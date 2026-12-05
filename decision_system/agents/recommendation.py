"""Agent de recommandation.

Deux modes :
* LLM : le modèle reçoit les faits (KPI, PRED) et les passages documentaires (DOC)
  et doit produire des recommandations en JSON citant ces identifiants ;
* règles : moteur déterministe (repli automatique si aucun LLM ou en cas d'échec).

Dans les deux cas, chaque recommandation porte la liste de ses preuves, ce qui
permet à l'agent critique de la vérifier.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from ..facts import Fact, format_value
from ..llm import LLMClient, LLMError
from ..rag.retriever import Retriever

PRIORITIES = ("haute", "moyenne", "basse")
FRESH = ("PRODUCE", "DAIRY", "BREAD/BAKERY", "MEATS", "POULTRY")
MAX_RECS = 12


@dataclass
class Recommendation:
    id: str
    title: str
    action: str
    rationale: str
    evidence: list[str]
    expected_impact: str = ""
    priority: str = "moyenne"
    owner: str = ""
    horizon: str = ""
    origin: str = "règles"
    status: str = "en_attente"          # valide | a_reviser | rejete
    critic_notes: list[str] = field(default_factory=list)
    confidence: float | None = None
    revisions: int = 0

    def text(self) -> str:
        return f"{self.title}. {self.action} {self.rationale} {self.expected_impact}"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Moteur de règles
# ---------------------------------------------------------------------------
class _RuleContext:
    def __init__(self, facts: list[Fact], docs: list[Fact], retriever: Retriever):
        self.facts, self.docs, self.retriever = facts, docs, retriever
        self.recs: list[tuple[float, Recommendation]] = []

    def by_metric(self, metric: str, dim: str | None = None) -> list[Fact]:
        return [f for f in self.facts if f.details.get("metric") == metric and f.value is not None
                and (dim is None or f.details.get("dim") == dim)]

    def one(self, metric: str, entity: str | None = None) -> Fact | None:
        for f in self.by_metric(metric):
            if entity is None or f.details.get("entity") == entity:
                return f
        return None

    def doc(self, query: str) -> str | None:
        hits = self.retriever.search(query, 1)
        if not hits:
            return None
        chunk = hits[0][0]
        if chunk.id not in {d.id for d in self.docs}:
            self.docs.append(chunk.to_fact(hits[0][1]))
        return chunk.id

    def add(self, weight: float, title: str, action: str, rationale: str, evidence: list,
            impact: str, priority: str, owner: str, horizon: str) -> None:
        ev = [e for e in dict.fromkeys(evidence) if e]
        self.recs.append((weight, Recommendation("", title, action, rationale, ev, impact, priority,
                                                 owner, horizon)))


def _v(f: Fact) -> str:
    return format_value(f.value, f.unit)


def _a(f: Fact) -> str:
    """Valeur absolue, quand le sens est déjà porté par le verbe (« supérieures de 12,3 % »)."""
    return format_value(abs(f.value), "pct" if f.unit in ("%", "pct") else f.unit)


def rule_based_recommendations(facts: list[Fact], docs: list[Fact], retriever: Retriever,
                               per_label: str = "jours") -> list[Recommendation]:
    ctx = _RuleContext(facts, docs, retriever)

    # 1. Réapprovisionnement guidé par la prévision
    for f in ctx.by_metric("forecast_growth"):
        ent = f.details.get("entity")
        if ent in (None, "global") or abs(f.value) < 8:
            continue
        hist = ctx.one("growth_28d", ent)
        if f.value > 0:
            ctx.add(abs(f.value), f"Relever les commandes de {ent}",
                    f"Augmenter les quantités commandées et le stock de sécurité de {ent} en ligne avec la "
                    f"hausse prévue ({_v(f)}), conformément à la procédure de réapprovisionnement.",
                    f"Le modèle prévoit une évolution de {_v(f)} des ventes de {ent} sur l'horizon de prévision."
                    + (f" Les ventes récentes évoluent déjà de {_v(hist)} sur 28 jours." if hist else ""),
                    [f.id, hist.id if hist else None, ctx.doc("réapprovisionnement fondé sur la prévision")],
                    "Réduction du risque de rupture sur la période de forte demande.",
                    "haute" if f.value >= 15 else "moyenne", "Supply chain", "Immédiat (14 jours)")
        else:
            ctx.add(abs(f.value), f"Réduire les commandes de {ent}",
                    f"Diminuer les commandes de {ent} pour éviter le surstock, la prévision étant en baisse "
                    f"({_v(f)}).",
                    f"Le modèle prévoit une évolution de {_v(f)} des ventes de {ent} par rapport à la période récente.",
                    [f.id, ctx.doc("prévision inférieure réduire les commandes surstock")],
                    "Baisse du stock immobilisé et de la casse.", "moyenne", "Supply chain",
                    "Immédiat (14 jours)")

    # 2. Catégories en déclin
    for f in ctx.by_metric("growth_90d", "category"):
        if f.value > -5:
            continue
        cat = f.details["entity"]
        up = ctx.one("promo_uplift", cat)
        extra, ev = "", [f.id, ctx.doc("catégories en déclin revue de catégorie")]
        if up is not None and up.value >= 10:
            extra = (f" L'effet promotionnel observé sur {cat} ({_v(up)}) justifie un test de promotion "
                     "ciblée sur des magasins pilotes avec magasins témoins.")
            ev += [up.id, ctx.doc("catégorie en recul promotion ciblée magasins pilotes témoins")]
        ctx.add(abs(f.value) * 1.5, f"Lancer une revue de catégorie {cat}",
                f"Conduire une revue de catégorie {cat} (prix vs concurrence, assortiment, visibilité en "
                f"rayon) et décider explicitement de relancer, maintenir ou réduire l'espace alloué.{extra}",
                f"Les ventes de {cat} évoluent de {_v(f)} sur 90 jours, au-delà du seuil de recul fixé par "
                "le plan stratégique.",
                ev, "Enrayer le déclin de la catégorie ou réallouer l'espace vers des catégories en croissance.",
                "haute" if f.value <= -10 else "moyenne", "Direction commerciale", "30 jours")

    # 3-4. Efficacité des promotions
    weak: list[tuple[Fact, Fact | None]] = []
    for f in ctx.by_metric("promo_uplift"):
        cat = f.details["entity"]
        freq = ctx.one("promo_frequency", cat)
        doc = ctx.doc("règle d'efficacité minimale promotion hausse des ventes")
        if f.value >= 10:
            over = freq is not None and freq.value > 50
            cap = 20 if cat in FRESH else 30
            action = (f"Concentrer le budget promotionnel sur {cat}, avec une remise plafonnée à {cap} % "
                      "et des opérations de 14 jours maximum.")
            if over:
                action += (f" La fréquence actuelle ({_v(freq)} des périodes) dépasse le plafond de 50 % : "
                           "réduire le nombre d'opérations en gardant les plus efficaces.")
            ctx.add(f.value, f"Prioriser les promotions sur {cat}", action,
                    f"Les ventes moyennes de {cat} sont supérieures de {_a(f)} les jours avec promotion, "
                    "au-dessus du seuil d'efficacité de 10 % de la politique promotionnelle.",
                    [f.id, freq.id if freq else None, doc,
                     ctx.doc("durée et fréquence promotion plafond 50 % du temps") if over else None,
                     ctx.doc("plafond de remise maximale")],
                    "Meilleur rendement du budget promotionnel.", "moyenne", "Direction commerciale",
                    "Prochain trimestre")
        elif f.value < 5:
            weak.append((f, freq))
    if weak:
        cats = [f.details["entity"] for f, _ in weak]
        details = "; ".join(f"{f.details['entity']} : {_v(f)}" + (f" (en promotion {_a(q)} du temps)" if q else "")
                            for f, q in weak)
        ev = [x.id for f, q in weak for x in (f, q) if x is not None]
        ctx.add(sum(5 - f.value for f, _ in weak), f"Réallouer le budget promotionnel de {', '.join(cats)}",
                f"Suspendre les mécaniques promotionnelles actuelles sur {', '.join(cats)} et réallouer le budget "
                "vers les catégories où l'effet promotionnel est le plus fort.",
                f"L'écart de ventes moyennes avec/sans promotion reste sous le seuil d'inefficacité de 5 % défini "
                f"par la politique promotionnelle — {details}.",
                ev + [ctx.doc("règle d'efficacité minimale promotion hausse des ventes")],
                "Économie de marge sans perte de volume significative.", "moyenne",
                "Direction commerciale", "Prochain trimestre")

    # 5. Magasins sous-performants
    for f in ctx.by_metric("growth_90d", "store"):
        if f.value > -5:
            continue
        store = f.details["entity"]
        severe = f.value <= -10
        ctx.add(abs(f.value) * 2, f"Plan d'action pour le {store}",
                f"Ouvrir un plan d'action magasin pour le {store} : diagnostic sous 30 jours (concurrence "
                "locale, effectifs, ruptures, qualité de service) et plan correctif chiffré"
                + (", avec revue par le comité de direction." if severe else "."),
                f"Les ventes du {store} évoluent de {_v(f)} sur 90 jours, au-delà du seuil de recul de 5 % "
                "défini par le plan stratégique" + (" (et du seuil de 10 % imposant une revue du comité)."
                                                    if severe else "."),
                [f.id, ctx.doc("magasins sous-performants plan d'action recul"),
                 ctx.doc("audit opérationnel baisse de performance")],
                "Identification des causes du décrochage et retour à la tendance du réseau.",
                "haute" if severe else "moyenne", "Direction régionale", "30 jours")

    # 6. Ruptures de stock (regroupées en une seule recommandation)
    zs = ctx.by_metric("zero_sales_share")
    if zs:
        pairs = [f"{f.details.get('category')} au {f.details.get('store')}" for f in zs]
        details = "; ".join(f"{p} : {_a(f)}" for p, f in zip(pairs, zs))
        title = (f"Audit de rupture : {pairs[0]}" if len(zs) == 1
                 else f"Audits de rupture sur {len(zs)} couples magasin × catégorie")
        ctx.add(max(f.value for f in zs) * 1.5, title,
                f"Déclencher sous 7 jours un audit de rupture pour {', '.join(pairs)} (stock informatique vs "
                "physique, délais fournisseurs, respect du plan de commande).",
                f"Part des {per_label} d'ouverture sans aucune vente, au-dessus du seuil de 5 % de la procédure "
                f"de gestion des stocks — {details}.",
                [f.id for f in zs] + [ctx.doc("détection des ruptures ventes nulles audit")],
                "Récupération des ventes perdues par indisponibilité.",
                "haute" if max(f.value for f in zs) >= 10 else "moyenne", "Responsables magasins", "7 jours")

    # 7. Effectifs et saisonnalité hebdomadaire
    peak, low = ctx.one("weekday_peak"), ctx.one("weekday_low")
    if peak is not None and peak.value >= 10:
        ctx.add(peak.value * 0.8, f"Renforcer les effectifs le {peak.details['entity']}",
                f"Renforcer les effectifs en caisse le {peak.details['entity']} et planifier les réassorts la "
                "veille au soir" + (f" ; programmer inventaires et formations le {low.details['entity']}."
                                    if low is not None else "."),
                f"Les ventes du {peak.details['entity']} sont supérieures de {_a(peak)} à la moyenne de la "
                "semaine (seuil de pic : 10 %)"
                + (f", celles du {low.details['entity']} inférieures de {_a(low)}." if low is not None else "."),
                [peak.id, low.id if low else None, ctx.doc("planification des effectifs jours de pic")],
                "Réduction de l'attente en caisse et des ruptures en rayon aux heures de pointe.",
                "basse", "Direction des opérations", "Prochain planning")

    # 8. Jours fériés
    hol = ctx.one("holiday_effect")
    if hol is not None and hol.value >= 10:
        ctx.add(hol.value * 0.5, "Préparer les jours fériés",
                "Augmenter les effectifs d'au moins 20 % les jours fériés et la veille, majorer le stock de "
                "sécurité de 20 % sur les 7 jours précédents, et éviter les promotions sur les catégories "
                "déjà en forte demande.",
                f"Les ventes moyennes des jours fériés sont supérieures de {_a(hol)} à celles des jours normaux.",
                [hol.id, ctx.doc("jours fériés effectifs augmentés"),
                 ctx.doc("stock de sécurité majoré jour férié"),
                 ctx.doc("périodes de forte affluence promotions déconseillées")],
                "Ventes captées pendant les pics sans cannibalisation par les promotions.", "moyenne",
                "Opérations et supply chain", "Avant le prochain jour férié")

    # 9. Qualité des données
    anom = ctx.one("anomaly_count")
    if anom is not None and anom.value > 0:
        ex = ", ".join(anom.details.get("exemples", [])[:3])
        ctx.add(min(anom.value, 10), "Qualifier les anomalies de ventes",
                "Faire qualifier les anomalies détectées par le contrôle de gestion sous 10 jours ouvrés, "
                "corriger les erreurs et les exclure de l'entraînement du modèle de prévision.",
                f"{int(anom.value)} point(s) de ventes dépassent 3 fois la médiane glissante du magasin"
                + (f" (ex. {ex})." if ex else "."),
                [anom.id, ctx.doc("anomalies qualité des données traitement")],
                "Prévisions et KPIs plus fiables.", "basse", "Contrôle de gestion / équipe data", "10 jours")

    # 10. Adoption du modèle de prévision
    gain, wape, base = ctx.one("wape_gain"), ctx.one("wape_model"), ctx.one("wape_baseline")
    if gain is not None and gain.value > 0 and wape is not None and base is not None:
        ctx.add(gain.value * 0.3, "Utiliser le modèle de prévision pour le réapprovisionnement",
                "Brancher les prévisions du modèle sur le calcul des commandes et suivre son erreur chaque "
                "mois (réentraînement si dégradation de plus de 5 points).",
                f"Sur le backtest, le modèle obtient une erreur (WAPE) de {_v(wape)} contre {_v(base)} pour la "
                f"méthode naïve saisonnière, soit une réduction de {_v(gain)}.",
                [wape.id, base.id, gain.id, ctx.doc("qualité de la prévision méthode naïve backtest")],
                "Commandes mieux calibrées : moins de ruptures et de surstocks.", "moyenne",
                "Équipe data et supply chain", "1 mois")

    ranked = sorted(ctx.recs, key=lambda wr: (PRIORITIES.index(wr[1].priority), -wr[0]))[:MAX_RECS]
    recs = [r for _, r in ranked]
    for i, r in enumerate(recs, 1):
        r.id = f"REC-{i:02d}"
    return recs


# ---------------------------------------------------------------------------
# Mode LLM
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """Tu es l'agent de recommandation d'une plateforme d'aide à la décision pour un réseau de magasins.
Tu reçois des FAITS calculés (identifiants KPI-xxx et PRED-xxx) et des EXTRAITS de documents internes (DOC-...).

Règles strictes :
1. N'utilise QUE les chiffres présents dans les faits ou les documents fournis, recopiés tels quels. Ne calcule aucun nouveau chiffre.
2. Chaque recommandation cite dans "preuves" au moins un identifiant KPI ou PRED ET au moins un identifiant DOC.
3. Respecte les règles des documents internes (plafonds de remise, seuils, délais).
4. Recommandations concrètes et actionnables, rédigées en français, sans généralités.
5. Réponds uniquement avec un objet JSON valide."""

SCHEMA = """{"recommandations": [{"titre": "...", "action": "...", "justification": "...",
 "preuves": ["KPI-001", "DOC-..."], "impact_attendu": "...", "priorite": "haute|moyenne|basse",
 "responsable": "...", "horizon": "..."}]}"""


def _context_block(facts: list[Fact], docs: list[Fact]) -> str:
    lines = ["FAITS :"] + [f.short() for f in facts] + ["", "EXTRAITS DE DOCUMENTS :"]
    lines += [f"[{d.id}] {d.label} : {d.details.get('texte', '')}" for d in docs]
    return "\n".join(lines)


def _parse_llm_recs(obj, origin: str) -> list[Recommendation]:
    items = obj.get("recommandations", obj) if isinstance(obj, dict) else obj
    recs = []
    for i, it in enumerate(items or [], 1):
        if not isinstance(it, dict):
            continue
        prio = str(it.get("priorite", "moyenne")).lower()
        recs.append(Recommendation(
            id=str(it.get("id") or f"REC-{i:02d}"), title=str(it.get("titre", "")).strip(),
            action=str(it.get("action", "")).strip(), rationale=str(it.get("justification", "")).strip(),
            evidence=[str(e).strip() for e in it.get("preuves", []) if str(e).strip()],
            expected_impact=str(it.get("impact_attendu", "")), owner=str(it.get("responsable", "")),
            horizon=str(it.get("horizon", "")), priority=prio if prio in PRIORITIES else "moyenne",
            origin=origin))
    return recs[:MAX_RECS]


def llm_recommendations(llm: LLMClient, facts: list[Fact], docs: list[Fact]) -> list[Recommendation]:
    user = (f"{_context_block(facts, docs)}\n\nProduis 6 à 8 recommandations prioritaires, au format :\n{SCHEMA}")
    recs = _parse_llm_recs(llm.complete_json(SYSTEM_PROMPT, user), llm.name)
    for i, r in enumerate(recs, 1):
        r.id = f"REC-{i:02d}"
    if not recs:
        raise LLMError("Le LLM n'a renvoyé aucune recommandation exploitable")
    return recs


def llm_revise(llm: LLMClient, recs: list[Recommendation], facts: list[Fact],
               docs: list[Fact]) -> list[Recommendation]:
    to_fix = [r for r in recs if r.status == "a_reviser"]
    keep = [r for r in recs if r.status == "valide"]
    payload = [{"id": r.id, "titre": r.title, "action": r.action, "justification": r.rationale,
                "preuves": r.evidence, "impact_attendu": r.expected_impact, "priorite": r.priority,
                "responsable": r.owner, "horizon": r.horizon, "problemes_signales": r.critic_notes}
               for r in to_fix]
    user = (f"{_context_block(facts, docs)}\n\nL'agent critique a signalé des problèmes sur ces recommandations :\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=1)}\n\nCorrige-les (chiffres exacts, preuves valides, "
            f"respect des règles) en conservant leur \"id\". Format :\n{SCHEMA}")
    revised = _parse_llm_recs(llm.complete_json(SYSTEM_PROMPT, user), llm.name)
    by_id = {r.id: r for r in to_fix}
    out = list(keep)
    for r in revised:
        old = by_id.pop(r.id, None)
        r.revisions = (old.revisions if old else 0) + 1
        out.append(r)
    out += list(by_id.values())  # non renvoyées par le LLM : conservées telles quelles
    return sorted(out, key=lambda r: r.id)


def generate_recommendations(llm: LLMClient, facts: list[Fact], docs: list[Fact], retriever: Retriever,
                             per_label: str = "jours", previous: list[Recommendation] | None = None
                             ) -> tuple[list[Recommendation], str]:
    """Renvoie (recommandations, journal). Repli sur les règles si le LLM échoue."""
    if previous is not None:  # tour de révision demandé par le critique
        if llm.enabled and any(r.origin != "règles" for r in previous):
            try:
                return llm_revise(llm, previous, facts, docs), f"révision par {llm.name}"
            except Exception as exc:
                note = f"révision LLM impossible ({exc}); recommandations à réviser retirées"
        else:
            note = "mode règles : recommandations à réviser retirées"
        return [r for r in previous if r.status == "valide"], note
    if llm.enabled:
        try:
            return llm_recommendations(llm, facts, docs), f"générées par {llm.name}"
        except Exception as exc:
            recs = rule_based_recommendations(facts, docs, retriever, per_label)
            return recs, f"échec LLM ({exc}) → repli sur le moteur de règles"
    return rule_based_recommendations(facts, docs, retriever, per_label), "générées par le moteur de règles"

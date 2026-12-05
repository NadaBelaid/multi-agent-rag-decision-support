"""Assistant décisionnel (questions / réponses façon chat).

Fonctionnement, en 3 temps :
1. Recherche : la question est comparée (TF-IDF) à une base de connaissances
   construite à partir des résultats des agents : faits KPI/PRED, tableaux
   détaillés (TAB, un fait par magasin, famille, mois...), recommandations (REC)
   et documents métier (DOC).
2. Réponse : le LLM répond UNIQUEMENT à partir de ces éléments et cite leurs
   identifiants. En cas d'indisponibilité, le LLM de secours prend le relais ;
   sans LLM, l'assistant affiche directement les éléments trouvés.
3. Vérification : les identifiants cités doivent exister et chaque pourcentage
   doit correspondre à un fait (même contrôle que l'agent critique).
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .agents.critic import verify_numbers
from .facts import Fact, FactRegistry, format_value
from .rag.retriever import FRENCH_STOPWORDS

ID_RE = re.compile(r"\b(?:KPI|PRED|TAB)-\d{3}\b|\bREC-\d{2}\b|\bDOC-[\w]+-\d+\b")

SYSTEM = """Tu es l'assistant décisionnel d'un réseau de magasins. Tu réponds aux questions des managers
à partir du CONTEXTE fourni (résultats calculés par les agents d'analyse et de prévision, recommandations
validées et documents internes).

Règles :
- Réponds en français, de façon concise : 2 à 6 phrases, ou une courte liste.
- Chaque chiffre doit venir du CONTEXTE, recopié tel quel, suivi de son identifiant entre crochets, ex. [KPI-012].
- Si l'information demandée n'est pas dans le CONTEXTE, dis-le clairement puis indique ce qui s'en rapproche.
- N'invente aucun chiffre, aucun magasin, aucune règle. Ne fais pas de calcul nouveau.
- L'effet des promotions est une association, pas une causalité prouvée : ne le présente pas autrement."""


def now_str() -> str:
    tz = os.getenv("APP_TIMEZONE", "Africa/Tunis")
    try:
        from zoneinfo import ZoneInfo

        return datetime.now(ZoneInfo(tz)).strftime("%d/%m/%Y %H:%M:%S")
    except Exception:
        return datetime.now().strftime("%d/%m/%Y %H:%M:%S")


# ---------------------------------------------------------------------------
# Base de connaissances
# ---------------------------------------------------------------------------
def table_facts(state) -> list[Fact]:
    """Faits détaillés (TAB-xxx) tirés des tableaux des agents, pour couvrir plus de questions."""
    an, pr, ds = state["analysis"], state["prediction"], state["dataset"]
    unit, reg = an.unit, FactRegistry("TAB", "kpi", "tableaux_agents")

    st = an.tables["magasins"]
    total = st["ventes"].sum()
    for r in st.itertuples():
        meta = ", ".join(f"{pre}{getattr(r, c)}" for c, pre in (("city", ""), ("type", "type "))
                         if hasattr(r, c) and str(getattr(r, c)) != "nan")
        name = f"{r.store}" + (f" ({meta})" if meta else "")
        reg.add(f"Ventes totales du {name}", r.ventes, unit, scope=f"magasin={r.store}")
        reg.add(f"Part du {name} dans les ventes totales", r.ventes / total * 100, "pct", scope=f"magasin={r.store}")
        if not np.isnan(r.croissance_90j_pct):
            reg.add(f"Croissance des ventes du {name} (90 derniers jours vs 90 précédents)",
                    r.croissance_90j_pct, "%", scope=f"magasin={r.store}")
    for r in an.tables["categories"].itertuples():
        reg.add(f"Ventes totales de la famille {r.category}", r.ventes, unit, scope=f"famille={r.category}")
        reg.add(f"Part de la famille {r.category} dans les ventes", r.part_pct, "pct", scope=f"famille={r.category}")
        for col, lab in (("croissance_28j_pct", "28"), ("croissance_90j_pct", "90")):
            v = getattr(r, col)
            if not np.isnan(v):
                reg.add(f"Croissance des ventes de la famille {r.category} ({lab} derniers jours vs {lab} précédents)",
                        v, "%", scope=f"famille={r.category}")
    promo = an.tables.get("promotions")
    if promo is not None and not promo.empty:
        for r in promo.itertuples():
            reg.add(f"Hausse des ventes moyennes de {r.category} avec promotion vs sans", r.uplift_pct, "%",
                    scope=f"famille={r.category}")
    wd = an.tables.get("jours_semaine")
    if wd is not None:
        for r in wd.itertuples():
            reg.add(f"Ventes du {r.jour} par rapport à la moyenne de la semaine", r.indice_pct, "%")

    mois = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
            "novembre", "décembre"]
    monthly = ds.sales.set_index("date")["sales"].resample("MS").sum()
    for d, v in monthly.items():
        reg.add(f"Ventes totales du mois de {mois[d.month - 1]} {d.year} ({d.strftime('%m/%Y')})", v, unit,
                scope=f"mois={d.strftime('%Y-%m')}")

    per = ds.period_label
    for r in pr.series_metrics.itertuples():
        reg.add(f"Ventes prévues pour {r.series} sur les {pr.horizon} prochains {per}",
                r.prevision_periodes_suivantes, unit, scope=f"série={r.series}")
        if not np.isnan(r.croissance_prevue_pct):
            reg.add(f"Évolution prévue des ventes de {r.series} ({pr.horizon} prochains {per} vs {pr.horizon} derniers)",
                    r.croissance_prevue_pct, "%", scope=f"série={r.series}")
        reg.add(f"Erreur de prévision (WAPE) pour {r.series}", r.wape_modele_pct, "pct", scope=f"série={r.series}")
    daily = pr.forecast.groupby("date")["yhat"].sum()
    if len(daily):
        reg.add(f"Pic de demande prévu le {daily.idxmax().strftime('%d/%m/%Y')} (ventes prévues ce jour-là)",
                daily.max(), unit)
    return reg.facts


class Assistant:
    def __init__(self, state, llm):
        self.state, self.llm = state, llm
        self.facts = state["analysis"].facts + state["prediction"].facts + table_facts(state)
        self.recs = state["recommendations"] + state.get("rejected", [])
        self.docs = [c.to_fact() for c in state["retriever"].chunks]
        self.items: list[tuple[str, str, object]] = []   # (id, texte indexé, objet)
        for f in self.facts:
            self.items.append((f.id, f"{f.label} {f.scope}", f))
        for r in self.recs:
            self.items.append((r.id, f"recommandation {r.title} {r.action} {r.rationale}", r))
        for d in self.docs:
            self.items.append((d.id, f"{d.label} {d.details.get('texte', '')}", d))
        self.vec = TfidfVectorizer(strip_accents="unicode", lowercase=True, stop_words=FRENCH_STOPWORDS,
                                   token_pattern=r"(?u)\b\w+\b", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([t for _, t, _ in self.items])
        self.known_ids = {i for i, _, _ in self.items}

    def search(self, query: str, k_facts: int = 14, k_recs: int = 4, k_docs: int = 3):
        scores = cosine_similarity(self.vec.transform([query]), self.matrix).ravel()
        order = np.argsort(-scores)
        facts, recs, docs = [], [], []
        for i in order:
            if scores[i] <= 0:
                break
            _, _, obj = self.items[i]
            if isinstance(obj, Fact) and obj.kind == "document":
                if len(docs) < k_docs:
                    docs.append(obj)
            elif isinstance(obj, Fact):
                if len(facts) < k_facts:
                    facts.append(obj)
            elif len(recs) < k_recs:
                recs.append(obj)
        return facts, recs, docs

    def headline(self) -> list[Fact]:
        return [f for f in self.facts if f.details.get("metric") in
                ("growth_28d", "growth_90d", "forecast_growth", "forecast_total", "wape_model")
                and f.details.get("entity", "global") == "global"]

    @staticmethod
    def _context(facts, recs, docs) -> str:
        lines = ["FAITS :"] + [f.short() for f in facts]
        if recs:
            lines += ["", "RECOMMANDATIONS :"] + [f"[{r.id}] ({r.status}, priorité {r.priority}) {r.title} : {r.action}"
                                                  for r in recs]
        if docs:
            lines += ["", "DOCUMENTS :"] + [f"[{d.id}] {d.label} : {d.details.get('texte', '')}" for d in docs]
        return "\n".join(lines)

    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        t0 = time.perf_counter()
        matched, recs, docs = self.search(question)
        facts = matched + [f for f in self.headline() if f not in matched]
        sources = [f.id for f in facts] + [r.id for r in recs] + [d.id for d in docs]
        recent = [m for m in (history or []) if m["role"] in ("user", "assistant")][-6:]
        convo = "\n".join(f"{'Utilisateur' if m['role'] == 'user' else 'Assistant'} : {m['content']}" for m in recent)
        user = (f"CONTEXTE :\n{self._context(facts, recs, docs)}\n\n"
                + (f"CONVERSATION RÉCENTE :\n{convo}\n\n" if convo else "")
                + f"QUESTION : {question}")
        if self.llm.enabled:
            try:
                text = self.llm.complete(SYSTEM, user, json_mode=False)
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                docs_text = " ".join(d.details.get("texte", "") for d in docs)
                unknown = sorted({i for i in ID_RE.findall(text) if i not in self.known_ids})
                unverified = verify_numbers(text, self.facts, docs_text)
                return {"content": text, "mode": self.llm.name, "sources": sources,
                        "verifie": not unknown and not unverified,
                        "problemes": ([f"Identifiants inconnus : {', '.join(unknown)}"] if unknown else [])
                        + ([f"Pourcentages non vérifiables : {', '.join(unverified)}"] if unverified else []),
                        "duree_s": round(time.perf_counter() - t0, 1)}
            except Exception as exc:
                note = f"LLM indisponible ({str(exc)[:120]}…). "
        else:
            note = "Aucun LLM configuré. "
        parts = [f"- {f.short()}" for f in (matched[:6] or self.headline())]
        parts += [f"- [{r.id}] {r.title}" for r in recs[:2]]
        parts += [f"- [{d.id}] {d.label} : « {d.details.get('texte', '')[:250]}… »" for d in docs[:1]]
        bullets = "\n".join(parts)
        return {"content": f"{note}Voici les éléments les plus proches de votre question dans les résultats des agents :\n\n"
                           f"{bullets}", "mode": "recherche sans LLM", "sources": sources, "verifie": True,
                "problemes": [], "duree_s": round(time.perf_counter() - t0, 1)}

    def lookup(self, item_id: str):
        for i, _, obj in self.items:
            if i == item_id:
                return obj
        return None

    def describe(self, item_id: str) -> str:
        obj = self.lookup(item_id)
        if obj is None:
            return item_id
        if isinstance(obj, Fact):
            if obj.kind == "document":
                return f"{obj.id} — {obj.label}"
            return f"{obj.id} — {obj.label} = {format_value(obj.value, obj.unit)}"
        return f"{obj.id} — {obj.title}"


# ---------------------------------------------------------------------------
# Historique persistant
# ---------------------------------------------------------------------------
def load_history(path: str | Path) -> list[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_history(path: str | Path, history: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")

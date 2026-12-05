"""Agent critique : validation des recommandations et de leurs preuves.

Deux niveaux de contrôle :

1. Contrôles déterministes (toujours actifs, non contournables) :
   * les preuves citées existent (KPI/PRED/DOC) ;
   * au moins une preuve chiffrée (KPI ou PRED) et une preuve documentaire (DOC) ;
   * chaque pourcentage cité dans le texte correspond à une preuve citée ;
   * respect des règles métier extraites des documents (plafond de remise...) ;
   * cohérence du sens de l'action avec la prévision citée ;
   * détection de signaux contradictoires (tendance passée vs prévision).
2. Revue par un LLM (optionnelle) : pertinence, clarté, cohérence métier.
   Le LLM peut demander une révision mais ne peut pas rejeter seul : seuls les
   contrôles déterministes rejettent.

Verdicts : « valide », « a_reviser », « rejete ».
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..facts import Fact, format_value
from ..llm import LLMClient
from ..rag.retriever import Retriever
from .recommendation import Recommendation

SEVERITY = {"valide": 0, "a_reviser": 1, "rejete": 2}
PCT_RE = re.compile(r"([+\-−]?\s?\d+(?:[.,]\d+)?)\s?%")
REMISE_RE = re.compile(r"remise[^.%]{0,60}?(\d+(?:[.,]\d+)?)\s?%", re.I)
FRESH = ("PRODUCE", "DAIRY", "BREAD/BAKERY", "MEATS", "POULTRY")


@dataclass
class CriticResult:
    round: int
    verdicts: list[dict] = field(default_factory=list)
    policies: dict = field(default_factory=dict)
    reviewer: str = "contrôles déterministes"

    @property
    def counts(self) -> dict:
        out = {"valide": 0, "a_reviser": 0, "rejete": 0}
        for v in self.verdicts:
            out[v["verdict"]] += 1
        return out


def _num(txt: str) -> float:
    return abs(float(txt.replace("−", "-").replace(" ", "").replace(",", ".")))


def percentages(text: str) -> list[float]:
    return [_num(m) for m in PCT_RE.findall(text)]


def _matches(x: float, allowed: list[float]) -> bool:
    return any(abs(x - a) <= 0.55 or (a and abs(x - a) / abs(a) <= 0.03) for a in allowed)


def extract_policies(retriever: Retriever) -> dict:
    """Lit les règles chiffrées directement dans les documents métier."""
    text = " ".join(c.text for c in retriever.chunks)
    pol = {}
    m = re.search(r"remise maximale autorisée est de (\d+(?:[.,]\d+)?)\s?%", text, re.I)
    if m:
        pol["remise_max_pct"] = _num(m.group(1))
    m = re.search(r"produits frais[^.]*?limitées à (\d+(?:[.,]\d+)?)\s?%", text, re.I)
    if m:
        pol["remise_max_frais_pct"] = _num(m.group(1))
    return pol


def verify_numbers(text: str, facts: list[Fact], docs_text: str = "") -> list[str]:
    """Pourcentages du texte absents des faits fournis (utilisé aussi pour la synthèse du rapport)."""
    allowed = [abs(f.value) for f in facts if f.value is not None and f.unit in ("%", "pct")]
    allowed += percentages(docs_text)
    return [f"{x:g} %" for x in percentages(text) if not _matches(x, allowed)]


class Critic:
    def __init__(self, facts: list[Fact], docs: list[Fact], retriever: Retriever, llm: LLMClient):
        self.facts = {f.id: f for f in facts}
        self.docs = {d.id: d for d in docs}
        self.retriever = retriever
        self.llm = llm
        self.policies = extract_policies(retriever)

    def _lookup(self, eid: str) -> Fact | None:
        if eid in self.facts:
            return self.facts[eid]
        if eid in self.docs:
            return self.docs[eid]
        chunk = self.retriever.get(eid)
        return chunk.to_fact() if chunk else None

    # ------------------------------------------------------------------
    def check(self, rec: Recommendation) -> dict:
        issues: list[str] = []      # bloquants pour la validation
        warnings: list[str] = []    # n'empêchent pas la validation, baissent la confiance
        verdict = "valide"

        def escalate(level: str) -> None:
            nonlocal verdict
            if SEVERITY[level] > SEVERITY[verdict]:
                verdict = level

        found = {e: self._lookup(e) for e in rec.evidence}
        missing = [e for e, f in found.items() if f is None]
        cited = [f for f in found.values() if f is not None]
        if not rec.evidence:
            issues.append("Aucune preuve citée.")
            escalate("rejete")
        if missing:
            issues.append(f"Preuves inexistantes : {', '.join(missing)}.")
            escalate("rejete")
        data_ev = [f for f in cited if f.kind in ("kpi", "prediction")]
        doc_ev = [f for f in cited if f.kind == "document"]
        if rec.evidence and not data_ev:
            issues.append("Aucune preuve chiffrée (KPI ou PRED) : la recommandation n'est pas fondée sur les données.")
            escalate("a_reviser")
        if rec.evidence and not doc_ev:
            issues.append("Aucun document métier cité : conformité aux règles internes non démontrée.")
            escalate("a_reviser")

        # chiffres cités vs preuves
        docs_text = " ".join(d.details.get("texte", "") for d in doc_ev)
        # un niveau de remise proposé est un paramètre de décision, contrôlé par la règle de plafond ci-dessous
        claims = REMISE_RE.sub(" ", rec.text())
        unverified = verify_numbers(claims, data_ev, docs_text)
        if unverified:
            elsewhere = []
            for u in unverified:
                x = _num(u.replace("%", ""))
                hit = [f.id for f in self.facts.values() if f.value is not None and f.unit in ("%", "pct")
                       and _matches(x, [abs(f.value)])]
                if hit:
                    elsewhere.append(f"{u} → présent dans {hit[0]}, non cité")
            issues.append("Chiffres non vérifiables avec les preuves citées : " + ", ".join(unverified)
                          + (f" ({'; '.join(elsewhere)})" if elsewhere else "") + ".")
            escalate("a_reviser")

        # règles métier : plafonds de remise
        text = rec.text()
        for m in REMISE_RE.finditer(text):
            val = _num(m.group(1))
            cap = self.policies.get("remise_max_pct")
            fresh_cap = self.policies.get("remise_max_frais_pct")
            if cap is not None and val > cap:
                issues.append(f"Remise de {val:g} % supérieure au plafond de {cap:g} % de la politique promotionnelle.")
                escalate("rejete")
            elif fresh_cap is not None and val > fresh_cap and any(c in text for c in FRESH):
                issues.append(f"Remise de {val:g} % sur des produits frais (plafond : {fresh_cap:g} %).")
                escalate("a_reviser")

        # cohérence du sens de l'action avec la prévision
        fg = [f for f in data_ev if f.details.get("metric") == "forecast_growth"]
        low = (rec.title + " " + rec.action).lower()
        if fg:
            up = re.search(r"(relever|augmenter|renforcer)[^.]{0,40}(command|stock)", low)
            down = re.search(r"(réduire|diminuer|baisser)[^.]{0,40}(command|stock)", low)
            if up and all(f.value < 0 for f in fg):
                issues.append("Hausse des commandes recommandée alors que la prévision citée est en baisse.")
                escalate("a_reviser")
            if down and all(f.value > 0 for f in fg):
                issues.append("Baisse des commandes recommandée alors que la prévision citée est en hausse.")
                escalate("a_reviser")

        # signaux contradictoires sur une même entité (tendance passée vs prévision)
        for f in data_ev:
            ent = f.details.get("entity")
            if f.details.get("metric") not in ("growth_90d", "forecast_growth") or ent in (None, "global"):
                continue
            other_metric = "forecast_growth" if f.details["metric"] == "growth_90d" else "growth_90d"
            other = next((o for o in self.facts.values() if o.details.get("metric") == other_metric
                          and o.details.get("entity") == ent and o.value is not None), None)
            if other and f.value * other.value < 0 and min(abs(f.value), abs(other.value)) >= 3:
                msg = (f"Signaux contradictoires pour {ent} : {f.id} ({format_value(f.value, f.unit)}) "
                       f"vs {other.id} ({format_value(other.value, other.unit)}) — à confirmer par un responsable métier.")
                if msg not in warnings:
                    warnings.append(msg)

        return {"id": rec.id, "verdict": verdict, "issues": issues, "warnings": warnings,
                "checks": {"preuves_existantes": not missing and bool(rec.evidence),
                           "preuve_chiffree": bool(data_ev), "preuve_documentaire": bool(doc_ev),
                           "chiffres_verifies": not unverified}}

    # ------------------------------------------------------------------
    def llm_review(self, recs: list[Recommendation]) -> dict[str, dict]:
        payload = []
        for r in recs:
            ev = []
            for e in r.evidence:
                f = self._lookup(e)
                if f is not None:
                    ev.append(f.short() + (f" : {f.details.get('texte', '')}" if f.kind == "document" else ""))
            payload.append({"id": r.id, "titre": r.title, "action": r.action, "justification": r.rationale,
                            "impact_attendu": r.expected_impact, "preuves": ev})
        system = ("Tu es l'agent critique d'une plateforme d'aide à la décision. Tu vérifies que chaque "
                  "recommandation est logiquement justifiée par ses preuves, actionnable, conforme aux documents "
                  "internes cités, et qu'elle ne surinterprète pas les données (corrélation ≠ causalité). "
                  "Sois exigeant mais juste. Réponds uniquement en JSON.")
        user = (json.dumps(payload, ensure_ascii=False, indent=1) +
                '\n\nFormat : {"evaluations": [{"id": "REC-01", "verdict": "valide|a_reviser", '
                '"problemes": ["..."], "confiance": 0.0-1.0}]}')
        obj = self.llm.complete_json(system, user)
        items = obj.get("evaluations", []) if isinstance(obj, dict) else obj
        return {str(i.get("id")): i for i in items if isinstance(i, dict)}

    def review(self, recs: list[Recommendation], round_no: int) -> CriticResult:
        res = CriticResult(round_no, policies=self.policies)
        llm_eval: dict[str, dict] = {}
        if self.llm.enabled and recs:
            try:
                llm_eval = self.llm_review(recs)
                res.reviewer = f"contrôles déterministes + {self.llm.name}"
            except Exception as exc:
                res.reviewer = f"contrôles déterministes (revue LLM indisponible : {exc.__class__.__name__})"
        for rec in recs:
            v = self.check(rec)
            conf = 1.0 - 0.1 * len(v["warnings"])
            le = llm_eval.get(rec.id)
            if le:
                lv = str(le.get("verdict", "valide")).lower().replace("é", "e").replace(" ", "_")
                probs = [f"[LLM] {p}" for p in le.get("problemes", []) if p]
                if lv != "valide" and v["verdict"] == "valide":
                    v["verdict"] = "a_reviser"
                    v["issues"] += probs or ["[LLM] Révision demandée."]
                else:
                    v["warnings"] += probs
                try:
                    conf *= float(le.get("confiance", 1.0))
                except (TypeError, ValueError):
                    pass
            if v["verdict"] == "a_reviser":
                conf -= 0.25
            elif v["verdict"] == "rejete":
                conf = 0.0
            v["confidence"] = round(max(0.0, min(1.0, conf)), 2)
            rec.status, rec.confidence = v["verdict"], v["confidence"]
            rec.critic_notes = v["issues"] + v["warnings"]
            res.verdicts.append(v)
        return res

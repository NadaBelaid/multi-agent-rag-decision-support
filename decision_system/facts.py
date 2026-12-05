"""Faits vérifiables (« preuves ») partagés entre les agents.

Chaque chiffre produit par l'agent d'analyse ou l'agent de prédiction devient un
``Fact`` doté d'un identifiant stable (KPI-001, PRED-004...). Les recommandations
doivent citer ces identifiants, et l'agent critique vérifie qu'ils existent et
que les chiffres mentionnés correspondent.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Fact:
    id: str
    kind: str          # "kpi" | "prediction" | "document"
    label: str         # phrase lisible, ex. « Croissance des ventes BEVERAGES (28 derniers jours) »
    value: float | None
    unit: str = ""     # "%", "ventes", "jours", "ratio", ...
    scope: str = "global"
    source: str = ""   # module ou document d'origine
    details: dict[str, Any] = field(default_factory=dict)

    def short(self) -> str:
        """Représentation compacte utilisée dans les prompts et le rapport."""
        if self.value is None:
            return f"[{self.id}] {self.label}"
        return f"[{self.id}] {self.label} = {format_value(self.value, self.unit)}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def format_value(value: float, unit: str = "") -> str:
    if unit == "%":      # variation signée
        return f"{value:+.1f} %".replace(".", ",")
    if unit == "pct":    # part ou taux non signé
        return f"{value:.1f} %".replace(".", ",")
    if unit == "ratio":
        return f"x{value:.2f}".replace(".", ",")
    if float(value).is_integer() and abs(value) < 1000:
        return f"{int(value)} {unit}".strip()
    if abs(value) >= 1000:
        txt = f"{value:,.0f}".replace(",", " ")
    else:
        txt = f"{value:.2f}".replace(".", ",")
    return f"{txt} {unit}".strip()


class FactRegistry:
    """Attribue des identifiants séquentiels par préfixe."""

    def __init__(self, prefix: str, kind: str, source: str):
        self.prefix = prefix
        self.kind = kind
        self.source = source
        self.facts: list[Fact] = []

    def add(self, label: str, value: float | None, unit: str = "", scope: str = "global",
            **details: Any) -> Fact:
        fid = f"{self.prefix}-{len(self.facts) + 1:03d}"
        if value is not None:
            value = float(round(value, 4))
        fact = Fact(fid, self.kind, label, value, unit, scope, self.source, details)
        self.facts.append(fact)
        return fact

"""Générateur de données de TEST au format Kaggle Favorita (utilisé uniquement par pytest).

La plateforme elle-même travaille exclusivement sur les données Kaggle réelles.
Ici, des situations connues sont injectées pour vérifier que les agents les
retrouvent (vérité terrain) :

* BEVERAGES en forte croissance, CLEANING en déclin sur les 6 derniers mois ;
* le Magasin 7 décroche sur les 120 derniers jours ;
* des ruptures de stock (ventes nulles) sur DAIRY au Magasin 4 ;
* des effets promotionnels très différents selon les familles ;
* deux journées aberrantes (erreur de saisie) au Magasin 2.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


FAMILIES = {
    # famille: (niveau de base, taux de promo, effet par article promu, croissance annuelle)
    "GROCERY I": (900, 6.0, 0.010, 0.04),
    "BEVERAGES": (600, 4.0, 0.030, 0.25),
    "PRODUCE": (450, 2.0, 0.004, 0.05),
    "CLEANING": (300, 3.0, 0.012, -0.02),
    "DAIRY": (280, 2.0, 0.015, 0.03),
    "BREAD/BAKERY": (160, 1.0, 0.006, 0.02),
    "POULTRY": (140, 1.0, 0.020, 0.03),
    "MEATS": (130, 1.0, 0.018, 0.01),
    "PERSONAL CARE": (110, 2.0, 0.045, 0.06),
    "HOME CARE": (90, 1.5, 0.008, 0.00),
}

STORES = [
    (1, "Quito", "Pichincha", "A", 1.40), (2, "Quito", "Pichincha", "B", 1.10),
    (3, "Guayaquil", "Guayas", "A", 1.30), (4, "Guayaquil", "Guayas", "C", 0.80),
    (5, "Cuenca", "Azuay", "B", 0.95), (6, "Ambato", "Tungurahua", "D", 0.70),
    (7, "Manta", "Manabi", "C", 0.85), (8, "Loja", "Loja", "D", 0.60),
    (9, "Machala", "El Oro", "E", 0.55), (10, "Santo Domingo", "Santo Domingo", "B", 0.90),
]

START, END = "2024-11-01", "2026-10-31"


def _holidays() -> pd.DataFrame:
    rows = []
    for year in (2024, 2025, 2026):
        for md, desc in [("01-01", "Primer dia del ano"), ("05-01", "Dia del Trabajo"),
                         ("05-24", "Batalla de Pichincha"), ("08-10", "Primer Grito de Independencia"),
                         ("10-09", "Independencia de Guayaquil"), ("11-02", "Dia de Difuntos"),
                         ("11-03", "Independencia de Cuenca"), ("12-25", "Navidad"),
                         ("12-24", "Navidad-1"), ("12-31", "Primer dia del ano-1")]:
            rows.append((f"{year}-{md}", "Holiday", "National", "Ecuador", desc, False))
        carnival = {2024: None, 2025: "2025-03-03", 2026: "2026-02-16"}[year]
        if carnival:
            rows.append((carnival, "Holiday", "National", "Ecuador", "Carnaval", False))
    return pd.DataFrame(rows, columns=["date", "type", "locale", "locale_name", "description",
                                       "transferred"])


def generate(out_dir: Path, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range(START, END, freq="D")
    n = len(dates)
    t_years = np.arange(n) / 365.0
    end = dates[-1]

    holidays = _holidays()
    hol_dates = set(pd.to_datetime(holidays["date"]))
    is_hol = np.array([d in hol_dates for d in dates])
    new_year = np.array([(d.month == 1 and d.day == 1) for d in dates])

    dow_effect = np.array([0.90, 0.92, 0.95, 0.98, 1.08, 1.25, 1.18])[dates.dayofweek]
    month_effect = np.where(dates.month == 12, 1.30, 1.0) * np.where(dates.month == 1, 0.92, 1.0)
    days_to_end = (end - dates).days.values

    frames = []
    for store_nbr, *_meta, size in STORES:
        store_factor = np.ones(n) * size
        if store_nbr == 7:  # décrochage progressif sur les 120 derniers jours
            store_factor *= np.where(days_to_end < 120, 1 - 0.25 * (120 - days_to_end) / 120, 1.0)
        for fam, (base, promo_rate, promo_eff, growth) in FAMILIES.items():
            trend = (1 + growth) ** t_years
            if fam == "CLEANING":  # déclin sur les 6 derniers mois
                trend *= np.where(days_to_end < 180, 1 - 0.30 * (180 - days_to_end) / 180, 1.0)
            promo = rng.poisson(promo_rate * size, n) * (rng.random(n) < 0.6)
            level = (base * store_factor * trend * dow_effect * month_effect
                     * np.where(is_hol, 1.30, 1.0) * (1 + promo_eff * promo))
            sales = level * rng.lognormal(0, 0.12, n)
            sales[new_year] = 0.0  # magasins fermés le 1er janvier
            if store_nbr == 4 and fam == "DAIRY":  # ruptures de stock
                sales[rng.random(n) < 0.09] = 0.0
            frames.append(pd.DataFrame({"date": dates, "store_nbr": store_nbr, "family": fam,
                                        "sales": np.round(sales, 2), "onpromotion": promo}))
    train = pd.concat(frames, ignore_index=True)

    # deux anomalies de saisie au Magasin 2
    for d in ("2025-06-14", "2026-03-07"):
        mask = (train["date"] == d) & (train["store_nbr"] == 2)
        train.loc[mask, "sales"] *= 6

    train = train.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    train.insert(0, "id", np.arange(len(train)))
    train["date"] = train["date"].dt.strftime("%Y-%m-%d")
    train.to_csv(out_dir / "train.csv", index=False)

    stores = pd.DataFrame([(s, c, st, ty, i + 1) for i, (s, c, st, ty, _) in enumerate(STORES)],
                          columns=["store_nbr", "city", "state", "type", "cluster"])
    stores.to_csv(out_dir / "stores.csv", index=False)
    holidays.to_csv(out_dir / "holidays_events.csv", index=False)
    return out_dir

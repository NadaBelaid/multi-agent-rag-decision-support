"""Agent d'analyse descriptive : KPIs calculés avec Pandas.

Tous les chiffres sont calculés ici, jamais par le LLM. Chaque indicateur est
enregistré comme ``Fact`` (KPI-xxx) pour pouvoir être cité et vérifié.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data.loader import Dataset
from ..facts import Fact, FactRegistry

WEEKDAYS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MAX_ENTITIES = 12   # nombre max. de catégories / magasins détaillés dans les faits


@dataclass
class AnalysisResult:
    facts: list[Fact]
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    unit: str = "unités"


def _growth(cur: float, prev: float) -> float | None:
    if prev is None or prev <= 0 or np.isnan(prev):
        return None
    return (cur / prev - 1) * 100


def _window_growth(df: pd.DataFrame, by: str, days: int, end: pd.Timestamp) -> pd.DataFrame:
    """Ventes des `days` derniers jours vs les `days` précédents, par dimension."""
    cur = df[df["date"] > end - pd.Timedelta(days=days)].groupby(by)["sales"].sum()
    prev = df[(df["date"] <= end - pd.Timedelta(days=days))
              & (df["date"] > end - pd.Timedelta(days=2 * days))].groupby(by)["sales"].sum()
    out = pd.DataFrame({"actuel": cur, "precedent": prev}).fillna(0)
    out["croissance_pct"] = np.where(out["precedent"] > 0,
                                     (out["actuel"] / out["precedent"].replace(0, np.nan) - 1) * 100,
                                     np.nan)
    return out


def _promo_uplift(df: pd.DataFrame) -> pd.DataFrame:
    """Ventes moyennes avec / sans promotion, comparées magasin par magasin."""
    d = df.assign(en_promo=df["promo"] > 0)
    if d["en_promo"].nunique() < 2:   # aucune donnée de promotion exploitable
        return pd.DataFrame()
    g = d.groupby(["category", "store", "en_promo"])["sales"].agg(["mean", "count"]).unstack("en_promo")
    g = g.dropna()
    if g.empty:
        return pd.DataFrame()
    valid = (g[("count", True)] >= 10) & (g[("count", False)] >= 10) & (g[("mean", False)] > 0)
    g = g[valid]
    ratio = (g[("mean", True)] / g[("mean", False)]).rename("ratio")
    freq = d.groupby("category")["en_promo"].mean() * 100
    out = ratio.groupby(level="category").median().to_frame()
    out["uplift_pct"] = (out["ratio"] - 1) * 100
    out["frequence_promo_pct"] = freq.reindex(out.index)
    out["magasins"] = ratio.groupby(level="category").size()
    return out.sort_values("uplift_pct", ascending=False)


def run_analysis(ds: Dataset) -> AnalysisResult:
    df = ds.sales
    reg = FactRegistry("KPI", "kpi", "agent_analyse")
    unit = "$" if ds.source == "walmart" else "unités"
    end = df["date"].max()
    tables: dict[str, pd.DataFrame] = {}

    # ---- Vue globale -------------------------------------------------------
    daily = df.groupby("date")["sales"].sum()
    open_days = daily[daily > 0]
    tables["ventes_totales"] = daily.rename("ventes").reset_index()
    reg.add("Ventes totales sur la période analysée", df["sales"].sum(), unit, metric="total_sales")
    reg.add(f"Ventes moyennes par période ({ds.period_label}, hors fermetures)",
            open_days.mean(), unit, metric="avg_sales")

    for days, name in [(28, "28 derniers jours"), (90, "90 derniers jours"), (365, "12 derniers mois")]:
        if (end - df["date"].min()).days >= 2 * days:
            gw = _window_growth(df.assign(_all="global"), "_all", days, end).iloc[0]
            g = gw["croissance_pct"]
            if not np.isnan(g):
                reg.add(f"Croissance des ventes globales ({name} vs période précédente)", g, "%",
                        metric=f"growth_{days}d", dim="global", entity="global")

    # ---- Catégories ---------------------------------------------------------
    cat_tot = df.groupby("category")["sales"].sum().sort_values(ascending=False)
    share = cat_tot / cat_tot.sum() * 100
    top_cats = list(cat_tot.index[:MAX_ENTITIES])
    reg.add(f"Part des 3 premières catégories dans les ventes ({', '.join(cat_tot.index[:3])})",
            share.iloc[:3].sum(), "pct", metric="top3_share")
    for cat in cat_tot.index[:5]:
        reg.add(f"Part de {cat} dans les ventes totales", share[cat], "pct", scope=f"catégorie={cat}",
                metric="share", dim="category", entity=cat)

    cat28 = _window_growth(df, "category", 28, end)
    cat90 = _window_growth(df, "category", 90, end)
    tables["categories"] = pd.DataFrame({
        "ventes": cat_tot, "part_pct": share,
        "croissance_28j_pct": cat28["croissance_pct"], "croissance_90j_pct": cat90["croissance_pct"],
    }).reset_index(names="category")
    for cat in top_cats:
        for days, tab in [(28, cat28), (90, cat90)]:
            if cat in tab.index and not np.isnan(tab.loc[cat, "croissance_pct"]):
                reg.add(f"Croissance des ventes {cat} ({days} derniers jours vs {days} précédents)",
                        tab.loc[cat, "croissance_pct"], "%", scope=f"catégorie={cat}",
                        metric=f"growth_{days}d", dim="category", entity=cat)

    # ---- Magasins -----------------------------------------------------------
    st_tot = df.groupby("store")["sales"].sum().sort_values(ascending=False)
    st90 = _window_growth(df, "store", 90, end)
    st_table = pd.DataFrame({"ventes": st_tot, "croissance_90j_pct": st90["croissance_pct"]})
    st_table = st_table.reset_index(names="store").merge(ds.stores, on="store", how="left")
    tables["magasins"] = st_table
    trend = st90["croissance_pct"].dropna().sort_values()
    for store in dict.fromkeys(list(trend.index[:5]) + list(trend.index[-3:])):
        reg.add(f"Croissance des ventes {store} (90 derniers jours vs 90 précédents)",
                trend[store], "%", scope=f"magasin={store}", metric="growth_90d", dim="store",
                entity=store)
    reg.add(f"Magasin le plus contributeur : {st_tot.index[0]} (part des ventes)",
            st_tot.iloc[0] / st_tot.sum() * 100, "pct", scope=f"magasin={st_tot.index[0]}",
            metric="share", dim="store", entity=st_tot.index[0])

    # ---- Promotions ---------------------------------------------------------
    uplift = _promo_uplift(df[df["category"].isin(top_cats)])
    tables["promotions"] = uplift.reset_index() if not uplift.empty else uplift
    if not uplift.empty:
        chosen = list(uplift.index[:4]) + [c for c in uplift.index[-3:] if c not in uplift.index[:4]]
        for cat in chosen:
            row = uplift.loc[cat]
            reg.add(f"Hausse des ventes moyennes de {cat} les jours avec promotion vs sans promotion",
                    row["uplift_pct"], "%", scope=f"catégorie={cat}", metric="promo_uplift",
                    dim="category", entity=cat)
            reg.add(f"Fréquence des jours/semaines avec promotion pour {cat}",
                    row["frequence_promo_pct"], "pct", scope=f"catégorie={cat}",
                    metric="promo_frequency", dim="category", entity=cat)

    # ---- Jours fériés -------------------------------------------------------
    if df["is_holiday"].any():
        hol = df.groupby("date").agg(ventes=("sales", "sum"), ferie=("is_holiday", "max"))
        hol = hol[hol["ventes"] > 0]
        if hol["ferie"].sum() >= 3:
            g = _growth(hol.loc[hol["ferie"], "ventes"].mean(), hol.loc[~hol["ferie"], "ventes"].mean())
            if g is not None:
                reg.add("Écart des ventes moyennes les jours fériés vs jours normaux", g, "%",
                        metric="holiday_effect")

    # ---- Saisonnalité hebdomadaire (données quotidiennes) -------------------
    if ds.freq == "D":
        wd = open_days.groupby(open_days.index.dayofweek).mean()
        idx = (wd / wd.mean() - 1) * 100
        tables["jours_semaine"] = pd.DataFrame({"jour": [WEEKDAYS_FR[i] for i in idx.index],
                                                "ventes_moyennes": wd.values,
                                                "indice_pct": idx.values})
        best, worst = idx.idxmax(), idx.idxmin()
        reg.add(f"Pic hebdomadaire : ventes du {WEEKDAYS_FR[best]} vs moyenne de la semaine",
                idx[best], "%", metric="weekday_peak", entity=WEEKDAYS_FR[best])
        reg.add(f"Creux hebdomadaire : ventes du {WEEKDAYS_FR[worst]} vs moyenne de la semaine",
                idx[worst], "%", metric="weekday_low", entity=WEEKDAYS_FR[worst])

    # ---- Ruptures probables (ventes nulles alors que le magasin est ouvert) --
    store_open = df.groupby(["store", "date"])["sales"].transform("sum") > 0
    sub = df[store_open]
    zero = sub.assign(nul=sub["sales"] <= 0).groupby(["store", "category"])["nul"].mean() * 100
    # on exclut les couples quasi jamais vendus (produit non référencé)
    zero = zero[(zero >= 5) & (zero <= 50)].sort_values(ascending=False)
    tables["ruptures"] = zero.rename("part_ventes_nulles_pct").reset_index()
    for (store, cat), val in zero.head(5).items():
        reg.add(f"Part des {ds.period_label} à ventes nulles (magasin ouvert) pour {cat} au {store}",
                val, "pct", scope=f"magasin={store}; catégorie={cat}", metric="zero_sales_share",
                dim="store_category", entity=f"{store}|{cat}", store=store, category=cat)

    # ---- Anomalies ----------------------------------------------------------
    sd = df.groupby(["store", "date"])["sales"].sum().reset_index()
    sd["mediane_glissante"] = sd.groupby("store")["sales"].transform(
        lambda s: s.rolling(15, center=True, min_periods=5).median())
    sd["ratio"] = sd["sales"] / sd["mediane_glissante"].replace(0, np.nan)
    anomalies = sd[sd["ratio"] >= 3].sort_values("ratio", ascending=False)
    tables["anomalies"] = anomalies.head(20).reset_index(drop=True)
    reg.add("Nombre de points anormaux détectés (ventes ≥ 3x la médiane glissante du magasin)",
            len(anomalies), "points", metric="anomaly_count",
            exemples=[f"{r.store} le {r.date.date()} (x{r.ratio:.1f})"
                      for r in anomalies.head(5).itertuples()])

    return AnalysisResult(reg.facts, tables, unit)

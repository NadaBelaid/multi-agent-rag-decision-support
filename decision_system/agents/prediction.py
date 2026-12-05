"""Agent de prédiction : modèle scikit-learn global multi-séries.

Approche « directe » : toutes les variables retardées ont un décalage >= horizon,
donc un seul modèle prédit les `h` prochaines périodes sans récursion (pas
d'accumulation d'erreurs, et pas de fuite d'information en validation).

* Modèle : HistGradientBoostingRegressor sur log1p(ventes), une ligne par
  (série, date), la série étant une variable catégorielle.
* Validation : 3 origines glissantes (backtest), comparées à une référence
  naïve saisonnière.
* Intervalles : quantiles 10 % / 90 % des résidus de validation, par série.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..data.loader import Dataset
from ..facts import Fact, FactRegistry

N_FOLDS = 3
MAX_SERIES_FACTS = 15


@dataclass
class PredictionResult:
    facts: list[Fact]
    level: str
    horizon: int
    freq: str
    history: pd.DataFrame          # series, date, y
    forecast: pd.DataFrame         # series, date, yhat, lo, hi
    validation: pd.DataFrame       # series, date, y, yhat, baseline, fold
    metrics: dict = field(default_factory=dict)
    series_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)


def _wape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = np.abs(y).sum()
    return float(np.abs(y - yhat).sum() / denom * 100) if denom > 0 else float("nan")


class DirectForecaster:
    def __init__(self, horizon: int, season: int, freq: str):
        self.h, self.season, self.freq = horizon, season, freq
        self.lags = sorted(set(range(horizon, horizon + season)) | {horizon + season,
                                                                     horizon + 2 * season})
        self.year_lag = 364 if freq == "D" else 52
        self.model: HistGradientBoostingRegressor | None = None
        self.feature_names: list[str] = []
        self.series_codes: dict[str, int] = {}

    def features(self, wide: pd.DataFrame) -> pd.DataFrame:
        """`wide` : index = dates (régulières), colonnes = séries. Renvoie un format long."""
        logw = np.log1p(wide.clip(lower=0))
        parts = {}
        for k in self.lags:
            parts[f"lag_{k}"] = logw.shift(k)
        if len(wide) > self.year_lag + self.h + 30:
            parts["lag_annee"] = logw.shift(self.year_lag)
        shifted = logw.shift(self.h)
        for w in (self.season, 4 * self.season):
            parts[f"moy_{w}"] = shifted.rolling(w, min_periods=1).mean()
        parts[f"ecart_{4 * self.season}"] = shifted.rolling(4 * self.season, min_periods=2).std()

        long = pd.concat({k: v.stack(future_stack=True) for k, v in parts.items()}, axis=1)
        long.index.names = ["date", "series"]
        long = long.reset_index()
        d = long["date"]
        long["mois"] = d.dt.month
        long["semaine"] = d.dt.isocalendar().week.astype(int).values
        long["jour_annee"] = d.dt.dayofyear
        if self.freq == "D":
            long["jour_semaine"] = d.dt.dayofweek
            long["jour_mois"] = d.dt.day
        long["serie_code"] = long["series"].map(self.series_codes).astype(int)
        return long

    def fit(self, feats: pd.DataFrame, y: pd.Series) -> None:
        self.feature_names = [c for c in feats.columns if c not in ("date", "series", "y")]
        cat_idx = [self.feature_names.index("serie_code")]
        self.model = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=0.1, categorical_features=cat_idx, random_state=0)
        self.model.fit(feats[self.feature_names], np.log1p(y.clip(lower=0)))

    def predict(self, feats: pd.DataFrame) -> np.ndarray:
        return np.clip(np.expm1(self.model.predict(feats[self.feature_names])), 0, None)


def _seasonal_naive(wide: pd.DataFrame, cutoff_pos: int, h: int, season: int) -> pd.DataFrame:
    """Prévision de référence : même position saisonnière avant la date de coupure."""
    rows = {}
    for step in range(1, h + 1):
        k = season * int(np.ceil(step / season))
        rows[wide.index[cutoff_pos + step]] = wide.iloc[cutoff_pos + step - k]
    return pd.DataFrame(rows).T


def run_prediction(ds: Dataset, level: str = "category", horizon: int = 0) -> PredictionResult:
    if level not in ("category", "store"):
        raise ValueError("level doit valoir 'category' ou 'store'")
    freq = ds.freq
    season = ds.season
    h = horizon or (14 if freq == "D" else 4)
    pd_freq = "D" if freq == "D" else pd.infer_freq(sorted(ds.sales["date"].unique())[-10:]) or "W"

    wide = ds.sales.pivot_table(index="date", columns=level, values="sales", aggfunc="sum")
    wide = wide.asfreq(pd_freq).fillna(0.0)
    wide.columns = wide.columns.astype(str)
    fc = DirectForecaster(h, season, freq)
    fc.series_codes = {s: i for i, s in enumerate(wide.columns)}

    # dates futures (lignes vides) pour construire les variables de prévision
    future_idx = pd.date_range(wide.index[-1], periods=h + 1, freq=pd_freq)[1:]
    wide_ext = pd.concat([wide, pd.DataFrame(index=future_idx, columns=wide.columns, dtype=float)])
    feats = fc.features(wide_ext)
    target = wide_ext.stack(future_stack=True).rename("y").reset_index()
    target.columns = ["date", "series", "y"]
    data = feats.merge(target, on=["date", "series"])
    min_date = wide.index[min(len(wide) - 1, fc.lags[-1])]
    data = data[data["date"] >= min_date]

    # ---- Backtest à origines glissantes -------------------------------------
    n = len(wide)
    val_frames = []
    for fold in range(N_FOLDS, 0, -1):
        cutoff_pos = n - 1 - fold * h
        cutoff = wide.index[cutoff_pos]
        if cutoff_pos < fc.lags[-1] + 4 * season:
            continue
        train = data[(data["date"] <= cutoff) & data["y"].notna()]
        test = data[(data["date"] > cutoff) & (data["date"] <= wide.index[cutoff_pos + h])]
        fc.fit(train, train["y"])
        pred = test[["series", "date", "y"]].copy()
        pred["yhat"] = fc.predict(test)
        base = _seasonal_naive(wide, cutoff_pos, h, season).stack().rename("baseline").reset_index()
        base.columns = ["date", "series", "baseline"]
        pred = pred.merge(base, on=["date", "series"], how="left")
        pred["fold"] = N_FOLDS - fold + 1
        val_frames.append(pred)
    validation = pd.concat(val_frames, ignore_index=True)

    wape_model = _wape(validation["y"], validation["yhat"])
    wape_base = _wape(validation["y"], validation["baseline"])
    mae = float(np.abs(validation["y"] - validation["yhat"]).mean())
    rmse = float(np.sqrt(((validation["y"] - validation["yhat"]) ** 2).mean()))
    bias = float((validation["yhat"].sum() / validation["y"].sum() - 1) * 100)

    # ---- Modèle final + intervalles -----------------------------------------
    train_all = data[data["y"].notna()]
    fc.fit(train_all, train_all["y"])
    future = data[data["date"].isin(future_idx)]
    forecast = future[["series", "date"]].copy()
    forecast["yhat"] = fc.predict(future)
    resid = (np.log1p(validation["y"].clip(lower=0)) - np.log1p(validation["yhat"]))
    q = resid.groupby(validation["series"]).quantile([0.1, 0.9]).unstack()
    q.columns = ["q10", "q90"]
    forecast = forecast.merge(q, left_on="series", right_index=True, how="left").fillna(0)
    forecast["lo"] = np.clip(np.expm1(np.log1p(forecast["yhat"]) + forecast["q10"]), 0, None)
    forecast["hi"] = np.expm1(np.log1p(forecast["yhat"]) + forecast["q90"])
    forecast = forecast.drop(columns=["q10", "q90"]).reset_index(drop=True)

    # ---- Métriques par série -------------------------------------------------
    last_h = wide.iloc[-h:].sum()
    rows = []
    for s, g in validation.groupby("series"):
        f_tot = forecast.loc[forecast["series"] == s, "yhat"].sum()
        rows.append({
            "series": s, "wape_modele_pct": _wape(g["y"], g["yhat"]),
            "wape_reference_pct": _wape(g["y"], g["baseline"]),
            "ventes_dernieres_periodes": float(last_h[s]), "prevision_periodes_suivantes": float(f_tot),
            "croissance_prevue_pct": (f_tot / last_h[s] - 1) * 100 if last_h[s] > 0 else np.nan,
        })
    series_metrics = pd.DataFrame(rows).sort_values("ventes_dernieres_periodes", ascending=False)

    # ---- Faits -----------------------------------------------------------------
    unit = "$" if ds.source == "walmart" else "unités"
    per = "jours" if freq == "D" else "semaines"
    nxt, prv = ("prochains", "derniers") if freq == "D" else ("prochaines", "dernières")
    dim = "catégorie" if level == "category" else "magasin"
    reg = FactRegistry("PRED", "prediction", "agent_prediction")
    reg.add(f"Erreur du modèle de prévision (WAPE, backtest {len(val_frames)} origines, horizon {h} {per})",
            wape_model, "pct", metric="wape_model")
    reg.add("Erreur de la référence naïve saisonnière (WAPE, même backtest)", wape_base, "pct",
            metric="wape_baseline")
    reg.add("Réduction relative de l'erreur du modèle par rapport à la référence naïve",
            (1 - wape_model / wape_base) * 100 if wape_base > 0 else 0.0, "pct",
            metric="wape_gain")
    reg.add("Biais moyen du modèle (sur/sous-prévision cumulée)", bias, "%", metric="bias")
    total_f, total_last = forecast["yhat"].sum(), last_h.sum()
    reg.add(f"Ventes totales prévues sur les {h} {nxt} {per}", total_f, unit, metric="forecast_total")
    if total_last > 0:
        reg.add(f"Évolution prévue des ventes totales ({h} {nxt} {per} vs {h} {prv})",
                (total_f / total_last - 1) * 100, "%", metric="forecast_growth", dim="global",
                entity="global")
    sm = series_metrics.dropna(subset=["croissance_prevue_pct"])
    chosen = list(sm["series"].head(MAX_SERIES_FACTS))
    chosen += [s for s in sm.loc[sm["croissance_prevue_pct"].abs() >= 10, "series"] if s not in chosen]
    for s in chosen:
        r = sm.set_index("series").loc[s]
        reg.add(f"Évolution prévue des ventes {s} ({h} {nxt} {per} vs {h} {prv})",
                r["croissance_prevue_pct"], "%", scope=f"{dim}={s}", metric="forecast_growth",
                dim=level, entity=s, prevision=round(r["prevision_periodes_suivantes"], 1),
                wape_serie=round(r["wape_modele_pct"], 1))
        reg.add(f"Erreur de prévision (WAPE) pour {s}", r["wape_modele_pct"], "pct",
                scope=f"{dim}={s}", metric="wape_series", dim=level, entity=s)

    history = wide.stack().rename("y").reset_index()
    history.columns = ["date", "series", "y"]
    metrics = {"wape_modele_pct": wape_model, "wape_reference_pct": wape_base, "mae": mae,
               "rmse": rmse, "biais_pct": bias, "horizon": h, "plis": len(val_frames),
               "variables": fc.feature_names}
    return PredictionResult(reg.facts, level, h, freq, history, forecast, validation, metrics,
                            series_metrics)

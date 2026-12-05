"""Chargement et normalisation des jeux de données Kaggle.

Deux jeux de données « Store Sales » de Kaggle sont détectés automatiquement :

* Favorita — « Store Sales - Time Series Forecasting » (quotidien) :
  train.csv (date, store_nbr, family, sales, onpromotion), stores.csv,
  holidays_events.csv
* Walmart — « Walmart Recruiting - Store Sales Forecasting » (hebdomadaire) :
  train.csv (Store, Dept, Date, Weekly_Sales, IsHoliday), features.csv, stores.csv

Les deux sont convertis vers un schéma canonique unique :
date | store | category | sales | promo | is_holiday
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

CANONICAL_COLUMNS = ["date", "store", "category", "sales", "promo", "is_holiday"]


@dataclass
class Dataset:
    sales: pd.DataFrame            # schéma canonique
    stores: pd.DataFrame           # métadonnées magasins (colonne « store » + attributs)
    freq: str                      # "D" (quotidien) ou "W" (hebdomadaire)
    source: str                    # "favorita" ou "walmart"
    notes: list[str] = field(default_factory=list)

    @property
    def period_label(self) -> str:
        return "jours" if self.freq == "D" else "semaines"

    @property
    def season(self) -> int:
        """Longueur de la saisonnalité courte (semaine pour du quotidien, 4 semaines sinon)."""
        return 7 if self.freq == "D" else 4

    def summary(self) -> dict:
        s = self.sales
        return {
            "source": self.source,
            "frequence": "quotidienne" if self.freq == "D" else "hebdomadaire",
            "debut": s["date"].min().date().isoformat(),
            "fin": s["date"].max().date().isoformat(),
            "lignes": int(len(s)),
            "magasins": int(s["store"].nunique()),
            "categories": int(s["category"].nunique()),
            "ventes_totales": float(s["sales"].sum()),
        }


def _find(data_dir: Path, name: str) -> Path | None:
    for candidate in (data_dir / name, data_dir / f"{name}.zip"):
        if candidate.exists():
            return candidate
    return None


def detect_format(data_dir: str | Path) -> str:
    data_dir = Path(data_dir)
    train = _find(data_dir, "train.csv")
    if train is None:
        raise FileNotFoundError(
            f"Aucun fichier train.csv trouvé dans {data_dir}. Téléchargez le jeu de données Kaggle "
            "et décompressez-le dans ce dossier (voir README)."
        )
    cols = set(pd.read_csv(train, nrows=0).columns)
    if {"store_nbr", "family", "sales"} <= cols:
        return "favorita"
    if {"Store", "Dept", "Weekly_Sales"} <= cols:
        return "walmart"
    raise ValueError(f"Format de train.csv non reconnu (colonnes : {sorted(cols)})")


def _trim(df: pd.DataFrame, max_history_days: int) -> pd.DataFrame:
    if max_history_days and max_history_days > 0:
        cutoff = df["date"].max() - pd.Timedelta(days=max_history_days)
        df = df[df["date"] > cutoff]
    return df.reset_index(drop=True)


def load_favorita(data_dir: Path, max_history_days: int) -> Dataset:
    notes: list[str] = []
    train = pd.read_csv(
        _find(data_dir, "train.csv"),
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        dtype={"store_nbr": "int16", "family": "category", "sales": "float32",
               "onpromotion": "float32"},
        parse_dates=["date"],
    )
    train = _trim(train, max_history_days)
    df = pd.DataFrame({
        "date": train["date"],
        "store": "Magasin " + train["store_nbr"].astype(str),
        "category": train["family"].astype(str),
        "sales": train["sales"].astype(float),
        "promo": train["onpromotion"].fillna(0).astype(float),
    })

    df["is_holiday"] = False
    hol_path = _find(data_dir, "holidays_events.csv")
    if hol_path is not None:
        hol = pd.read_csv(hol_path, parse_dates=["date"])
        transferred = hol.get("transferred", pd.Series(False, index=hol.index))
        transferred = transferred.astype(str).str.lower().isin(["true", "1"])
        national = hol[(hol["locale"] == "National") & (~transferred) & (hol["type"] != "Work Day")]
        df["is_holiday"] = df["date"].isin(set(national["date"]))
        notes.append("Jours fériés : seuls les jours fériés nationaux non transférés sont pris en compte.")
    else:
        notes.append("holidays_events.csv absent : effet des jours fériés non analysé.")

    stores_path = _find(data_dir, "stores.csv")
    if stores_path is not None:
        st = pd.read_csv(stores_path)
        st["store"] = "Magasin " + st["store_nbr"].astype(str)
        stores = st.drop(columns=["store_nbr"])
    else:
        stores = pd.DataFrame({"store": sorted(df["store"].unique())})

    return Dataset(df[CANONICAL_COLUMNS], stores, "D", "favorita", notes)


def load_walmart(data_dir: Path, max_history_days: int) -> Dataset:
    notes: list[str] = []
    train = pd.read_csv(_find(data_dir, "train.csv"), parse_dates=["Date"])
    df = pd.DataFrame({
        "date": train["Date"],
        "store": "Magasin " + train["Store"].astype(str),
        "category": "Dept " + train["Dept"].astype(str),
        "sales": train["Weekly_Sales"].astype(float),
        "is_holiday": train["IsHoliday"].astype(bool),
        "_store_id": train["Store"],
    })
    neg = int((df["sales"] < 0).sum())
    if neg:
        notes.append(f"{neg} ventes hebdomadaires négatives (retours) ramenées à 0.")
        df["sales"] = df["sales"].clip(lower=0)

    df["promo"] = 0.0
    feat_path = _find(data_dir, "features.csv")
    if feat_path is not None:
        feat = pd.read_csv(feat_path, parse_dates=["Date"])
        md_cols = [c for c in feat.columns if c.startswith("MarkDown")]
        feat["promo"] = feat[md_cols].fillna(0).clip(lower=0).sum(axis=1)
        df = df.merge(feat[["Store", "Date", "promo"]].rename(columns={"Store": "_store_id",
                                                                       "Date": "date"}),
                      on=["_store_id", "date"], how="left", suffixes=("_x", ""))
        df["promo"] = df["promo"].fillna(0.0)
        df = df.drop(columns=[c for c in df.columns if c.endswith("_x")])
        notes.append("Promotion = somme des MarkDown1-5 (disponibles à partir de nov. 2011).")
    df = _trim(df.drop(columns=["_store_id"]), max_history_days)

    stores_path = _find(data_dir, "stores.csv")
    if stores_path is not None:
        st = pd.read_csv(stores_path)
        st["store"] = "Magasin " + st["Store"].astype(str)
        stores = st.drop(columns=["Store"]).rename(columns={"Type": "type", "Size": "size"})
    else:
        stores = pd.DataFrame({"store": sorted(df["store"].unique())})
    return Dataset(df[CANONICAL_COLUMNS], stores, "W", "walmart", notes)


def load_dataset(data_dir: str | Path | None, max_history_days: int = 730) -> Dataset:
    """Charge un dossier contenant les CSV Kaggle (Favorita ou Walmart)."""
    if not data_dir:
        raise FileNotFoundError("Aucun dossier de données indiqué : placez les fichiers Kaggle dans data/raw.")
    data_dir = Path(data_dir)
    fmt = detect_format(data_dir)
    if fmt == "favorita":
        return load_favorita(data_dir, max_history_days)
    return load_walmart(data_dir, max_history_days)


def has_data(data_dir: str | Path) -> bool:
    return _find(Path(data_dir), "train.csv") is not None


def import_uploads(files: list[tuple[str, bytes]], data_dir: str | Path) -> list[str]:
    """Enregistre des fichiers importés (archive Kaggle .zip ou CSV) dans `data_dir`.

    Les archives complètes sont décompressées ; les fichiers d'un éventuel
    sous-dossier sont remontés à la racine. Renvoie la liste des fichiers présents.
    """
    import io
    import shutil
    import zipfile

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, content in files:
        name = Path(name).name
        if name.endswith(".zip") and not name.endswith(".csv.zip"):
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                for member in z.namelist():
                    base = Path(member).name
                    if base and (base.endswith(".csv") or base.endswith(".csv.zip")):
                        with z.open(member) as src, open(data_dir / base, "wb") as dst:
                            shutil.copyfileobj(src, dst)
        else:
            (data_dir / name).write_bytes(content)
    return sorted(p.name for p in data_dir.iterdir() if p.is_file() and not p.name.startswith("."))

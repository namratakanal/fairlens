"""Dataset download and preparation.

Source: Statlog German Credit Data via OpenML (``credit-g``, id 31),
originally UCI Machine Learning Repository "German Credit Data"
(DOI 10.24432/C5NC77, CC BY 4.0). The script downloads the data;
the raw file is cached locally under data/ and is not redistributed
in this repository (see .gitignore).
"""
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "german_credit.csv"
TARGET = "class"


def download_dataset(path: Path = DATA_PATH, force: bool = False) -> pd.DataFrame:
    """Download German Credit (OpenML credit-g v1) or load the local cache."""
    if path.exists() and not force:
        return pd.read_csv(path)
    bunch = fetch_openml(name="credit-g", version=1, as_frame=True)
    df = bunch.frame.copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def add_sensitive_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """Derive audit groups. Note the source coding itself is a finding:
    personal_status conflates sex with marital status and has no
    'female single' category."""
    out = df.copy()
    out["sex"] = out["personal_status"].str.startswith("female").map(
        {True: "female", False: "male"})
    out["age_group"] = pd.cut(
        out["age"], bins=[0, 29, 44, 200],
        labels=["under_30", "30_to_44", "45_plus"]).astype(str)
    out["age_under_30"] = (out["age"] < 30).map(
        {True: "under_30", False: "30_plus"})
    return out


def encode_features(df: pd.DataFrame):
    """One-hot encode the 20 model features. Returns (X, y) with y=1 for
    'good' credit (the favourable / approval outcome)."""
    feature_cols = [c for c in df.columns
                    if c not in (TARGET, "sex", "age_group", "age_under_30")]
    X = pd.get_dummies(df[feature_cols], drop_first=False, dtype=float)
    y = (df[TARGET] == "good").astype(int)
    return X, y

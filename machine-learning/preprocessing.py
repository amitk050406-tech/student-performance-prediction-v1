"""Data loading, cleaning and preprocessing pipeline for the UCI Student Performance dataset."""
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

RANDOM_STATE = 42
PASS_MARK = 10          # G3 < 10 (out of 20) => "may benefit from additional support"
DATA_DIR = Path(__file__).parent / "dataset"
MODEL_DIR = Path(__file__).parent / "saved_model"

NUMERIC = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
           "freetime", "goout", "Dalc", "Walc", "health", "absences"]
CATEGORICAL = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob", "reason",
               "guardian", "schoolsup", "famsup", "paid", "activities", "nursery",
               "higher", "internet", "romantic"]
LATE_GRADES = ["G1", "G2"]   # only available later in the academic year


def load_data(subject="mat"):
    """Load student-mat.csv (maths) or student-por.csv (Portuguese). UCI files use ';'."""
    path = DATA_DIR / f"student-{subject}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Download the UCI Student Performance "
                                "dataset and place student-mat.csv / student-por.csv in dataset/.")
    return clean_data(pd.read_csv(path, sep=";"))


def clean_data(df):
    """Remove duplicates, strip whitespace and enforce sensible ranges."""
    df = df.drop_duplicates().copy()
    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].str.strip()
    mask = (df["G3"].between(0, 20)) & (df["absences"] >= 0)
    for col in LATE_GRADES:
        if col in df.columns:
            mask &= df[col].between(0, 20)
    df = df[mask]
    return df.reset_index(drop=True)


def feature_columns(stage="early"):
    """stage='early' excludes G1/G2 (usable early in the year); 'late' includes them."""
    if stage not in ("early", "late"):
        raise ValueError("stage must be 'early' or 'late'")
    numeric = NUMERIC + (LATE_GRADES if stage == "late" else [])
    return numeric, CATEGORICAL


def build_preprocessor(stage="early", scale=True):
    numeric, categorical = feature_columns(stage)
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])


def make_xy(df, task="regression", stage="early"):
    numeric, categorical = feature_columns(stage)
    X = df[numeric + categorical]
    y = df["G3"] if task == "regression" else (df["G3"] < PASS_MARK).astype(int)
    return X, y


def split_data(df, task="regression", stage="early", test_size=0.2):
    """Same split every time (fixed seed); stratified for classification."""
    X, y = make_xy(df, task, stage)
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE,
                            stratify=y if task == "classification" else None)

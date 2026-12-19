"""Tests for preprocessing, training, evaluation, and saved-model inference."""
import sys
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import pytest

ML_DIR = Path(__file__).resolve().parent.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import evaluate  # noqa: E402
from preprocessing import (  # noqa: E402
    CATEGORICAL,
    LATE_GRADES,
    MODEL_DIR,
    NUMERIC,
    PASS_MARK,
    build_preprocessor,
    clean_data,
    feature_columns,
    load_data,
    make_xy,
    split_data,
)
import train  # noqa: E402


def test_load_data_mat():
    df = load_data("mat")
    assert df.shape == (395, 33)
    assert df.isnull().sum().sum() == 0


def test_load_data_missing_raises():
    with pytest.raises(FileNotFoundError):
        load_data("nonexistent_subject")


def test_clean_data_strips_strings_and_filters_invalid_rows():
    base = load_data("mat").iloc[:2].copy()
    # Add whitespace, duplicate row, and out-of-range rows
    base["school"] = base["school"].astype(object)
    base.iloc[0, base.columns.get_loc("school")] = " GP "
    dup = base.iloc[[0]].copy()
    bad_g3 = base.iloc[[0]].copy()
    bad_g3["G3"] = 25
    bad_abs = base.iloc[[0]].copy()
    bad_abs["absences"] = -1
    bad_g1 = base.iloc[[0]].copy()
    bad_g1["G1"] = -2
    raw = pd.concat([base, dup, bad_g3, bad_abs, bad_g1], ignore_index=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cleaned = clean_data(raw)

    assert len(caught) == 0
    assert len(cleaned) == 2
    assert cleaned.iloc[0]["school"] == "GP"


def test_feature_columns_early_vs_late():
    early_num, early_cat = feature_columns("early")
    late_num, late_cat = feature_columns("late")

    assert early_num == NUMERIC
    assert early_cat == CATEGORICAL
    assert late_num == NUMERIC + LATE_GRADES
    assert late_cat == CATEGORICAL

    with pytest.raises(ValueError):
        feature_columns("midterm")


def test_split_data_stratification_and_no_leakage():
    df = load_data("mat")
    X_train, X_test, y_train, y_test = split_data(df, task="classification", stage="early")

    assert set(LATE_GRADES).isdisjoint(X_train.columns)
    assert len(X_train) + len(X_test) == len(df)
    assert abs(y_train.mean() - y_test.mean()) < 0.02

    X_all, y_all = make_xy(df, task="classification", stage="late")
    assert set(LATE_GRADES).issubset(X_all.columns)
    assert set(y_all.unique()).issubset({0, 1})
    assert (y_all == (df["G3"] < PASS_MARK).astype(int)).all()


def test_preprocessor_handles_missing_and_unseen_categories():
    df = load_data("mat")
    X_train, X_test, _, _ = split_data(df, task="regression", stage="early")
    prep = build_preprocessor("early")
    prep.fit(X_train)

    sample = X_test.iloc[[0]].copy()
    sample.iloc[0, sample.columns.get_loc("age")] = np.nan
    sample.iloc[0, sample.columns.get_loc("school")] = "UNKNOWN_SCHOOL"
    transformed = prep.transform(sample)
    assert transformed.shape[0] == 1
    assert not np.isnan(transformed.toarray() if hasattr(transformed, "toarray") else transformed).any()


def test_metrics_functions():
    reg = evaluate.regression_metrics(np.array([10.0, 14.0]), np.array([12.0, 12.0]))
    assert reg["MAE"] == pytest.approx(2.0)
    assert reg["MSE"] == pytest.approx(4.0)
    assert reg["RMSE"] == pytest.approx(2.0)
    assert reg["R2"] == pytest.approx(0.0)

    clf = evaluate.classification_metrics(np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0]))
    assert clf["Accuracy"] == pytest.approx(0.75)
    assert clf["Precision"] == pytest.approx(1.0)
    assert clf["Recall"] == pytest.approx(0.5)
    assert clf["F1"] == pytest.approx(2 / 3)


def test_importing_evaluate_does_not_force_agg_backend():
    import subprocess
    code = (
        "import matplotlib; matplotlib.use('svg'); "
        "import evaluate; "
        "assert matplotlib.get_backend().lower() == 'svg'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ML_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_saved_models_predict_with_missing_values():
    df = load_data("mat")
    for task in ("regression", "classification"):
        for stage in ("early", "late"):
            model_path = MODEL_DIR / f"{task}_{stage}_mat.joblib"
            assert model_path.exists(), f"Missing {model_path}"
            pipe = joblib.load(model_path)
            cols = feature_columns(stage)[0] + feature_columns(stage)[1]
            row = df[cols].iloc[[0]].copy()
            row.iloc[0, row.columns.get_loc("age")] = np.nan
            row.iloc[0, row.columns.get_loc("school")] = None
            pred = pipe.predict(row)
            assert pred.shape == (1,)


def test_compare_models_does_not_mutate_module_estimators():
    df = load_data("mat")
    results = train.compare_models(df, "regression", "early")
    assert set(results.keys()) == set(train.REGRESSORS.keys())
    for est in train.REGRESSORS.values():
        assert not hasattr(est, "n_features_in_")

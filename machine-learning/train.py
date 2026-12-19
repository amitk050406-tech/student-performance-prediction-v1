"""Train and compare regression + classification models, for early and late prediction stages.

Usage: python train.py [mat|por]
The best model per (task, stage) is chosen by cross-validation on the TRAINING set only,
then refit and saved with its full preprocessing pipeline to saved_model/.
"""
import argparse
import json

import joblib
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from preprocessing import MODEL_DIR, RANDOM_STATE, build_preprocessor, load_data, split_data

REGRESSORS = {
    "linear_regression": LinearRegression(),
    "decision_tree": DecisionTreeRegressor(max_depth=5, random_state=RANDOM_STATE),
    "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                           random_state=RANDOM_STATE, n_jobs=-1),
}
CLASSIFIERS = {
    "logistic_regression": LogisticRegression(max_iter=2000, class_weight="balanced",
                                              random_state=RANDOM_STATE),
    "decision_tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                            random_state=RANDOM_STATE),
    "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                            class_weight="balanced",
                                            random_state=RANDOM_STATE, n_jobs=-1),
    "knn": KNeighborsClassifier(n_neighbors=7),
}


def compare_models(df, task, stage):
    models = REGRESSORS if task == "regression" else CLASSIFIERS
    scoring = "neg_root_mean_squared_error" if task == "regression" else "f1"
    cv = (KFold if task == "regression" else StratifiedKFold)(5, shuffle=True, random_state=RANDOM_STATE)
    X_train, _, y_train, _ = split_data(df, task, stage)
    results = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", build_preprocessor(stage)), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring)
        mean = -scores.mean() if task == "regression" else scores.mean()
        results[name] = {"cv_mean": round(float(mean), 4), "cv_std": round(float(scores.std()), 4)}
    return results


def main(subject="mat"):
    df = load_data(subject)
    MODEL_DIR.mkdir(exist_ok=True)
    summary = {}
    for task in ("regression", "classification"):
        for stage in ("early", "late"):
            results = compare_models(df, task, stage)
            pick = min if task == "regression" else max
            best = pick(results, key=lambda n: results[n]["cv_mean"])
            models = REGRESSORS if task == "regression" else CLASSIFIERS
            pipe = Pipeline([("prep", build_preprocessor(stage)), ("model", clone(models[best]))])
            X_train, _, y_train, _ = split_data(df, task, stage)
            pipe.fit(X_train, y_train)
            joblib.dump(pipe, MODEL_DIR / f"{task}_{stage}_{subject}.joblib")
            summary[f"{task}_{stage}"] = {"best_model": best, "cv_results": results}
            metric = "CV RMSE" if task == "regression" else "CV F1"
            print(f"[{task}/{stage}] best={best}  " +
                  "  ".join(f"{n}: {r['cv_mean']:.3f}" for n, r in results.items()), f"({metric})")
    (MODEL_DIR / f"training_summary_{subject}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train and compare student performance models.")
    parser.add_argument("subject", nargs="?", default="mat", help="Dataset subject: 'mat' or 'por' (default: mat)")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args().subject)

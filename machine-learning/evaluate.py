"""Evaluate saved models on the held-out test set. Usage: python evaluate.py [mat|por]"""
import argparse
import json

import joblib
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)

from preprocessing import MODEL_DIR, load_data, split_data


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": float(np.sqrt(mse)), "R2": r2_score(y_true, y_pred)}


def classification_metrics(y_true, y_pred):
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0)}


def main(subject="mat"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    df = load_data(subject)
    report = {}
    for task in ("regression", "classification"):
        for stage in ("early", "late"):
            model_path = MODEL_DIR / f"{task}_{stage}_{subject}.joblib"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"{model_path} not found. Run 'python train.py {subject}' before evaluating."
                )
            pipe = joblib.load(model_path)
            _, X_test, _, y_test = split_data(df, task, stage)
            pred = pipe.predict(X_test)
            m = regression_metrics(y_test, pred) if task == "regression" else classification_metrics(y_test, pred)
            report[f"{task}_{stage}"] = {k: round(float(v), 4) for k, v in m.items()}
            print(f"[{task}/{stage}]", report[f"{task}_{stage}"])
            if task == "classification":
                ConfusionMatrixDisplay.from_predictions(
                    y_test, pred, display_labels=["No support flag", "May need support"], cmap="Blues")
                plt.title(f"Confusion matrix ({stage})")
                plt.savefig(MODEL_DIR / f"confusion_{stage}_{subject}.png", dpi=120, bbox_inches="tight")
                plt.close()
    (MODEL_DIR / f"test_metrics_{subject}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate saved student performance models.")
    parser.add_argument("subject", nargs="?", default="mat", help="Dataset subject: 'mat' or 'por' (default: mat)")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args().subject)

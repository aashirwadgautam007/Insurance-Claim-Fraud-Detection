"""Train, compare, evaluate, and save an insurance claim fraud classifier."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "insurance_claims.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "fraud_detection_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"

TARGET = "fraud_reported"
DROP_COLUMNS = ["claim_id", TARGET]


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])


def choose_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose a probability threshold using validation data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1_values = (2 * precision[:-1] * recall[:-1]) / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    best_index = int(np.nanargmax(f1_values))
    return float(np.clip(thresholds[best_index], 0.05, 0.95))


def metric_summary(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "average_precision": round(float(average_precision_score(y_true, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
    }


def main() -> None:
    if not DATA_PATH.exists():
        print("Dataset not found. Creating it first...")
        from generate_data import generate_claims
        data = generate_claims()
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(DATA_PATH, index=False)

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")

    X = df.drop(columns=DROP_COLUMNS)
    y = df[TARGET].astype(int)
    if y.nunique() != 2:
        raise ValueError("Target must contain both classes: 0 (not flagged) and 1 (fraud-labelled).")

    # Keep test data untouched until model and threshold selection are complete.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_val, y_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )

    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = []
    fitted_candidates = {}
    preprocessor = build_preprocessor(X_train)
    for name, estimator in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ])
        pipeline.fit(X_train, y_train)
        valid_probabilities = pipeline.predict_proba(X_valid)[:, 1]
        valid_ap = average_precision_score(y_valid, valid_probabilities)
        results.append({"model": name, "validation_average_precision": float(valid_ap)})
        fitted_candidates[name] = (pipeline, valid_probabilities)
        print(f"{name}: validation average precision = {valid_ap:.4f}")

    best_name = max(results, key=lambda item: item["validation_average_precision"])["model"]
    best_pipeline, valid_probabilities = fitted_candidates[best_name]
    threshold = choose_f1_threshold(y_valid, valid_probabilities)

    # Refit the selected pipeline on train + validation, then evaluate once on test.
    final_pipeline = best_pipeline
    final_pipeline.fit(X_train_val, y_train_val)
    test_probabilities = final_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = metric_summary(y_test, test_probabilities, threshold)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, MODEL_PATH)

    metadata = {
        "project_name": "Insurance Claim Fraud Detection",
        "dataset_type": "synthetic educational/demo data",
        "target_column": TARGET,
        "positive_class": "1 = fraud-labelled claim",
        "selected_model": best_name,
        "decision_threshold": threshold,
        "feature_columns": X.columns.tolist(),
        "training_rows": int(len(X_train_val)),
        "test_rows": int(len(X_test)),
        "fraud_rate_percent": round(float(y.mean() * 100), 2),
        "validation_model_comparison": results,
        "test_metrics": test_metrics,
        "warning": "A model score is a screening signal, not proof of fraud or an automatic basis for claim denial.",
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (REPORT_DIR / "classification_report.txt").write_text(
        classification_report(y_test, (test_probabilities >= threshold).astype(int), zero_division=0),
        encoding="utf-8",
    )
    (REPORT_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    # Save a confusion-matrix plot for the project report/presentation.
    cm = np.array(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion Matrix — Test Set")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.set_xticks([0, 1], labels=["Not flagged", "Fraud-labelled"])
    ax.set_yticks([0, 1], labels=["Not flagged", "Fraud-labelled"])
    for (row, col), value in np.ndenumerate(cm):
        ax.text(col, row, str(value), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    print("\nTraining complete.")
    print(f"Selected model: {best_name}")
    print(f"Decision threshold (chosen on validation set): {threshold:.4f}")
    print("Test metrics:")
    for key in ["precision", "recall", "f1_score", "roc_auc", "average_precision", "accuracy"]:
        print(f"  {key}: {test_metrics[key]:.4f}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics and report files: {REPORT_DIR}")


if __name__ == "__main__":
    main()

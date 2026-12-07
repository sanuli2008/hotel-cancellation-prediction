"""
Train and compare three models for hotel booking cancellation prediction.

Run from the project root:
    python -m src.train

Outputs:
    models/model.joblib          best model (full preprocessing + classifier pipeline)
    models/model_info.json       model name, metrics and features
    reports/metrics.json         metrics for every model
    reports/figures/*.png        ROC curves, confusion matrix, feature importance
"""

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data_prep import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, ROOT, load_training_data

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RANDOM_STATE = 42


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", numeric, NUMERIC_FEATURES),
        ]
    )


def get_models(pos_weight: float = 1.0) -> dict:
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("prep", make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=500,
                        max_depth=8,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        scale_pos_weight=pos_weight,  # balances the 72/28 class split
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate(model, X_test, y_test) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }


def plot_feature_importance(pipeline, path, top_n=15):
    names = pipeline.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    importances = pipeline.named_steps["clf"].feature_importances_
    top = pd.Series(importances, index=names).sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    top.plot.barh(ax=ax, color="#2a6f97")
    ax.set_title(f"Top {top_n} features driving cancellations")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_training_data()
    print(f"Dataset after cleaning: {len(X):,} bookings, cancellation rate {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    results, fitted = {}, {}
    fig, ax = plt.subplots(figsize=(7, 6))
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    for name, model in get_models(pos_weight).items():
        start = time.time()
        model.fit(X_train, y_train)
        results[name] = evaluate(model, X_test, y_test)
        results[name]["train_seconds"] = round(time.time() - start, 1)
        fitted[name] = model
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
        print(f"{name:20s} {results[name]}")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_title("ROC curves – test set")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best = fitted[best_name]
    print(f"\nBest model: {best_name} (ROC-AUC {results[best_name]['roc_auc']})")

    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_estimator(
        best, X_test, y_test, display_labels=["Not cancelled", "Cancelled"], cmap="Blues", ax=ax
    )
    ax.set_title(f"Confusion matrix – {best_name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if hasattr(best.named_steps["clf"], "feature_importances_"):
        plot_feature_importance(best, FIGURES_DIR / "feature_importance.png")

    joblib.dump(best, MODELS_DIR / "model.joblib", compress=3)
    with open(MODELS_DIR / "model_info.json", "w") as f:
        json.dump(
            {
                "model": best_name,
                "metrics": results[best_name],
                "features": FEATURES,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            },
            f,
            indent=2,
        )
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Saved models/model.joblib, reports/metrics.json and figures in reports/figures/")


if __name__ == "__main__":
    main()

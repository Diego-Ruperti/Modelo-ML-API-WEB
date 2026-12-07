"""Entrenamiento y evaluación del modelo de mantenimiento predictivo (AI4I 2020).

Genera un Pipeline autocontenido de scikit-learn (sin clases personalizadas)
y lo guarda en `models/modelo_falla.pkl`, junto con `models/model_metadata.json`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "ai4i2020.csv"
MODELS_DIR = ROOT_DIR / "models"
MODEL_PATH = MODELS_DIR / "modelo_falla.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

TARGET_COL = "Machine failure"
CATEGORICAL_FEATURES = ["Type"]
NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FEATURE_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
EXCLUDED_COLS = ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Construye los pipelines candidatos usando solo transformadores nativos de scikit-learn."""
    base_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    poly_preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num_poly", PolynomialFeatures(degree=2, include_bias=False), NUMERIC_FEATURES),
        ]
    )

    return {
        "RandomForest_Baseline": Pipeline(
            steps=[
                ("preprocessor", base_preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting_Poly": Pipeline(
            steps=[
                ("preprocessor", poly_preprocessor),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.06,
                        max_depth=6,
                        l2_regularization=0.1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_pipeline(pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Calcula métricas enfocadas en la clase positiva (falla = 1)."""
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, pos_label=1, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred)

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_falla": round(float(precision), 4),
        "recall_falla": round(float(recall), 4),
        "f1_falla": round(float(f1), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
        },
        "classification_report": classification_report(y_test, y_pred, digits=4),
    }


def train_and_save() -> None:
    """Ejecuta la carga, validación, comparación de modelos, evaluación y persistencia."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset en {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"Dataset cargado: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(f"Valores faltantes totales: {int(df.isnull().sum().sum())}")
    print(f"Filas duplicadas: {int(df.duplicated().sum())}")

    failure_counts = df[TARGET_COL].value_counts().to_dict()
    failure_rate = float(df[TARGET_COL].mean())
    print(
        f"Distribución '{TARGET_COL}': 0={failure_counts.get(0, 0)}, "
        f"1={failure_counts.get(1, 0)} ({failure_rate:.2%} fallas)"
    )
    print(f"Columnas excluidas para evitar fuga de información: {EXCLUDED_COLS}")

    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Split estratificado -> Train: {len(X_train)} filas | Test: {len(X_test)} filas")

    pipelines = build_candidate_pipelines()
    results: dict[str, dict] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        metrics = evaluate_pipeline(pipe, X_test, y_test)
        results[name] = {"pipeline": pipe, "metrics": metrics}

        cm = metrics["confusion_matrix"]
        print(f"\n=== {name} ===")
        print(
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Precision(1): {metrics['precision_falla']:.4f} | "
            f"Recall(1): {metrics['recall_falla']:.4f} | "
            f"F1(1): {metrics['f1_falla']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        print(f"Matriz de confusión [[TN, FP], [FN, TP]]: [[{cm['tn']}, {cm['fp']}], [{cm['fn']}, {cm['tp']}]]")
        print(metrics["classification_report"])

    # Seleccionar el modelo con mejor F1 para la clase falla (y desempate por Recall/ROC-AUC)
    best_name = max(
        results,
        key=lambda k: (
            results[k]["metrics"]["f1_falla"],
            results[k]["metrics"]["recall_falla"],
            results[k]["metrics"]["roc_auc"],
        ),
    )
    best_pipeline = results[best_name]["pipeline"]
    best_metrics = {k: v for k, v in results[best_name]["metrics"].items() if k != "classification_report"}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)

    metadata = {
        "model_name": best_name,
        "estimator": type(best_pipeline.named_steps["classifier"]).__name__,
        "target": TARGET_COL,
        "features": FEATURE_COLS,
        "excluded_columns": EXCLUDED_COLS,
        "dataset": {
            "source": "AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository, Matzka 2020)",
            "synthetic": True,
            "rows": int(df.shape[0]),
            "failure_rate": round(failure_rate, 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "metrics_test": best_metrics,
        "baseline_comparison": {
            name: {k: v for k, v in data["metrics"].items() if k != "classification_report"}
            for name, data in results.items()
        },
        "sklearn_version": sklearn.__version__,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nModelo seleccionado: {best_name}")
    print(f"Artefacto guardado en: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Metadatos guardados en: {METADATA_PATH}")


if __name__ == "__main__":
    train_and_save()

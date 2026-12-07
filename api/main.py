"""API REST y aplicación web con FastAPI para mantenimiento predictivo (AI4I 2020)."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse, JSONResponse

from api.schemas import MachineMeasurement, PredictionResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "modelo_falla.pkl"
METADATA_PATH = ROOT_DIR / "models" / "model_metadata.json"
WEB_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

DISCLAIMER_TEXT = (
    "La probabilidad es una estimación del modelo entrenado con datos sintéticos "
    "(AI4I 2020), no una certeza ni un diagnóstico técnico."
)


def _load_artifacts(app: FastAPI) -> None:
    """Carga el pipeline entrenado y sus metadatos en el estado de la aplicación."""
    app.state.model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    if METADATA_PATH.exists():
        app.state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        app.state.metadata = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_artifacts(app)
    yield


app = FastAPI(
    title="API de Mantenimiento Predictivo — AI4I 2020",
    description=(
        "Servicio REST y panel web para estimar la probabilidad de falla en maquinaria "
        "a partir de mediciones de proceso. Basado en el dataset sintético UCI AI4I 2020."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _get_estimator_name(model: Any, metadata: dict[str, Any]) -> str:
    if metadata.get("estimator"):
        return str(metadata["estimator"])
    if model is not None and hasattr(model, "named_steps") and "classifier" in model.named_steps:
        return type(model.named_steps["classifier"]).__name__
    return type(model).__name__ if model is not None else "No cargado"


def _classify_risk(probability: float) -> str:
    if probability >= 0.5:
        return "Alto"
    if probability >= 0.2:
        return "Moderado"
    return "Bajo"


def _to_model_dataframe(payload: MachineMeasurement) -> pd.DataFrame:
    """Convierte el esquema limpio snake_case al DataFrame exacto que espera el Pipeline."""
    row = {
        "Type": payload.type,
        "Air temperature [K]": payload.air_temperature_k,
        "Process temperature [K]": payload.process_temperature_k,
        "Rotational speed [rpm]": payload.rotational_speed_rpm,
        "Torque [Nm]": payload.torque_nm,
        "Tool wear [min]": payload.tool_wear_min,
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


@app.get("/", summary="Bienvenida, panel web y enlace a /docs")
def root(request: Request):
    """Sirve la interfaz web en navegadores y JSON informativo para clientes API."""
    accept = request.headers.get("accept", "")
    if "text/html" in accept and WEB_INDEX_PATH.exists():
        return HTMLResponse(content=WEB_INDEX_PATH.read_text(encoding="utf-8"))

    return JSONResponse(
        content={
            "mensaje": "Bienvenido a la API de Mantenimiento Predictivo (AI4I 2020).",
            "docs": "/docs",
            "web_ui": "/web",
            "health": "/health",
            "model_info": "/model-info",
            "predict": "/predict",
        }
    )


@app.get("/web", response_class=HTMLResponse, summary="Interfaz web interactiva")
def web_ui():
    """Devuelve el panel web interactivo para probar predicciones desde el navegador."""
    if not WEB_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="Interfaz web no encontrada.")
    return HTMLResponse(content=WEB_INDEX_PATH.read_text(encoding="utf-8"))


@app.get("/health", summary="Estado del servicio y carga del modelo")
def health():
    """Confirma si el servicio está activo y si el artefacto .pkl cargó correctamente."""
    model = getattr(app.state, "model", None)
    metadata = getattr(app.state, "metadata", {})
    if model is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "error",
                "model_loaded": False,
                "detail": f"No se encontró el artefacto del modelo en {MODEL_PATH.name}.",
            },
        )
    return {
        "status": "ok",
        "model_loaded": True,
        "estimator": _get_estimator_name(model, metadata),
    }


@app.get("/model-info", summary="Información del modelo, variables y métricas")
def model_info():
    """Informa el objetivo, las variables de entrada, el estimador y las métricas de prueba."""
    model = getattr(app.state, "model", None)
    metadata = getattr(app.state, "metadata", {})
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo no está cargado.",
        )

    return {
        "target": metadata.get("target", "Machine failure (0 = Sin falla, 1 = Falla)"),
        "estimator": _get_estimator_name(model, metadata),
        "pipeline_name": metadata.get("model_name", "Pipeline scikit-learn"),
        "input_variables": [
            {"api_field": "type", "dataset_column": "Type", "unit": "L | M | H"},
            {"api_field": "air_temperature_k", "dataset_column": "Air temperature [K]", "unit": "K"},
            {"api_field": "process_temperature_k", "dataset_column": "Process temperature [K]", "unit": "K"},
            {"api_field": "rotational_speed_rpm", "dataset_column": "Rotational speed [rpm]", "unit": "rpm"},
            {"api_field": "torque_nm", "dataset_column": "Torque [Nm]", "unit": "Nm"},
            {"api_field": "tool_wear_min", "dataset_column": "Tool wear [min]", "unit": "min"},
        ],
        "excluded_columns": metadata.get(
            "excluded_columns",
            ["UDI", "Product ID", "Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"],
        ),
        "dataset": metadata.get(
            "dataset",
            {
                "source": "AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository, Matzka 2020)",
                "synthetic": True,
            },
        ),
        "metrics_test": metadata.get("metrics_test", {}),
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.post("/predict", response_model=PredictionResponse, summary="Predecir falla de maquinaria")
def predict(payload: MachineMeasurement):
    """Recibe mediciones de la máquina y devuelve la clase predicha y la probabilidad de falla."""
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="El modelo no está cargado.",
        )

    features_df = _to_model_dataframe(payload)
    pred_class = int(model.predict(features_df)[0])
    failure_prob = float(model.predict_proba(features_df)[0][1])

    return PredictionResponse(
        prediction=pred_class,
        label="Posible falla" if pred_class == 1 else "Sin falla",
        failure_probability=round(failure_prob, 4),
        risk_level=_classify_risk(failure_prob),
        disclaimer=DISCLAIMER_TEXT,
        input_received=payload,
    )

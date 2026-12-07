"""Esquemas Pydantic de entrada y salida para la API de mantenimiento predictivo."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MachineMeasurement(BaseModel):
    """Mediciones de entrada de la máquina en formato limpio (snake_case)."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "type": "M",
                    "air_temperature_k": 298.5,
                    "process_temperature_k": 308.9,
                    "rotational_speed_rpm": 1520,
                    "torque_nm": 41.2,
                    "tool_wear_min": 45,
                },
                {
                    "type": "L",
                    "air_temperature_k": 303.2,
                    "process_temperature_k": 310.8,
                    "rotational_speed_rpm": 1290,
                    "torque_nm": 64.5,
                    "tool_wear_min": 215,
                },
            ]
        }
    )

    type: Literal["L", "M", "H"] = Field(
        ...,
        description="Calidad/tipo de producto: L (Low), M (Medium) o H (High).",
    )
    air_temperature_k: float = Field(
        ...,
        ge=250.0,
        le=350.0,
        description="Temperatura del aire en Kelvin [K]. Rango típico del dataset: 295.3 - 304.5 K.",
    )
    process_temperature_k: float = Field(
        ...,
        ge=250.0,
        le=400.0,
        description="Temperatura del proceso en Kelvin [K]. Rango típico del dataset: 305.7 - 313.8 K.",
    )
    rotational_speed_rpm: float = Field(
        ...,
        ge=100.0,
        le=10000.0,
        description="Velocidad de rotación en revoluciones por minuto [rpm]. Rango típico: 1168 - 2886 rpm.",
    )
    torque_nm: float = Field(
        ...,
        ge=0.0,
        le=200.0,
        description="Torque en Newton-metro [Nm]. Rango típico: 3.8 - 76.6 Nm.",
    )
    tool_wear_min: float = Field(
        ...,
        ge=0.0,
        le=500.0,
        description="Desgaste de la herramienta en minutos [min]. Rango típico: 0 - 253 min.",
    )

    @field_validator("type", mode="before")
    @classmethod
    def normalize_type(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value


class PredictionResponse(BaseModel):
    """Respuesta estructurada de predicción de falla."""

    prediction: int = Field(..., description="Clase predicha: 0 = Sin falla, 1 = Posible falla.")
    label: str = Field(..., description="Etiqueta legible de la predicción.")
    failure_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probabilidad estimada de falla por el modelo (entre 0 y 1).",
    )
    risk_level: Literal["Bajo", "Moderado", "Alto"] = Field(
        ...,
        description="Nivel orientativo de riesgo basado en la probabilidad estimada.",
    )
    disclaimer: str = Field(..., description="Advertencia sobre los límites de la estimación.")
    input_received: MachineMeasurement

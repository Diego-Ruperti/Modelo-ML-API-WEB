"""Pruebas automatizadas para la API y la interfaz web de mantenimiento predictivo."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


def test_root_json_and_html():
    with TestClient(app) as client:
        res_json = client.get("/", headers={"Accept": "application/json"})
        assert res_json.status_code == 200
        data = res_json.json()
        assert data["docs"] == "/docs"
        assert data["web_ui"] == "/web"

        res_html = client.get("/", headers={"Accept": "text/html"})
        assert res_html.status_code == 200
        assert "Mantenimiento Predictivo" in res_html.text
        assert "/docs" in res_html.text


def test_web_ui_endpoint():
    with TestClient(app) as client:
        res = client.get("/web")
        assert res.status_code == 200
        assert "Mediciones de la máquina" in res.text


def test_health_and_model_info():
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_data = health_res.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["estimator"] == "HistGradientBoostingClassifier"

        info_res = client.get("/model-info")
        assert info_res.status_code == 200
        info_data = info_res.json()
        assert info_data["target"] == "Machine failure"
        assert len(info_data["input_variables"]) == 6
        assert "TWF" in info_data["excluded_columns"]
        assert info_data["metrics_test"]["f1_falla"] > 0.8


def test_predict_normal_and_failure_samples():
    # Entradas inventadas como ejemplos de prueba
    normal_sample = {
        "type": "M",
        "air_temperature_k": 298.5,
        "process_temperature_k": 308.9,
        "rotational_speed_rpm": 1520,
        "torque_nm": 41.2,
        "tool_wear_min": 45,
    }
    high_risk_sample = {
        "type": "L",
        "air_temperature_k": 303.2,
        "process_temperature_k": 310.8,
        "rotational_speed_rpm": 1290,
        "torque_nm": 64.5,
        "tool_wear_min": 215,
    }

    with TestClient(app) as client:
        res_ok = client.post("/predict", json=normal_sample)
        assert res_ok.status_code == 200
        data_ok = res_ok.json()
        assert data_ok["prediction"] == 0
        assert data_ok["failure_probability"] < 0.2
        assert data_ok["risk_level"] == "Bajo"

        res_fail = client.post("/predict", json=high_risk_sample)
        assert res_fail.status_code == 200
        data_fail = res_fail.json()
        assert data_fail["prediction"] == 1
        assert data_fail["failure_probability"] > 0.5
        assert data_fail["risk_level"] == "Alto"
        assert data_ok["failure_probability"] != data_fail["failure_probability"]


def test_predict_type_normalization_and_validation():
    with TestClient(app) as client:
        res_lower = client.post(
            "/predict",
            json={
                "type": "h",
                "air_temperature_k": 299.0,
                "process_temperature_k": 309.4,
                "rotational_speed_rpm": 1600,
                "torque_nm": 35.0,
                "tool_wear_min": 30,
            },
        )
        assert res_lower.status_code == 200
        assert res_lower.json()["input_received"]["type"] == "H"

        res_bad = client.post(
            "/predict",
            json={
                "type": "X",
                "air_temperature_k": 100.0,
                "process_temperature_k": 309.0,
                "rotational_speed_rpm": 1500,
                "torque_nm": -5.0,
                "tool_wear_min": 10,
            },
        )
        assert res_bad.status_code == 422

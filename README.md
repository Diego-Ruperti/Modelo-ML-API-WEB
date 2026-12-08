# ¿La máquina fallará? — Mantenimiento Predictivo (AI4I 2020)

Servicio de Machine Learning end-to-end para estimar si una máquina industrial presenta riesgo de falla a partir de mediciones operativas, empaquetado con **FastAPI**, interfaz **Web interactiva**, **Docker** y listo para desplegar en **Render**.

> **URL pública en Render:** https://modelo-ml-api-web.onrender.com  
> **Swagger (`/docs`):** https://modelo-ml-api-web.onrender.com/docs · **Salud (`/health`):** https://modelo-ml-api-web.onrender.com/health · **Interfaz Web (`/web`):** https://modelo-ml-api-web.onrender.com/web

---

## 1. Fuente y naturaleza del dataset

* **Fuente y atribución:** Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset*. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C
* **Naturaleza sintética:** Aunque es un dataset público real en el repositorio de UCI, **sus 10.000 registros son sintéticos**, generados mediante un modelo que simula procesos industriales de mantenimiento predictivo. **No** son mediciones capturadas directamente en una planta o fábrica real.
* **Desbalance de clases:** `9.661` casos sin falla (`0`, `96.61%`) frente a `339` casos con falla (`1`, `3.39%`). No tiene valores nulos ni filas duplicadas.

---

## 2. Variables del modelo (sin fuga de información)

* **Objetivo (`y`):** `Machine failure` (`0` = sin falla, `1` = falla).
* **Predictores (`X`):**
  1. `Type` (`L`, `M`, `H`): calidad del producto.
  2. `Air temperature [K]`: temperatura del aire alrededor del proceso (rango típico: `295.3 – 304.5 K`).
  3. `Process temperature [K]`: temperatura del proceso (rango típico: `305.7 – 313.8 K`).
  4. `Rotational speed [rpm]`: velocidad de giro del husillo (rango típico: `1168 – 2886 rpm`).
  5. `Torque [Nm]`: par mecánico aplicado (rango típico: `3.8 – 76.6 Nm`).
  6. `Tool wear [min]`: desgaste acumulado de la herramienta (rango típico: `0 – 253 min`).
* **Columnas excluidas para evitar fuga de información (*data leakage*):**
  * Identificadores: `UDI`, `Product ID`.
  * Objetivo: `Machine failure`.
  * Modos de falla específicos: `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (revelan directamente la etiqueta de falla y no estarían disponibles antes de que ocurra la avería).

---

## 3. Modelado y métricas de evaluación

El entrenamiento en [`src/train.py`](src/train.py) utiliza `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` (`8.000` filas de entrenamiento, `2.000` de prueba) y compara dos `Pipeline` de `scikit-learn` autocontenidos (sin clases personalizadas):

| Modelo | Accuracy | Precision (falla=1) | Recall (falla=1) | F1 (falla=1) | ROC-AUC | Matriz de confusión `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `RandomForest_Baseline` | 0.9820 | 0.9000 | 0.5294 | 0.6667 | 0.9596 | `[[1928, 4], [32, 36]]` |
| **`HistGradientBoosting_Poly`** *(seleccionado)* | **0.9890** | **0.9107** | **0.7500** | **0.8226** | **0.9765** | **`[[1927, 5], [17, 51]]`** |

### ¿Por qué no basta `accuracy` y cuál es el costo de no detectar una falla?

* Un modelo trivial que responda siempre `"no falla"` (`0`) obtendría `96.61%` de `accuracy` sin detectar ni una sola avería.
* En mantenimiento industrial, un **falso negativo (FN)** —no alertar una falla real— puede derivar en paros no planificados, daño severo al equipo, pérdida de producción, desperdicio de material o riesgos de seguridad para los operarios; normalmente su costo es mucho mayor que el de un **falso positivo (FP)** (una inspección preventiva adicional).
* Por eso se priorizan **Recall**, **Precision** y **F1** de la clase `1`: `HistGradientBoosting_Poly` (que combina `OneHotEncoder` + `PolynomialFeatures(degree=2)` + `HistGradientBoostingClassifier`) eleva el **Recall de 52.94% a 75.00%** y el **F1 de 0.6667 a 0.8226**, reduciendo los falsos negativos de `32` a `17` en el conjunto de prueba.

---

## 4. Estructura del proyecto

```text
proyecto/
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, endpoints y carga de models/modelo_falla.pkl
│   ├── schemas.py           # Validación Pydantic y límites razonables
│   └── static/
│       └── index.html       # Interfaz web interactiva (/ y /web)
├── data/
│   └── ai4i2020.csv         # Dataset UCI AI4I 2020
├── models/
│   ├── modelo_falla.pkl     # Pipeline entrenado (serializado con joblib)
│   └── model_metadata.json  # Métricas y metadatos del entrenamiento
├── src/
│   └── train.py             # Script reproducible de entrenamiento y evaluación
├── tests/
│   └── test_api.py          # Pruebas automatizadas con pytest
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Ejecución local

### Crear entorno e instalar dependencias

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(En macOS/Linux: `source .venv/bin/activate`)*

### Reentrenar el modelo (opcional, el `.pkl` ya viene generado)

```powershell
python src/train.py
```

### Levantar la API y la Web UI

```powershell
uvicorn api.main:app --reload
```

* **Panel Web interactivo:** `http://127.0.0.1:8000/` (también en `http://127.0.0.1:8000/web`)
* **Documentación Swagger:** `http://127.0.0.1:8000/docs`
* **Health check:** `http://127.0.0.1:8000/health`

---

## 6. Endpoints y ejemplos JSON

| Ruta | Método | Propósito |
| --- | --- | --- |
| `/` | `GET` | Panel Web interactivo en navegador o JSON de bienvenida (`Accept: application/json`) con enlace a `/docs`. |
| `/web` | `GET` | Interfaz web interactiva para probar predicciones visualmente. |
| `/health` | `GET` | Confirma que el servicio está activo y cargó `models/modelo_falla.pkl`. |
| `/model-info` | `GET` | Informa objetivo, variables de entrada, columnas excluidas, estimador y métricas de prueba. |
| `/predict` | `POST` | Recibe mediciones JSON y devuelve clase (`0`/`1`), etiqueta, probabilidad estimada y nivel de riesgo. |

### Ejemplos inventados de prueba para `POST /predict`

> **Nota:** Los siguientes JSON son **entradas inventadas por el autor como ejemplos de prueba** para validar la API.

**Ejemplo de prueba 1 — Operación normal esperada:**

```json
{
  "type": "M",
  "air_temperature_k": 298.5,
  "process_temperature_k": 308.9,
  "rotational_speed_rpm": 1520,
  "torque_nm": 41.2,
  "tool_wear_min": 45
}
```

**Ejemplo de prueba 2 — Condición de alto estrés (riesgo elevado):**

```json
{
  "type": "L",
  "air_temperature_k": 303.2,
  "process_temperature_k": 310.8,
  "rotational_speed_rpm": 1290,
  "torque_nm": 64.5,
  "tool_wear_min": 215
}
```

> **CUIDADO:** La probabilidad devuelta por `/predict` es una **estimación del modelo**, no una certeza ni un diagnóstico técnico.

---

## 7. Docker y despliegue en Render

### Probar contenedor localmente

```bash
docker build -t mantenimiento-api .
docker run --rm -p 8000:10000 -e PORT=10000 mantenimiento-api
```

Luego abre `http://localhost:8000/` o `http://localhost:8000/docs`.

### Despliegue en Render

1. Sube este repositorio a GitHub (verificando que `.venv/` y archivos temporales estén excluidos en `.gitignore`).
2. En Render, crea un **New Web Service** conectado al repositorio.
3. Selecciona la rama principal (`main`) y el **Runtime: Docker** (Render detectará el `Dockerfile` automáticamente).
4. Asegúrate de que el contenedor escuche en `0.0.0.0` y use la variable `PORT` (el `Dockerfile` ya usa `uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-10000}`).
5. Tras el despliegue, verifica `/health`, `/docs`, `/model-info` y `/predict` desde la URL pública y actualiza la URL al inicio de este `README.md`.

---

## 8. Reflexión técnica y límites del ejercicio

* **Sobre las métricas y variables:** Aunque el modelo alcanza `F1 = 0.8226` y `ROC-AUC = 0.9765` en el conjunto de prueba, todavía presenta `17` falsos negativos (`Recall = 75.00%`). Las variables disponibles capturan condiciones instantáneas (temperaturas, torque, velocidad, desgaste), pero no historial temporal ni vibración/acústica.
* **Límites de los datos sintéticos:** AI4I 2020 es un dataset sintético y educativo. Sus métricas **no demuestran** que el modelo pueda predecir averías en maquinaria real.
* **Qué faltaría para uso industrial en fábrica:**
  1. **Datos reales del equipo específico** (telemetría de PLC/sensores IoT, vibración, corriente eléctrica, historial de órdenes de mantenimiento).
  2. **Validación temporal** (*time-based split*), evitando entrenar con mediciones futuras respecto a las de prueba.
  3. **Calibración de umbrales según costos reales** de paro vs. inspección junto con ingenieros de mantenimiento.
  4. **Monitoreo de deriva (*data/concept drift*)**, reentrenamiento controlado, auditoría de seguridad y validación humana: una predicción **no reemplaza la inspección técnica**.

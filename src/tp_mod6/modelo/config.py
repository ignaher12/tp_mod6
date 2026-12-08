"""Configuracion central del clasificador: features, rutas, rangos y bandas.

Dataset: PhysioNet/CinC Challenge 2012 - Predicting Mortality of ICU Patients.
Variable objetivo: In-hospital_death (0 = sobrevive, 1 = fallece).
Se usan las variantes `_first` (valor al ingreso) como analogo a
"parametros disponibles al momento de la consulta".
"""

from __future__ import annotations

from pathlib import Path

from tp_mod6.contratos import Banda, CampoVital

# --- Rutas (relativas a la raiz del proyecto tp_mod6) ---------------------
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
X_PATH = DATA_DIR / "X_train_2025.csv"
Y_PATH = DATA_DIR / "y_train_2025.csv"

MODELS_DIR = PROJECT_ROOT / "artefactos"
MODEL_PATH = MODELS_DIR / "modelo.pkl"
META_PATH = MODELS_DIR / "modelo_meta.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

TARGET = "In-hospital_death"
RANDOM_STATE = 42

# --- Features del modelo (columnas crudas del dataset) --------------------
# Orden canonico: el pipeline espera exactamente estas columnas en este orden.
# La frecuencia respiratoria no está: en PhysioNet solo la tiene anotada el 28 % y su curva
# aprendida baja el riesgo con FR alta (decisión c18). El formulario la pide para el diagnóstico.
MODEL_FEATURES: list[str] = [
    "Age",
    "Gender",
    "HR_first",
    "Temp_first",
    "SaO2_first",
    "NISysABP_first",
    "NIDiasABP_first",
    "GCS_first",
    "Glucose_first",
    "Weight",
]

# --- Mapa nombre amigable (UI/agente) -> columna del modelo ---------------
# El agente recolecta datos con nombres humanos; aca se traducen a columnas.
UI_TO_MODEL: dict[CampoVital, str] = {
    "edad": "Age",
    "sexo": "Gender",  # 0 = mujer, 1 = hombre (codificacion del dataset)
    "frecuencia_cardiaca": "HR_first",
    "temperatura": "Temp_first",
    "saturacion_o2": "SaO2_first",
    "presion_sistolica": "NISysABP_first",
    "presion_diastolica": "NIDiasABP_first",
    "glasgow": "GCS_first",
    "glucemia": "Glucose_first",
    "peso": "Weight",
}
MODEL_TO_UI: dict[str, CampoVital] = {v: k for k, v in UI_TO_MODEL.items()}

# --- Rangos fisiologicos plausibles (para validar la entrada) -------------
# Valores fuera de rango se marcan como invalidos (caso "restriccion incumplida").
RANGOS: dict[str, tuple[float, float]] = {
    "Age": (0, 120),
    "Gender": (0, 1),
    "HR_first": (20, 300),
    "Temp_first": (25, 45),
    "SaO2_first": (40, 100),
    "NISysABP_first": (40, 300),
    "NIDiasABP_first": (20, 200),
    "GCS_first": (3, 15),
    "Glucose_first": (10, 2000),
    "Weight": (20, 400),
}

# --- Bandas de triaje (los umbrales se calculan al entrenar, ver train.py) -
# AMARILLO desde el umbral de Youden; ROJO desde este percentil del riesgo fuera de pliegue del
# entrenamiento (el 20 % de mayor riesgo).
PERCENTIL_ROJO = 80
# ROJO  -> prioridad 1 (mas urgente)
# AMARILLO -> prioridad 2
# VERDE -> prioridad 3
BANDA_PRIORIDAD: dict[Banda, int] = {"ROJO": 1, "AMARILLO": 2, "VERDE": 3}

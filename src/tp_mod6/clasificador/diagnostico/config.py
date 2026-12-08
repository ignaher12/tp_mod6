"""Configuracion del clasificador multiclase de orientacion diagnostica.

IMPORTANTE (documentacion para la entrega)
------------------------------------------
Este clasificador usa un dataset SINTETICO. No existe un dataset publico que
cubra las 4 clases {neumonia, paro cardiaco, ACV, ninguna} con las vitales que
captura la UI. Taguear un dataset real con reglas clinicas habria producido un
target tautologico (el modelo re-aprende la regla). En su lugar se generan datos
con distribuciones por clase SOLAPADAS y con ruido, fundamentadas en guias
clinicas; asi la tarea de clasificacion es no-trivial y honesta.

Las medias/desvios por clase estan fundamentados en:
  - NEWS2 (Royal College of Physicians) para rangos normales/anormales de
    FR, SpO2, temperatura, FC, TAS y conciencia.
  - CURB-65 / IDSA-ATS para neumonia: FR>=30, hipoxemia, fiebre, taquicardia.
  - AHA/ASA 2019 (ACV isquemico): HTA en ~75% de los casos, conciencia reducida,
    temperatura y SpO2 habitualmente normales, edad mayor.
  - Registros GWTG-R / sueco (signos previos al paro): FC<=60 o >=100,
    hipotension (TAS<=90), hipoxia, conciencia reducida.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SYNTH_DIR = PROJECT_ROOT / "data" / "synthetic"
DATASET_PATH = SYNTH_DIR / "diagnostico.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "diagnostico_modelo.pkl"
META_PATH = MODELS_DIR / "diagnostico_meta.json"
METRICS_PATH = MODELS_DIR / "diagnostico_metrics.json"

RANDOM_STATE = 42
N_MUESTRAS = 3000

TARGET = "condicion"
CLASES = ["ninguna", "neumonia", "paro_cardiaco", "acv"]
CLASE_A_ETIQUETA = {
    "ninguna": "Ninguna",
    "neumonia": "Neumonía",
    "paro_cardiaco": "Paro cardíaco",
    "acv": "ACV",
}

# Features del modelo (nombres base, sin sufijo _first)
MODEL_FEATURES = [
    "Age",
    "Gender",
    "HR",
    "Temp",
    "RespRate",
    "SaO2",
    "NISysABP",
    "NIDiasABP",
    "GCS",
]

# Mapa nombre amigable (UI/agente) -> columna. Mismas claves que el triaje.
UI_TO_MODEL = {
    "edad": "Age",
    "sexo": "Gender",
    "frecuencia_cardiaca": "HR",
    "temperatura": "Temp",
    "frecuencia_respiratoria": "RespRate",
    "saturacion_o2": "SaO2",
    "presion_sistolica": "NISysABP",
    "presion_diastolica": "NIDiasABP",
    "glasgow": "GCS",
}
MODEL_TO_UI = {v: k for k, v in UI_TO_MODEL.items()}

# Rangos fisiologicos plausibles (truncado del generador + validacion de entrada)
RANGOS = {
    "Age": (0, 120),
    "Gender": (0, 1),
    "HR": (20, 300),
    "Temp": (25, 45),
    "RespRate": (3, 80),
    "SaO2": (40, 100),
    "NISysABP": (40, 300),
    "NIDiasABP": (20, 200),
    "GCS": (3, 15),
}

# Proporcion de cada clase en el dataset sintetico
PROPORCIONES = {
    "ninguna": 0.40,
    "neumonia": 0.25,
    "acv": 0.20,
    "paro_cardiaco": 0.15,
}

# Distribuciones condicionales por clase: feature -> (media, desvio).
# Clip final a RANGOS. El solapamiento entre clases es DELIBERADO y amplio:
# los desvios son grandes y las medias cercanas para que la clasificacion
# tenga incertidumbre genuina (accuracy realista ~0.80, no trivial). Esto
# refleja que las condiciones comparten signos (p.ej. hipoxia en neumonia y
# paro, conciencia reducida en ACV y paro).
# HR de paro_cardiaco se genera como mezcla bimodal (ver generate.py).
DISTRIBUCIONES = {
    "ninguna": {
        "Age": (45, 20), "HR": (78, 14), "Temp": (36.8, 0.5),
        "RespRate": (16, 3), "SaO2": (97.5, 1.8), "NISysABP": (124, 16),
        "NIDiasABP": (78, 10), "GCS": (15, 0.3),
    },
    "neumonia": {
        "Age": (60, 18), "HR": (100, 18), "Temp": (38.2, 1.1),
        "RespRate": (26, 7), "SaO2": (91, 5), "NISysABP": (118, 20),
        "NIDiasABP": (72, 14), "GCS": (14.4, 1.0),
    },
    "acv": {
        "Age": (67, 14), "HR": (84, 16), "Temp": (37.1, 0.7),
        "RespRate": (19, 5), "SaO2": (95, 3.5), "NISysABP": (165, 28),
        "NIDiasABP": (96, 18), "GCS": (12.5, 2.8),
    },
    "paro_cardiaco": {
        # HR -> mezcla bimodal definida en generate.py
        "Age": (64, 15), "HR": (None, None), "Temp": (36.6, 0.9),
        "RespRate": (23, 8), "SaO2": (89, 7), "NISysABP": (92, 20),
        "NIDiasABP": (60, 15), "GCS": (12, 3.2),
    },
}

# Ruido de etiqueta: fraccion de filas cuya etiqueta se cambia al azar.
# Simula la ambiguedad diagnostica real y evita separabilidad artificial.
LABEL_NOISE = 0.10

# Faltantes simulados (como en la realidad: FR y SpO2 no siempre se miden)
MISSING_RATE = {"RespRate": 0.15, "SaO2": 0.12}

REFERENCIAS = {
    "NEWS2": "Royal College of Physicians, National Early Warning Score 2 (2017)",
    "CURB-65": "British Thoracic Society / NICE QS110; IDSA-ATS 2019 (AAFP)",
    "ACV": "AHA/ASA 2019 Guideline, Early Management of Acute Ischemic Stroke",
    "paro": "GWTG-Resuscitation; registro sueco de signos previos al paro intrahospitalario",
}

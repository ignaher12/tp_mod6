"""Configuracion del clasificador multiclase de orientacion diagnostica.

IMPORTANTE (documentacion para la entrega)
------------------------------------------
Este clasificador usa un dataset SINTETICO. No existe un dataset publico que
cubra las 4 clases del contrato {neumonia, insuficiencia_cardiaca, ACV, ninguna}
con las vitales que captura la UI. Taguear un dataset real con reglas clinicas
habria producido un target tautologico (el modelo re-aprende la regla). En su
lugar se generan datos con distribuciones por clase SOLAPADAS y con ruido,
fundamentadas en guias clinicas; asi la tarea de clasificacion es no-trivial y
honesta.

Las clases provienen del contrato compartido `tp_mod6.contratos.Diagnostico`
(acordado con la parte de RAG). Las medias/desvios por clase estan fundamentados
en:
  - NEWS2 (Royal College of Physicians) para rangos normales/anormales de
    FR, SpO2, temperatura, FC, TAS y conciencia.
  - CURB-65 / IDSA-ATS para neumonia: FR>=30, hipoxemia, fiebre, taquicardia.
  - AHA/ASA 2019 (ACV isquemico): HTA en ~75% de los casos, conciencia reducida,
    temperatura y SpO2 habitualmente normales, edad mayor.
  - ESC 2021 (insuficiencia cardiaca aguda): disnea/taquipnea, hipoxemia por
    congestion pulmonar, taquicardia compensadora, TAS normal-a-elevada,
    conciencia habitualmente conservada, SIN fiebre (clave vs neumonia).
"""

from __future__ import annotations

from pathlib import Path

from tp_mod6.contratos import CampoVital, Diagnostico

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SYNTH_DIR = PROJECT_ROOT / "data" / "synthetic"
DATASET_PATH = SYNTH_DIR / "diagnostico.csv"

MODELS_DIR = PROJECT_ROOT / "artefactos"
MODEL_PATH = MODELS_DIR / "diagnostico_modelo.pkl"
META_PATH = MODELS_DIR / "diagnostico_meta.json"
METRICS_PATH = MODELS_DIR / "diagnostico_metrics.json"

RANDOM_STATE = 42
N_MUESTRAS = 3000

TARGET = "condicion"
# Clases y nombres para mostrar vienen del contrato compartido (enum Diagnostico)
CLASES = [
    Diagnostico.NINGUNA.value,
    Diagnostico.NEUMONIA.value,
    Diagnostico.INSUFICIENCIA_CARDIACA.value,
    Diagnostico.ACV.value,
]
CLASE_A_ETIQUETA = {d.value: d.nombre for d in Diagnostico}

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
UI_TO_MODEL: dict[CampoVital, str] = {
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
MODEL_TO_UI: dict[str, CampoVital] = {v: k for k, v in UI_TO_MODEL.items()}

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
    "insuficiencia_cardiaca": 0.15,
}

# Distribuciones condicionales por clase: feature -> (media, desvio).
# Clip final a RANGOS. El solapamiento entre clases es DELIBERADO y amplio:
# los desvios son grandes y las medias cercanas para que la clasificacion
# tenga incertidumbre genuina (accuracy realista ~0.80, no trivial). Esto
# refleja que las condiciones comparten signos: neumonia e insuficiencia
# cardiaca comparten taquipnea e hipoxia (se distinguen por la fiebre);
# ACV e insuficiencia comparten edad mayor.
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
    "insuficiencia_cardiaca": {
        # Insuficiencia cardiaca aguda descompensada: disnea/taquipnea, hipoxia
        # por congestion, taquicardia compensadora, TAS normal-a-elevada,
        # conciencia conservada, SIN fiebre.
        "Age": (70, 12), "HR": (95, 18), "Temp": (36.8, 0.5),
        "RespRate": (24, 6), "SaO2": (92, 4), "NISysABP": (132, 26),
        "NIDiasABP": (82, 15), "GCS": (14.8, 0.6),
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
    "insuficiencia_cardiaca": "ESC 2021 Guidelines for acute and chronic heart failure",
}

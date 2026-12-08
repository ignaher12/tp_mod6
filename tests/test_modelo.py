"""Evaluacion del modelo sobre datos de evaluacion y guardas de regresion."""

from __future__ import annotations

import json

from tp_mod6.clasificador import config
from tp_mod6.clasificador.benchmark import evaluar
from tp_mod6.clasificador.diagnostico import config as dcfg


def test_sin_fuga_de_time() -> None:
    # 'time' es periodo de seguimiento: no disponible al momento de consulta.
    assert "time" not in config.MODEL_FEATURES


def test_determinismo() -> None:
    entrada: dict[str, object] = {
        "edad": 70, "sexo": 1, "frecuencia_cardiaca": 95, "temperatura": 37.0,
        "frecuencia_respiratoria": 24, "saturacion_o2": 92, "presion_sistolica": 140,
        "presion_diastolica": 85, "glasgow": 15, "glucemia": 150, "peso": 80,
    }
    assert evaluar(entrada)["prob"] == evaluar(entrada)["prob"]


def test_metricas_triaje() -> None:
    with open(config.METRICS_PATH, encoding="utf-8") as f:
        m = json.load(f)
    thr = m["logistic_regression"]["umbral_youden"]
    assert thr["roc_auc"] >= 0.65
    assert thr["recall_fallece"] >= 0.50


def test_metricas_diagnostico() -> None:
    with open(dcfg.METRICS_PATH, encoding="utf-8") as f:
        md = json.load(f)
    lr = md["logistic_regression"]
    assert lr["accuracy"] >= 0.70
    assert lr["roc_auc_ovr_macro"] >= 0.80

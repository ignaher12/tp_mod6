"""Evaluacion del modelo sobre datos de evaluacion y guardas de regresion."""

from __future__ import annotations

from tp_mod6.contratos import SignosVitales
from tp_mod6.modelo import config
from tp_mod6.modelo import predecir_riesgo
from tp_mod6.modelo.benchmark import evaluar
from tp_mod6.modelo.diagnostico import config as dcfg
from tp_mod6.modelo.diagnostico.train import MetricasDiagnostico
from tp_mod6.modelo.train import MetricasTriaje


def test_sin_fuga_de_time() -> None:
    # 'time' es periodo de seguimiento: no disponible al momento de consulta.
    assert "time" not in config.MODEL_FEATURES


def test_determinismo() -> None:
    entrada = SignosVitales(
        edad=70, sexo=1, frecuencia_cardiaca=95, temperatura=37.0,
        frecuencia_respiratoria=24, saturacion_o2=92, presion_sistolica=140,
        presion_diastolica=85, glasgow=15, glucemia=150, peso=80,
    )
    assert evaluar(entrada)["prob"] == evaluar(entrada)["prob"]


def test_triaje_no_usa_la_frecuencia_respiratoria() -> None:
    # c18: la FR solo la usa el diagnóstico; ni cambia el riesgo ni se informa como faltante.
    base = SignosVitales(
        edad=70, sexo=1, frecuencia_cardiaca=95, temperatura=37.0, saturacion_o2=92,
        presion_sistolica=140, presion_diastolica=85, glasgow=15, glucemia=150, peso=80,
    )
    sin_fr = predecir_riesgo(base)
    con_fr = predecir_riesgo(base.model_copy(update={"frecuencia_respiratoria": 200}))
    assert sin_fr.probabilidad == con_fr.probabilidad
    assert "frecuencia_respiratoria" not in sin_fr.features_faltantes
    assert con_fr.valido and not con_fr.fuera_de_rango


def test_metricas_triaje() -> None:
    m = MetricasTriaje.model_validate_json(config.METRICS_PATH.read_bytes())
    thr = m.logistic_regression.umbral_amarillo
    assert thr.roc_auc >= 0.65
    assert thr.recall_fallece >= 0.50


def test_metricas_diagnostico() -> None:
    md = MetricasDiagnostico.model_validate_json(dcfg.METRICS_PATH.read_bytes())
    lr = md.logistic_regression
    assert lr.accuracy >= 0.70
    assert lr.roc_auc_ovr_macro >= 0.80

"""La explicación es exacta: los aportes reconstruyen la probabilidad que da el modelo."""

import math

import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from tp_mod6.contratos import Diagnostico, SignosVitales
from tp_mod6.modelo import (
    config,
    explicar_diagnostico,
    explicar_riesgo,
    predecir_diagnostico,
    predecir_riesgo,
)
from tp_mod6.modelo.data import cargar_datos
from tp_mod6.rag.datos import cargar_pacientes

PACIENTES = cargar_pacientes()
# Los datos que el triaje convierte en una columna "se midió / no se midió".
CON_INDICADOR = {"frecuencia_respiratoria", "saturacion_o2", "presion_sistolica", "glucemia", "peso"}


def _muestra_de_prueba(n: int = 60) -> list[SignosVitales]:
    """`n` pacientes de la partición de prueba de train.py, con y sin datos faltantes."""
    X, y = cargar_datos()
    _, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )
    filas = X_test.sample(n, random_state=0)
    return [
        SignosVitales.model_validate(
            {config.MODEL_TO_UI[c]: v for c, v in fila.items() if not pd.isna(v)}
        )
        for _, fila in filas.iterrows()
    ]


@pytest.mark.parametrize(
    "paciente",
    [*PACIENTES, *_muestra_de_prueba()],
    ids=[*(p.id_paciente for p in PACIENTES), *(f"prueba{i}" for i in range(60))],
)
def test_aportes_del_triaje_dan_la_probabilidad(paciente: SignosVitales) -> None:
    e = explicar_riesgo(paciente)

    assert e.intercepto + sum(a.aporte for a in e.aportes) == pytest.approx(e.logit)
    probabilidad = 1 / (1 + math.exp(-e.logit))
    assert probabilidad == pytest.approx(predecir_riesgo(paciente).probabilidad, abs=1e-4)


@pytest.mark.parametrize("paciente", PACIENTES, ids=[p.id_paciente for p in PACIENTES])
def test_triaje_explica_cada_dato_una_vez(paciente: SignosVitales) -> None:
    aportes = explicar_riesgo(paciente).aportes
    valores = [a.campo for a in aportes if not a.medido]
    medidos = [a.campo for a in aportes if a.medido]

    assert sorted(valores) == sorted(config.UI_TO_MODEL)
    assert sorted(medidos) == sorted(CON_INDICADOR)


@pytest.mark.parametrize("paciente", PACIENTES, ids=[p.id_paciente for p in PACIENTES])
def test_aportes_del_diagnostico_dan_las_probabilidades(paciente: SignosVitales) -> None:
    logits = {d: explicar_diagnostico(paciente, d).logit for d in Diagnostico}
    total = sum(math.exp(v) for v in logits.values())

    for d, p in predecir_diagnostico(paciente).probabilidades.items():
        assert math.exp(logits[d]) / total == pytest.approx(p, abs=1e-4)


def test_dato_no_cargado_usa_un_valor_estimado() -> None:
    p008 = next(p for p in PACIENTES if p.id_paciente == "P008")
    aportes = {a.campo: a for a in explicar_riesgo(p008).aportes if not a.medido}

    assert aportes["frecuencia_respiratoria"].valor is None
    assert 3 <= aportes["frecuencia_respiratoria"].valor_usado <= 80
    assert aportes["temperatura"].valor == aportes["temperatura"].valor_usado == 37.3

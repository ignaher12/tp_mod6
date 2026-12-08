"""La explicación es exacta: los aportes reconstruyen la probabilidad que da el modelo."""

import math

import pytest

from tp_mod6.contratos import Diagnostico, FormularioPaciente
from tp_mod6.modelo import (
    explicar_diagnostico,
    explicar_riesgo,
    predecir_diagnostico,
    predecir_riesgo,
)
from tp_mod6.rag.datos import cargar_pacientes

PACIENTES = cargar_pacientes()


@pytest.mark.parametrize("paciente", PACIENTES, ids=[p.id_paciente for p in PACIENTES])
def test_aportes_del_triaje_dan_la_probabilidad(paciente: FormularioPaciente) -> None:
    datos = paciente.datos_modelo()
    e = explicar_riesgo(datos)

    assert e.intercepto + sum(a.aporte for a in e.aportes) == pytest.approx(e.logit)
    probabilidad = 1 / (1 + math.exp(-e.logit))
    assert probabilidad == pytest.approx(predecir_riesgo(datos)["probabilidad"], abs=1e-4)


@pytest.mark.parametrize("paciente", PACIENTES, ids=[p.id_paciente for p in PACIENTES])
def test_aportes_del_diagnostico_dan_las_probabilidades(paciente: FormularioPaciente) -> None:
    datos = paciente.datos_modelo()
    logits = {d: explicar_diagnostico(datos, d).logit for d in Diagnostico}
    total = sum(math.exp(v) for v in logits.values())

    for d, p in predecir_diagnostico(datos).probabilidades.items():
        assert math.exp(logits[d]) / total == pytest.approx(p, abs=1e-4)


def test_dato_no_cargado_usa_un_valor_estimado() -> None:
    p008 = next(p for p in PACIENTES if p.id_paciente == "P008")
    aportes = {a.campo: a for a in explicar_riesgo(p008.datos_modelo()).aportes if not a.medido}

    assert aportes["frecuencia_respiratoria"].valor is None
    assert 3 <= aportes["frecuencia_respiratoria"].valor_usado <= 80
    assert aportes["temperatura"].valor == aportes["temperatura"].valor_usado == 37.3

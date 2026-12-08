"""Evaluación de la búsqueda: cuentas a mano y resultado con el índice real."""

import httpx
import pytest

from tp_mod6.rag.busqueda import crear_indice
from tp_mod6.rag.datos import cargar_notas
from tp_mod6.rag.evaluacion import ResultadoCaso, ResultadoModo, evaluar


def test_recall_y_precision_de_un_paciente_contados_a_mano() -> None:
    # esperaba 3 notas, devolvió 2 de ellas y una de más
    caso = ResultadoCaso(
        id_paciente="P001", esperadas=["N001", "N002", "N004"], devueltas=["N002", "N004", "N005"]
    )
    assert caso.recall == pytest.approx(2 / 3)
    assert caso.precision == pytest.approx(2 / 3)


def test_totales_suman_las_notas_de_todos_los_pacientes() -> None:
    modo = ResultadoModo(
        modo="ambos",
        casos=[
            ResultadoCaso(id_paciente="A", esperadas=["N1", "N2", "N3"], devueltas=["N1"]),
            ResultadoCaso(id_paciente="B", esperadas=[], devueltas=[]),
        ],
    )
    assert modo.recall == pytest.approx(1 / 3)
    assert modo.precision == 1.0
    assert modo.casos[1].recall is None and modo.casos[1].precision is None


def _ollama_disponible() -> bool:
    try:
        return httpx.get("http://127.0.0.1:11434/api/tags", timeout=2).is_success
    except httpx.HTTPError:
        return False


@pytest.mark.skipif(not _ollama_disponible(), reason="necesita Ollama corriendo")
def test_con_el_indice_real() -> None:
    resultados = {r.modo: r for r in evaluar(crear_indice(cargar_notas()))}

    for r in resultados.values():
        p008 = next(c for c in r.casos if c.id_paciente == "P008")
        assert p008.devueltas == [], r.modo

    # con las dos búsquedas juntas se encuentran exactamente las notas marcadas
    assert resultados["ambos"].recall == 1.0
    assert resultados["ambos"].precision == 1.0

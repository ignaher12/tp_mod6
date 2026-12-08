"""Evaluación de la búsqueda: cuentas a mano y resultado con el índice real."""

from datetime import date

import httpx
import pytest

from tp_mod6.rag.busqueda import Nota, NotaRecuperada, crear_indice
from tp_mod6.rag.datos import cargar_notas
from tp_mod6.rag.evaluacion import Candidatos, Resultado, ResultadoCaso, elegir_umbral, evaluar
from tp_mod6.rag.reranker import UMBRAL_RERANKER, cargar_reranker


def test_recall_y_precision_de_un_paciente_contados_a_mano() -> None:
    # esperaba 3 notas, devolvió 2 de ellas y una de más
    caso = ResultadoCaso(
        id_paciente="P001", esperadas=["N001", "N002", "N004"], devueltas=["N002", "N004", "N005"]
    )
    assert caso.recall == pytest.approx(2 / 3)
    assert caso.precision == pytest.approx(2 / 3)


def test_totales_suman_las_notas_de_todos_los_pacientes() -> None:
    resultado = Resultado(
        casos=[
            ResultadoCaso(id_paciente="A", esperadas=["N1", "N2", "N3"], devueltas=["N1"]),
            ResultadoCaso(id_paciente="B", esperadas=[], devueltas=[]),
        ],
    )
    assert resultado.recall == pytest.approx(1 / 3)
    assert resultado.precision == 1.0
    assert resultado.casos[1].recall is None and resultado.casos[1].precision is None


def _nota(id_nota: str, puntaje_reranker: float | None) -> NotaRecuperada:
    return NotaRecuperada(
        nota=Nota(id_nota=id_nota, id_paciente="A", fecha=date(2024, 1, 1), texto=""),
        puntaje=0.5,
        encontrada_por=["motivo_consulta"],
        puntaje_reranker=puntaje_reranker,
    )


def test_el_umbral_queda_en_el_centro_entre_la_irrelevante_mas_alta_y_la_relevante_mas_baja() -> None:
    candidatos = Candidatos(
        id_paciente="A",
        esperadas=["R1", "R2", "D"],
        notas=[_nota("R1", 0.9), _nota("R2", 0.6), _nota("I1", 0.2), _nota("I2", 0.1), _nota("D", None)],
        ms_reranker=0,
    )
    umbral = elegir_umbral([candidatos])
    assert umbral == pytest.approx(0.4)
    # la nota sin puntaje del reranker (la trajo un diagnóstico) queda siempre
    assert candidatos.resultado(umbral).devueltas == ["R1", "R2", "D"]


def _ollama_disponible() -> bool:
    try:
        return httpx.get("http://127.0.0.1:11434/api/tags", timeout=2).is_success
    except httpx.HTTPError:
        return False


@pytest.mark.skipif(not _ollama_disponible(), reason="necesita Ollama corriendo")
def test_con_el_indice_real() -> None:
    resultados = {r.modo: r for r in evaluar(crear_indice(cargar_notas()), cargar_reranker())}
    ambos = resultados["ambos"]

    # sin reranker, los negativos difíciles bajan la precisión y P008 recibe 4 notas
    assert ambos.sin_reranker.recall == pytest.approx(22 / 24)
    assert ambos.sin_reranker.precision == pytest.approx(22 / 43)
    p008 = next(c for c in ambos.sin_reranker.casos if c.id_paciente == "P008")
    assert len(p008.devueltas) == 4

    # con reranker, con el umbral elegido sin mirar al paciente evaluado
    assert ambos.con_reranker_lopo.recall >= 0.8
    assert ambos.con_reranker_lopo.precision >= 0.8
    for resultado in (ambos.con_reranker, ambos.con_reranker_lopo):
        p008 = next(c for c in resultado.casos if c.id_paciente == "P008")
        assert p008.devueltas == []

    # el umbral de la demo da lo mismo que el elegido con los 9 pacientes
    assert abs(ambos.umbral - UMBRAL_RERANKER) < 0.01

    # el reranker solo revisa lo que trae el motivo: la búsqueda por diagnósticos no cambia
    diagnosticos = resultados["diagnosticos"]
    assert diagnosticos.con_reranker_lopo.casos == diagnosticos.sin_reranker.casos

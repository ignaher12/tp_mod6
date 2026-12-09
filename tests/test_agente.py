"""Agente: armado y verificación del resumen con juicios armados a mano, y el grafo real."""

from datetime import date

from typing import Any, override

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import Runnable, RunnableLambda

from tp_mod6.agente.estado import (
    BorradorFormulario,
    Busqueda,
    EstadoConsulta,
    Modelos,
    NotaDevuelta,
    NotaJuzgada,
    Respuestas,
    Veredicto,
)
from tp_mod6.agente.grafo import (
    aplicar_respuestas,
    enfermedad_de,
    juzgar_nota,
    preguntas_pendientes,
)
from tp_mod6.agente.resumen import SIN_ANTECEDENTES, redactar, verificar
from tp_mod6.contratos import (
    DatoFueraDeRango,
    Diagnostico,
    FormularioPaciente,
    PrediccionDiagnostico,
    PrediccionRiesgo,
)
from tp_mod6.modelo.explicacion import Explicacion
from tp_mod6.rag.busqueda import Nota

NOTAS = {
    n.id_nota: n
    for n in [
        Nota(id_nota="N001", id_paciente="P1", fecha=date(2020, 1, 2), texto="EPOC", diagnostico="EPOC"),
        Nota(id_nota="N002", id_paciente="P1", fecha=date(2021, 3, 4), texto="neumonía previa"),
        Nota(id_nota="N003", id_paciente="P2", fecha=date(2022, 5, 6), texto="otra persona"),
    ]
}
SIN_EXPLICACION = Explicacion(intercepto=0, logit=0, aportes=[])


def _juicio(id_nota: str, veredicto: Veredicto, oracion: str = "") -> NotaJuzgada:
    n = NOTAS[id_nota]
    return NotaJuzgada(
        id_nota=id_nota, fecha=n.fecha, diagnostico=n.diagnostico, veredicto=veredicto,
        razon="razón", oracion=oracion,
    )


def _estado(
    juicios: list[NotaJuzgada], devueltas: list[str] | None = None, temperatura: float | None = 38.5
) -> EstadoConsulta:
    """Un estado con las búsquedas y los juicios dados. Por defecto, cada juicio es de una nota
    devuelta."""
    devueltas = [j.id_nota for j in juicios] if devueltas is None else devueltas
    form = FormularioPaciente(
        id_paciente="P1", nombre="Ana", motivo_consulta="tos y fiebre", edad=70, sexo=0,
        temperatura=temperatura,
    )
    faltantes = [c for c, v in form.valores().items() if v is None]
    modelos = Modelos(
        triaje=PrediccionRiesgo(
            probabilidad=0.2, banda="ROJO", prioridad=1, features_faltantes=faltantes,
            fuera_de_rango=[],
        ),
        explicacion_triaje=SIN_EXPLICACION,
        umbral_amarillo=0.07,
        umbral_rojo=0.13,
        diagnostico=PrediccionDiagnostico(
            probabilidades={
                Diagnostico.NEUMONIA: 0.9, Diagnostico.INSUFICIENCIA_CARDIACA: 0.05,
                Diagnostico.ACV: 0.03, Diagnostico.NINGUNA: 0.02,
            },
            features_faltantes=[c for c in faltantes if c not in ("glucemia", "peso")],
            fuera_de_rango=[],
        ),
        explicacion_diagnostico=SIN_EXPLICACION,
    )
    busqueda = Busqueda(
        texto="Neumonía", tipo="enfermedad", diagnostico=Diagnostico.NEUMONIA,
        devueltas=[
            NotaDevuelta(
                id_nota=i, fecha=NOTAS[i].fecha, diagnostico=None, puntaje=0.5, puntaje_reranker=None
            )
            for i in devueltas
        ],
        descartadas=[], ms=1.0,
    )
    estado = EstadoConsulta(
        borrador=BorradorFormulario(**form.model_dump()), formulario=form, modelos=modelos,
        busquedas=[busqueda], juicios=juicios,
    )
    return estado.model_copy(update={"resumen": redactar(estado, NOTAS)})


def _fallas(estado: EstadoConsulta) -> dict[str, str]:
    return {c.tipo: c.detalle for c in verificar(estado, NOTAS).chequeos if not c.ok}


def _con_sintesis(estado: EstadoConsulta, sintesis: str) -> EstadoConsulta:
    """El estado con la síntesis del resumen cambiada, como si el armado tuviera un error."""
    resumen = estado.resumen
    assert resumen is not None
    antecedentes = resumen.antecedentes.model_copy(update={"sintesis": sintesis})
    return estado.model_copy(
        update={"resumen": resumen.model_copy(update={"antecedentes": antecedentes})}
    )


def test_cita_cada_nota_que_sirve_con_su_oracion_y_fecha() -> None:
    estado = _estado([
        _juicio("N002", "sirve", "Tuvo fiebre y consolidación."),
        _juicio("N001", "sirve", "Tiene EPOC"),
    ])
    resumen = estado.resumen
    assert resumen is not None
    assert resumen.antecedentes.sintesis == (
        "Tiene EPOC [N001, 2020-01-02]. Tuvo fiebre y consolidación [N002, 2021-03-04]."
    )
    assert [n.id_nota for n in resumen.antecedentes.citadas] == ["N001", "N002"]
    assert resumen.antecedentes.citadas[0].diagnostico == "EPOC"
    assert resumen.modelos.banda == "ROJO" and resumen.modelos.prediccion is Diagnostico.NEUMONIA
    assert resumen.modelos.puntaje_triaje == pytest.approx(100 * (2 / 3 + (0.2 - 0.13) / 0.87 / 3))
    assert not resumen.faltantes.sin_antecedentes
    assert _fallas(estado) == {}


def test_no_cita_las_notas_que_no_sirven() -> None:
    estado = _estado([_juicio("N001", "sirve", "Tiene EPOC."), _juicio("N002", "no_sirve")])
    resumen = estado.resumen
    assert resumen is not None
    assert [n.id_nota for n in resumen.antecedentes.citadas] == ["N001"]
    assert _fallas(estado) == {}


def test_si_ninguna_sirve_dice_que_no_hay_antecedentes() -> None:
    estado = _estado([_juicio("N001", "no_sirve")], temperatura=None)
    resumen = estado.resumen
    assert resumen is not None
    assert resumen.antecedentes.sintesis == SIN_ANTECEDENTES
    assert resumen.antecedentes.citadas == []
    assert resumen.faltantes.sin_antecedentes
    assert "temperatura" in resumen.faltantes.no_cargados
    assert resumen.declarado.signos["temperatura"] is None
    assert _fallas(estado) == {}


def test_una_nota_que_sirve_y_no_esta_citada_no_pasa() -> None:
    estado = _estado([_juicio("N001", "sirve", "Tiene EPOC."), _juicio("N002", "sirve", "Neumonía.")])
    estado = _con_sintesis(estado, "Tiene EPOC [N001, 2020-01-02].")
    assert _fallas(estado)["citas"] == "N002 sirve y no está citada"


def test_una_nota_sin_juzgar_se_marca_y_no_se_cita() -> None:
    estado = _estado([_juicio("N001", "sirve", "Tiene EPOC."), _juicio("N002", "sin_juzgar")])
    resumen = estado.resumen
    assert resumen is not None
    assert [n.id_nota for n in resumen.antecedentes.citadas] == ["N001"]
    assert "N002" in _fallas(estado)["juicios"]


def test_una_nota_devuelta_sin_juicio_no_pasa() -> None:
    estado = _estado([_juicio("N001", "no_sirve")], devueltas=["N001", "N002"])
    assert "N002" in _fallas(estado)["juicios"]


def test_la_oracion_nombra_una_nota_de_otro_paciente_o_que_no_existe() -> None:
    otra = _estado([_juicio("N001", "sirve", "Igual que N003")])
    assert "N003 es de otro paciente" in _fallas(otra)["citas"]
    resumen = otra.resumen
    assert resumen is not None and [n.id_nota for n in resumen.antecedentes.citadas] == ["N001"]
    assert "N999 no existe" in _fallas(_estado([_juicio("N001", "sirve", "Como N999")]))["citas"]


def test_una_cita_con_otra_fecha_o_no_devuelta_no_pasa() -> None:
    estado = _estado([_juicio("N001", "sirve", "Tiene EPOC.")])
    assert "tiene fecha" in _fallas(_con_sintesis(estado, "EPOC [N001, 2019-01-02]."))["citas"]
    no_devuelta = _estado([_juicio("N001", "sirve", "Tiene EPOC.")], devueltas=[])
    assert "no la devolvió ninguna búsqueda" in _fallas(no_devuelta)["citas"]


class _LLMFijo(FakeListChatModel):
    """Un LLM falso cuya salida estructurada son, en orden, las de `salidas`."""

    salidas: list[dict[str, object]]

    @override
    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:
        return RunnableLambda(lambda _: self.salidas.pop(0))


def _juzgar(salidas: list[dict[str, object]]) -> NotaJuzgada:
    estado = _estado([])
    assert estado.formulario is not None and estado.modelos is not None
    llm = _LLMFijo(responses=[], salidas=salidas)
    return juzgar_nota(llm, estado.formulario, estado.modelos.diagnostico, NOTAS["N002"])


def test_el_juicio_toma_id_y_fecha_de_la_nota() -> None:
    j = _juzgar([{"razon": "neumonía previa", "sirve": True, "oracion": "Tuvo neumonía."}])
    assert (j.id_nota, j.fecha, j.veredicto, j.oracion) == (
        "N002", date(2021, 3, 4), "sirve", "Tuvo neumonía."
    )


def test_si_el_llm_no_devuelve_un_juicio_valido_pregunta_una_vez_mas() -> None:
    bien: dict[str, object] = {"razon": "otra cosa", "sirve": False, "oracion": ""}
    assert _juzgar([{"sirve": "quizás"}, bien]).veredicto == "no_sirve"
    assert _juzgar([{"sirve": "quizás"}, {}]).veredicto == "sin_juzgar"


def test_si_cambian_los_numeros_la_verificacion_lo_detecta() -> None:
    estado = _estado([])
    resumen = estado.resumen
    assert resumen is not None
    alterado = resumen.model_copy(
        update={"modelos": resumen.modelos.model_copy(update={"banda": "VERDE"})}
    )
    assert "modelos" in _fallas(estado.model_copy(update={"resumen": alterado}))


def test_validar_pide_el_motivo_y_los_datos_imposibles() -> None:
    borrador = BorradorFormulario(id_paciente="P1", nombre="Ana", motivo_consulta=" ", temperatura=65)
    assert [p.campo for p in preguntas_pendientes(borrador)] == ["motivo_consulta", "temperatura"]
    corregido, correcciones = aplicar_respuestas(
        borrador, Respuestas(motivo_consulta="tos", signos={"temperatura": None})
    )
    assert preguntas_pendientes(corregido) == []
    assert corregido.temperatura is None and len(correcciones) == 2


def test_fuera_de_rango_aparece_en_faltantes() -> None:
    estado = _estado([])
    modelos = estado.modelos
    assert modelos is not None
    fuera = [DatoFueraDeRango(campo="temperatura", valor=65, minimo=25, maximo=45)]
    modelos = modelos.model_copy(
        update={"triaje": modelos.triaje.model_copy(update={"fuera_de_rango": fuera})}
    )
    estado = estado.model_copy(update={"modelos": modelos})
    resumen = redactar(estado, NOTAS)
    assert [f.campo for f in resumen.faltantes.fuera_de_rango] == ["temperatura"]


def test_nombre_de_enfermedad() -> None:
    assert enfermedad_de("neumonia") is Diagnostico.NEUMONIA
    assert enfermedad_de("Insuficiencia cardíaca") is Diagnostico.INSUFICIENCIA_CARDIACA
    assert enfermedad_de("ACV") is Diagnostico.ACV
    assert enfermedad_de("Accidente cerebrovascular") is Diagnostico.ACV
    assert enfermedad_de("fiebre y tos") is None


def _ollama_con_qwen() -> bool:
    try:
        modelos = httpx.get("http://127.0.0.1:11434/api/tags", timeout=2).json()["models"]
    except httpx.HTTPError:
        return False
    return any(m["name"] == "qwen3:8b" for m in modelos)


@pytest.mark.skipif(not _ollama_con_qwen(), reason="necesita Ollama con qwen3:8b")
def test_grafo_pausa_por_un_dato_imposible_y_termina_al_contestar() -> None:
    from tp_mod6.agente.grafo import Agente, Listo, Pausa, Recursos, crear_llm
    from tp_mod6.rag.busqueda import crear_indice
    from tp_mod6.rag.datos import cargar_notas, cargar_pacientes
    from tp_mod6.rag.reranker import cargar_reranker

    notas = cargar_notas()
    agente = Agente(
        Recursos(
            indice=crear_indice(notas), notas={n.id_nota: n for n in notas},
            reranker=cargar_reranker(), llm=crear_llm(),
        )
    )
    p009 = next(p for p in cargar_pacientes() if p.id_paciente == "P009")
    borrador = BorradorFormulario(**p009.model_dump()).model_copy(update={"temperatura": 65.0})
    salida = agente.iniciar(borrador)
    assert isinstance(salida, Pausa)
    assert [p.campo for p in salida.preguntas] == ["temperatura"]
    salida = agente.reanudar(salida.id_consulta, Respuestas(signos={"temperatura": 39.2}))
    assert isinstance(salida, Listo)
    assert salida.formulario.temperatura == 39.2
    assert salida.verificacion.ok
    devueltas = {n.id_nota for b in salida.busquedas for n in b.devueltas}
    assert {j.id_nota for j in salida.juicios} == devueltas
    citadas = {n.id_nota for n in salida.resumen.antecedentes.citadas}
    assert citadas == {j.id_nota for j in salida.juicios if j.veredicto == "sirve"}

"""Agente: redacción y verificación del resumen con estados armados a mano, y el grafo real."""

from datetime import date

import httpx
import pytest

from tp_mod6.agente.estado import (
    BorradorFormulario,
    Busqueda,
    EstadoConsulta,
    Modelos,
    NotaDevuelta,
    Respuestas,
)
from tp_mod6.agente.grafo import aplicar_respuestas, enfermedad_de, preguntas_pendientes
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


def _estado(sintesis: str, devueltas: list[str], temperatura: float | None = 38.5) -> EstadoConsulta:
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
        descartadas=[], intento=1, ms=1.0,
    )
    estado = EstadoConsulta(
        borrador=BorradorFormulario(**form.model_dump()), formulario=form, modelos=modelos,
        busquedas=[busqueda], sintesis=sintesis, intentos=1,
    )
    return estado.model_copy(update={"resumen": redactar(estado, NOTAS)})


def _fallas(estado: EstadoConsulta) -> dict[str, str]:
    return {c.tipo: c.detalle for c in verificar(estado, NOTAS).chequeos if not c.ok}


def test_resumen_copia_los_modelos_y_lista_las_notas_citadas() -> None:
    estado = _estado("Tuvo EPOC [N001, 2020-01-02] y una neumonía [N002, 2021-03-04].", ["N001", "N002"])
    resumen = estado.resumen
    assert resumen is not None
    assert resumen.modelos.banda == "ROJO" and resumen.modelos.prediccion is Diagnostico.NEUMONIA
    assert resumen.modelos.puntaje_triaje == pytest.approx(100 * (2 / 3 + (0.2 - 0.13) / 0.87 / 3))
    assert [n.id_nota for n in resumen.antecedentes.citadas] == ["N001", "N002"]
    assert resumen.antecedentes.citadas[0].diagnostico == "EPOC"
    assert not resumen.faltantes.sin_antecedentes
    assert _fallas(estado) == {}


def test_lista_los_datos_sin_cargar() -> None:
    estado = _estado(SIN_ANTECEDENTES, [], temperatura=None)
    resumen = estado.resumen
    assert resumen is not None
    assert "temperatura" in resumen.faltantes.no_cargados
    assert resumen.declarado.signos["temperatura"] is None
    assert resumen.faltantes.sin_antecedentes
    assert _fallas(estado) == {}


def test_cita_una_nota_que_no_devolvio_ninguna_busqueda() -> None:
    estado = _estado("Tuvo EPOC [N001, 2020-01-02].", [])
    assert "no la devolvió ninguna búsqueda" in _fallas(estado)["citas"]


def test_cita_una_nota_de_otro_paciente() -> None:
    estado = _estado("Algo [N003, 2022-05-06].", ["N001"])
    assert "otro paciente" in _fallas(estado)["citas"]
    resumen = estado.resumen
    assert resumen is not None and resumen.antecedentes.citadas == []


def test_cita_una_nota_que_no_existe_o_con_otra_fecha() -> None:
    assert "no existe" in _fallas(_estado("Algo [N999, 2022-05-06].", ["N001"]))["citas"]
    assert "tiene fecha" in _fallas(_estado("EPOC [N001, 2019-01-02].", ["N001"]))["citas"]


def test_la_sintesis_no_repite_porcentajes_ni_omite_la_falta_de_antecedentes() -> None:
    assert "porcentajes" in _fallas(_estado("Neumonía 90 %. EPOC [N001, 2020-01-02].", ["N001"]))["sintesis"]
    assert "No cita notas" in _fallas(_estado("Nada para decir.", []))["sintesis"]


def test_si_cambian_los_numeros_la_verificacion_lo_detecta() -> None:
    estado = _estado(SIN_ANTECEDENTES, [])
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
    estado = _estado(SIN_ANTECEDENTES, [])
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
    citadas = {n.id_nota for n in salida.resumen.antecedentes.citadas}
    assert citadas <= {n.id_nota for b in salida.busquedas for n in b.devueltas}

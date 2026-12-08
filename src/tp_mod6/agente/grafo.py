"""El agente: un grafo de LangGraph con cinco nodos.

    validar → modelos → antecedentes → redactar → verificar → (fin | antecedentes)

Solo `antecedentes` usa un LLM. Lo demás es código, porque es lo que la consigna exige que
salga siempre igual: pedir los datos que faltan, correr los modelos, separar las secciones del
resumen y verificarlo. El LLM decide una sola cosa: qué buscar en el historial, y escribe la
síntesis de lo que encontró.
"""

import time
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, RunnableConfig, interrupt
from pydantic import BaseModel, TypeAdapter

from tp_mod6.contratos import CampoVital, Diagnostico, FormularioPaciente, PrediccionDiagnostico
from tp_mod6.modelo import (
    explicar_diagnostico,
    explicar_riesgo,
    predecir_diagnostico,
    predecir_riesgo,
)
from tp_mod6.modelo import config as config_triaje
from tp_mod6.modelo.diagnostico import config as config_diagnostico
from tp_mod6.modelo.predictor import umbrales_banda
from tp_mod6.rag.busqueda import (
    PUNTAJE_MINIMO,
    Nota,
    NotaRecuperada,
    buscar_candidatos,
    revisar_con_reranker,
)
from tp_mod6.rag.evaluacion import K
from tp_mod6.rag.reranker import UMBRAL_RERANKER, Reranker

from .estado import (
    BorradorFormulario,
    Busqueda,
    Correccion,
    EstadoConsulta,
    Modelos,
    NotaDevuelta,
    Pregunta,
    Respuestas,
    Resumen,
    TiempoNodo,
    TipoBusqueda,
    Verificacion,
)
from .resumen import ETIQUETAS, SIN_ANTECEDENTES, devolucion, redactar, verificar

MODELO_AGENTE = "qwen3:8b"
INTENTOS_MAXIMOS = 2
"""El agente vuelve a buscar una sola vez si la verificación encuentra citas mal."""

RANGOS: dict[CampoVital, tuple[float, float]] = {
    **{config_diagnostico.MODEL_TO_UI[c]: r for c, r in config_diagnostico.RANGOS.items()},
    **{config_triaje.MODEL_TO_UI[c]: r for c, r in config_triaje.RANGOS.items()},
}
"""Rangos válidos de los dos modelos: la frecuencia respiratoria solo la usa el diagnóstico."""


@dataclass(frozen=True)
class Recursos:
    """Lo que el agente necesita cargado: el índice de notas, el reranker y el LLM."""

    indice: InMemoryVectorStore
    notas: dict[str, Nota]
    reranker: Reranker
    llm: BaseChatModel


def crear_llm() -> ChatOllama:
    """Qwen3 8B en Ollama, sin modo de razonamiento y con temperatura 0 para repetir resultados."""
    return ChatOllama(model=MODELO_AGENTE, temperature=0, seed=0, reasoning=False, num_ctx=8192)


# --- validar -------------------------------------------------------------------------------


def preguntas_pendientes(borrador: BorradorFormulario) -> list[Pregunta]:
    """Lo que hay que pedirle al paciente: el motivo, si está vacío, y cada dato fuera de rango."""
    preguntas: list[Pregunta] = []
    if not borrador.motivo_consulta.strip():
        preguntas.append(
            Pregunta(
                campo="motivo_consulta",
                texto="¿Por qué viene a la consulta? Cuéntelo con sus palabras.",
            )
        )
    for campo, valor in borrador.valores().items():
        minimo, maximo = RANGOS[campo]
        if valor is not None and not minimo <= valor <= maximo:
            nombre, unidad = ETIQUETAS[campo]
            preguntas.append(
                Pregunta(
                    campo=campo,
                    texto=f"{nombre}: cargó {valor:g} {unidad}, que no es posible (va de {minimo:g} "
                    f"a {maximo:g}). ¿Cuál es el valor correcto? Si no lo sabe, déjelo vacío.",
                    valor_actual=valor,
                    minimo=minimo,
                    maximo=maximo,
                )
            )
    return preguntas


def aplicar_respuestas(
    borrador: BorradorFormulario, respuestas: Respuestas
) -> tuple[BorradorFormulario, list[Correccion]]:
    cambios: dict[str, object] = {}
    correcciones: list[Correccion] = []
    if respuestas.motivo_consulta is not None:
        cambios["motivo_consulta"] = respuestas.motivo_consulta.strip()
        correcciones.append(
            Correccion(
                campo="motivo_consulta",
                antes=borrador.motivo_consulta or "(vacío)",
                despues=respuestas.motivo_consulta.strip() or "(vacío)",
            )
        )
    actuales = borrador.valores()
    for campo, valor in respuestas.signos.items():
        cambios[campo] = valor
        correcciones.append(
            Correccion(
                campo=campo,
                antes=f"{actuales[campo]:g}" if actuales[campo] is not None else "(vacío)",
                despues=f"{valor:g}" if valor is not None else "no lo sabe",
            )
        )
    return borrador.model_copy(update=cambios), correcciones


def _validar(estado: EstadoConsulta) -> dict[str, object]:
    """Pide al paciente lo que falta o es imposible, hasta que el formulario sea válido.

    `interrupt` pausa el grafo y devuelve las preguntas a quien lo corre. Cuando el paciente
    contesta, LangGraph vuelve a correr este nodo desde el principio, y `interrupt` devuelve la
    respuesta en vez de pausar.
    """
    borrador, correcciones = estado.borrador, list(estado.correcciones)
    while preguntas := preguntas_pendientes(borrador):
        respuesta = interrupt([p.model_dump() for p in preguntas])
        borrador, nuevas = aplicar_respuestas(borrador, Respuestas.model_validate(respuesta))
        correcciones += nuevas
    formulario = FormularioPaciente.model_validate(borrador.model_dump())
    return {"borrador": borrador, "formulario": formulario, "correcciones": correcciones}


# --- modelos -------------------------------------------------------------------------------


def _modelos(estado: EstadoConsulta) -> dict[str, object]:
    form = estado.formulario
    assert form is not None
    diagnostico = predecir_diagnostico(form)
    umbral_amarillo, umbral_rojo = umbrales_banda()
    modelos = Modelos(
        triaje=predecir_riesgo(form),
        explicacion_triaje=explicar_riesgo(form),
        umbral_amarillo=umbral_amarillo,
        umbral_rojo=umbral_rojo,
        diagnostico=diagnostico,
        explicacion_diagnostico=explicar_diagnostico(form, diagnostico.prediccion),
    )
    return {"modelos": modelos}


# --- antecedentes (el LLM) -----------------------------------------------------------------


def _normal(texto: str) -> str:
    sin_tildes = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return " ".join(sin_tildes.lower().replace(".", " ").split())


def enfermedad_de(texto: str) -> Diagnostico | None:
    """La enfermedad, si el texto es su nombre ("Neumonía", "insuficiencia cardiaca", "ACV")."""
    t = _normal(texto)
    for d in Diagnostico:
        if d is not Diagnostico.NINGUNA and t in {
            _normal(d.nombre), _normal(d.corto), _normal(d.value.replace("_", " ")),
            _normal(d.nombre.split(" (")[0]),
        }:
            return d
    return None


def _devuelta(n: NotaRecuperada) -> NotaDevuelta:
    return NotaDevuelta(
        id_nota=n.nota.id_nota,
        fecha=n.nota.fecha,
        diagnostico=n.nota.diagnostico,
        puntaje=round(n.puntaje, 3),
        puntaje_reranker=None if n.puntaje_reranker is None else round(n.puntaje_reranker, 3),
    )


def crear_herramienta(
    recursos: Recursos, formulario: FormularioPaciente, intento: int, registro: list[Busqueda]
) -> BaseTool:
    """La herramienta de búsqueda de una consulta, con el paciente fijado por el código.

    El LLM solo elige el texto. El ID del paciente no es un argumento: queda guardado en la
    función, así el LLM no puede buscar en el historial de otro paciente. Cada llamada se anota
    en `registro`, que es la traza de lo que decidió el agente.
    """
    id_paciente, motivo = formulario.id_paciente, formulario.motivo_consulta

    def buscar(texto: str) -> str:
        inicio = time.perf_counter()
        diagnostico = enfermedad_de(texto)
        tipo: TipoBusqueda
        if diagnostico is not None:
            # como en buscar_antecedentes: lo que trae una enfermedad no pasa por el reranker
            tipo = "enfermedad"
            devueltas = buscar_candidatos(
                recursos.indice, id_paciente, None, [diagnostico], K, PUNTAJE_MINIMO
            )
            descartadas: list[NotaRecuperada] = []
        else:
            tipo = "motivo" if _normal(texto) == _normal(motivo) else "libre"
            candidatas = buscar_candidatos(
                recursos.indice, id_paciente, texto, None, K, PUNTAJE_MINIMO
            )
            revisadas = revisar_con_reranker(recursos.reranker, texto, candidatas)
            devueltas = [n for n in revisadas if n.queda(UMBRAL_RERANKER)]
            descartadas = [n for n in revisadas if not n.queda(UMBRAL_RERANKER)]
        registro.append(
            Busqueda(
                texto=texto,
                tipo=tipo,
                diagnostico=diagnostico,
                devueltas=[_devuelta(n) for n in devueltas],
                descartadas=[_devuelta(n) for n in descartadas],
                intento=intento,
                ms=round((time.perf_counter() - inicio) * 1000, 1),
            )
        )
        if not devueltas:
            return "No se encontraron notas relevantes para esta búsqueda."
        return f"Se encontraron {len(devueltas)} notas:\n\n" + "\n\n".join(
            f"[{n.nota.id_nota}, {n.nota.fecha}] Diagnóstico registrado: "
            f"{n.nota.diagnostico or 'ninguno'}.\n{n.nota.texto}"
            for n in devueltas
        )

    def buscar_antecedentes(texto: str) -> str:
        """Busca en el historial clínico del paciente de esta consulta las notas relevantes
        para `texto`. Para buscar una enfermedad, pasá solo su nombre (por ejemplo
        "Neumonía"): la herramienta agrega sus síntomas, tratamientos y factores de riesgo.
        Para buscar por el motivo de consulta, pasalo copiado tal cual. Devuelve cada nota con
        su ID, su fecha, el diagnóstico registrado y su texto."""
        return buscar(texto)

    return tool(buscar_antecedentes)


def _probabilidades(d: PrediccionDiagnostico) -> str:
    orden = sorted(d.probabilidades.items(), key=lambda x: -x[1])
    return ", ".join(f"{c.nombre} {p:.0%}" for c, p in orden)


def prompt_sistema(formulario: FormularioPaciente, diagnostico: PrediccionDiagnostico) -> str:
    """Las instrucciones del agente. Ver docs/diseno.md, sección 11."""
    a_buscar = diagnostico.diagnosticos_a_buscar()
    if a_buscar:
        enfermedades = ", ".join(d.nombre.split(" (")[0] for d in a_buscar)
        paso_2 = (
            f"2. Hacé una búsqueda por cada una de estas enfermedades: {enfermedades}. Pasá solo "
            "el nombre de la enfermedad."
        )
    else:
        paso_2 = "2. Ninguna enfermedad llega al 20 %: no hace falta buscar enfermedades."
    return f"""Preparás la consulta médica de {formulario.nombre}. Tu tarea es buscar antecedentes \
en su historial clínico con la herramienta buscar_antecedentes y escribir una síntesis breve \
para el médico.

Motivo de consulta, en palabras del paciente: "{formulario.motivo_consulta}"

Orientación del modelo de diagnóstico (no es un diagnóstico): {_probabilidades(diagnostico)}.

Cómo buscar:
1. Buscá con el motivo de consulta, copiado tal cual.
{paso_2}
3. Si lo que encontraste sugiere otro antecedente que conviene revisar, podés hacer más \
búsquedas con tus palabras. No es obligatorio.

Cómo escribir la síntesis:
- En español, de 1 a 5 oraciones, sin títulos ni listas.
- Mencioná solo los antecedentes que sirven para la consulta de hoy. Si una nota devuelta no \
tiene relación con la consulta, no la menciones.
- Después de cada antecedente, citá la nota con su ID y su fecha entre corchetes, exactamente \
así: [N043, 2023-05-01]. Citá solo notas que devolvió la herramienta.
- Decí solo lo que dicen las notas. No agregues interpretaciones, diagnósticos ni recomendaciones.
- Si ninguna nota devuelta sirve, escribí solo: "{SIN_ANTECEDENTES}"
- No repitas los resultados ni las probabilidades de los modelos: el sistema los escribe aparte."""


def _texto(mensaje: AIMessage) -> str:
    texto = mensaje.text
    if "</think>" in texto:  # por si el modelo razona aunque se lo desactive
        texto = texto.split("</think>", 1)[1]
    return texto.strip()


def _antecedentes(recursos: Recursos) -> Callable[[EstadoConsulta], dict[str, object]]:
    def nodo(estado: EstadoConsulta) -> dict[str, object]:
        form, modelos = estado.formulario, estado.modelos
        assert form is not None and modelos is not None
        intento = estado.intentos + 1
        registro: list[Busqueda] = []
        agente = create_agent(
            recursos.llm,
            [crear_herramienta(recursos, form, intento, registro)],
            system_prompt=prompt_sistema(form, modelos.diagnostico),
        )
        pedido = "Buscá los antecedentes y escribí la síntesis."
        if estado.devolucion is not None:
            pedido = f"{estado.devolucion}\n\n{pedido}"
        salida = agente.invoke({"messages": [HumanMessage(pedido)]}, {"recursion_limit": 24})
        ultimo = salida["messages"][-1]
        assert isinstance(ultimo, AIMessage)
        return {
            "sintesis": _texto(ultimo),
            "busquedas": [*estado.busquedas, *registro],
            "intentos": intento,
        }

    return nodo


# --- redactar y verificar ------------------------------------------------------------------


def _redactar(recursos: Recursos) -> Callable[[EstadoConsulta], dict[str, object]]:
    def nodo(estado: EstadoConsulta) -> dict[str, object]:
        return {"resumen": redactar(estado, recursos.notas)}

    return nodo


def _verificar(recursos: Recursos) -> Callable[[EstadoConsulta], dict[str, object]]:
    def nodo(estado: EstadoConsulta) -> dict[str, object]:
        verificacion = verificar(estado, recursos.notas)
        resumen = estado.resumen
        assert resumen is not None
        fallas = verificacion.fallas_del_agente()
        if fallas and estado.intentos < INTENTOS_MAXIMOS:
            return {"verificacion": verificacion, "devolucion": devolucion(verificacion)}
        # último intento: se queda el resumen y se marca lo que falló
        faltantes = resumen.faltantes.model_copy(
            update={"verificacion": [c.detalle for c in verificacion.chequeos if not c.ok]}
        )
        return {
            "verificacion": verificacion,
            "devolucion": None,
            "resumen": resumen.model_copy(update={"faltantes": faltantes}),
        }

    return nodo


def _despues_de_verificar(estado: EstadoConsulta) -> str:
    return "antecedentes" if estado.devolucion is not None else END


# --- el grafo ------------------------------------------------------------------------------


class _NodoGrafo(Protocol):
    """Un nodo como lo espera LangGraph: recibe el estado por nombre (`state`)."""

    def __call__(self, state: EstadoConsulta) -> dict[str, object]: ...


def _medido(nombre: str, nodo: Callable[[EstadoConsulta], dict[str, object]]) -> _NodoGrafo:
    """Agrega al estado cuánto tardó el nodo."""

    def medido(state: EstadoConsulta) -> dict[str, object]:
        inicio = time.perf_counter()
        cambios = nodo(state)
        ms = round((time.perf_counter() - inicio) * 1000, 1)
        return {**cambios, "tiempos": [*state.tiempos, TiempoNodo(nodo=nombre, ms=ms)]}

    return medido


def crear_grafo(
    recursos: Recursos,
) -> CompiledStateGraph[EstadoConsulta, None, EstadoConsulta, EstadoConsulta]:
    grafo: StateGraph[EstadoConsulta, None, EstadoConsulta, EstadoConsulta] = StateGraph(
        EstadoConsulta
    )
    grafo.add_node("validar", _medido("validar", _validar))
    grafo.add_node("modelos", _medido("modelos", _modelos))
    grafo.add_node("antecedentes", _medido("antecedentes", _antecedentes(recursos)))
    grafo.add_node("redactar", _medido("redactar", _redactar(recursos)))
    grafo.add_node("verificar", _medido("verificar", _verificar(recursos)))
    grafo.add_edge(START, "validar")
    grafo.add_edge("validar", "modelos")
    grafo.add_edge("modelos", "antecedentes")
    grafo.add_edge("antecedentes", "redactar")
    grafo.add_edge("redactar", "verificar")
    grafo.add_conditional_edges("verificar", _despues_de_verificar)
    # el checkpointer guarda el estado de cada consulta en memoria, para retomarla después de
    # una pausa
    # los tipos del estado que el checkpointer puede volver a leer
    tipos = [BorradorFormulario, FormularioPaciente, Diagnostico, Correccion, Modelos, Busqueda,
             Resumen, Verificacion, TiempoNodo]
    serializador = JsonPlusSerializer(
        allowed_msgpack_modules=[(t.__module__, t.__name__) for t in tipos]
    )
    return grafo.compile(checkpointer=InMemorySaver(serde=serializador))


# --- cómo se usa ---------------------------------------------------------------------------


class Pausa(BaseModel):
    """El agente necesita datos del paciente para seguir."""

    estado: Literal["pausado"] = "pausado"
    id_consulta: str
    preguntas: list[Pregunta]


class Listo(BaseModel):
    estado: Literal["listo"] = "listo"
    id_consulta: str
    formulario: FormularioPaciente
    resumen: Resumen
    verificacion: Verificacion
    busquedas: list[Busqueda]
    """Lo que eligió buscar el agente y qué volvió, en orden."""
    intentos: int
    tiempos: list[TiempoNodo]


type Salida = Pausa | Listo

_PREGUNTAS = TypeAdapter(list[Pregunta])


class Agente:
    """Corre el grafo de una consulta y la retoma si quedó en pausa."""

    def __init__(self, recursos: Recursos) -> None:
        self._grafo = crear_grafo(recursos)

    def iniciar(self, borrador: BorradorFormulario) -> Salida:
        id_consulta = uuid.uuid4().hex
        return self._correr(id_consulta, EstadoConsulta(borrador=borrador))

    def reanudar(self, id_consulta: str, respuestas: Respuestas) -> Salida:
        return self._correr(id_consulta, Command(resume=respuestas.model_dump()))

    def _correr(self, id_consulta: str, entrada: EstadoConsulta | Command[str]) -> Salida:
        config: RunnableConfig = {"configurable": {"thread_id": id_consulta}}
        self._grafo.invoke(entrada, config)
        foto = self._grafo.get_state(config)
        if foto.interrupts:
            preguntas = _PREGUNTAS.validate_python(foto.interrupts[0].value)
            return Pausa(id_consulta=id_consulta, preguntas=preguntas)
        estado = EstadoConsulta.model_validate(foto.values)
        assert estado.formulario is not None and estado.resumen is not None
        assert estado.verificacion is not None
        return Listo(
            id_consulta=id_consulta,
            formulario=estado.formulario,
            resumen=estado.resumen,
            verificacion=estado.verificacion,
            busquedas=estado.busquedas,
            intentos=estado.intentos,
            tiempos=estado.tiempos,
        )

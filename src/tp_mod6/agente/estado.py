"""Tipos del agente: lo que entra, el estado del grafo y el resumen que sale.

El grafo de LangGraph guarda un `EstadoConsulta` por consulta. Cada nodo lee el estado y
devuelve los campos que cambia.
"""

from datetime import date
from typing import Literal

from pydantic import BaseModel, computed_field

from tp_mod6.contratos import (
    Banda,
    CampoVital,
    DatoFueraDeRango,
    Diagnostico,
    FormularioPaciente,
    PrediccionDiagnostico,
    PrediccionRiesgo,
    SignosVitales,
)
from tp_mod6.modelo.explicacion import Explicacion

# --- Lo que entra ------------------------------------------------------------


class BorradorFormulario(SignosVitales):
    """Lo que cargó el paciente, todavía sin validar.

    A diferencia de `FormularioPaciente`, acepta un motivo de consulta vacío: el agente es el
    que se lo pide al paciente. El nodo `validar` lo convierte en un `FormularioPaciente`.
    """

    id_paciente: str
    nombre: str
    motivo_consulta: str = ""


type CampoPregunta = Literal["motivo_consulta"] | CampoVital
"""Un dato que el agente le puede pedir al paciente."""


class Pregunta(BaseModel):
    """Un dato que falta o es imposible, con el texto que se le muestra al paciente."""

    campo: CampoPregunta
    texto: str
    valor_actual: float | None = None
    """El valor imposible que cargó. None si el dato es el motivo."""
    minimo: float | None = None
    maximo: float | None = None


class Respuestas(BaseModel):
    """Lo que contesta el paciente cuando el agente le pregunta."""

    motivo_consulta: str | None = None
    signos: dict[CampoVital, float | None] = {}
    """El valor corregido de cada signo vital. None si el paciente no lo sabe: queda sin cargar
    y el modelo lo estima."""


class Correccion(BaseModel):
    """Un dato que el paciente cambió al contestar."""

    campo: CampoPregunta
    antes: str
    despues: str


# --- Lo que hace el agente ---------------------------------------------------


class NotaDevuelta(BaseModel):
    """Una nota que devolvió (o descartó) una búsqueda del agente."""

    id_nota: str
    fecha: date
    diagnostico: str | None
    puntaje: float
    """Similitud coseno entre la búsqueda y la nota."""
    puntaje_reranker: float | None
    """None si la búsqueda no pasa por el reranker (búsqueda por enfermedad)."""


type TipoBusqueda = Literal["motivo", "enfermedad", "libre"]
"""Con qué buscó el agente: el motivo copiado, el nombre de una enfermedad o texto propio."""


class Busqueda(BaseModel):
    """Una llamada del agente a la herramienta: qué eligió buscar y qué volvió."""

    texto: str
    """Lo que escribió el agente."""
    tipo: TipoBusqueda
    diagnostico: Diagnostico | None
    """La enfermedad, si el texto es su nombre."""
    devueltas: list[NotaDevuelta]
    """Las notas que recibió el agente."""
    descartadas: list[NotaDevuelta]
    """Las que trajo la búsqueda por embeddings y descartó el reranker."""
    ms: float


type Veredicto = Literal["sirve", "no_sirve", "sin_juzgar"]
"""Lo que decidió el LLM sobre una nota. "sin_juzgar" si no devolvió juicio para ella."""


class NotaJuzgada(BaseModel):
    """Una nota que devolvió una búsqueda del agente, con lo que decidió el LLM sobre ella."""

    id_nota: str
    fecha: date
    diagnostico: str | None
    veredicto: Veredicto
    razon: str
    """Por qué sirve o no, en palabras del LLM."""
    oracion: str
    """Lo que dice la nota, en una oración para el médico. Vacía si no sirve."""


class Modelos(BaseModel):
    """Salida de los dos modelos de ML, con su explicación."""

    triaje: PrediccionRiesgo
    explicacion_triaje: Explicacion
    umbral_amarillo: float
    umbral_rojo: float
    diagnostico: PrediccionDiagnostico
    explicacion_diagnostico: Explicacion

    @computed_field
    @property
    def puntaje_triaje(self) -> float:
        """Puntaje de 0 a 100 con un tercio por banda, igual que en la página (docs/diseno.md, 4)."""
        a, r = self.umbral_amarillo, self.umbral_rojo
        x = min(1.0, max(0.0, self.triaje.probabilidad))
        if x < a:
            return 100 * x / a / 3
        if x < r:
            return 100 * (1 / 3 + (x - a) / (r - a) / 3)
        return 100 * (2 / 3 + (x - r) / (1 - r) / 3)


class TiempoNodo(BaseModel):
    nodo: str
    ms: float


# --- Lo que sale -------------------------------------------------------------


class Declarado(BaseModel):
    """Sección 1: lo que declaró el paciente, tal cual."""

    motivo_consulta: str
    signos: dict[CampoVital, float | None]
    """None si no lo cargó."""
    correcciones: list[Correccion]


class ResultadoModelos(BaseModel):
    """Sección 2: copiado de la salida de los modelos, sin pasar por el LLM."""

    banda: Banda
    probabilidad: float
    puntaje_triaje: float
    prioridad: int
    probabilidades: dict[Diagnostico, float]
    prediccion: Diagnostico


class NotaCitada(BaseModel):
    id_nota: str
    fecha: date
    diagnostico: str | None


class Antecedentes(BaseModel):
    """Sección 3: la síntesis y la lista de notas que cita."""

    sintesis: str
    """Armada por el código: la oración del LLM de cada nota que sirve, seguida de su cita."""
    citadas: list[NotaCitada]
    """Leídas del historial, no del texto del LLM. Solo las notas que existen y son del paciente."""


class Faltantes(BaseModel):
    """Sección 4: lo que el médico no tiene."""

    no_cargados: list[CampoVital]
    """Signos vitales sin cargar: el modelo los estimó."""
    fuera_de_rango: list[DatoFueraDeRango]
    sin_antecedentes: bool
    """True si la síntesis no cita ninguna nota."""
    verificacion: list[str]
    """Lo que no pasó la verificación. Vacío si pasó."""


class Resumen(BaseModel):
    id_paciente: str
    nombre: str
    declarado: Declarado
    modelos: ResultadoModelos
    antecedentes: Antecedentes
    faltantes: Faltantes


type TipoChequeo = Literal["citas", "juicios", "modelos", "faltantes"]


class Chequeo(BaseModel):
    tipo: TipoChequeo
    ok: bool
    detalle: str


class Verificacion(BaseModel):
    chequeos: list[Chequeo]

    @computed_field
    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.chequeos)


# --- El estado del grafo -----------------------------------------------------


class EstadoConsulta(BaseModel):
    borrador: BorradorFormulario
    formulario: FormularioPaciente | None = None
    """El formulario validado. None hasta que pasa `validar`."""
    correcciones: list[Correccion] = []
    modelos: Modelos | None = None
    busquedas: list[Busqueda] = []
    """Todas las búsquedas del agente, en orden."""
    juicios: list[NotaJuzgada] = []
    """Una por cada nota distinta que devolvieron las búsquedas, en el orden en que volvieron."""
    resumen: Resumen | None = None
    verificacion: Verificacion | None = None
    tiempos: list[TiempoNodo] = []

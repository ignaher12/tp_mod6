"""Servidor de demostracion: sirve el front HTML y expone los modelos reales.

El HTML (demo/triaje.html) consume este backend por fetch, asi la inferencia
corre sobre los pipelines de scikit-learn entrenados (unica fuente de verdad;
sin logica de modelo duplicada en JavaScript). Tambien busca los antecedentes
del paciente con el RAG, que necesita Ollama corriendo y un reranker local.

Ademas de los resultados, devuelve lo que pasa detras de escena: la explicacion
de cada prediccion, los textos con que se busco, el puntaje de todas las notas
del paciente y cuanto tardo cada paso.

Levantar:
    uv run python demo/server.py [puerto]
Luego abrir:  http://127.0.0.1:8000        (la sala de triaje)
Docs API:     http://127.0.0.1:8000/docs   (Swagger interactivo)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from tp_mod6.agente.estado import BorradorFormulario, Respuestas
from tp_mod6.agente.grafo import MODELO_AGENTE, Agente, Recursos, Salida, crear_llm
from tp_mod6.contratos import (
    PROBABILIDAD_MINIMA_BUSQUEDA,
    CampoVital,
    Diagnostico,
    FormularioPaciente,
    PrediccionDiagnostico,
    PrediccionRiesgo,
)
from tp_mod6.modelo import (
    explicar_diagnostico,
    explicar_riesgo,
    predecir_diagnostico,
    predecir_riesgo,
)
from tp_mod6.modelo import config as config_triaje
from tp_mod6.modelo.diagnostico import config as config_diagnostico
from tp_mod6.modelo.explicacion import Explicacion
from tp_mod6.modelo.fichas import FichaModelo, ficha_diagnostico, ficha_triaje
from tp_mod6.modelo.predictor import umbrales_banda
from tp_mod6.rag.busqueda import (
    MODELO_EMBEDDINGS,
    PUNTAJE_MINIMO,
    Consulta,
    NotaPuntuada,
    NotaRecuperada,
    buscar_candidatos,
    consultas,
    crear_indice,
    puntuar_historial,
    revisar_con_reranker,
)
from tp_mod6.rag.datos import cargar_casos, cargar_notas, cargar_pacientes
from tp_mod6.rag.evaluacion import K, ResultadoModo, evaluar
from tp_mod6.rag.reranker import MODELO_RERANKER, UMBRAL_RERANKER, cargar_reranker

DEMO_DIR = Path(__file__).resolve().parent

NOTA_DIAGNOSTICO = (
    "Orientación diagnóstica de un modelo entrenado con datos sintéticos. No es un "
    "diagnóstico: requiere revisión del médico."
)

# --- Lo que devuelve la API -------------------------------------------------


class PacienteDemo(FormularioPaciente):
    descripcion: str
    """Qué caso muestra este paciente (de data/casos_prueba.json)."""


class NombreDiagnostico(BaseModel):
    nombre: str
    corto: str


class ConfigBusqueda(BaseModel):
    k: int
    """Notas que trae cada búsqueda, como en la evaluación."""
    puntaje_minimo: float
    modelo_embeddings: str
    modelo_reranker: str
    umbral_reranker: float
    probabilidad_minima: float
    """Probabilidad desde la cual se buscan antecedentes de una enfermedad."""
    notas_total: int
    modelo_agente: str
    """El LLM del agente (paso 7)."""


class Sistema(BaseModel):
    """Lo que no depende del paciente: fichas de los modelos, rangos y configuración del RAG."""

    triaje: FichaModelo
    diagnostico: FichaModelo
    rangos: dict[CampoVital, tuple[float, float]]
    """Rango válido de cada dato del formulario."""
    campos_triaje: list[CampoVital]
    """Datos que usa el modelo de triaje."""
    campos_diagnostico: list[CampoVital]
    """Datos que usa el modelo de diagnóstico."""
    diagnosticos: dict[Diagnostico, NombreDiagnostico]
    busqueda: ConfigBusqueda


class ResultadoTriaje(BaseModel):
    prediccion: PrediccionRiesgo
    umbral_amarillo: float
    umbral_rojo: float
    explicacion: Explicacion


class ResultadoDiagnostico(BaseModel):
    prediccion: PrediccionDiagnostico
    explicacion: Explicacion
    """Explicación de la clase más probable."""
    nota: str


class ResultadoBusqueda(BaseModel):
    diagnosticos_buscados: list[Diagnostico]
    consultas: list[Consulta]
    notas_paciente: int
    """Notas del historial del paciente. La búsqueda no mira las de otros."""
    notas: list[NotaPuntuada]
    """Todas las notas del paciente, de mayor a menor puntaje de embeddings."""
    antecedentes: list[NotaRecuperada]
    """Las notas que quedan después del reranker."""


class Tiempos(BaseModel):
    """Milisegundos de cada paso, medidos en el servidor."""

    triaje: float
    diagnostico: float
    seleccion: float
    """Elegir qué enfermedades buscar."""
    busqueda: float
    """Búsqueda por embeddings: calcular el embedding de cada consulta y comparar."""
    reranker: float


class Resultado(BaseModel):
    triaje: ResultadoTriaje
    diagnostico: ResultadoDiagnostico
    busqueda: ResultadoBusqueda
    tiempos_ms: Tiempos


# --- Estado que se arma al arrancar ----------------------------------------

NOTAS = cargar_notas()
INDICE = crear_indice(NOTAS)
RERANKER = cargar_reranker()
CASOS = {c.id_paciente: c for c in cargar_casos()}

SISTEMA = Sistema(
    triaje=ficha_triaje(),
    diagnostico=ficha_diagnostico(),
    rangos={
        **{config_diagnostico.MODEL_TO_UI[c]: r for c, r in config_diagnostico.RANGOS.items()},
        **{config_triaje.MODEL_TO_UI[c]: r for c, r in config_triaje.RANGOS.items()},
    },
    campos_triaje=list(config_triaje.UI_TO_MODEL),
    campos_diagnostico=list(config_diagnostico.UI_TO_MODEL),
    diagnosticos={d: NombreDiagnostico(nombre=d.nombre, corto=d.corto) for d in Diagnostico},
    busqueda=ConfigBusqueda(
        k=K,
        puntaje_minimo=PUNTAJE_MINIMO,
        modelo_embeddings=MODELO_EMBEDDINGS,
        modelo_reranker=MODELO_RERANKER,
        umbral_reranker=UMBRAL_RERANKER,
        probabilidad_minima=PROBABILIDAD_MINIMA_BUSQUEDA,
        notas_total=len(NOTAS),
        modelo_agente=MODELO_AGENTE,
    ),
)
EVALUACION = evaluar(INDICE, RERANKER)
AGENTE = Agente(
    Recursos(
        indice=INDICE, notas={n.id_nota: n for n in NOTAS}, reranker=RERANKER, llm=crear_llm()
    )
)

app = FastAPI(
    title="Sala de Triaje · API",
    description="Ejecuta el modelo de triaje (probabilidad de morir durante la internación) "
    "y el de orientación diagnóstica sobre los datos del paciente, busca sus antecedentes "
    "en el historial de notas clínicas y corre el agente que arma el resumen para el "
    "médico. Demo académica.",
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(DEMO_DIR / "triaje.html")


@app.get("/api/pacientes")
def pacientes() -> list[PacienteDemo]:
    """Los pacientes de prueba (data/pacientes.json), con el caso que muestra cada uno."""
    return [
        PacienteDemo(**p.model_dump(), descripcion=CASOS[p.id_paciente].descripcion)
        for p in cargar_pacientes()
    ]


@app.get("/api/sistema")
def sistema() -> Sistema:
    """Fichas de los modelos, rangos válidos y configuración de la búsqueda."""
    return SISTEMA


@app.get("/api/evaluacion")
def evaluacion() -> list[ResultadoModo]:
    """Evaluación de la búsqueda sobre los casos de prueba, sin y con reranker. Se calcula al arrancar."""
    return EVALUACION


def _ms(desde: float) -> float:
    return round((time.perf_counter() - desde) * 1000, 1)


@app.post("/api/predecir")
def predecir(form: FormularioPaciente) -> Resultado:
    """Corre los dos modelos y la búsqueda, y devuelve también lo que pasó detrás de escena."""
    inicio = time.perf_counter()
    t = predecir_riesgo(form)
    ms_triaje = _ms(inicio)

    inicio = time.perf_counter()
    d = predecir_diagnostico(form)
    ms_diagnostico = _ms(inicio)

    inicio = time.perf_counter()
    diagnosticos = d.diagnosticos_a_buscar()
    ms_seleccion = _ms(inicio)

    inicio = time.perf_counter()
    candidatos = buscar_candidatos(
        INDICE, form.id_paciente, form.motivo_consulta, diagnosticos, k=K,
        puntaje_minimo=PUNTAJE_MINIMO,
    )
    ms_busqueda = _ms(inicio)

    inicio = time.perf_counter()
    candidatos = revisar_con_reranker(RERANKER, form.motivo_consulta, candidatos)
    ms_reranker = _ms(inicio)
    antecedentes = [n for n in candidatos if n.queda(UMBRAL_RERANKER)]

    umbral_amarillo, umbral_rojo = umbrales_banda()
    return Resultado(
        triaje=ResultadoTriaje(
            prediccion=t,
            umbral_amarillo=umbral_amarillo,
            umbral_rojo=umbral_rojo,
            explicacion=explicar_riesgo(form),
        ),
        diagnostico=ResultadoDiagnostico(
            prediccion=d,
            explicacion=explicar_diagnostico(form, d.prediccion),
            nota=NOTA_DIAGNOSTICO,
        ),
        busqueda=ResultadoBusqueda(
            diagnosticos_buscados=diagnosticos,
            consultas=consultas(form.motivo_consulta, diagnosticos),
            notas_paciente=sum(n.id_paciente == form.id_paciente for n in NOTAS),
            notas=puntuar_historial(
                INDICE, form.id_paciente, form.motivo_consulta, diagnosticos, candidatos,
                k=K, puntaje_minimo=PUNTAJE_MINIMO, umbral_reranker=UMBRAL_RERANKER,
            ),
            antecedentes=antecedentes,
        ),
        tiempos_ms=Tiempos(
            triaje=ms_triaje,
            diagnostico=ms_diagnostico,
            seleccion=ms_seleccion,
            busqueda=ms_busqueda,
            reranker=ms_reranker,
        ),
    )


@app.post("/api/agente")
def agente(borrador: BorradorFormulario) -> Salida:
    """Corre el agente: valida, corre los modelos, busca antecedentes y arma el resumen.

    Si falta el motivo o hay un dato imposible, devuelve `estado = "pausado"` con las preguntas;
    se sigue con `POST /api/agente/{id_consulta}/reanudar`. Tarda decenas de segundos (el LLM).
    """
    return AGENTE.iniciar(borrador)


@app.post("/api/agente/{id_consulta}/reanudar")
def reanudar_agente(id_consulta: str, respuestas: Respuestas) -> Salida:
    """Sigue una consulta pausada con las respuestas del paciente."""
    return AGENTE.reanudar(id_consulta, respuestas)


def main() -> None:
    import uvicorn

    puerto = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    uvicorn.run(app, host="127.0.0.1", port=puerto)


if __name__ == "__main__":
    main()

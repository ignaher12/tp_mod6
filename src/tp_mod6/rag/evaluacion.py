"""Evaluación de la búsqueda de antecedentes sobre los casos de prueba (`data/casos_prueba.json`).

Mide tres modos con la configuración de la demo (k=4, PUNTAJE_MINIMO): buscar solo por el
motivo de consulta, solo por los diagnósticos que predice el modelo, o por ambos. Cada modo se
mide sin reranker y con reranker, sobre los mismos candidatos.

El umbral del reranker se elige con los mismos 9 pacientes, así que medir con ese umbral es
optimista. Por eso también se mide dejando un paciente afuera: para cada paciente, el umbral se
elige con los otros 8 y se aplica a él (leave-one-patient-out).

Uso (necesita Ollama; la primera vez descarga el reranker):
    uv run python -m tp_mod6.rag.evaluacion
"""

import time
from typing import Literal

from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, computed_field

from tp_mod6.modelo import predecir_diagnostico
from tp_mod6.rag.busqueda import (
    PUNTAJE_MINIMO,
    NotaRecuperada,
    buscar_candidatos,
    crear_indice,
    revisar_con_reranker,
)
from tp_mod6.rag.datos import cargar_casos, cargar_notas, cargar_pacientes
from tp_mod6.rag.reranker import Reranker, cargar_reranker

type Modo = Literal["motivo", "diagnosticos", "ambos"]
MODOS: list[Modo] = ["motivo", "diagnosticos", "ambos"]
K = 4
"""Notas que trae cada búsqueda. Las mismas para los dos lados de la comparación."""


class ResultadoCaso(BaseModel):
    id_paciente: str
    esperadas: list[str]
    devueltas: list[str]

    @computed_field
    @property
    def aciertos(self) -> int:
        return len(set(self.esperadas) & set(self.devueltas))

    @computed_field
    @property
    def recall(self) -> float | None:
        """De las notas que debía encontrar, qué parte encontró. None si no debía encontrar ninguna."""
        return self.aciertos / len(self.esperadas) if self.esperadas else None

    @computed_field
    @property
    def precision(self) -> float | None:
        """De las notas que devolvió, qué parte eran correctas. None si no devolvió ninguna."""
        return self.aciertos / len(self.devueltas) if self.devueltas else None


class Resultado(BaseModel):
    """Una forma de buscar, medida sobre todos los pacientes."""

    casos: list[ResultadoCaso]

    @computed_field
    @property
    def recall(self) -> float:
        """Sobre todas las notas esperadas de todos los pacientes juntas."""
        return sum(c.aciertos for c in self.casos) / sum(len(c.esperadas) for c in self.casos)

    @computed_field
    @property
    def precision(self) -> float:
        """Sobre todas las notas devueltas de todos los pacientes juntas."""
        devueltas = sum(len(c.devueltas) for c in self.casos)
        return sum(c.aciertos for c in self.casos) / devueltas if devueltas else 1.0

    @computed_field
    @property
    def f1(self) -> float:
        r, p = self.recall, self.precision
        return 2 * r * p / (r + p) if r + p else 0.0


class ResultadoModo(BaseModel):
    modo: Modo
    sin_reranker: Resultado
    con_reranker: Resultado
    """Con el umbral elegido mirando los 9 pacientes. Optimista."""
    umbral: float
    con_reranker_lopo: Resultado
    """Cada paciente con el umbral elegido mirando los otros 8. La estimación honesta."""
    umbrales_lopo: dict[str, float]
    """El umbral con que se evaluó cada paciente en `con_reranker_lopo`."""
    ms_reranker: dict[str, float]
    """Milisegundos que tardó el reranker con cada paciente."""


class Candidatos(BaseModel):
    """Lo que trae la búsqueda por embeddings para un paciente, ya puntuado por el reranker."""

    id_paciente: str
    esperadas: list[str]
    notas: list[NotaRecuperada]
    ms_reranker: float

    def resultado(self, umbral: float) -> ResultadoCaso:
        return ResultadoCaso(
            id_paciente=self.id_paciente,
            esperadas=self.esperadas,
            devueltas=[n.nota.id_nota for n in self.notas if n.queda(umbral)],
        )


def _medir(candidatos: list[Candidatos], umbral: float) -> Resultado:
    return Resultado(casos=[c.resultado(umbral) for c in candidatos])


def elegir_umbral(candidatos: list[Candidatos]) -> float:
    """El umbral del reranker con mejor F1 sobre estos pacientes.

    Todos los umbrales entre dos puntajes seguidos dan el mismo resultado. Si varios tramos
    seguidos empatan, devuelve el centro del tramo más largo, lo más lejos posible de las
    notas de los dos bordes.
    """
    puntajes = sorted(
        {n.puntaje_reranker for c in candidatos for n in c.notas if n.puntaje_reranker is not None}
    )
    bordes = [0.0, *puntajes, 1.0]
    # el tramo i son los umbrales entre bordes[i] y bordes[i + 1]: quedan las notas >= bordes[i + 1]
    f1 = [_medir(candidatos, bordes[i + 1]).f1 for i in range(len(bordes) - 1)]
    mejor = max(f1)
    inicio, largo, i = 0, 0, 0
    while i < len(f1):
        if f1[i] != mejor:
            i += 1
            continue
        j = i
        while j + 1 < len(f1) and f1[j + 1] == mejor:
            j += 1
        if j - i + 1 > largo:
            inicio, largo = i, j - i + 1
        i = j + 1
    return (bordes[inicio] + bordes[inicio + largo]) / 2


def buscar_y_puntuar(
    indice: InMemoryVectorStore, reranker: Reranker, modo: Modo
) -> list[Candidatos]:
    """Corre las dos etapas de la búsqueda para cada caso de prueba, sin aplicar el umbral."""
    pacientes = {p.id_paciente: p for p in cargar_pacientes()}
    resultado: list[Candidatos] = []
    for caso in cargar_casos():
        paciente = pacientes[caso.id_paciente]
        motivo = paciente.motivo_consulta if modo != "diagnosticos" else None
        diagnosticos = predecir_diagnostico(paciente).diagnosticos_a_buscar()
        notas = buscar_candidatos(
            indice,
            caso.id_paciente,
            motivo,
            diagnosticos if modo != "motivo" else None,
            k=K,
            puntaje_minimo=PUNTAJE_MINIMO,
        )
        inicio = time.perf_counter()
        if motivo is not None:
            notas = revisar_con_reranker(reranker, motivo, notas)
        ms = (time.perf_counter() - inicio) * 1000
        resultado.append(
            Candidatos(
                id_paciente=caso.id_paciente,
                esperadas=caso.notas_relevantes,
                notas=notas,
                ms_reranker=ms,
            )
        )
    return resultado


def evaluar(indice: InMemoryVectorStore, reranker: Reranker) -> list[ResultadoModo]:
    """Corre la búsqueda para cada caso de prueba en cada modo, sin y con reranker."""
    resultados: list[ResultadoModo] = []
    for modo in MODOS:
        candidatos = buscar_y_puntuar(indice, reranker, modo)
        umbrales_lopo = {
            c.id_paciente: elegir_umbral([o for o in candidatos if o is not c]) for c in candidatos
        }
        umbral = elegir_umbral(candidatos)
        resultados.append(
            ResultadoModo(
                modo=modo,
                sin_reranker=_medir(candidatos, umbral=0.0),  # con umbral 0 quedan todas
                con_reranker=_medir(candidatos, umbral),
                umbral=umbral,
                con_reranker_lopo=Resultado(
                    casos=[c.resultado(umbrales_lopo[c.id_paciente]) for c in candidatos]
                ),
                umbrales_lopo=umbrales_lopo,
                ms_reranker={c.id_paciente: round(c.ms_reranker, 1) for c in candidatos},
            )
        )
    return resultados


def _pct(x: float | None) -> str:
    return "  —  " if x is None else f"{x:4.0%}"


def main() -> None:
    resultados = evaluar(crear_indice(cargar_notas()), cargar_reranker())
    print(f"k={K}, puntaje mínimo {PUNTAJE_MINIMO}. Recall / precisión sobre los 9 pacientes.\n")
    print("modo           sin reranker   con reranker, 8 → 1   con reranker, los 9")
    for r in resultados:
        filas = (r.sin_reranker, r.con_reranker_lopo, r.con_reranker)
        celdas = "".join(f"{x.recall:6.0%} / {x.precision:4.0%}      " for x in filas)
        print(f"{r.modo:13s}{celdas}umbral con los 9: {r.umbral:.3f}")
    for r in resultados:
        print(f"\n== {r.modo}. Con reranker, cada paciente con el umbral elegido con los otros 8:")
        for sin, con in zip(r.sin_reranker.casos, r.con_reranker_lopo.casos, strict=True):
            descartadas = sorted(set(sin.devueltas) - set(con.devueltas))
            print(
                f"  {sin.id_paciente}  sin: {_pct(sin.recall)} / {_pct(sin.precision)}"
                f"   con: {_pct(con.recall)} / {_pct(con.precision)}"
                f"   umbral {r.umbrales_lopo[sin.id_paciente]:.3f}"
                f"   reranker {r.ms_reranker[sin.id_paciente]:4.0f} ms"
                f"   devueltas {con.devueltas}  descartadas {descartadas}"
            )


if __name__ == "__main__":
    main()

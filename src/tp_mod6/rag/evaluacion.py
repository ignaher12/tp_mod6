"""Evaluación de la búsqueda de antecedentes sobre los casos de prueba (`data/casos_prueba.json`).

Mide tres variantes con la configuración de la demo (k=4, PUNTAJE_MINIMO): buscar solo
por el motivo de consulta, solo por los diagnósticos que predice el modelo, o por ambos.

Uso (necesita Ollama):
    uv run python -m tp_mod6.rag.evaluacion
"""

from typing import Literal

from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, computed_field

from tp_mod6.modelo import predecir_diagnostico
from tp_mod6.rag.busqueda import PUNTAJE_MINIMO, buscar_antecedentes, crear_indice
from tp_mod6.rag.datos import cargar_casos, cargar_notas, cargar_pacientes

type Modo = Literal["motivo", "diagnosticos", "ambos"]
MODOS: list[Modo] = ["motivo", "diagnosticos", "ambos"]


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


class ResultadoModo(BaseModel):
    modo: Modo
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


def evaluar(indice: InMemoryVectorStore) -> list[ResultadoModo]:
    """Corre la búsqueda para cada caso de prueba en cada modo."""
    pacientes = {p.id_paciente: p for p in cargar_pacientes()}
    casos = cargar_casos()
    resultados: list[ResultadoModo] = []
    for modo in MODOS:
        por_caso: list[ResultadoCaso] = []
        for caso in casos:
            paciente = pacientes[caso.id_paciente]
            diagnosticos = predecir_diagnostico(paciente.datos_modelo()).diagnosticos_a_buscar()
            encontradas = buscar_antecedentes(
                indice,
                caso.id_paciente,
                paciente.motivo_consulta if modo != "diagnosticos" else None,
                diagnosticos if modo != "motivo" else None,
                k=4,
                puntaje_minimo=PUNTAJE_MINIMO,
            )
            por_caso.append(
                ResultadoCaso(
                    id_paciente=caso.id_paciente,
                    esperadas=caso.notas_relevantes,
                    devueltas=[r.nota.id_nota for r in encontradas],
                )
            )
        resultados.append(ResultadoModo(modo=modo, casos=por_caso))
    return resultados


def _pct(x: float | None) -> str:
    return "  —  " if x is None else f"{x:5.0%}"


def main() -> None:
    for r in evaluar(crear_indice(cargar_notas())):
        print(f"\n{r.modo}: recall {r.recall:.0%}  precisión {r.precision:.0%}")
        for c in r.casos:
            print(
                f"  {c.id_paciente}  recall {_pct(c.recall)}  precisión {_pct(c.precision)}"
                f"  esperadas {c.esperadas}  devueltas {c.devueltas}"
            )


if __name__ == "__main__":
    main()

"""Pacientes, notas clínicas y casos de prueba inventados, guardados en `data/`."""

from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from tp_mod6.contratos import Diagnostico, FormularioPaciente
from tp_mod6.rag.busqueda import Nota

DATA_DIR = Path(__file__).resolve().parents[3] / "data"


class CasoPrueba(BaseModel):
    """Respuesta esperada para un paciente de prueba. Solo se usa para evaluar."""

    id_paciente: str
    descripcion: str
    """Qué caso muestra este paciente, para la página de demostración. La búsqueda no lo lee."""
    diagnostico_esperado: Diagnostico
    notas_relevantes: list[str]
    """IDs de las notas que la búsqueda debería encontrar para la consulta actual."""


def _cargar[T](archivo: str, tipo: type[T]) -> list[T]:
    return TypeAdapter(list[tipo]).validate_json((DATA_DIR / archivo).read_bytes())


def cargar_pacientes() -> list[FormularioPaciente]:
    return _cargar("pacientes.json", FormularioPaciente)


def cargar_notas() -> list[Nota]:
    return _cargar("notas.json", Nota)


def cargar_casos() -> list[CasoPrueba]:
    return _cargar("casos_prueba.json", CasoPrueba)

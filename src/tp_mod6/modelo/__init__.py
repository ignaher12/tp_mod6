"""Modelo de predicción: entrenamiento, evaluación y la función predecir().

Dos modelos independientes, cada uno con interfaz estable para el agente:

- `predecir_riesgo`      -> riesgo de mortalidad / triaje (dato REAL, ICU 2012).
                            Asigna banda y prioridad de turno.
- `predecir_diagnostico` -> orientación diagnóstica multiclase
                            {Neumonía, Insuficiencia cardíaca, ACV, Ninguna}
                            (dataset SINTÉTICO fundamentado en guías clínicas).

`predecir` corre ambos y devuelve su salida combinada (lo que consume el agente).
"""

from pydantic import BaseModel

from tp_mod6.contratos import PrediccionDiagnostico, PrediccionRiesgo

from .diagnostico import explicar_diagnostico, predecir_diagnostico
from .predictor import explicar_riesgo, predecir_riesgo

__all__ = [
    "Prediccion",
    "explicar_diagnostico",
    "explicar_riesgo",
    "predecir",
    "predecir_diagnostico",
    "predecir_riesgo",
]


class Prediccion(BaseModel):
    """Salida de los dos modelos para un paciente."""

    triaje: PrediccionRiesgo
    diagnostico: PrediccionDiagnostico


def predecir(datos_paciente: dict[str, object]) -> Prediccion:
    """Ejecuta triaje y orientación diagnóstica sobre los datos del paciente."""
    return Prediccion(
        triaje=predecir_riesgo(datos_paciente),
        diagnostico=predecir_diagnostico(datos_paciente),
    )

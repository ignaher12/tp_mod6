"""Modelo de predicción: entrenamiento, evaluación y la función predecir().

Dos modelos independientes, cada uno con interfaz estable para el agente:

- `predecir_riesgo`      -> riesgo de mortalidad / triaje (dato REAL, ICU 2012).
                            Asigna banda y prioridad de turno.
- `predecir_diagnostico` -> orientación diagnóstica multiclase
                            {Neumonía, Insuficiencia cardíaca, ACV, Ninguna}
                            (dataset SINTÉTICO fundamentado en guías clínicas).

`predecir` corre ambos y devuelve su salida combinada (lo que consume el agente).
"""

from .diagnostico import predecir_diagnostico
from .predictor import predecir_riesgo

__all__ = ["predecir", "predecir_riesgo", "predecir_diagnostico"]


def predecir(datos_paciente: dict[str, object]) -> dict[str, dict[str, object]]:
    """Ejecuta triaje y orientación diagnóstica sobre los datos del paciente.

    Retorna {"triaje": <predecir_riesgo>, "diagnostico": <predecir_diagnostico>}.
    """
    return {
        "triaje": predecir_riesgo(datos_paciente),
        "diagnostico": predecir_diagnostico(datos_paciente),
    }

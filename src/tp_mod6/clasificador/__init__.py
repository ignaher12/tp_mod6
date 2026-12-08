"""Clasificadores de la preconsulta medica.

Dos modelos independientes, ambos con interfaz estable para el agente:

- `predecir_riesgo`      -> riesgo de mortalidad / triaje (dato REAL, ICU 2012).
                            Asigna banda y prioridad de turno.
- `predecir_diagnostico` -> orientacion diagnostica multiclase
                            {Neumonía, Paro cardíaco, ACV, Ninguna}
                            (dataset SINTETICO fundamentado en guias clinicas).
"""

from .diagnostico import predecir_diagnostico
from .predictor import predecir_riesgo

__all__ = ["predecir_riesgo", "predecir_diagnostico"]

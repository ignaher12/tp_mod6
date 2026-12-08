"""Tipos compartidos entre el modelo de predicción y el RAG.

Cualquier cambio en este archivo afecta a las dos partes: acordarlo antes de modificarlo.
"""

from enum import StrEnum


class Diagnostico(StrEnum):
    """Clases que predice el modelo."""

    NEUMONIA = "neumonia"
    INSUFICIENCIA_CARDIACA = "insuficiencia_cardiaca"
    ACV = "acv"
    NINGUNA = "ninguna"

    @property
    def nombre(self) -> str:
        """Nombre para mostrar en el resumen al médico."""
        match self:
            case Diagnostico.NEUMONIA:
                return "Neumonía"
            case Diagnostico.INSUFICIENCIA_CARDIACA:
                return "Insuficiencia cardíaca"
            case Diagnostico.ACV:
                return "Accidente cerebrovascular (ACV)"
            case Diagnostico.NINGUNA:
                return "Ninguna de las anteriores"

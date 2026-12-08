"""Tipos compartidos entre el modelo de predicción y el RAG.

Cualquier cambio en este archivo afecta a las dos partes.
"""

from enum import StrEnum

from pydantic import BaseModel, computed_field

PROBABILIDAD_MINIMA_BUSQUEDA = 0.2
"""Probabilidad desde la cual se buscan antecedentes de una enfermedad."""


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


class PrediccionDiagnostico(BaseModel):
    """Salida del clasificador de diagnóstico."""

    probabilidades: dict[Diagnostico, float]
    """Probabilidad de cada una de las 4 clases. Suman 1."""
    features_faltantes: list[str]
    """Datos del formulario que no se cargaron; el modelo los imputó."""
    fuera_de_rango: list[str]
    """Datos con valores imposibles para una persona, como una temperatura de 65 °C."""

    @computed_field
    @property
    def prediccion(self) -> Diagnostico:
        """La clase más probable."""
        return max(self.probabilidades, key=lambda d: self.probabilidades[d])

    @computed_field
    @property
    def confianza(self) -> float:
        """Probabilidad de la clase más probable."""
        return self.probabilidades[self.prediccion]

    @computed_field
    @property
    def valido(self) -> bool:
        """False si algún dato está fuera de rango."""
        return not self.fuera_de_rango

    def diagnosticos_a_buscar(
        self, probabilidad_minima: float = PROBABILIDAD_MINIMA_BUSQUEDA
    ) -> list[Diagnostico]:
        """Enfermedades cuyos antecedentes conviene buscar, de más a menos probable.

        Incluye las que alcanzan la probabilidad mínima. Nunca incluye NINGUNA,
        porque no es una enfermedad.
        """
        candidatos = [
            d
            for d, p in self.probabilidades.items()
            if d is not Diagnostico.NINGUNA and p >= probabilidad_minima
        ]
        return sorted(candidatos, key=lambda d: self.probabilidades[d], reverse=True)

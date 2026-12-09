"""Tipos compartidos entre el modelo de predicción y el RAG.

Cualquier cambio en este archivo afecta a las dos partes.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, computed_field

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
                return "Ninguna de las tres enfermedades"

    @property
    def corto(self) -> str:
        """Nombre corto, para gráficos y tablas."""
        match self:
            case Diagnostico.NEUMONIA:
                return "Neumonía"
            case Diagnostico.INSUFICIENCIA_CARDIACA:
                return "Insuf. cardíaca"
            case Diagnostico.ACV:
                return "ACV"
            case Diagnostico.NINGUNA:
                return "Ninguna"


type CampoVital = Literal[
    "edad",
    "sexo",
    "frecuencia_cardiaca",
    "temperatura",
    "frecuencia_respiratoria",
    "saturacion_o2",
    "presion_sistolica",
    "presion_diastolica",
    "glasgow",
    "glucemia",
    "peso",
]
"""Nombre de un signo vital: un campo de `SignosVitales`."""


type Banda = Literal["ROJO", "AMARILLO", "VERDE"]
"""Banda de triaje: ROJO es la más urgente."""


class DatoFueraDeRango(BaseModel):
    """Un signo vital con un valor imposible para una persona, como una temperatura de 65 °C."""

    campo: CampoVital
    valor: float
    minimo: float
    maximo: float


class PrediccionRiesgo(BaseModel):
    """Salida del modelo de triaje."""

    probabilidad: float
    """Probabilidad estimada de morir durante la internación, de 0 a 1."""
    banda: Banda
    prioridad: int
    """1 (más urgente) a 3 (menos urgente)."""
    features_faltantes: list[CampoVital]
    """Datos del formulario que no se cargaron; el modelo los imputó."""
    fuera_de_rango: list[DatoFueraDeRango]
    """Datos con valores imposibles para una persona."""

    @computed_field
    @property
    def valido(self) -> bool:
        """False si algún dato está fuera de rango."""
        return not self.fuera_de_rango


class PrediccionDiagnostico(BaseModel):
    """Salida del clasificador de diagnóstico."""

    probabilidades: dict[Diagnostico, float]
    """Probabilidad de cada una de las 4 clases. Suman 1."""
    features_faltantes: list[CampoVital]
    """Datos del formulario que no se cargaron; el modelo los imputó."""
    fuera_de_rango: list[DatoFueraDeRango]
    """Datos con valores imposibles para una persona."""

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


class SignosVitales(BaseModel):
    """Lo que reciben los dos modelos. Todos opcionales: si falta uno, el modelo lo imputa."""

    edad: int | None = None
    sexo: Literal[0, 1] | None = None
    """0 = mujer, 1 = hombre, como en los datos del modelo."""
    frecuencia_cardiaca: float | None = None
    temperatura: float | None = None
    frecuencia_respiratoria: float | None = None
    saturacion_o2: float | None = None
    presion_sistolica: float | None = None
    presion_diastolica: float | None = None
    glasgow: int | None = None
    glucemia: float | None = None
    """Solo la usa el triaje. El modelo de diagnóstico la ignora."""
    peso: float | None = None
    """Solo lo usa el triaje. El modelo de diagnóstico lo ignora."""

    def valores(self) -> dict[CampoVital, float | None]:
        """Cada signo vital por su nombre, para mapearlo a las columnas de un modelo."""
        return {
            "edad": self.edad,
            "sexo": self.sexo,
            "frecuencia_cardiaca": self.frecuencia_cardiaca,
            "temperatura": self.temperatura,
            "frecuencia_respiratoria": self.frecuencia_respiratoria,
            "saturacion_o2": self.saturacion_o2,
            "presion_sistolica": self.presion_sistolica,
            "presion_diastolica": self.presion_diastolica,
            "glasgow": self.glasgow,
            "glucemia": self.glucemia,
            "peso": self.peso,
        }


class FormularioPaciente(SignosVitales):
    """Lo que el paciente carga antes de la consulta: sus datos y sus signos vitales."""

    id_paciente: str
    nombre: str
    """Solo para mostrar. Ningún modelo lo usa."""
    motivo_consulta: str = Field(min_length=1)
    """Qué le pasa al paciente, en sus palabras."""

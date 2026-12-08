"""Explicación exacta de una predicción de una regresión logística.

La regresión logística calcula un puntaje (logit) que es una suma:
intercepto + coeficiente_1 * x_1 + ... + coeficiente_n * x_n, donde cada x es una columna que el
pipeline armó a partir de un dato (imputado, transformado y escalado). Cada columna depende de un
solo dato, así que el aporte de un dato es la suma de los términos de sus columnas. No es una
aproximación: el intercepto más los aportes da exactamente el logit del modelo.

Hay dos formas de pipeline:
- triaje: `variables` (un `ColumnTransformer` con un transformador por dato, que puede dar varias
  columnas) -> escalador -> regresión logística;
- diagnóstico: imputador (una columna por dato) -> escalador -> regresión logística.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tp_mod6.contratos import CampoVital, Diagnostico


class Aporte(BaseModel):
    campo: CampoVital
    """Nombre del dato en el formulario (edad, temperatura...)."""
    valor: float | None
    """Lo que cargó el paciente. None si no lo cargó."""
    valor_usado: float
    """El valor con que trabajó el modelo: el cargado o el que estimó el imputador."""
    aporte: float
    """Cuánto suma al logit. Positivo: sube la probabilidad de la clase."""


class Explicacion(BaseModel):
    intercepto: float
    logit: float
    """Intercepto más la suma de los aportes."""
    aportes: list[Aporte]
    """De mayor a menor aporte en valor absoluto."""


@dataclass(frozen=True)
class Grupo:
    """Las columnas que el pipeline arma a partir de un dato."""

    columna: str
    """Columna del dato en la entrada del modelo."""
    indices: list[int]
    """Posición de las columnas en la entrada de la regresión logística."""
    mediana: float
    """Con qué valor completa el imputador el dato si falta."""


def grupos(modelo: Pipeline) -> list[Grupo]:
    """Las columnas de la regresión logística agrupadas por el dato del que salen."""
    primero = modelo[0]
    if isinstance(primero, ColumnTransformer):
        return _grupos_por_dato(primero)
    if isinstance(primero, SimpleImputer):
        return _grupos_imputador(primero)
    raise TypeError(f"Pipeline sin explicación: empieza con {type(primero).__name__}")


def _grupos_por_dato(variables: ColumnTransformer) -> list[Grupo]:
    salida: list[Grupo] = []
    for nombre, cols in variables.output_indices_.items():
        if cols.stop == cols.start:  # `remainder`, sin columnas
            continue
        imputador: SimpleImputer = variables.named_transformers_[nombre][0]
        salida.append(
            Grupo(nombre, list(range(cols.start, cols.stop)), float(imputador.statistics_[0]))
        )
    return salida


def _grupos_imputador(imputador: SimpleImputer) -> list[Grupo]:
    return [
        Grupo(str(c), [i], float(m))
        for i, (c, m) in enumerate(zip(imputador.feature_names_in_, imputador.statistics_))
    ]


def explicar(
    modelo: Pipeline,
    fila: pd.DataFrame,
    campos: Mapping[str, CampoVital],
    clase: Literal[1] | Diagnostico,
) -> Explicacion:
    """Aporte de cada dato de `fila` al logit de `clase`.

    `modelo` es el Pipeline entrenado y `campos` da el nombre en el formulario de cada columna de
    `fila`. `clase` es 1 en el triaje (la clase positiva, fallece) o un `Diagnostico` en el
    modelo multiclase.
    """
    clasificador: LogisticRegression = modelo.named_steps["clf"]
    indice = list(clasificador.classes_).index(clase)
    fila_coef = 0 if len(clasificador.coef_) == 1 else indice
    coeficientes: np.ndarray = clasificador.coef_[fila_coef]
    escalados: np.ndarray = modelo[:-1].transform(fila)[0]
    crudos = fila.iloc[0]

    def _aporte(g: Grupo) -> Aporte:
        crudo = crudos[g.columna]
        valor = None if pd.isna(crudo) else float(crudo)
        return Aporte(
            campo=campos[g.columna],
            valor=valor,
            valor_usado=g.mediana if valor is None else valor,
            aporte=float(coeficientes[g.indices] @ escalados[g.indices]),
        )

    aportes = [_aporte(g) for g in grupos(modelo)]
    intercepto = float(clasificador.intercept_[fila_coef])
    return Explicacion(
        intercepto=intercepto,
        logit=intercepto + sum(a.aporte for a in aportes),
        aportes=sorted(aportes, key=lambda a: abs(a.aporte), reverse=True),
    )

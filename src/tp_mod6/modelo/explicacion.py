"""Explicación exacta de una predicción de los pipelines imputador -> escalador -> regresión logística.

La regresión logística calcula un puntaje (logit) que es una suma:
intercepto + coeficiente_1 * x_1 + ... + coeficiente_n * x_n, donde cada x es el dato ya
imputado y escalado por el pipeline. Cada término es el aporte de un dato. No es una
aproximación: el intercepto más los aportes da exactamente el logit del modelo.
"""

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from tp_mod6.contratos import CampoVital


class Aporte(BaseModel):
    campo: CampoVital
    """Nombre del dato en el formulario (edad, temperatura...)."""
    valor: float | None
    """Lo que cargó el paciente. None si no lo cargó."""
    valor_usado: float
    """El valor con que trabajó el modelo: el cargado o el que estimó el imputador."""
    medido: bool = False
    """True si es el aporte de que el dato se haya medido o no, y no el de su valor."""
    aporte: float
    """Cuánto suma al logit. Positivo: sube la probabilidad de la clase."""


class Explicacion(BaseModel):
    intercepto: float
    logit: float
    """Intercepto más la suma de los aportes."""
    aportes: list[Aporte]
    """De mayor a menor aporte en valor absoluto."""


def explicar(modelo: Any, fila: pd.DataFrame, campos: list[CampoVital], clase: object) -> Explicacion:
    """Aporte de cada dato de `fila` al logit de `clase`.

    `modelo` es el Pipeline entrenado y `campos` el nombre en el formulario de cada
    columna de `fila`. En un modelo binario, `clase` tiene que ser la clase positiva.

    Si el imputador agrega columnas que indican si faltaba un dato, cada una tiene su
    propio aporte, marcado con `medido=True`.
    """
    imputador, clasificador = modelo[0], modelo[-1]
    indice = list(clasificador.classes_).index(clase)
    fila_coef = 0 if len(clasificador.coef_) == 1 else indice
    coeficientes: np.ndarray = clasificador.coef_[fila_coef]
    escalados: np.ndarray = modelo[:-1].transform(fila)[0]
    imputados: np.ndarray = imputador.transform(fila)[0]
    crudos = fila.iloc[0]

    # columnas que agrega el pipeline: indican si faltaba el dato i
    indicador = getattr(imputador, "indicator_", None)
    con_indicador = [int(i) for i in indicador.features_] if indicador is not None else []
    columnas = [(i, False) for i in range(len(campos))] + [(i, True) for i in con_indicador]

    aportes = [
        Aporte(
            campo=campos[i],
            valor=None if pd.isna(crudos.iloc[i]) else float(crudos.iloc[i]),
            valor_usado=float(imputados[i]),
            medido=medido,
            aporte=float(coeficientes[columna] * escalados[columna]),
        )
        for columna, (i, medido) in enumerate(columnas)
    ]
    intercepto = float(clasificador.intercept_[fila_coef])
    return Explicacion(
        intercepto=intercepto,
        logit=intercepto + sum(a.aporte for a in aportes),
        aportes=sorted(aportes, key=lambda a: abs(a.aporte), reverse=True),
    )

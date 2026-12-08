"""Pipeline adoptado para el triaje (candidato c15 de decision.tsv), listo para llevar a train.py.

Es una regresión logística sobre columnas que dependen de un solo dato del formulario:

- edad y sexo: el valor, imputado con la mediana;
- Glasgow: 4 columnas, una por categoría (4-8, 9-12, 13-14, 15; 3 es la referencia);
- 8 vitales continuas: 4 columnas de spline cúbico con 3 nudos en cuantiles cada una;
- 5 columnas "no se midió" (FR, SpO2, presión, glucemia, peso).

El `ColumnTransformer` tiene un transformador por dato, con el nombre de la columna, y uno por
indicador, `faltante_<columna>`. `aportes_por_variable` muestra cómo agrupar los aportes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from tp_mod6.modelo import config

# Glasgow 3 es sobre todo el paciente sedado o intubado (mortalidad 11 % en train), 4 a 8 el daño
# neurológico grave (17 % a 44 %), 15 el paciente lúcido (11 %): el riesgo no es monótono.
CORTES_GLASGOW = (4, 9, 13, 15)
LINEALES = ("Age", "Gender")
CON_SPLINE = (
    "HR_first",
    "Temp_first",
    "RespRate_first",
    "SaO2_first",
    "NISysABP_first",
    "NIDiasABP_first",
    "Glucose_first",
    "Weight",
)
# Uno por patrón de faltantes: FC, temperatura y Glasgow faltan juntos (50 pacientes, sin señal)
# y la presión diastólica falta cuando falta la sistólica.
CON_INDICADOR = ("RespRate_first", "SaO2_first", "NISysABP_first", "Glucose_first", "Weight")


def _categoria_glasgow(x: np.ndarray) -> np.ndarray:
    return np.digitize(x, bins=np.asarray(CORTES_GLASGOW))


def _transformador(columna: str) -> BaseEstimator:
    if columna in LINEALES:
        return FunctionTransformer(feature_names_out="one-to-one")
    if columna == "GCS_first":
        return make_pipeline(
            FunctionTransformer(_categoria_glasgow),
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
        )
    return SplineTransformer(
        n_knots=3, degree=3, knots="quantile", extrapolation="linear", include_bias=False
    )


def construir_pipeline_triaje() -> Pipeline:
    """Por dato: mediana -> transformación; indicadores de faltante -> escalado -> regresión
    logística sin pesos por clase (probabilidades calibradas) y C=0.02 (elegido por CV)."""
    columnas: list[tuple[str, BaseEstimator, list[str]]] = [
        (c, make_pipeline(SimpleImputer(strategy="median"), _transformador(c)), [c])
        for c in config.MODEL_FEATURES
    ]
    columnas += [(f"faltante_{c}", MissingIndicator(features="all"), [c]) for c in CON_INDICADOR]
    return Pipeline(
        [
            ("variables", ColumnTransformer(columnas)),
            ("escalador", StandardScaler()),
            (
                "clf",
                LogisticRegression(C=0.02, max_iter=20000, random_state=config.RANDOM_STATE),
            ),
        ]
    )


def aportes_por_variable(modelo: Pipeline, fila: pd.DataFrame) -> dict[str, float]:
    """Aporte al logit de cada transformador (un dato o su `faltante_`): la suma de coeficiente x
    columna escalada sobre las columnas que produjo. Intercepto + suma = logit exacto."""
    variables: ColumnTransformer = modelo.named_steps["variables"]
    escaladas = modelo[:-1].transform(fila)[0]
    coeficientes = modelo.named_steps["clf"].coef_[0]
    return {
        nombre: float(coeficientes[cols] @ escaladas[cols])
        for nombre, cols in variables.output_indices_.items()
        if cols.stop > cols.start
    }

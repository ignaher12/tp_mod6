"""Pipeline del modelo de triaje (candidato c18 de experimentos/triaje/decision.tsv).

Vive en su propio módulo porque `modelo.pkl` guarda una referencia a `_categoria_glasgow`: tiene
que poder importarse igual al entrenar (`python -m tp_mod6.modelo.train`) y al predecir.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from . import config

# Glasgow 3 es sobre todo el paciente sedado o intubado (mortalidad 11 % en train), 4 a 8 el daño
# neurológico grave (17 % a 44 %), 15 el paciente lúcido (11 %): el riesgo no es monótono.
CORTES_GLASGOW = (4, 9, 13, 15)
LINEALES = ("Age", "Gender")


def _categoria_glasgow(x: np.ndarray) -> np.ndarray:
    return np.digitize(x, bins=np.asarray(CORTES_GLASGOW))


def _transformador(columna: str) -> BaseEstimator:
    """Edad y sexo: el valor. Glasgow: 4 columnas, una por categoría (3 es la referencia). Las 7
    vitales continuas: spline cúbico con 3 nudos en cuantiles (4 columnas), para que el riesgo
    pueda subir en los dos extremos."""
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
    """Regresión logística sobre columnas que dependen de un solo dato del formulario.

    `variables` tiene un transformador por dato, con el nombre de la columna: mediana del
    entrenamiento -> transformación. Que un dato falte no es una columna aparte: en la UCI de
    PhysioNet eso dependía de cómo se anotaba, y el formulario siempre pide los datos (decisión
    c17). La frecuencia respiratoria no entra (decisión c18). Después, escalado y regresión
    logística con C=0.02 y sin pesos por clase, así las probabilidades quedan calibradas. Se
    eligió con validación cruzada: ver experimentos/triaje/README.md.
    """
    columnas = [
        (c, make_pipeline(SimpleImputer(strategy="median"), _transformador(c)), [c])
        for c in config.MODEL_FEATURES
    ]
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

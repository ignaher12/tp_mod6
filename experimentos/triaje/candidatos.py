"""Candidatos del triaje: cada uno cambia una sola cosa respecto de su padre.

Los modelos aditivos son una regresión logística sobre columnas que dependen de una sola variable
del formulario. El `ColumnTransformer` tiene un transformador por variable (con el nombre de la
columna) y uno por indicador de faltante (`faltante_<columna>`); `output_indices_` dice qué columnas
transformadas salen de cada uno, que es lo que necesita la explicación exacta para agrupar aportes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from tp_mod6.modelo import config

FEATURES = config.MODEL_FEATURES
CONTINUAS = [c for c in FEATURES if c not in ("Gender", "GCS_first")]

# Transformación de una columna ya imputada.
Transformacion = Callable[[], BaseEstimator]


def lineal() -> BaseEstimator:
    return FunctionTransformer(feature_names_out="one-to-one")


def spline(n_nudos: int = 5, grado: int = 3) -> Transformacion:
    """Base de splines con nudos en cuantiles: deja que el riesgo suba en los dos extremos."""
    return lambda: SplineTransformer(
        n_knots=n_nudos, degree=grado, knots="quantile", extrapolation="linear", include_bias=False
    )


def categorias(cortes: Sequence[float]) -> Transformacion:
    """Una columna por intervalo (`np.digitize` con `cortes`), sin el primero."""
    return lambda: make_pipeline(
        FunctionTransformer(partial(np.digitize, bins=np.asarray(cortes))),
        OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
    )


def _recortar(X: pd.DataFrame) -> pd.DataFrame:
    lo = pd.Series({c: config.RANGOS[c][0] for c in X.columns})
    hi = pd.Series({c: config.RANGOS[c][1] for c in X.columns})
    return X.clip(lower=lo, upper=hi, axis=1)


def _fuera_de_rango_a_faltante(X: pd.DataFrame) -> pd.DataFrame:
    lo = pd.Series({c: config.RANGOS[c][0] for c in X.columns})
    hi = pd.Series({c: config.RANGOS[c][1] for c in X.columns})
    return X.where((X >= lo) & (X <= hi))


def pipeline_aditivo(
    transformaciones: Mapping[str, Transformacion],
    indicadores: Sequence[str],
    *,
    limpieza: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    C: float = 1.0,
    class_weight: str | None = "balanced",
    l1_ratio: float = 0.0,
) -> Pipeline:
    """Limpieza opcional -> (imputación por mediana -> transformación) por variable, indicadores de
    faltante -> escalado -> regresión logística."""
    columnas: list[tuple[str, BaseEstimator, list[str]]] = [
        (col, make_pipeline(SimpleImputer(strategy="median"), t()), [col])
        for col, t in transformaciones.items()
    ]
    columnas += [
        (f"faltante_{col}", MissingIndicator(features="all"), [col]) for col in indicadores
    ]
    pasos: list[tuple[str, BaseEstimator]] = []
    if limpieza is not None:
        pasos.append(("limpieza", FunctionTransformer(limpieza, feature_names_out="one-to-one")))
    pasos += [
        ("variables", ColumnTransformer(columnas)),
        ("escalador", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                C=C,
                l1_ratio=l1_ratio,
                solver="saga" if l1_ratio > 0 else "lbfgs",
                class_weight=class_weight,
                max_iter=20000,
                random_state=config.RANDOM_STATE,
            ),
        ),
    ]
    return Pipeline(pasos)


def construir_pipeline_base() -> Pipeline:
    """Copia congelada de `construir_pipeline_lr` de train.py en 89aabba (la línea de base)."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
                ),
            ),
        ]
    )


def construir_techo_hgb() -> BaseEstimator:
    """Referencia no aditiva (interacciones libres). Solo para medir cuánto deja afuera la aditividad."""
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_leaf_nodes=8,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=config.RANDOM_STATE,
    )


@dataclass(frozen=True)
class Candidato:
    id: str
    padre: str | None
    hipotesis: str
    construir: Callable[[], BaseEstimator]
    aditivo: bool = True


TODOS_LINEALES: dict[str, Transformacion] = {c: lineal for c in FEATURES}

CANDIDATOS: list[Candidato] = [
    Candidato("base", None, "pipeline actual de train.py", construir_pipeline_base),
    Candidato(
        "a0_equivalente",
        "base",
        "control: el armado por variable con ColumnTransformer reproduce la base",
        lambda: pipeline_aditivo(TODOS_LINEALES, FEATURES),
    ),
    Candidato(
        "ref_hgb",
        None,
        "techo de referencia no aditivo (no se adopta)",
        construir_techo_hgb,
        aditivo=False,
    ),
]


def por_id(id_: str) -> Candidato:
    return next(c for c in CANDIDATOS if c.id == id_)

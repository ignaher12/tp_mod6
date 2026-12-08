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
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from tp_mod6.modelo import config
from tp_mod6.modelo.pipeline_triaje import construir_pipeline_triaje

from .protocolo import COLUMNAS

FEATURES = COLUMNAS
RANGOS = {**config.RANGOS, "RespRate_first": (3.0, 80.0)}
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


def _fuera_de_normal(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.hstack([np.maximum(0.0, lo - x), np.maximum(0.0, x - hi)])


def desvio(lo: float, hi: float) -> Transformacion:
    """Dos columnas: cuánto está por debajo de `lo` y cuánto por encima de `hi` (0 dentro del rango)."""
    return lambda: FunctionTransformer(partial(_fuera_de_normal, lo=lo, hi=hi))


def _recortar(X: pd.DataFrame) -> pd.DataFrame:
    lo = pd.Series({c: RANGOS[c][0] for c in X.columns})
    hi = pd.Series({c: RANGOS[c][1] for c in X.columns})
    return X.clip(lower=lo, upper=hi, axis=1)


def _fuera_de_rango_a_faltante(X: pd.DataFrame) -> pd.DataFrame:
    lo = pd.Series({c: RANGOS[c][0] for c in X.columns})
    hi = pd.Series({c: RANGOS[c][1] for c in X.columns})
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


def construir_techo_hgb(
    max_leaf_nodes: int = 8, max_iter: int = 300, sin_interacciones: bool = False
) -> BaseEstimator:
    """Referencia de boosting. Con interacciones mide cuánto deja afuera la aditividad; sin ellas
    (cada árbol usa una sola variable) es un modelo aditivo con curvas libres."""
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=40,
        l2_regularization=1.0,
        # sklearn acepta "no_interactions"; el stub de tipos dice "no_interaction"
        interaction_cst="no_interactions" if sin_interacciones else None,  # pyrefly: ignore[bad-argument-type]
        random_state=config.RANDOM_STATE,
    )


def construir_techo_rf() -> BaseEstimator:
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestClassifier(
            n_estimators=500, min_samples_leaf=10, max_features=0.5, n_jobs=1,
            random_state=config.RANDOM_STATE,
        ),
    )


@dataclass(frozen=True)
class Candidato:
    id: str
    padre: str | None
    hipotesis: str
    construir: Callable[[], BaseEstimator]
    aditivo: bool = True


TODOS_LINEALES: dict[str, Transformacion] = {c: lineal for c in FEATURES}

# Glasgow 3 en esta UCI es sobre todo el paciente sedado o intubado tras cirugía (mortalidad 11 %),
# 4 a 8 es el daño neurológico grave (17 % a 44 %), 15 es el paciente lúcido (11 %).
GCS_CATEGORIAS = categorias([4, 9, 13, 15])


def _con(base: Mapping[str, Transformacion], **cambios: Transformacion) -> dict[str, Transformacion]:
    return {**base, **cambios}


T1 = _con(TODOS_LINEALES, GCS_first=GCS_CATEGORIAS)
T2 = _con(T1, **{c: spline(4) for c in CONTINUAS})

RANGOS_NORMALES: dict[str, tuple[float, float]] = {
    "HR_first": (60, 100),
    "Temp_first": (36, 38),
    "RespRate_first": (12, 20),
    "SaO2_first": (96, 100),
    "NISysABP_first": (100, 140),
    "NIDiasABP_first": (60, 90),
    "Glucose_first": (70, 180),
}
T8 = _con(T2, **{c: desvio(lo, hi) for c, (lo, hi) in RANGOS_NORMALES.items()})

def _log(x: np.ndarray) -> np.ndarray:
    return np.log(x)


def log_spline(n_nudos: int = 4) -> Transformacion:
    """Spline sobre el logaritmo: más resolución en valores bajos, cola derecha comprimida."""
    return lambda: make_pipeline(FunctionTransformer(_log), spline(n_nudos)())


T14 = _con(T1, **{c: spline(3) for c in CONTINUAS if c != "Age"})

# En el entrenamiento FC, temperatura y Glasgow faltan en los mismos 50 pacientes, y las dos
# presiones en los mismos 369 (salvo uno); la edad nunca falta y el sexo en 3 casos.
INDICADORES_SIN_DUPLICADOS = [
    "HR_first",
    "RespRate_first",
    "SaO2_first",
    "NISysABP_first",
    "Glucose_first",
    "Weight",
]

# Lo que quedó: c18, las transformaciones de c15 sin indicadores y sin la FR (ver decision.tsv).
# `tp_mod6.modelo.pipeline_triaje` lo escribe sin esta maquinaria.
T_FINAL = {c: t for c, t in T14.items() if c != "RespRate_first"}
INDICADORES_C15 = INDICADORES_SIN_DUPLICADOS[1:]

CANDIDATOS: list[Candidato] = [
    Candidato("base", None, "pipeline actual de train.py", construir_pipeline_base),
    Candidato(
        "a0_equivalente",
        "base",
        "control: el armado por variable con ColumnTransformer reproduce la base",
        lambda: pipeline_aditivo(TODOS_LINEALES, FEATURES),
    ),
    Candidato(
        "c1_gcs_categorias",
        "a0_equivalente",
        "Glasgow no monótono: 3 (sedado) es de bajo riesgo, 4-8 de alto; una pendiente promedia los dos",
        lambda: pipeline_aditivo(T1, FEATURES),
    ),
    Candidato(
        "c2_splines",
        "c1_gcs_categorias",
        "riesgo en U o J (FC, temperatura, presión, glucemia, peso): splines cúbicos por vital",
        lambda: pipeline_aditivo(T2, FEATURES),
    ),
    *[
        Candidato(
            f"c3_C{C:g}",
            "c1_gcs_categorias",
            "con 12-16 columnas y 320 muertes por pliegue, C=1 podría regularizar de menos o de más",
            partial(pipeline_aditivo, T1, FEATURES, C=C),
        )
        for C in (0.003, 0.01, 0.03, 0.1, 0.3)
    ],
    *[
        Candidato(
            f"c4_splines_C{C:g}",
            "c1_gcs_categorias",
            "los splines de c2 sobreajustaron (brecha 0.054, pendiente 0.66): con más penalización L2 "
            "deberían conservar la forma en U sin el ruido",
            partial(pipeline_aditivo, T2, FEATURES, C=C),
        )
        for C in (0.003, 0.01, 0.03, 0.1)
    ],
    Candidato(
        "c5_sin_balanceo",
        "c4_splines_C0.01",
        "class_weight=balanced corre todas las probabilidades hacia arriba (sesgo +0.30); sin él el "
        "orden debería quedar igual y la probabilidad mostrada, calibrada",
        lambda: pipeline_aditivo(T2, FEATURES, C=0.01, class_weight=None),
    ),
    Candidato(
        "c6_recorte",
        "c5_sin_balanceo",
        "valores imposibles (PAS 2, glucemia 8, FR 100) estiran la extrapolación lineal de los "
        "splines: recortar a los rangos de config.RANGOS dentro del pipeline",
        lambda: pipeline_aditivo(T2, FEATURES, limpieza=_recortar, C=0.01, class_weight=None),
    ),
    Candidato(
        "c7_indicadores_unicos",
        "c5_sin_balanceo",
        "indicadores de faltante duplicados (FC=temp=Glasgow, PAS=PAD) reparten el mismo efecto en "
        "varias columnas: uno por patrón, sin cambiar la información",
        lambda: pipeline_aditivo(T2, INDICADORES_SIN_DUPLICADOS, C=0.01, class_weight=None),
    ),
    Candidato(
        "c8_desvio_normal",
        "c7_indicadores_unicos",
        "el riesgo de una vital sube al alejarse del rango normal y es plano adentro: dos columnas "
        "por vital (debajo/encima) en vez de 5 de spline",
        lambda: pipeline_aditivo(T8, INDICADORES_SIN_DUPLICADOS, C=0.01, class_weight=None),
    ),
    *[
        Candidato(
            f"c8_desvio_normal_C{C:g}",
            "c7_indicadores_unicos",
            "control de c8: la penalización elegida para 45 columnas de spline puede ahogar 14 de desvío",
            partial(pipeline_aditivo, T8, INDICADORES_SIN_DUPLICADOS, C=C, class_weight=None),
        )
        for C in (0.1, 1.0)
    ],
    *[
        Candidato(
            f"c9_nudos{n}",
            "c7_indicadores_unicos",
            "4 nudos es arbitrario: menos nudos, curvas más suaves y menos varianza; más, formas más finas",
            partial(
                pipeline_aditivo,
                _con(T1, **{c: spline(n) for c in CONTINUAS}),
                INDICADORES_SIN_DUPLICADOS,
                C=0.01,
                class_weight=None,
            ),
        )
        for n in (3, 5, 6)
    ],
    Candidato(
        "c10_edad_lineal",
        "c7_indicadores_unicos",
        "la mortalidad sube casi monótona con la edad (8 % a 24 % por decil): una pendiente alcanza",
        lambda: pipeline_aditivo(
            _con(T2, Age=lineal), INDICADORES_SIN_DUPLICADOS, C=0.01, class_weight=None
        ),
    ),
    Candidato(
        "c11_gcs_cada_valor",
        "c7_indicadores_unicos",
        "las 5 categorías de Glasgow las elegí mirando la tabla; una columna por valor (3 a 15) "
        "deja que la penalización decida",
        lambda: pipeline_aditivo(
            _con(T2, GCS_first=categorias(list(range(4, 16)))),
            INDICADORES_SIN_DUPLICADOS,
            C=0.01,
            class_weight=None,
        ),
    ),
    *[
        Candidato(
            f"c12_elasticnet{r:g}",
            "c7_indicadores_unicos",
            "con ~70 columnas, L1 puede anular las bases de spline sin señal y reducir varianza",
            partial(
                pipeline_aditivo,
                T2,
                INDICADORES_SIN_DUPLICADOS,
                C=C,
                class_weight=None,
                l1_ratio=r,
            ),
        )
        for r, C in ((0.5, 0.02), (1.0, 0.03))
    ],
    Candidato(
        "c13_log_glucemia_peso",
        "c7_indicadores_unicos",
        "glucemia y peso tienen cola derecha larga (hasta 1268 y 280): el spline en escala log "
        "extrapola mejor en la cola",
        lambda: pipeline_aditivo(
            _con(T2, Glucose_first=log_spline(), Weight=log_spline()),
            INDICADORES_SIN_DUPLICADOS,
            C=0.01,
            class_weight=None,
        ),
    ),
    *[
        Candidato(
            f"c14_simple_C{C:g}",
            "c9_nudos3",
            "las dos simplificaciones neutras (3 nudos, edad lineal) juntas, con C revisado porque "
            "0.01 se eligió para 4 nudos",
            partial(pipeline_aditivo, T14, INDICADORES_SIN_DUPLICADOS, C=C, class_weight=None),
        )
        for C in (0.01, 0.02, 0.05)
    ],
    Candidato(
        "c15_sin_indicador_fc",
        "c14_simple_C0.02",
        "el indicador de FC marca a 50 pacientes sin ninguna vital (mortalidad 6 %): con tan pocos "
        "casos su coeficiente puede ser ruido",
        lambda: pipeline_aditivo(T14, INDICADORES_C15, C=0.02, class_weight=None),
    ),
    Candidato(
        "c16_peso_lineal",
        "c14_simple_C0.02",
        "la mortalidad baja con el peso (23 % a 10 % por decil) casi monótona: una pendiente alcanza",
        lambda: pipeline_aditivo(
            _con(T14, Weight=lineal), INDICADORES_SIN_DUPLICADOS, C=0.02, class_weight=None
        ),
    ),
    Candidato(
        "c17_sin_indicadores",
        "c15_sin_indicador_fc",
        "los indicadores codifican la costumbre de la UCI de no anotar la FR (falta en el 72 %, "
        "mortalidad 16 % sin anotar y 7 % anotada); el formulario siempre la pide: cambio de "
        "población, no señal del paciente",
        lambda: pipeline_aditivo(T14, [], C=0.02, class_weight=None),
    ),
    Candidato(
        "c18_sin_fr",
        "c17_sin_indicadores",
        "sin indicadores, la curva de la FR sale solo del 28 % que la tenía anotada y baja el riesgo "
        "con FR alta (32 rpm -0,22 de logit, 40 rpm -0,46): no se traslada al formulario",
        lambda: pipeline_aditivo(T_FINAL, [], C=0.02, class_weight=None),
    ),
    Candidato(
        "final",
        "c18_sin_fr",
        "control: pipeline_triaje.construir_pipeline_triaje, el modelo que se entrega, es c18",
        construir_pipeline_triaje,
    ),
    Candidato(
        "ref_hgb",
        None,
        "techo de referencia no aditivo (no se adopta)",
        construir_techo_hgb,
        aditivo=False,
    ),
    *[
        Candidato(
            f"ref_hgb_hojas{h}_it{it}",
            None,
            "techo: boosting con interacciones, grilla chica",
            partial(construir_techo_hgb, h, it),
            aditivo=False,
        )
        for h, it in ((4, 300), (4, 600), (16, 150), (8, 150))
    ],
    Candidato(
        "ref_hgb_aditivo",
        None,
        "boosting sin interacciones: curvas libres por variable, para ver si a los splines les "
        "falta forma",
        partial(construir_techo_hgb, 4, 600, True),
        aditivo=False,
    ),
    Candidato(
        "ref_rf", None, "techo: bosque aleatorio", construir_techo_rf, aditivo=False
    ),
]


def por_id(id_: str) -> Candidato:
    return next(c for c in CANDIDATOS if c.id == id_)

"""Entrenamiento y evaluacion del clasificador de mortalidad (triaje).

Uso:
    uv run python -m tp_mod6.modelo.train

Genera en artefactos/:
    - modelo.pkl        (pipeline LogisticRegression serializado con joblib)
    - modelo_meta.json  (orden de features, umbral, bandas, mapa UI)
    - metrics.json      (metricas sobre test + comparacion + fairness)
"""

from __future__ import annotations

from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tp_mod6.contratos import Banda, CampoVital

from . import config
from .data import cargar_datos, resumen_faltantes


class MetaTriaje(BaseModel):
    """Contenido de `artefactos/modelo_meta.json`: lo que la inferencia usa además del pipeline."""

    model_features: list[str]
    """Columnas del pipeline, en orden."""
    ui_to_model: dict[CampoVital, str]
    target: str
    umbral_amarillo: float
    """Desde esta probabilidad la banda es AMARILLO. Es la mitad del rojo."""
    umbral_rojo: float
    """Desde esta probabilidad la banda es ROJO. Es el umbral de Youden."""
    banda_prioridad: dict[Banda, int]
    rangos: dict[str, tuple[float, float]]


# --- Esquema de metrics.json -------------------------------------------------


class MatrizConfusion(BaseModel):
    tn: int
    fp: int
    fn: int
    tp: int


class MetricasUmbral(BaseModel):
    """Métricas de un modelo con un umbral de decisión, sobre los datos de evaluación."""

    umbral: float
    roc_auc: float
    pr_auc: float
    recall_fallece: float
    precision_fallece: float
    f1_fallece: float
    matriz_confusion: MatrizConfusion


class MetricasLR(BaseModel):
    umbral_05: MetricasUmbral
    umbral_youden: MetricasUmbral
    """Con el umbral de la banda roja."""


class DatosTriaje(BaseModel):
    fuente: str
    n_total: int
    n_train: int
    n_test: int
    tasa_mortalidad: float
    llenado_pct: dict[str, float]
    """Porcentaje de pacientes con cada columna cargada."""


class RecallSexo(BaseModel):
    n: int
    positivos_reales: int
    """Pacientes de ese sexo que murieron: la base del recall."""
    recall_fallece: float


class MetricasTriaje(BaseModel):
    """Contenido de `artefactos/metrics.json`."""

    dataset: DatosTriaje
    modelo_primario: str
    logistic_regression: MetricasLR
    comparacion_hist_gradient_boosting: MetricasUmbral
    """Con umbral 0,5."""
    importancias_lr: dict[str, float]
    """Coeficiente de cada columna, de mayor a menor en valor absoluto."""
    fairness_por_sexo_umbral_youden: dict[Literal["mujer", "hombre"], RecallSexo]


def construir_pipeline_lr() -> Pipeline:
    """Pipeline interpretable: imputacion por mediana + escalado + regresion logistica.

    Cada vital faltante se reemplaza por su mediana en el entrenamiento. Se probo
    IterativeImputer (MICE): predice igual (AUC test 0,701 contra 0,703 con mediana)
    pero, sin limites, extrapola valores absurdos en combinaciones poco comunes (un
    peso de 189 kg). Se mantiene `add_indicator` porque el hecho de que una vital no
    se haya medido resulto ser predictivo.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


def _umbral_youden(y_true: pd.Series, proba: np.ndarray) -> float:
    """Umbral que maximiza el indice J de Youden (tpr - fpr).

    Apropiado para clases desbalanceadas: prioriza capturar la clase positiva
    (fallece), que es el error clinicamente mas costoso.
    """
    fpr, tpr, thr = roc_curve(y_true, proba)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def _metricas(y_true: pd.Series, proba: np.ndarray, umbral: float) -> MetricasUmbral:
    pred = (proba >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return MetricasUmbral(
        umbral=round(float(umbral), 4),
        roc_auc=round(float(roc_auc_score(y_true, proba)), 4),
        pr_auc=round(float(average_precision_score(y_true, proba)), 4),
        recall_fallece=round(float(recall_score(y_true, pred, pos_label=1)), 4),
        precision_fallece=round(
            float(precision_score(y_true, pred, pos_label=1, zero_division=0)), 4
        ),
        f1_fallece=round(float(f1_score(y_true, pred, pos_label=1)), 4),
        matriz_confusion=MatrizConfusion(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp)),
    )


def _importancias_lr(pipe: Pipeline) -> dict[str, float]:
    """Coeficientes de la LR mapeados a nombres de feature (explicabilidad)."""
    imputer: SimpleImputer = pipe.named_steps["imputer"]
    base = list(config.MODEL_FEATURES)
    # add_indicator agrega columnas 'faltante_<feature>' para las que tenian NaN
    if imputer.indicator_ is not None:
        ind: list[str] = [f"faltante_{base[i]}" for i in imputer.indicator_.features_]
    else:
        ind = []
    nombres = base + ind
    coefs = pipe.named_steps["clf"].coef_[0]
    pares = sorted(zip(nombres, coefs), key=lambda kv: abs(kv[1]), reverse=True)
    return {n: round(float(c), 4) for n, c in pares}


def _fairness_por_sexo(
    X_test: pd.DataFrame, y_test: pd.Series, proba: np.ndarray, umbral: float
) -> dict[Literal["mujer", "hombre"], RecallSexo]:
    """Recall de cada sexo. Un sexo sin pacientes que murieron no tiene recall y no aparece."""
    pred = (proba >= umbral).astype(int)
    sexos: list[tuple[float, Literal["mujer", "hombre"]]] = [(0.0, "mujer"), (1.0, "hombre")]
    out: dict[Literal["mujer", "hombre"], RecallSexo] = {}
    for val, etiqueta in sexos:
        mask = (X_test["Gender"] == val).to_numpy()
        yt = y_test.to_numpy()[mask]
        if yt.sum() == 0:
            continue
        out[etiqueta] = RecallSexo(
            n=int(mask.sum()),
            positivos_reales=int(yt.sum()),
            recall_fallece=round(float(recall_score(yt, pred[mask], pos_label=1)), 4),
        )
    return out


def main() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = cargar_datos()
    print(f"Dataset: {len(X)} filas, {X.shape[1]} features, "
          f"{int(y.sum())} muertes ({100 * y.mean():.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )

    # --- Modelo primario: Regresion Logistica -----------------------------
    lr = construir_pipeline_lr()

    # Umbral elegido con validacion cruzada SOBRE TRAIN (sin tocar test)
    proba_cv = cross_val_predict(
        lr, X_train, y_train, cv=5, method="predict_proba"
    )[:, 1]
    umbral = _umbral_youden(y_train, proba_cv)

    lr.fit(X_train, y_train)
    proba_test_lr = lr.predict_proba(X_test)[:, 1]

    met_lr_05 = _metricas(y_test, proba_test_lr, 0.5)
    met_lr_thr = _metricas(y_test, proba_test_lr, umbral)

    # --- Modelo de comparacion: HistGradientBoosting (NaN nativo) ---------
    hgb = HistGradientBoostingClassifier(
        class_weight="balanced", random_state=config.RANDOM_STATE
    )
    hgb.fit(X_train, y_train)
    proba_test_hgb = hgb.predict_proba(X_test)[:, 1]
    met_hgb_05 = _metricas(y_test, proba_test_hgb, 0.5)

    # --- Bandas de triaje a partir del umbral ------------------------------
    umbral_rojo = round(umbral, 4)
    umbral_amarillo = round(umbral / 2, 4)

    # --- Persistencia ------------------------------------------------------
    joblib.dump(lr, config.MODEL_PATH)

    meta = MetaTriaje(
        model_features=config.MODEL_FEATURES,
        ui_to_model=config.UI_TO_MODEL,
        target=config.TARGET,
        umbral_amarillo=umbral_amarillo,
        umbral_rojo=umbral_rojo,
        banda_prioridad=config.BANDA_PRIORIDAD,
        rangos=config.RANGOS,
    )
    config.META_PATH.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    metrics = MetricasTriaje(
        dataset=DatosTriaje(
            fuente="PhysioNet/CinC Challenge 2012 (Kaggle: death-classification-icu)",
            n_total=len(X),
            n_train=len(X_train),
            n_test=len(X_test),
            tasa_mortalidad=round(float(y.mean()), 4),
            llenado_pct={str(c): float(v) for c, v in resumen_faltantes(X).items()},
        ),
        modelo_primario="LogisticRegression (impute+scale, class_weight=balanced)",
        logistic_regression=MetricasLR(umbral_05=met_lr_05, umbral_youden=met_lr_thr),
        comparacion_hist_gradient_boosting=met_hgb_05,
        importancias_lr=_importancias_lr(lr),
        fairness_por_sexo_umbral_youden=_fairness_por_sexo(
            X_test, y_test, proba_test_lr, umbral
        ),
    )
    config.METRICS_PATH.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")

    # --- Reporte en consola ------------------------------------------------
    print("\n=== Regresion Logistica (test) ===")
    print(f"  Umbral 0.5    -> recall_fallece={met_lr_05.recall_fallece}  "
          f"precision={met_lr_05.precision_fallece}  AUC={met_lr_05.roc_auc}")
    print(f"  Umbral Youden={umbral_rojo} -> recall_fallece={met_lr_thr.recall_fallece}  "
          f"precision={met_lr_thr.precision_fallece}  f1={met_lr_thr.f1_fallece}")
    print(f"\n=== HistGradientBoosting (test, umbral 0.5) ===")
    print(f"  recall_fallece={met_hgb_05.recall_fallece}  "
          f"precision={met_hgb_05.precision_fallece}  AUC={met_hgb_05.roc_auc}")
    print("\n=== Fairness (recall por sexo, umbral Youden) ===")
    for k, v in metrics.fairness_por_sexo_umbral_youden.items():
        print(f"  {k}: {v}")
    print(f"\nTop features (|coef| LR): "
          f"{list(metrics.importancias_lr.items())[:5]}")
    print(f"\nGuardado: {config.MODEL_PATH.name}, {config.META_PATH.name}, "
          f"{config.METRICS_PATH.name} en {config.MODELS_DIR}")


if __name__ == "__main__":
    main()

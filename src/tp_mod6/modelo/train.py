"""Entrenamiento y evaluacion del clasificador de mortalidad (triaje).

Uso:
    uv run python -m tp_mod6.modelo.train

Genera en artefactos/:
    - modelo.pkl        (pipeline de regresión logística serializado con joblib)
    - modelo_meta.json  (orden de features, umbrales de las bandas, mapa UI)
    - metrics.json      (metricas sobre test + comparacion + fairness)
"""

from __future__ import annotations

from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, model_validator
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from tp_mod6.contratos import Banda, CampoVital

from . import config
from .data import cargar_datos, resumen_faltantes
from .explicacion import grupos
from .pipeline_triaje import construir_pipeline_triaje


class MetaTriaje(BaseModel):
    """Contenido de `artefactos/modelo_meta.json`: lo que la inferencia usa además del pipeline."""

    model_features: list[str]
    """Columnas del pipeline, en orden."""
    ui_to_model: dict[CampoVital, str]
    target: str
    umbral_amarillo: float
    """Desde esta probabilidad la banda es AMARILLO: el umbral de Youden, más riesgo que el
    esperado."""
    umbral_rojo: float
    """Desde esta probabilidad la banda es ROJO: el percentil `config.PERCENTIL_ROJO` del riesgo,
    el 20 % de mayor riesgo del entrenamiento."""
    banda_prioridad: dict[Banda, int]
    rangos: dict[str, tuple[float, float]]

    @model_validator(mode="after")
    def _amarillo_antes_que_rojo(self) -> "MetaTriaje":
        if not self.umbral_amarillo < self.umbral_rojo:
            raise ValueError(
                f"umbral_amarillo ({self.umbral_amarillo}) debe ser menor que umbral_rojo "
                f"({self.umbral_rojo})"
            )
        return self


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
    umbral_amarillo: MetricasUmbral
    """Marcado = AMARILLO o ROJO."""
    umbral_rojo: MetricasUmbral
    """Marcado = ROJO."""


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
    aporte_tipico_lr: dict[str, float]
    """Desvío, en el entrenamiento, del aporte al logit de cada dato: cuánto mueve el puntaje de
    un paciente a otro. De mayor a menor."""
    fairness_por_sexo_umbral_amarillo: dict[Literal["mujer", "hombre"], RecallSexo]
    fairness_por_sexo_umbral_rojo: dict[Literal["mujer", "hombre"], RecallSexo]


def proba_fuera_de_pliegue(modelo: Pipeline, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Probabilidad de cada paciente de `X` con un modelo que no lo vio: 5 pliegues mezclados."""
    cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_STATE)
    return cross_val_predict(modelo, X, y, cv=cv, method="predict_proba")[:, 1]


def umbrales(y: np.ndarray | pd.Series, proba: np.ndarray) -> tuple[float, float]:
    """(amarillo, rojo) a partir de predicciones fuera de pliegue del entrenamiento.

    Amarillo: el umbral de Youden (máximo de tpr - fpr), desde donde el paciente tiene más riesgo
    que el esperado. Rojo: el percentil `config.PERCENTIL_ROJO` del riesgo, el 20 % de mayor
    riesgo. Redondeados a 4 decimales, como quedan en `modelo_meta.json`.
    """
    fpr, tpr, thr = roc_curve(y, proba)
    youden = float(thr[int(np.argmax(tpr - fpr))])
    rojo = float(np.percentile(proba, config.PERCENTIL_ROJO))
    return round(youden, 4), round(rojo, 4)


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


def _aporte_tipico(pipe: Pipeline, X: pd.DataFrame) -> dict[str, float]:
    """Cuánto mueve el logit cada dato en `X`: el desvío de su aporte entre pacientes, de mayor a
    menor. El aporte es el de `explicar()`."""
    escalados: np.ndarray = pipe[:-1].transform(X)
    coefs: np.ndarray = pipe.named_steps["clf"].coef_[0]
    tipicos = {
        g.columna: float((escalados[:, g.indices] @ coefs[g.indices]).std()) for g in grupos(pipe)
    }
    return {n: round(v, 4) for n, v in sorted(tipicos.items(), key=lambda kv: kv[1], reverse=True)}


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
    lr = construir_pipeline_triaje()

    # Umbrales de las bandas con predicciones fuera de pliegue SOBRE TRAIN (sin tocar test)
    umbral_amarillo, umbral_rojo = umbrales(y_train, proba_fuera_de_pliegue(lr, X_train, y_train))

    lr.fit(X_train, y_train)
    proba_test_lr = lr.predict_proba(X_test)[:, 1]

    met_lr_05 = _metricas(y_test, proba_test_lr, 0.5)
    met_lr_amarillo = _metricas(y_test, proba_test_lr, umbral_amarillo)
    met_lr_rojo = _metricas(y_test, proba_test_lr, umbral_rojo)

    # --- Modelo de comparacion: HistGradientBoosting (NaN nativo) ---------
    hgb = HistGradientBoostingClassifier(
        class_weight="balanced", random_state=config.RANDOM_STATE
    )
    hgb.fit(X_train, y_train)
    proba_test_hgb = hgb.predict_proba(X_test)[:, 1]
    met_hgb_05 = _metricas(y_test, proba_test_hgb, 0.5)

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
        modelo_primario="LogisticRegression (splines, Glasgow por categorías, C=0.02, sin "
        "pesos por clase)",
        logistic_regression=MetricasLR(
            umbral_05=met_lr_05, umbral_amarillo=met_lr_amarillo, umbral_rojo=met_lr_rojo
        ),
        comparacion_hist_gradient_boosting=met_hgb_05,
        aporte_tipico_lr=_aporte_tipico(lr, X_train),
        fairness_por_sexo_umbral_amarillo=_fairness_por_sexo(
            X_test, y_test, proba_test_lr, umbral_amarillo
        ),
        fairness_por_sexo_umbral_rojo=_fairness_por_sexo(
            X_test, y_test, proba_test_lr, umbral_rojo
        ),
    )
    config.METRICS_PATH.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")

    # --- Reporte en consola ------------------------------------------------
    print("\n=== Regresion Logistica (test) ===")
    print(f"  Umbral 0.5    -> recall_fallece={met_lr_05.recall_fallece}  "
          f"precision={met_lr_05.precision_fallece}  AUC={met_lr_05.roc_auc}")
    for nombre, met in (("amarillo (Youden)", met_lr_amarillo), ("rojo (percentil 80)", met_lr_rojo)):
        print(f"  Umbral {nombre}={met.umbral} -> recall_fallece={met.recall_fallece}  "
              f"precision={met.precision_fallece}  f1={met.f1_fallece}")
    print(f"\n=== HistGradientBoosting (test, umbral 0.5) ===")
    print(f"  recall_fallece={met_hgb_05.recall_fallece}  "
          f"precision={met_hgb_05.precision_fallece}  AUC={met_hgb_05.roc_auc}")
    for nombre, fairness in (
        ("amarillo", metrics.fairness_por_sexo_umbral_amarillo),
        ("rojo", metrics.fairness_por_sexo_umbral_rojo),
    ):
        print(f"\n=== Fairness (recall por sexo, umbral {nombre}) ===")
        for k, v in fairness.items():
            print(f"  {k}: {v}")
    print(f"\nDatos que más mueven el logit (desvío del aporte en train): "
          f"{list(metrics.aporte_tipico_lr.items())[:5]}")
    print(f"\nGuardado: {config.MODEL_PATH.name}, {config.META_PATH.name}, "
          f"{config.METRICS_PATH.name} en {config.MODELS_DIR}")


if __name__ == "__main__":
    main()

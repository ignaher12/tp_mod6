"""Entrenamiento del clasificador multiclase de orientacion diagnostica.

Uso:
    uv run python -m tp_mod6.modelo.diagnostico.train

Requiere que exista data/synthetic/diagnostico.csv (correr generate primero).
Genera en artefactos/: diagnostico_modelo.pkl, diagnostico_meta.json,
diagnostico_metrics.json.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tp_mod6.contratos import CampoVital, Diagnostico

from . import config
from .generate import generar


class MetaDiagnostico(BaseModel):
    """Contenido de `artefactos/diagnostico_meta.json`: cómo se generaron los datos sintéticos.

    La inferencia no lo lee. Queda como documentación del modelo entrenado.
    """

    tipo: str
    model_features: list[str]
    ui_to_model: dict[CampoVital, str]
    clases: list[str]
    clase_a_etiqueta: dict[str, str]
    rangos: dict[str, tuple[float, float]]
    proporciones: dict[str, float]
    distribuciones: dict[str, dict[str, tuple[float, float]]]
    """Media y desvío de cada columna, por clase."""
    missing_rate: dict[str, float]
    referencias: dict[str, str]


# --- Esquema de diagnostico_metrics.json ------------------------------------


class MetricasClase(BaseModel):
    precision: float
    recall: float
    f1: float
    n: int
    """Pacientes de esa clase en los datos de evaluación."""


class MatrizConfusion(BaseModel):
    labels: list[str]
    matriz: list[list[int]]
    """Fila: clase real. Columna: clase predicha. En el orden de `labels`."""


class MetricasMulticlase(BaseModel):
    """Métricas de un clasificador sobre los datos de evaluación."""

    accuracy: float
    balanced_accuracy: float
    f1_macro: float
    roc_auc_ovr_macro: float
    por_clase: dict[Diagnostico, MetricasClase]
    matriz_confusion: MatrizConfusion


class MetricasDiagnostico(BaseModel):
    """Contenido de `artefactos/diagnostico_metrics.json`."""

    modelo_primario: str
    n_train: int
    n_test: int
    logistic_regression: MetricasMulticlase
    comparacion_random_forest: MetricasMulticlase
    referencias: dict[str, str]


def construir_pipeline_lr() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    random_state=config.RANDOM_STATE,
                ),
            ),
        ]
    )


def _cargar() -> pd.DataFrame:
    if config.DATASET_PATH.exists():
        return pd.read_csv(config.DATASET_PATH)
    # fallback: generar al vuelo
    config.SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    df = generar()
    df.to_csv(config.DATASET_PATH, index=False)
    return df


def _metricas_multiclase(
    y_true: pd.Series, y_pred: np.ndarray, proba: np.ndarray, clases: list[str]
) -> MetricasMulticlase:
    # roc_auc_score exige labels ordenadas y columnas de proba en ese orden
    orden = sorted(clases)
    idx = [clases.index(c) for c in orden]
    proba_ord = proba[:, idx]
    # sin `average` devuelve un arreglo por clase; sklearn lo declara como float | arreglo
    precision, recall, f1, n = (
        np.asarray(v)
        for v in precision_recall_fscore_support(y_true, y_pred, labels=clases, zero_division=0)
    )
    return MetricasMulticlase(
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        balanced_accuracy=round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        f1_macro=round(float(f1_score(y_true, y_pred, average="macro")), 4),
        roc_auc_ovr_macro=round(
            float(roc_auc_score(y_true, proba_ord, multi_class="ovr",
                                average="macro", labels=orden)), 4
        ),
        por_clase={
            Diagnostico(c): MetricasClase(
                precision=float(precision[i]), recall=float(recall[i]), f1=float(f1[i]),
                n=int(n[i]),
            )
            for i, c in enumerate(clases)
        },
        matriz_confusion=MatrizConfusion(
            labels=clases,
            matriz=confusion_matrix(y_true, y_pred, labels=clases).tolist(),
        ),
    )


def main() -> None:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = _cargar()

    X = df[config.MODEL_FEATURES]
    y = df[config.TARGET]
    print(f"Dataset: {len(df)} filas. Clases: {dict(y.value_counts())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )
    clases = config.CLASES

    # --- Modelo primario: Regresion Logistica multinomial ------------------
    lr = construir_pipeline_lr()
    lr.fit(X_train, y_train)
    proba_lr = pd.DataFrame(lr.predict_proba(X_test), columns=lr.classes_)[clases].to_numpy()
    pred_lr = np.asarray(lr.predict(X_test))
    met_lr = _metricas_multiclase(y_test, pred_lr, proba_lr, clases)

    # --- Comparacion: Random Forest ---------------------------------------
    rf = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=config.RANDOM_STATE,
    )
    # RF no acepta NaN: imputar aparte para la comparacion
    imp = SimpleImputer(strategy="median").fit(X_train)
    rf.fit(imp.transform(X_train), y_train)
    proba_rf = pd.DataFrame(
        rf.predict_proba(imp.transform(X_test)), columns=rf.classes_
    )[clases].to_numpy()
    pred_rf = np.asarray(rf.predict(imp.transform(X_test)))
    met_rf = _metricas_multiclase(y_test, pred_rf, proba_rf, clases)

    # --- Persistencia ------------------------------------------------------
    joblib.dump(lr, config.MODEL_PATH)

    meta = MetaDiagnostico(
        tipo="SINTETICO - orientacion diagnostica (POC academico)",
        model_features=config.MODEL_FEATURES,
        ui_to_model=config.UI_TO_MODEL,
        clases=clases,
        clase_a_etiqueta=config.CLASE_A_ETIQUETA,
        rangos=config.RANGOS,
        proporciones=config.PROPORCIONES,
        distribuciones=config.DISTRIBUCIONES,
        missing_rate=config.MISSING_RATE,
        referencias=config.REFERENCIAS,
    )
    config.META_PATH.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    metrics = MetricasDiagnostico(
        modelo_primario="LogisticRegression multinomial (impute+scale, balanced)",
        n_train=len(X_train),
        n_test=len(X_test),
        logistic_regression=met_lr,
        comparacion_random_forest=met_rf,
        referencias=config.REFERENCIAS,
    )
    config.METRICS_PATH.write_text(metrics.model_dump_json(indent=2), encoding="utf-8")

    # --- Reporte -----------------------------------------------------------
    print("\n=== Regresion Logistica (test) ===")
    print(f"  accuracy={met_lr.accuracy}  balanced_acc={met_lr.balanced_accuracy}"
          f"  f1_macro={met_lr.f1_macro}  AUC_ovr={met_lr.roc_auc_ovr_macro}")
    print("  recall por clase:")
    for d, m in met_lr.por_clase.items():
        print(f"    {d.value:<14} recall={m.recall:.3f}  precision={m.precision:.3f}")
    print(f"\n=== Random Forest (comparacion) ===")
    print(f"  accuracy={met_rf.accuracy}  f1_macro={met_rf.f1_macro}"
          f"  AUC_ovr={met_rf.roc_auc_ovr_macro}")
    print(f"\nGuardado en {config.MODELS_DIR}")


if __name__ == "__main__":
    main()

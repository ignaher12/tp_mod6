"""Entrenamiento del clasificador multiclase de orientacion diagnostica.

Uso:
    uv run python -m tp_mod6.clasificador.diagnostico.train

Requiere que exista data/synthetic/diagnostico.csv (correr generate primero).
Genera en models/: diagnostico_modelo.pkl, diagnostico_meta.json,
diagnostico_metrics.json.
"""

from __future__ import annotations

import json
from typing import cast

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .generate import generar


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
) -> dict[str, object]:
    # roc_auc_score exige labels ordenadas y columnas de proba en ese orden
    orden = sorted(clases)
    idx = [clases.index(c) for c in orden]
    proba_ord = proba[:, idx]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "roc_auc_ovr_macro": round(
            float(roc_auc_score(y_true, proba_ord, multi_class="ovr",
                                average="macro", labels=orden)), 4
        ),
        "classification_report": classification_report(
            y_true, y_pred, labels=clases, output_dict=True, zero_division=0
        ),
        "matriz_confusion": {
            "labels": clases,
            "matriz": confusion_matrix(y_true, y_pred, labels=clases).tolist(),
        },
    }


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

    meta = {
        "tipo": "SINTETICO - orientacion diagnostica (POC academico)",
        "model_features": config.MODEL_FEATURES,
        "ui_to_model": config.UI_TO_MODEL,
        "clases": clases,
        "clase_a_etiqueta": config.CLASE_A_ETIQUETA,
        "rangos": config.RANGOS,
        "proporciones": config.PROPORCIONES,
        "distribuciones": config.DISTRIBUCIONES,
        "missing_rate": config.MISSING_RATE,
        "referencias": config.REFERENCIAS,
    }
    with open(config.META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    metrics = {
        "modelo_primario": "LogisticRegression multinomial (impute+scale, balanced)",
        "n_train": len(X_train),
        "n_test": len(X_test),
        "logistic_regression": met_lr,
        "comparacion_random_forest": met_rf,
        "referencias": config.REFERENCIAS,
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    # --- Reporte -----------------------------------------------------------
    print("\n=== Regresion Logistica (test) ===")
    print(f"  accuracy={met_lr['accuracy']}  balanced_acc={met_lr['balanced_accuracy']}"
          f"  f1_macro={met_lr['f1_macro']}  AUC_ovr={met_lr['roc_auc_ovr_macro']}")
    print("  recall por clase:")
    reporte = cast("dict[str, dict[str, float]]", met_lr["classification_report"])
    for c in clases:
        print(f"    {c:<14} recall={reporte[c]['recall']:.3f}"
              f"  precision={reporte[c]['precision']:.3f}")
    print(f"\n=== Random Forest (comparacion) ===")
    print(f"  accuracy={met_rf['accuracy']}  f1_macro={met_rf['f1_macro']}"
          f"  AUC_ovr={met_rf['roc_auc_ovr_macro']}")
    print(f"\nGuardado en {config.MODELS_DIR}")


if __name__ == "__main__":
    main()

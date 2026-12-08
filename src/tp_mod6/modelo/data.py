"""Carga y preparacion del dataset ICU (PhysioNet Challenge 2012)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config


def cargar_datos(
    x_path: Path = config.X_PATH,
    y_path: Path = config.Y_PATH,
    columnas: list[str] = config.MODEL_FEATURES,
) -> tuple[pd.DataFrame, pd.Series]:
    """Devuelve (X, y) con `columnas` (por defecto, las features del modelo) y el target binario.

    No imputa ni escala: los NaN se conservan para que el pipeline
    (imputer) o el modelo nativo (HistGradientBoosting) los manejen.
    """
    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            f"No se encuentran los CSV en {config.DATA_DIR}. "
            "Descargar el dataset de Kaggle (death-classification-icu) y "
            "descomprimir X_train_2025.csv e y_train_2025.csv alli."
        )

    X_full = pd.read_csv(x_path)
    y = pd.read_csv(y_path)[config.TARGET].astype(int)

    faltantes = [c for c in columnas if c not in X_full.columns]
    if faltantes:
        raise KeyError(f"Columnas ausentes en el dataset: {faltantes}")

    X = X_full[columnas].copy()
    return X, y


def resumen_faltantes(X: pd.DataFrame) -> pd.Series:
    """Porcentaje de valores presentes por columna (para documentar)."""
    return (X.notna().mean() * 100).round(1)

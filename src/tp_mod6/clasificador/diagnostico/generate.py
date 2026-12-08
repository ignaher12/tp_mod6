"""Generador del dataset sintetico multiclase de orientacion diagnostica.

Uso:
    uv run python -m tp_mod6.clasificador.diagnostico.generate

Produce data/synthetic/diagnostico.csv con las features y la columna `condicion`.
Las distribuciones por clase estan fundamentadas en guias clinicas (ver config).
El solapamiento entre clases es intencional para que la clasificacion no sea
trivial.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _muestra_clase(clase: str, n: int, rng: np.random.Generator) -> pd.DataFrame:
    dist = config.DISTRIBUCIONES[clase]
    datos: dict[str, np.ndarray] = {}

    # Sexo: 50/50, no informativo para el diagnostico (control de fairness)
    datos["Gender"] = rng.integers(0, 2, size=n).astype(float)

    for feat, (media, sd) in dist.items():
        if clase == "paro_cardiaco" and feat == "HR":
            # Mezcla bimodal: ~55% taquicardia, ~45% bradicardia (peri-paro)
            taqui = rng.normal(122, 22, size=n)
            bradi = rng.normal(50, 12, size=n)
            es_taqui = rng.random(n) < 0.55
            datos["HR"] = np.clip(np.where(es_taqui, taqui, bradi),
                                  *config.RANGOS["HR"])
            continue
        valores = rng.normal(media, sd, size=n)
        lo, hi = config.RANGOS[feat]
        datos[feat] = np.clip(valores, lo, hi)

    df = pd.DataFrame(datos)
    # GCS es entero
    df["GCS"] = df["GCS"].round().clip(*config.RANGOS["GCS"]).astype(int)
    # Edad entera
    df["Age"] = df["Age"].round().clip(*config.RANGOS["Age"]).astype(int)
    df[config.TARGET] = clase
    return df


def generar(n_total=config.N_MUESTRAS, seed=config.RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    partes = []
    for clase, prop in config.PROPORCIONES.items():
        n = int(round(n_total * prop))
        partes.append(_muestra_clase(clase, n, rng))
    df = pd.concat(partes, ignore_index=True)

    # Ruido de etiqueta: cambiar al azar una fraccion de las etiquetas
    if config.LABEL_NOISE > 0:
        n_flip = int(round(len(df) * config.LABEL_NOISE))
        idx_flip = rng.choice(len(df), size=n_flip, replace=False)
        df.loc[idx_flip, config.TARGET] = rng.choice(config.CLASES, size=n_flip)

    # Faltantes simulados en FR y SpO2 (realismo: no siempre se miden)
    for feat, rate in config.MISSING_RATE.items():
        mask = rng.random(len(df)) < rate
        df.loc[mask, feat] = np.nan

    # Reordenar columnas y barajar filas
    df = df[config.MODEL_FEATURES + [config.TARGET]]
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    config.SYNTH_DIR.mkdir(parents=True, exist_ok=True)
    df = generar()
    df.to_csv(config.DATASET_PATH, index=False)
    print(f"Dataset sintetico generado: {len(df)} filas -> {config.DATASET_PATH}")
    print("\nDistribucion de clases:")
    print(df[config.TARGET].value_counts())
    print("\nMedias por clase (sanity check):")
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(df.groupby(config.TARGET)[
            ["Age", "HR", "Temp", "RespRate", "SaO2", "NISysABP", "GCS"]
        ].mean().round(1))


if __name__ == "__main__":
    main()

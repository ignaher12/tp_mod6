"""Nota aparte: cuánto agregaría un dato más del ingreso. No se adopta.

Se midió contra c15, el modelo final de ese momento, que todavía tenía indicadores de faltante.

Uso:
    uv run python -m experimentos.triaje.nota_campo_extra

- Altura: el formulario no la pide. Se prueba como variable propia (spline + indicador) y como IMC.
- Presión invasiva: cuando falta la presión con manguito, usar la de la vía arterial. Es la misma
  pregunta del formulario medida de otra forma, pero una vía arterial al llegar es propia de la UCI.
"""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split

from tp_mod6.modelo import config

from .candidatos import INDICADORES_C15, T_FINAL, Transformacion, pipeline_aditivo, spline
from .protocolo import Particion, comparar, evaluar


def _particion_extendida() -> Particion:
    """Misma partición que `protocolo.particion()`: depende solo de `y` y de la semilla."""
    X_full = pd.read_csv(config.X_PATH)
    y = pd.read_csv(config.Y_PATH)[config.TARGET].astype(int)
    X = X_full[config.MODEL_FEATURES].copy()
    altura = X_full["Height"].where(X_full["Height"].between(120, 220))
    X["Height"] = altura
    X["IMC"] = X["Weight"] / (altura / 100) ** 2
    X["PAS_coalescida"] = X["NISysABP_first"].fillna(X_full["SysABP_first"])
    X["PAD_coalescida"] = X["NIDiasABP_first"].fillna(X_full["DiasABP_first"])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )
    return Particion(X_train, y_train, X_test, y_test)


def _modelo(
    transformaciones: dict[str, Transformacion], indicadores: list[str]
) -> BaseEstimator:
    return pipeline_aditivo(transformaciones, indicadores, C=0.02, class_weight=None)


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    datos = _particion_extendida()
    print(f"Altura válida en train: {datos.X_train['Height'].notna().mean():.0%}")
    final = evaluar(_modelo(T_FINAL, INDICADORES_C15), datos)
    sin_pas = {k: v for k, v in T_FINAL.items() if k not in ("NISysABP_first", "NIDiasABP_first")}
    variantes: dict[str, BaseEstimator] = {
        "+ altura": _modelo({**T_FINAL, "Height": spline(3)}, [*INDICADORES_C15, "Height"]),
        "+ IMC (en lugar de peso)": _modelo(
            {**{k: v for k, v in T_FINAL.items() if k != "Weight"}, "IMC": spline(3)},
            [*INDICADORES_C15, "IMC"],
        ),
        "presión invasiva si falta la de manguito": _modelo(
            {**sin_pas, "PAS_coalescida": spline(3), "PAD_coalescida": spline(3)},
            [i if i != "NISysABP_first" else "PAS_coalescida" for i in INDICADORES_C15],
        ),
    }
    print(f"{'c15':<42}ROC-AUC {final.media('roc_auc'):.4f}")
    for nombre, modelo in variantes.items():
        r = evaluar(modelo, datos)
        c = comparar(r, final)
        print(
            f"{nombre:<42}ROC-AUC {r.media('roc_auc'):.4f}  Δ {c.delta:+.4f}  t {c.t:.2f}  "
            f"p {c.p:.3f}  PR-AUC {r.media('pr_auc'):.4f}"
        )


if __name__ == "__main__":
    main()

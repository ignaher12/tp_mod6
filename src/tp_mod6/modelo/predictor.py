"""Interfaz de inferencia: `predecir_riesgo`.

Esta es la funcion estable que el agente (LangChain) envuelve como tool.
No requiere conocer scikit-learn: recibe los `SignosVitales` del paciente y
devuelve un `PrediccionRiesgo` con la probabilidad, la banda de triaje y los datos
faltantes.
"""

from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from tp_mod6.contratos import (
    Banda,
    CampoVital,
    DatoFueraDeRango,
    PrediccionRiesgo,
    SignosVitales,
)

from . import config
from .explicacion import Explicacion, explicar
from .train import MetaTriaje


@lru_cache(maxsize=1)
def _cargar_modelo() -> tuple[Pipeline, MetaTriaje]:
    if not config.MODEL_PATH.exists() or not config.META_PATH.exists():
        raise FileNotFoundError(
            "Modelo no entrenado. Ejecutar primero: "
            "uv run python -m tp_mod6.modelo.train"
        )
    modelo = joblib.load(config.MODEL_PATH)
    return modelo, MetaTriaje.model_validate_json(config.META_PATH.read_bytes())


def _valores(signos: SignosVitales) -> dict[str, float]:
    """Signos vitales cargados, por columna del modelo."""
    cargados = signos.valores()
    return {
        col: float(valor)
        for campo, col in config.UI_TO_MODEL.items()
        if (valor := cargados[campo]) is not None
    }


def _validar(valores: dict[str, float]) -> tuple[list[CampoVital], list[DatoFueraDeRango]]:
    """Devuelve (faltantes, fuera_de_rango) en nombres amigables."""
    faltantes: list[CampoVital] = []
    fuera: list[DatoFueraDeRango] = []
    for col in config.MODEL_FEATURES:
        amigable = config.MODEL_TO_UI[col]
        if col not in valores:
            faltantes.append(amigable)
            continue
        lo, hi = config.RANGOS[col]
        if not (lo <= valores[col] <= hi):
            fuera.append(DatoFueraDeRango(campo=amigable, valor=valores[col], minimo=lo, maximo=hi))
    return faltantes, fuera


def _fila(valores: dict[str, float]) -> pd.DataFrame:
    """Fila en el orden canonico; faltantes como NaN (el imputer los completa)."""
    return pd.DataFrame(
        [[valores.get(col, float("nan")) for col in config.MODEL_FEATURES]],
        columns=config.MODEL_FEATURES,
    )


def _banda(proba: float, meta: MetaTriaje) -> Banda:
    if proba >= meta.umbral_rojo:
        return "ROJO"
    if proba >= meta.umbral_amarillo:
        return "AMARILLO"
    return "VERDE"


def predecir_riesgo(signos: SignosVitales) -> PrediccionRiesgo:
    """Predice el riesgo de mortalidad y asigna banda/prioridad de triaje.

    Parametros
    ----------
    signos : SignosVitales
        Los signos vitales que falten (None) se imputan y se reportan.

    Retorna
    -------
    PrediccionRiesgo (ver tp_mod6.contratos): probabilidad, banda, prioridad,
    datos faltantes y datos fuera de rango.
    """
    modelo, meta = _cargar_modelo()

    valores = _valores(signos)
    faltantes, fuera = _validar(valores)

    proba = float(modelo.predict_proba(_fila(valores))[0, 1])
    banda = _banda(proba, meta)

    return PrediccionRiesgo(
        probabilidad=round(proba, 4),
        banda=banda,
        prioridad=meta.banda_prioridad[banda],
        features_faltantes=faltantes,
        fuera_de_rango=fuera,
    )


def explicar_riesgo(signos: SignosVitales) -> Explicacion:
    """Aporte de cada dato al logit del riesgo (ver `explicacion.py`)."""
    modelo, _ = _cargar_modelo()
    campos = [config.MODEL_TO_UI[c] for c in config.MODEL_FEATURES]
    return explicar(modelo, _fila(_valores(signos)), campos, clase=1)


def umbrales_banda() -> tuple[float, float]:
    """(umbral_amarillo, umbral_rojo): desde ahi la banda pasa a AMARILLO y a ROJO."""
    _, meta = _cargar_modelo()
    return meta.umbral_amarillo, meta.umbral_rojo

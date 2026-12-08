"""Interfaz de inferencia: `predecir_riesgo`.

Esta es la funcion estable que el agente (LangChain) envuelve como tool.
No requiere conocer scikit-learn: recibe un dict con nombres amigables y
devuelve un dict con la probabilidad, la banda de triaje y los datos faltantes.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib
import pandas as pd

from . import config
from .explicacion import Explicacion, explicar


@lru_cache(maxsize=1)
def _cargar_modelo() -> tuple[Any, dict[str, Any]]:
    if not config.MODEL_PATH.exists() or not config.META_PATH.exists():
        raise FileNotFoundError(
            "Modelo no entrenado. Ejecutar primero: "
            "uv run python -m tp_mod6.modelo.train"
        )
    modelo = joblib.load(config.MODEL_PATH)
    with open(config.META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    return modelo, meta


def _normalizar_entrada(datos: dict[str, object]) -> dict[str, float]:
    """Acepta claves amigables (UI) o nombres de columna; devuelve por columna."""
    out: dict[str, float] = {}
    for clave, valor in datos.items():
        if valor is None or valor == "":
            continue
        col = config.UI_TO_MODEL.get(clave, clave)  # amigable o ya-columna
        if col in config.MODEL_FEATURES and isinstance(valor, (int, float, str)):
            try:
                out[col] = float(valor)
            except (TypeError, ValueError):
                continue  # valor no numerico -> se trata como faltante
    return out


def _validar(valores: dict[str, float]) -> tuple[list[str], list[str]]:
    """Devuelve (faltantes, fuera_de_rango) en nombres amigables."""
    faltantes: list[str] = []
    fuera: list[str] = []
    for col in config.MODEL_FEATURES:
        amigable = config.MODEL_TO_UI.get(col, col)
        if col not in valores:
            faltantes.append(amigable)
            continue
        lo, hi = config.RANGOS.get(col, (float("-inf"), float("inf")))
        if not (lo <= valores[col] <= hi):
            fuera.append(f"{amigable}={valores[col]} (rango {lo}-{hi})")
    return faltantes, fuera


def _fila(valores: dict[str, float]) -> pd.DataFrame:
    """Fila en el orden canonico; faltantes como NaN (el imputer los completa)."""
    return pd.DataFrame(
        [[valores.get(col, float("nan")) for col in config.MODEL_FEATURES]],
        columns=config.MODEL_FEATURES,
    )


def _banda(proba: float, meta: dict[str, Any]) -> str:
    b = meta["bandas"]
    if proba >= b["_umbral_rojo"]:
        return "ROJO"
    if proba >= b["_umbral_verde"]:
        return "AMARILLO"
    return "VERDE"


def predecir_riesgo(datos_paciente: dict[str, object]) -> dict[str, object]:
    """Predice el riesgo de mortalidad y asigna banda/prioridad de triaje.

    Parametros
    ----------
    datos_paciente : dict
        Claves amigables (edad, frecuencia_cardiaca, temperatura,
        frecuencia_respiratoria, saturacion_o2, presion_sistolica,
        presion_diastolica, glasgow, glucemia, peso, sexo) o nombres de
        columna del modelo. Las claves ausentes se imputan y se reportan.

    Retorna
    -------
    dict con:
        probabilidad : float      probabilidad estimada de fallecer [0-1]
        banda : str               ROJO / AMARILLO / VERDE
        prioridad : int           1 (mas urgente) .. 3 (menos)
        features_faltantes : list nombres de datos no provistos (imputados)
        fuera_de_rango : list     datos con valores no fisiologicos
        valido : bool             False si hay valores fuera de rango
    """
    modelo, meta = _cargar_modelo()

    valores = _normalizar_entrada(datos_paciente)
    faltantes, fuera = _validar(valores)

    proba = float(modelo.predict_proba(_fila(valores))[0, 1])
    banda = _banda(proba, meta)

    return {
        "probabilidad": round(proba, 4),
        "banda": banda,
        "prioridad": meta["banda_prioridad"][banda],
        "features_faltantes": faltantes,
        "fuera_de_rango": fuera,
        "valido": len(fuera) == 0,
    }


def explicar_riesgo(datos_paciente: dict[str, object]) -> Explicacion:
    """Aporte de cada dato al logit del riesgo (ver `explicacion.py`)."""
    modelo, _ = _cargar_modelo()
    campos = [config.MODEL_TO_UI[c] for c in config.MODEL_FEATURES]
    return explicar(modelo, _fila(_normalizar_entrada(datos_paciente)), campos, clase=1)


def umbrales_banda() -> tuple[float, float]:
    """(umbral_verde, umbral_rojo): desde ahi la banda pasa a AMARILLO y a ROJO."""
    _, meta = _cargar_modelo()
    return meta["bandas"]["_umbral_verde"], meta["bandas"]["_umbral_rojo"]

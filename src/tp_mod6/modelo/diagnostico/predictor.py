"""Interfaz de inferencia del clasificador multiclase: `predecir_diagnostico`.

Orientacion diagnostica para revision del medico. NO es un diagnostico.
El modelo es sintetico (POC academico): sus probabilidades son orientativas.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import joblib
import pandas as pd

from tp_mod6.contratos import Diagnostico, PrediccionDiagnostico

from ..explicacion import Explicacion, explicar
from . import config


@lru_cache(maxsize=1)
def _cargar_modelo() -> tuple[Any, dict[str, Any]]:
    if not config.MODEL_PATH.exists() or not config.META_PATH.exists():
        raise FileNotFoundError(
            "Modelo de diagnostico no entrenado. Ejecutar primero:\n"
            "  uv run python -m tp_mod6.modelo.diagnostico.generate\n"
            "  uv run python -m tp_mod6.modelo.diagnostico.train"
        )
    modelo = joblib.load(config.MODEL_PATH)
    with open(config.META_PATH, encoding="utf-8") as f:
        meta = json.load(f)
    return modelo, meta


def _normalizar_entrada(datos: dict[str, object]) -> dict[str, float]:
    out: dict[str, float] = {}
    for clave, valor in datos.items():
        if valor is None or valor == "":
            continue
        col = config.UI_TO_MODEL.get(clave, clave)
        if col in config.MODEL_FEATURES and isinstance(valor, (int, float, str)):
            try:
                out[col] = float(valor)
            except (TypeError, ValueError):
                continue
    return out


def _validar(valores: dict[str, float]) -> tuple[list[str], list[str]]:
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
    return pd.DataFrame(
        [[valores.get(col, float("nan")) for col in config.MODEL_FEATURES]],
        columns=config.MODEL_FEATURES,
    )


def predecir_diagnostico(datos_paciente: dict[str, object]) -> PrediccionDiagnostico:
    """Devuelve probabilidades por condicion para orientacion del medico.

    Parametros
    ----------
    datos_paciente : dict
        Mismas claves amigables que el triaje (edad, frecuencia_cardiaca,
        temperatura, frecuencia_respiratoria, saturacion_o2, presion_sistolica,
        presion_diastolica, glasgow, sexo). Claves ausentes se imputan.

    Retorna
    -------
    PrediccionDiagnostico (ver tp_mod6.contratos): probabilidad de cada
    Diagnostico, datos faltantes y datos fuera de rango.
    """
    modelo, meta = _cargar_modelo()

    valores = _normalizar_entrada(datos_paciente)
    faltantes, fuera = _validar(valores)

    proba = modelo.predict_proba(_fila(valores))[0]
    clases_modelo = list(modelo.classes_)

    return PrediccionDiagnostico(
        probabilidades={
            Diagnostico(c): round(float(proba[clases_modelo.index(c)]), 4)
            for c in config.CLASES
        },
        features_faltantes=faltantes,
        fuera_de_rango=fuera,
    )


def explicar_diagnostico(datos_paciente: dict[str, object], clase: Diagnostico) -> Explicacion:
    """Aporte de cada dato al logit de `clase` (ver `explicacion.py`)."""
    modelo, _ = _cargar_modelo()
    campos = [config.MODEL_TO_UI[c] for c in config.MODEL_FEATURES]
    return explicar(modelo, _fila(_normalizar_entrada(datos_paciente)), campos, clase.value)

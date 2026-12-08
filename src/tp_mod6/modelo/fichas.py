"""Ficha de cada modelo: qué predice, con qué datos y qué métricas sacó en evaluación.

Las métricas se leen de los archivos que escribe el entrenamiento (`artefactos/*metrics.json`),
así la ficha siempre muestra el modelo que está entrenado.
"""

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from tp_mod6.contratos import Diagnostico

from . import config as config_triaje
from .diagnostico import config as config_diagnostico


class Metrica(BaseModel):
    nombre: str
    valor: float
    ayuda: str
    """Qué mide, en una oración."""


class RecallGrupo(BaseModel):
    """Recall de un subgrupo de pacientes o de una clase."""

    grupo: str
    n: int
    """Casos con que se calcula el recall: en el triaje, los que murieron; en el diagnóstico,
    los pacientes de esa clase."""
    recall: float


class FichaModelo(BaseModel):
    predice: str
    datos: str
    sintetico: bool
    """True si los datos de entrenamiento son inventados."""
    fuente: str
    muestras: str
    algoritmo: str
    evaluacion: str
    """Sobre qué datos se calcularon las métricas."""
    metricas: list[Metrica]
    recall_por_grupo: list[RecallGrupo]
    titulo_grupos: str
    comparacion: str
    limitacion: str


def _coma(x: float, decimales: int = 2) -> str:
    """Número con coma decimal, como se escribe en castellano."""
    return f"{x:.{decimales}f}".replace(".", ",")


def _leer(ruta: Path) -> dict[str, Any]:
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def ficha_triaje() -> FichaModelo:
    m = _leer(config_triaje.METRICS_PATH)
    lr = m["logistic_regression"]["umbral_youden"]
    hgb = m["comparacion_hist_gradient_boosting"]["umbral_0.5"]
    ds = m["dataset"]
    return FichaModelo(
        predice="La probabilidad de morir durante la internación (In-hospital_death). "
        "Con ella se asigna la banda de triaje y se ordena la sala.",
        datos="Reales: pacientes de terapia intensiva del PhysioNet/CinC Challenge 2012. "
        "Se usa el primer valor de cada signo vital, el que habría al llegar.",
        sintetico=False,
        fuente=ds["fuente"],
        muestras=f"{ds['n_total']} pacientes: {ds['n_train']} para entrenar y "
        f"{ds['n_test']} para evaluar. Murió el {_coma(ds['tasa_mortalidad'] * 100, 0)} %.",
        algoritmo="Regresión logística, con imputación de faltantes, escalado y clases "
        "balanceadas.",
        evaluacion=f"Sobre los {ds['n_test']} pacientes de evaluación, con el umbral de la "
        f"banda roja ({_coma(lr['umbral'])}).",
        metricas=[
            Metrica(nombre="ROC AUC", valor=lr["roc_auc"],
                    ayuda="Qué tan bien pone a los que murieron por encima de los que no. "
                    "0,5 es azar."),
            Metrica(nombre="Recall (murió)", valor=lr["recall_fallece"],
                    ayuda="De los que murieron, qué parte quedó en rojo."),
            Metrica(nombre="Precisión (murió)", valor=lr["precision_fallece"],
                    ayuda="De los que quedaron en rojo, qué parte murió."),
        ],
        titulo_grupos="Fairness: recall por sexo",
        recall_por_grupo=[
            RecallGrupo(grupo=grupo.capitalize(), n=v["positivos_reales"], recall=v["recall_fallece"])
            for grupo, v in m["fairness_por_sexo_umbral_youden"].items()
        ],
        comparacion=f"Se comparó con HistGradientBoosting: ROC AUC {_coma(hgb['roc_auc'])} y "
        f"recall {_coma(hgb['recall_fallece'])}. Se eligió la regresión logística porque rinde "
        "igual o mejor y se puede explicar.",
        limitacion="Se entrenó con pacientes de terapia intensiva: sirve para ordenar la "
        "fila, no como probabilidad literal de morir.",
    )


def ficha_diagnostico() -> FichaModelo:
    m = _leer(config_diagnostico.METRICS_PATH)
    lr = m["logistic_regression"]
    reporte = lr["classification_report"]
    return FichaModelo(
        predice="Cuál de 4 clases es más probable: neumonía, insuficiencia cardíaca, ACV o "
        "ninguna. Con eso se decide qué antecedentes buscar.",
        datos="Sintéticos: no hay un dataset público con estas 4 clases y estos signos "
        "vitales. Se generaron con distribuciones por clase tomadas de guías clínicas, "
        "solapadas y con un 10 % de etiquetas cambiadas al azar.",
        sintetico=True,
        fuente="; ".join(m["referencias"].values()),
        muestras=f"{m['n_train'] + m['n_test']} pacientes sintéticos: {m['n_train']} para "
        f"entrenar y {m['n_test']} para evaluar.",
        algoritmo="Regresión logística multinomial, con imputación por mediana, escalado y "
        "clases balanceadas.",
        evaluacion=f"Sobre los {m['n_test']} pacientes de evaluación.",
        metricas=[
            Metrica(nombre="Accuracy", valor=lr["accuracy"],
                    ayuda="Qué parte de los pacientes clasificó bien."),
            Metrica(nombre="Accuracy balanceada", valor=lr["balanced_accuracy"],
                    ayuda="El promedio del recall de cada clase."),
            Metrica(nombre="ROC AUC", valor=lr["roc_auc_ovr_macro"],
                    ayuda="Promedio de cada clase contra el resto."),
        ],
        titulo_grupos="Recall por clase",
        recall_por_grupo=[
            RecallGrupo(grupo=Diagnostico(c).corto, n=int(reporte[c]["support"]),
                        recall=reporte[c]["recall"])
            for c in config_diagnostico.CLASES
        ],
        comparacion="Se comparó con Random Forest: accuracy "
        f"{_coma(m['comparacion_random_forest']['accuracy'])}. Se eligió la regresión logística "
        "porque rinde parecido y se puede explicar.",
        limitacion="Los datos son inventados: las probabilidades orientan, no diagnostican.",
    )

"""Protocolo de evaluación del triaje: partición congelada, validación cruzada repetida y métricas.

La partición 80/20 es la misma de `tp_mod6.modelo.train` (estratificada, `RANDOM_STATE`). Todo lo
que se elige (transformaciones, C, umbral) se elige con validación cruzada repetida sobre el 80 %;
el 20 % de prueba se usa una sola vez, en `final.py`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split

from tp_mod6.modelo import config
from tp_mod6.modelo.data import cargar_datos

# Las 11 columnas con que se evaluaron c1 a c17, en su orden: las del modelo entregado más la FR,
# que c18 sacó. Cada pipeline elige las suyas por nombre.
COLUMNAS = [
    "Age",
    "Gender",
    "HR_first",
    "Temp_first",
    "RespRate_first",
    "SaO2_first",
    "NISysABP_first",
    "NIDiasABP_first",
    "GCS_first",
    "Glucose_first",
    "Weight",
]
N_PLIEGUES = 5
N_REPETICIONES = 5
N_EVALUACIONES = N_PLIEGUES * N_REPETICIONES


@dataclass(frozen=True)
class Particion:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def particion() -> Particion:
    """La misma partición 80/20 que usa `train.py`, con las 11 `COLUMNAS`."""
    X, y = cargar_datos(columnas=COLUMNAS)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.RANDOM_STATE
    )
    return Particion(X_train, y_train, X_test, y_test)


def validacion_cruzada() -> RepeatedStratifiedKFold:
    """5 pliegues x 5 repeticiones, los mismos para todos los candidatos."""
    return RepeatedStratifiedKFold(
        n_splits=N_PLIEGUES, n_repeats=N_REPETICIONES, random_state=config.RANDOM_STATE
    )


def _proba(estimador: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    return estimador.predict_proba(X)[:, 1]  # pyrefly: ignore[missing-attribute]


def pendiente_calibracion(y: np.ndarray, proba: np.ndarray) -> float:
    """Pendiente de la recalibración logística: 1 es ideal, < 1 indica predicciones demasiado extremas."""
    p = np.clip(proba, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    return float(LogisticRegression(C=1e6).fit(logit, y).coef_[0, 0])


Puntuador = Callable[[BaseEstimator, pd.DataFrame, pd.Series], float]

PUNTUADORES: dict[str, Puntuador] = {
    "roc_auc": lambda e, X, y: float(roc_auc_score(y, _proba(e, X))),
    "pr_auc": lambda e, X, y: float(average_precision_score(y, _proba(e, X))),
    "brier": lambda e, X, y: float(brier_score_loss(y, _proba(e, X))),
    "pendiente_cal": lambda e, X, y: pendiente_calibracion(y.to_numpy(), _proba(e, X)),
    # calibración en lo grande: probabilidad media predicha menos tasa observada
    "sesgo_cal": lambda e, X, y: float(_proba(e, X).mean() - y.mean()),
}


@dataclass(frozen=True)
class Resultado:
    """Una fila por pliegue (25), en el mismo orden para todos los candidatos."""

    validacion: pd.DataFrame
    auc_train: np.ndarray

    def media(self, metrica: str) -> float:
        return float(self.validacion[metrica].mean())

    def desvio(self, metrica: str) -> float:
        return float(self.validacion[metrica].std(ddof=1))

    @property
    def brecha(self) -> float:
        """AUC en el pliegue de entrenamiento menos AUC en el de validación."""
        return float((self.auc_train - self.validacion["roc_auc"]).mean())


def evaluar(estimador: BaseEstimator, datos: Particion) -> Resultado:
    cv = cross_validate(
        estimador,
        datos.X_train,
        datos.y_train,
        cv=validacion_cruzada(),
        scoring=PUNTUADORES,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )
    validacion = pd.DataFrame({m: cv[f"test_{m}"] for m in PUNTUADORES})
    return Resultado(validacion=validacion, auc_train=np.asarray(cv["train_roc_auc"]))


@dataclass(frozen=True)
class Comparacion:
    delta: float
    """Diferencia media de ROC-AUC (candidato - referencia) sobre los mismos 25 pliegues."""
    t: float
    """t pareado corregido de Nadeau y Bengio: los pliegues comparten datos, el t ingenuo exagera."""
    p: float


def comparar(candidato: Resultado, referencia: Resultado, metrica: str = "roc_auc") -> Comparacion:
    d = (candidato.validacion[metrica] - referencia.validacion[metrica]).to_numpy()
    n = len(d)
    proporcion_test = 1 / (N_PLIEGUES - 1)  # n_test / n_train en cada pliegue
    var = d.var(ddof=1) * (1 / n + proporcion_test)
    t = float(d.mean() / np.sqrt(var)) if var > 0 else 0.0
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    return Comparacion(delta=float(d.mean()), t=t, p=p)


def piso_de_ruido(resultado: Resultado) -> float:
    """Error estándar de la AUC media: desvío entre pliegues / raíz del número de evaluaciones."""
    return resultado.desvio("roc_auc") / np.sqrt(N_EVALUACIONES)

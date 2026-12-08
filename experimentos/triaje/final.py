"""Chequeos de sobreajuste y evaluación sobre el 20 % de prueba: línea de base, c15, c17 y final (c18).

Uso:
    uv run python -m experimentos.triaje.final

1. Curvas de aprendizaje (AUC de entrenamiento y de validación según el tamaño del entrenamiento).
2. Umbrales de las bandas con predicciones fuera de pliegue sobre train (`train.umbrales`, los
   mismos 5 pliegues mezclados que train.py): amarillo = Youden, rojo = percentil 80 del riesgo.
3. Estabilidad: cuánto aporta cada dato al logit en cada uno de los 25 pliegues.
4. Prueba: ROC-AUC con IC 95 % bootstrap, PR-AUC, Brier, calibración, y con cada umbral recall,
   precisión y recall por sexo. Es la tercera mirada a la prueba: la primera eligió c15; sacar los
   indicadores (c17) y la FR (c18) se decidió con validación cruzada y por validez, no por la prueba.
5. Comprobación de la explicación: intercepto + aportes agrupados por dato = logit del modelo.

Escribe docs/img/triaje_curva_aprendizaje.png, docs/img/triaje_calibracion.png y
experimentos/triaje/resultados_final.json.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from typing import TypedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import learning_curve
from sklearn.pipeline import Pipeline

from tp_mod6.modelo import config
from tp_mod6.modelo.explicacion import explicar
from tp_mod6.modelo.pipeline_triaje import construir_pipeline_triaje
from tp_mod6.modelo.train import proba_fuera_de_pliegue, umbrales

from .candidatos import INDICADORES_C15, T14, construir_pipeline_base, pipeline_aditivo
from .protocolo import Particion, particion, pendiente_calibracion, validacion_cruzada

IMG = config.PROJECT_ROOT / "docs" / "img"
SALIDA = Path(__file__).with_name("resultados_final.json")
MODELOS: dict[str, Callable[[], Pipeline]] = {
    "base": construir_pipeline_base,
    "c15": lambda: pipeline_aditivo(T14, INDICADORES_C15, C=0.02, class_weight=None),
    "c17": lambda: pipeline_aditivo(T14, [], C=0.02, class_weight=None),
    "final": construir_pipeline_triaje,
}
NOMBRES = {
    "base": "Línea de base",
    "c15": "c15, con indicadores",
    "c17": "c17, con FR",
    "final": "Final (c18), sin FR",
}
COLORES = {"base": "#f47230", "c15": "#999999", "c17": "#9b6dd6", "final": "#257de0"}
TINTA = "#333333"
GRILLA = "#e5e5e5"
N_BOOTSTRAP = 2000


def _estilo(ax: plt.Axes) -> None:
    ax.grid(color=GRILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#999999")
    ax.tick_params(colors=TINTA)


def curvas_de_aprendizaje(datos: Particion) -> dict[str, dict[str, list[float]]]:
    tamanos = np.linspace(0.1, 1.0, 10)
    fig, ax = plt.subplots(figsize=(8, 6))
    salida: dict[str, dict[str, list[float]]] = {}
    for id_, construir in MODELOS.items():
        curva = learning_curve(
            construir(),
            datos.X_train,
            datos.y_train,
            train_sizes=tamanos,
            cv=validacion_cruzada(),
            scoring="roc_auc",
            n_jobs=-1,
        )
        n, tr, va = curva[0], curva[1], curva[2]  # el stub declara 5 valores; sin return_times son 3
        color = COLORES[id_]
        for puntajes, estilo, etiqueta in ((tr, "--", "entrenamiento"), (va, "-", "validación")):
            media, desvio = puntajes.mean(axis=1), puntajes.std(axis=1)
            ax.plot(n, media, estilo, color=color, linewidth=2, label=f"{NOMBRES[id_]}, {etiqueta}")
            ax.fill_between(n, media - desvio, media + desvio, color=color, alpha=0.12, linewidth=0)
        salida[id_] = {
            "n": [int(x) for x in n],
            "auc_train": [round(float(x), 4) for x in tr.mean(axis=1)],
            "auc_validacion": [round(float(x), 4) for x in va.mean(axis=1)],
            "desvio_validacion": [round(float(x), 4) for x in va.std(axis=1)],
        }
    ax.set_xlabel("Pacientes usados para entrenar", color=TINTA)
    ax.set_ylabel("ROC-AUC", color=TINTA)
    ax.set_title(
        "Curva de aprendizaje del triaje (validación cruzada 5x5, banda = ±1 desvío)",
        color=TINTA,
        fontsize=11,
    )
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    _estilo(ax)
    fig.tight_layout()
    fig.savefig(IMG / "triaje_curva_aprendizaje.png", dpi=150)
    plt.close(fig)
    return salida


def _tabla_calibracion(y: np.ndarray, proba: np.ndarray, n_grupos: int = 10) -> pd.DataFrame:
    deciles = pd.qcut(proba, n_grupos, labels=False, duplicates="drop")
    return (
        pd.DataFrame({"predicha": proba, "observada": y, "grupo": deciles})
        .groupby("grupo")
        .agg(predicha=("predicha", "mean"), observada=("observada", "mean"), n=("observada", "size"))
    )


def grafico_calibracion(
    y_cv: np.ndarray, oof: dict[str, np.ndarray], y_test: np.ndarray, test: dict[str, np.ndarray]
) -> None:
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    paneles = (
        ("Validación cruzada sobre entrenamiento", y_cv, oof),
        ("Prueba (20 %)", y_test, test),
    )
    for ax, (titulo, y, probas) in zip(ejes, paneles):
        ax.plot([0, 1], [0, 1], color="#999999", linewidth=1, linestyle=":", label="Calibración perfecta")
        for id_, proba in probas.items():
            t = _tabla_calibracion(y, proba)
            ax.plot(
                t["predicha"], t["observada"], "-o", color=COLORES[id_], linewidth=2, markersize=6,
                markeredgecolor="white", label=NOMBRES[id_],
            )
        ax.set_title(titulo, color=TINTA, fontsize=11)
        ax.set_xlabel("Probabilidad de muerte predicha (media por decil)", color=TINTA)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        _estilo(ax)
    ejes[0].set_ylabel("Proporción de muertes observada", color=TINTA)
    fig.tight_layout()
    fig.savefig(IMG / "triaje_calibracion.png", dpi=150)
    plt.close(fig)


def _columnas_por_dato(modelo: Pipeline) -> dict[str, list[int]]:
    """Columnas de la regresión logística que salen de cada dato o indicador `faltante_<dato>`."""
    primero = modelo[0]
    if isinstance(primero, ColumnTransformer):
        indices = primero.output_indices_.items()
        return {n: list(range(c.start, c.stop)) for n, c in indices if c.stop > c.start}
    assert isinstance(primero, SimpleImputer)  # la base: imputador con add_indicator=True
    datos = [str(c) for c in primero.feature_names_in_]
    indicadores = [f"faltante_{datos[i]}" for i in primero.indicator_.features_]
    return {n: [i] for i, n in enumerate([*datos, *indicadores])}


def estabilidad(datos: Particion) -> dict[str, dict[str, list[float]]]:
    """Por pliegue, el desvío del aporte de cada dato entre los pacientes: cuánto mueve el logit."""
    salida: dict[str, dict[str, list[float]]] = {}
    for id_, construir in MODELOS.items():
        pesos: dict[str, list[float]] = {}
        for idx_tr, _ in validacion_cruzada().split(datos.X_train, datos.y_train):
            X = datos.X_train.iloc[idx_tr]
            modelo = construir().fit(X, datos.y_train.iloc[idx_tr])
            Z = modelo[:-1].transform(X)
            coef = modelo.named_steps["clf"].coef_[0]
            for nombre, cols in _columnas_por_dato(modelo).items():
                pesos.setdefault(nombre, []).append(float((Z[:, cols] @ coef[cols]).std()))
        salida[id_] = {n: [round(float(np.mean(v)), 3), round(float(np.std(v)), 3)] for n, v in pesos.items()}
    return salida


def _ic_bootstrap(y: np.ndarray, probas: dict[str, np.ndarray]) -> dict[str, list[float]]:
    rng = np.random.default_rng(config.RANDOM_STATE)
    otros = [k for k in probas if k != "final"]
    muestras: dict[str, list[float]] = {k: [] for k in [*probas, *(f"final_menos_{k}" for k in otros)]}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs = {k: float(roc_auc_score(y[idx], p[idx])) for k, p in probas.items()}
        for k, v in aucs.items():
            muestras[k].append(v)
        for k in otros:
            muestras[f"final_menos_{k}"].append(aucs["final"] - aucs[k])
    return {k: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])] for k, v in muestras.items()}


class RecallSexo(TypedDict):
    n: int
    muertes: int
    recall: float


class ConUmbral(TypedDict):
    """Marcado = probabilidad >= `umbral`."""

    umbral: float
    recall: float
    precision: float
    marcados: int
    recall_por_sexo: dict[str, RecallSexo]


class MetricasTest(TypedDict):
    roc_auc: float
    pr_auc: float
    brier: float
    pendiente_calibracion: float
    sesgo_calibracion: float
    amarillo_o_rojo: ConUmbral
    """Con el umbral amarillo (Youden)."""
    rojo: ConUmbral
    """Con el umbral rojo (percentil 80)."""


def _con_umbral(X_test: pd.DataFrame, y: np.ndarray, proba: np.ndarray, umbral: float) -> ConUmbral:
    pred = (proba >= umbral).astype(int)
    por_sexo: dict[str, RecallSexo] = {}
    for valor, etiqueta in ((0.0, "mujer"), (1.0, "hombre")):
        m = (X_test["Gender"] == valor).to_numpy()
        por_sexo[etiqueta] = RecallSexo(
            n=int(m.sum()),
            muertes=int(y[m].sum()),
            recall=round(float(recall_score(y[m], pred[m])), 4),
        )
    return ConUmbral(
        umbral=umbral,
        recall=round(float(recall_score(y, pred)), 4),
        precision=round(float(precision_score(y, pred)), 4),
        marcados=int(pred.sum()),
        recall_por_sexo=por_sexo,
    )


def _metricas_test(
    X_test: pd.DataFrame, y: np.ndarray, proba: np.ndarray, umbral: tuple[float, float]
) -> MetricasTest:
    amarillo, rojo = umbral
    return MetricasTest(
        roc_auc=round(float(roc_auc_score(y, proba)), 4),
        pr_auc=round(float(average_precision_score(y, proba)), 4),
        brier=round(float(brier_score_loss(y, proba)), 4),
        pendiente_calibracion=round(pendiente_calibracion(y, proba), 3),
        sesgo_calibracion=round(float(proba.mean() - y.mean()), 4),
        amarillo_o_rojo=_con_umbral(X_test, y, proba, amarillo),
        rojo=_con_umbral(X_test, y, proba, rojo),
    )


def comprobar_explicacion(modelo: Pipeline, X: pd.DataFrame) -> float:
    """Máxima diferencia entre intercepto + aportes de `explicar()` y el logit del modelo."""
    logits = modelo.decision_function(X)
    maximo = 0.0
    for i in range(len(X)):
        e = explicar(modelo, X.iloc[[i]], config.MODEL_TO_UI, clase=1)
        maximo = max(maximo, abs(e.intercepto + sum(a.aporte for a in e.aportes) - logits[i]))
    return maximo


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    datos = particion()
    y_tr, y_te = datos.y_train.to_numpy(), datos.y_test.to_numpy()

    print("Curvas de aprendizaje...")
    curvas = curvas_de_aprendizaje(datos)
    print("Estabilidad de los aportes en los 25 pliegues...")
    estable = estabilidad(datos)

    oof: dict[str, np.ndarray] = {}
    corte: dict[str, tuple[float, float]] = {}
    for id_, construir in MODELOS.items():
        oof[id_] = proba_fuera_de_pliegue(construir(), datos.X_train, datos.y_train)
        corte[id_] = umbrales(y_tr, oof[id_])

    # --- prueba (tercera mirada, ver el docstring) -----------------------------------------
    modelos = {id_: c().fit(datos.X_train, y_tr) for id_, c in MODELOS.items()}
    test = {id_: m.predict_proba(datos.X_test)[:, 1] for id_, m in modelos.items()}
    metricas = {id_: _metricas_test(datos.X_test, y_te, test[id_], corte[id_]) for id_ in MODELOS}
    ic = _ic_bootstrap(y_te, test)
    resultados = {
        "test": metricas,
        "ic95_roc_auc_bootstrap": ic,
        "curvas_de_aprendizaje": curvas,
        "aporte_tipico_por_dato_media_desvio_25_pliegues": estable,
        "error_maximo_explicacion": comprobar_explicacion(modelos["final"], datos.X_test),
    }
    grafico_calibracion(y_tr, oof, y_te, test)
    SALIDA.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nPrueba: {len(y_te)} pacientes, {int(y_te.sum())} muertes")
    for id_ in MODELOS:
        r = metricas[id_]
        print(
            f"  {NOMBRES[id_]:<14} ROC-AUC {r['roc_auc']:.4f} [{ic[id_][0]:.3f}, {ic[id_][1]:.3f}]  "
            f"PR-AUC {r['pr_auc']:.4f}  Brier {r['brier']:.4f}  pendiente {r['pendiente_calibracion']:.2f}"
        )
        for banda, b in (("amarillo_o_rojo", r["amarillo_o_rojo"]), ("rojo", r["rojo"])):
            print(
                f"      {banda:<16} umbral {b['umbral']:.4f}  recall {b['recall']:.3f}  "
                f"precisión {b['precision']:.3f}  marcados {b['marcados']}  por sexo {b['recall_por_sexo']}"
            )
    for k in MODELOS:
        if k != "final":
            print(f"  Diferencia de ROC-AUC (final - {k}), IC 95 %: {ic[f'final_menos_{k}']}")
    print(f"  Error máximo de la explicación agrupada: {resultados['error_maximo_explicacion']:.2e}")
    for id_ in MODELOS:
        c = curvas[id_]
        print(
            f"  Curva {NOMBRES[id_]}: n {c['n'][0]}->{c['n'][-1]}  train {c['auc_train'][0]}->{c['auc_train'][-1]}  "
            f"validación {c['auc_validacion'][0]}->{c['auc_validacion'][-1]}"
        )
    print(f"\nEscrito: {SALIDA.name}, {IMG / 'triaje_curva_aprendizaje.png'}, {IMG / 'triaje_calibracion.png'}")


if __name__ == "__main__":
    main()

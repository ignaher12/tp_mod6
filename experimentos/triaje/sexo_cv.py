"""Recall y ROC-AUC por sexo con predicciones fuera de pliegue sobre train (sin tocar la prueba).

Uso:
    uv run python -m experimentos.triaje.sexo_cv

Cinco validaciones cruzadas de 5 pliegues mezclados con semillas distintas; en cada una los dos
umbrales salen de las mismas predicciones, como en train.py: amarillo = Youden, rojo = percentil 80.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from tp_mod6.modelo.train import umbrales

from .final import MODELOS, NOMBRES
from .protocolo import particion

SEXOS = ((0.0, "mujer"), (1.0, "hombre"))


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    datos = particion()
    y = datos.y_train.to_numpy()
    sexo = datos.X_train["Gender"].to_numpy()
    print(f"{'modelo':<22}{'sexo':<8}{'recall amarillo o rojo':>24}{'recall rojo':>16}{'ROC-AUC':>10}")
    for id_, construir in MODELOS.items():
        amarillo: dict[str, list[float]] = {s: [] for _, s in SEXOS}
        rojo: dict[str, list[float]] = {s: [] for _, s in SEXOS}
        auc: dict[str, list[float]] = {s: [] for _, s in SEXOS}
        for semilla in range(5):
            cv = StratifiedKFold(5, shuffle=True, random_state=semilla)
            p = cross_val_predict(construir(), datos.X_train, y, cv=cv, method="predict_proba")[:, 1]
            corte_amarillo, corte_rojo = umbrales(y, p)
            for valor, etiqueta in SEXOS:
                m = sexo == valor
                amarillo[etiqueta].append(float(recall_score(y[m], p[m] >= corte_amarillo)))
                rojo[etiqueta].append(float(recall_score(y[m], p[m] >= corte_rojo)))
                auc[etiqueta].append(float(roc_auc_score(y[m], p[m])))
        for _, etiqueta in SEXOS:
            a, r = np.asarray(amarillo[etiqueta]), np.asarray(rojo[etiqueta])
            print(
                f"{NOMBRES[id_]:<22}{etiqueta:<8}{a.mean():>17.3f}±{a.std():.3f}"
                f"{r.mean():>9.3f}±{r.std():.3f}{np.mean(auc[etiqueta]):>10.3f}"
            )


if __name__ == "__main__":
    main()

"""Recall y ROC-AUC por sexo con predicciones fuera de pliegue sobre train (sin tocar la prueba).

Uso:
    uv run python -m experimentos.triaje.sexo_cv

Cinco validaciones cruzadas de 5 pliegues con semillas distintas; en cada una el umbral de Youden
sale de las mismas predicciones, como en train.py.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .final import MODELOS, NOMBRES
from .protocolo import particion


def main() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    datos = particion()
    y = datos.y_train.to_numpy()
    sexo = datos.X_train["Gender"].to_numpy()
    print(f"{'modelo':<15}{'sexo':<8}{'recall (media±desvío)':>24}{'ROC-AUC':>10}")
    for id_, construir in MODELOS.items():
        recall: dict[str, list[float]] = {"mujer": [], "hombre": []}
        auc: dict[str, list[float]] = {"mujer": [], "hombre": []}
        for semilla in range(5):
            cv = StratifiedKFold(5, shuffle=True, random_state=semilla)
            p = cross_val_predict(construir(), datos.X_train, y, cv=cv, method="predict_proba")[:, 1]
            fpr, tpr, thr = roc_curve(y, p)
            umbral = thr[int(np.argmax(tpr - fpr))]
            for valor, etiqueta in ((0.0, "mujer"), (1.0, "hombre")):
                m = sexo == valor
                recall[etiqueta].append(float(recall_score(y[m], p[m] >= umbral)))
                auc[etiqueta].append(float(roc_auc_score(y[m], p[m])))
        for etiqueta in recall:
            r = np.asarray(recall[etiqueta])
            print(
                f"{NOMBRES[id_]:<15}{etiqueta:<8}{r.mean():>17.3f}±{r.std():.3f}"
                f"{np.mean(auc[etiqueta]):>12.3f}"
            )


if __name__ == "__main__":
    main()

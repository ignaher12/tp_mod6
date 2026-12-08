"""Genera los graficos de evaluacion del informe en docs/img/.

Uso:
    uv run python scripts/graficos_eval.py

Reusa los mismos splits (random_state fijo) y los modelos de artefactos/.
"""

from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from tp_mod6.modelo import config as tcfg
from tp_mod6.modelo.data import cargar_datos
from tp_mod6.modelo.diagnostico import config as dcfg
from tp_mod6.modelo.train import MetaTriaje

IMG = tcfg.PROJECT_ROOT / "docs" / "img"
IMG.mkdir(parents=True, exist_ok=True)

ACCENT = "#0d9488"
INK = "#13212e"
plt.rcParams.update({
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#aab4bd",
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "figure.dpi": 140,
})


def heatmap(
    cm: np.ndarray, labels: list[str], titulo: str, archivo: str,
    xlab: str = "Predicho", ylab: str = "Real",
) -> None:
    n = len(labels)
    fig, ax = plt.subplots(figsize=(0.9 * n + 2.2, 0.9 * n + 1.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), labels, rotation=20, ha="right")
    ax.set_yticks(range(n), labels)
    vmax = cm.max()
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > vmax * 0.6 else INK, fontweight="bold")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(IMG / archivo, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # ---------------- Triaje ----------------
    X, y = cargar_datos()
    _, Xte, _, yte = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=tcfg.RANDOM_STATE
    )
    tri = joblib.load(tcfg.MODEL_PATH)
    proba = tri.predict_proba(Xte)[:, 1]
    thr = MetaTriaje.model_validate_json(tcfg.META_PATH.read_bytes()).umbral_rojo
    auc = roc_auc_score(yte, proba)

    # ROC
    fpr, tpr, _ = roc_curve(yte, proba)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(fpr, tpr, color=ACCENT, lw=2.2, label=f"LogReg (AUC = {auc:.2f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#9aa6ae", lw=1)
    ax.set_xlabel("1 - especificidad (falsos positivos)")
    ax.set_ylabel("Sensibilidad (recall de 'fallece')")
    ax.set_title("Triaje · curva ROC")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(IMG / "triaje_roc.png", bbox_inches="tight")
    plt.close(fig)

    # Matriz de confusion con el umbral rojo: "marcado" = banda ROJO
    pred = (proba >= thr).astype(int)
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    heatmap(cm, ["Sobrevive", "Fallece"],
            f"Triaje · matriz de confusión (ROJO desde {thr:.2f})", "triaje_confusion.png")

    # ---------------- Diagnostico ----------------
    df = pd.read_csv(dcfg.DATASET_PATH)
    Xd, yd = df[dcfg.MODEL_FEATURES], df[dcfg.TARGET]
    _, Xdte, _, ydte = train_test_split(
        Xd, yd, test_size=0.2, stratify=yd, random_state=dcfg.RANDOM_STATE
    )
    dia = joblib.load(dcfg.MODEL_PATH)
    predd = dia.predict(Xdte)
    clases = dcfg.CLASES
    cortos = ["Ninguna", "Neumonía", "Insuf.\ncardíaca", "ACV"]

    cmd = confusion_matrix(ydte, predd, labels=clases)
    heatmap(cmd, [c.replace("\n", " ") for c in cortos],
            "Diagnóstico · matriz de confusión", "diagnostico_confusion.png")

    # Recall por clase
    # sin `average` devuelve un arreglo por clase; sklearn lo declara como float | arreglo
    rec = np.asarray(recall_score(ydte, predd, labels=clases, average=None))
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    pos = np.arange(len(clases))
    ax.bar(pos, rec, color=ACCENT, width=0.62)
    for i, v in enumerate(rec):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(pos, [c.replace("\n", " ") for c in cortos])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall")
    ax.set_title("Diagnóstico · recall por clase")
    fig.tight_layout()
    fig.savefig(IMG / "diagnostico_recall.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Gráficos generados en {IMG}:")
    for p in sorted(IMG.glob("*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()

"""Tabla de métricas de los candidatos, con validación cruzada repetida sobre el 80 % de entrenamiento.

Uso (desde la raíz del proyecto):
    uv run python -m experimentos.triaje.ejecutar            # todos los candidatos
    uv run python -m experimentos.triaje.ejecutar base c3    # algunos (más sus padres)

Cada candidato se compara con su padre y con la base sobre los mismos 25 pliegues.
"""

from __future__ import annotations

import sys
import time
import warnings

from .candidatos import CANDIDATOS, por_id
from .protocolo import N_EVALUACIONES, Resultado, comparar, evaluar, particion, piso_de_ruido


def _con_ancestros(ids: list[str]) -> list[str]:
    elegidos: set[str] = {"base"}
    for id_ in ids:
        actual: str | None = id_
        while actual is not None:
            elegidos.add(actual)
            actual = por_id(actual).padre
    return [c.id for c in CANDIDATOS if c.id in elegidos]


def main(argv: list[str]) -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    ids = _con_ancestros(argv) if argv else [c.id for c in CANDIDATOS]
    datos = particion()
    print(
        f"Entrenamiento: {len(datos.X_train)} pacientes, {int(datos.y_train.sum())} muertes. "
        f"Validación cruzada estratificada 5x5 ({N_EVALUACIONES} evaluaciones, mismos pliegues)."
    )
    resultados: dict[str, Resultado] = {}
    for id_ in ids:
        inicio = time.perf_counter()
        resultados[id_] = evaluar(por_id(id_).construir(), datos)
        print(f"  {id_}: {time.perf_counter() - inicio:.1f} s", file=sys.stderr)

    base = resultados["base"]
    print(f"Piso de ruido de la base (desvío/raíz(25)): {piso_de_ruido(base):.4f}\n")
    encabezado = (
        f"{'id':<22}{'padre':<16}{'ROC-AUC':>15}{'Δpadre':>8}{'t':>6}{'p':>7}{'Δbase':>8}"
        f"{'PR-AUC':>8}{'Brier':>8}{'pend':>6}{'sesgo':>7}{'AUCtr':>7}{'brecha':>7}"
    )
    print(encabezado)
    print("-" * len(encabezado))
    for id_, r in resultados.items():
        cand = por_id(id_)
        padre = cand.padre if cand.padre in resultados else None
        vs_padre = comparar(r, resultados[padre]) if padre else None
        vs_base = comparar(r, base)
        print(
            f"{id_:<22}{padre or '-':<16}"
            f"{r.media('roc_auc'):>9.4f}±{r.desvio('roc_auc'):.3f}"
            + (
                f"{vs_padre.delta:>+8.4f}{vs_padre.t:>6.2f}{vs_padre.p:>7.3f}"
                if vs_padre
                else f"{'':>21}"
            )
            + f"{vs_base.delta:>+8.4f}{r.media('pr_auc'):>8.4f}{r.media('brier'):>8.4f}"
            f"{r.media('pendiente_cal'):>6.2f}{r.media('sesgo_cal'):>+7.3f}"
            f"{r.auc_train.mean():>7.4f}{r.brecha:>7.4f}"
        )


if __name__ == "__main__":
    main(sys.argv[1:])

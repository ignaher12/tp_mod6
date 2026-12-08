"""Benchmark de la salida de los modelos (evaluacion del enunciado).

Define >=5 casos (tipico, dato faltante, evidencia insuficiente, restriccion
incumplida y un caso extra) y, para cada uno, registra la entrada, el resultado
esperado, la salida observada y el resultado de la validacion.

Uso:
    uv run python -m tp_mod6.modelo.benchmark
Genera docs/benchmark_resultados.md y lo imprime por consola.
Los mismos casos se verifican de forma automatica en tests/test_benchmark.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

from pydantic import BaseModel, ValidationError

from tp_mod6.contratos import CampoVital, DatoFueraDeRango, SignosVitales

from . import config
from .diagnostico import config as dcfg
from .diagnostico.train import MetricasDiagnostico
from .train import MetricasTriaje
from .diagnostico.predictor import predecir_diagnostico
from .predictor import predecir_riesgo


class Resultado(TypedDict):
    banda: str
    prioridad: int
    prob: float
    valido: bool
    faltantes: list[CampoVital]
    fuera: list[DatoFueraDeRango]
    dx_top: str
    confianza: float


def evaluar(entrada: SignosVitales) -> Resultado:
    """Corre ambos modelos y devuelve una vista tipada de su salida."""
    t = predecir_riesgo(entrada)
    d = predecir_diagnostico(entrada)
    return Resultado(
        banda=t.banda,
        prioridad=t.prioridad,
        prob=t.probabilidad,
        valido=t.valido,
        faltantes=t.features_faltantes,
        fuera=t.fuera_de_rango,
        dx_top=d.prediccion.nombre,
        confianza=d.confianza,
    )


@dataclass(frozen=True)
class Caso:
    id: str
    categoria: str
    entrada: SignosVitales
    esperado: str
    check: Callable[[Resultado], bool]


# Paciente base (neumonia grave) reutilizado en varios casos
_GRAVE = SignosVitales(
    edad=82, sexo=1, frecuencia_cardiaca=125, temperatura=39.1,
    frecuencia_respiratoria=32, saturacion_o2=88, presion_sistolica=88,
    presion_diastolica=52, glasgow=13, glucemia=184, peso=70,
)

CASOS: list[Caso] = [
    Caso(
        id="tipico",
        categoria="Caso típico",
        entrada=_GRAVE,
        esperado="Triaje ROJO (alta prioridad) y orientación = Neumonía",
        check=lambda r: r["banda"] == "ROJO" and r["dx_top"] == "Neumonía",
    ),
    Caso(
        id="dato_faltante",
        categoria="Dato faltante",
        # mismo paciente pero sin SpO2 ni glucemia
        entrada=_GRAVE.model_copy(update={"saturacion_o2": None, "glucemia": None}),
        esperado="Devuelve predicción e informa los datos faltantes (SpO2 y glucemia)",
        check=lambda r: (
            "saturacion_o2" in r["faltantes"]
            and "glucemia" in r["faltantes"]
            and r["valido"] and 0.0 <= r["prob"] <= 1.0
        ),
    ),
    Caso(
        id="evidencia_insuficiente",
        categoria="Evidencia insuficiente (análogo del modelo)",
        entrada=SignosVitales(
            edad=29, sexo=0, frecuencia_cardiaca=72, temperatura=36.7,
            frecuencia_respiratoria=15, saturacion_o2=99, presion_sistolica=120,
            presion_diastolica=78, glasgow=15, glucemia=92, peso=64,
        ),
        esperado="Sin orientación específica (predice 'Ninguna') y triaje VERDE",
        check=lambda r: r["dx_top"].startswith("Ninguna") and r["banda"] == "VERDE",
    ),
    Caso(
        id="restriccion_incumplida",
        categoria="Restricción incumplida",
        entrada=_GRAVE.model_copy(update={"temperatura": 65}),  # fuera de rango fisiológico
        esperado="valido=False y 'temperatura' listada en fuera_de_rango",
        check=lambda r: (not r["valido"])
        and any(d.campo == "temperatura" for d in r["fuera"]),
    ),
    Caso(
        id="discriminacion_acv",
        categoria="Caso adicional · discriminación de condición",
        entrada=SignosVitales(
            edad=77, sexo=1, frecuencia_cardiaca=92, temperatura=36.8,
            frecuencia_respiratoria=20, saturacion_o2=95, presion_sistolica=198,
            presion_diastolica=112, glasgow=9, glucemia=160, peso=78,
        ),
        esperado="HTA severa + conciencia reducida → orientación = ACV",
        check=lambda r: "ACV" in r["dx_top"],
    ),
]


def _resumen_entrada(e: SignosVitales) -> str:
    orden: list[tuple[CampoVital, str]] = [
        ("edad", ""), ("frecuencia_cardiaca", "lpm"), ("temperatura", "°C"),
        ("frecuencia_respiratoria", "rpm"), ("saturacion_o2", "%"),
        ("presion_sistolica", "sis"), ("glasgow", "GCS"), ("glucemia", "mg/dL"),
    ]
    valores = e.valores()
    partes = [f"{v:g}{u}" for k, u in orden if (v := valores[k]) is not None]
    return ", ".join(partes)


def _observado(r: Resultado) -> str:
    out = f"triaje={r['prob'] * 100:.0f}% {r['banda']}, dx={r['dx_top']} ({r['confianza'] * 100:.0f}%)"
    if r["faltantes"]:
        out += f", faltan={r['faltantes']}"
    if r["fuera"]:
        fuera = [f"{d.campo}={d.valor:g} (rango {d.minimo:g}-{d.maximo:g})" for d in r["fuera"]]
        out += f", valido={r['valido']}, fuera={fuera}"
    return out


class Fila(BaseModel):
    """Un renglón del reporte del benchmark."""

    id: str
    categoria: str
    entrada: str
    esperado: str
    observado: str
    resultado: Literal["PASS", "FAIL"]


def correr() -> list[Fila]:
    filas: list[Fila] = []
    for c in CASOS:
        r = evaluar(c.entrada)
        filas.append(Fila(
            id=c.id, categoria=c.categoria,
            entrada=_resumen_entrada(c.entrada),
            esperado=c.esperado, observado=_observado(r),
            resultado="PASS" if c.check(r) else "FAIL",
        ))
    return filas


def _metricas_resumen() -> str:
    lineas: list[str] = []
    try:
        m = MetricasTriaje.model_validate_json(config.METRICS_PATH.read_bytes())
        lr = m.logistic_regression
        lineas.append(
            f"- **Triaje** (test): ROC-AUC {lr.umbral_rojo.roc_auc}, "
            f"recall(fallece) en ROJO {lr.umbral_rojo.recall_fallece} y en AMARILLO o ROJO "
            f"{lr.umbral_amarillo.recall_fallece}, mortalidad base {m.dataset.tasa_mortalidad}"
        )
    except (OSError, ValidationError):
        lineas.append("- Triaje: métricas no disponibles (entrenar el modelo).")
    try:
        md = MetricasDiagnostico.model_validate_json(dcfg.METRICS_PATH.read_bytes())
        d = md.logistic_regression
        lineas.append(
            f"- **Diagnóstico** (test): accuracy {d.accuracy}, "
            f"f1-macro {d.f1_macro}, AUC-ovr {d.roc_auc_ovr_macro}"
        )
    except (OSError, ValidationError):
        lineas.append("- Diagnóstico: métricas no disponibles (entrenar el modelo).")
    return "\n".join(lineas)


def _markdown(filas: list[Fila]) -> str:
    total = len(filas)
    ok = sum(1 for f in filas if f.resultado == "PASS")
    out = ["# Benchmark de la salida de los modelos", ""]
    out.append(f"Resultado: **{ok}/{total} casos PASS**.")
    out.append("")
    out.append("## Modelo sobre datos de evaluación")
    out.append(_metricas_resumen())
    out.append("")
    out.append("## Casos de validación")
    out.append("")
    out.append("| Caso | Categoría | Entrada | Esperado | Observado | Resultado |")
    out.append("|---|---|---|---|---|---|")
    for f in filas:
        out.append(
            f"| {f.id} | {f.categoria} | {f.entrada} | "
            f"{f.esperado} | {f.observado} | **{f.resultado}** |"
        )
    out.append("")
    out.append(
        "> La verificación es automática (aserciones sobre la salida de "
        "`predecir_riesgo` y `predecir_diagnostico`). Se reejecuta con "
        "`uv run pytest` o `uv run python -m tp_mod6.modelo.benchmark`."
    )
    out.append("")
    return "\n".join(out)


def main() -> None:
    filas = correr()
    md = _markdown(filas)
    doc = config.PROJECT_ROOT / "docs" / "benchmark_resultados.md"
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text(md, encoding="utf-8")

    ok = sum(1 for f in filas if f.resultado == "PASS")
    print(f"Benchmark: {ok}/{len(filas)} PASS\n")
    for f in filas:
        print(f"[{f.resultado}] {f.categoria}")
        print(f"       esperado : {f.esperado}")
        print(f"       observado: {f.observado}")
    print(f"\nReporte escrito en {doc}")


if __name__ == "__main__":
    main()

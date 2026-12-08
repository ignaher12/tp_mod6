"""Servidor de demostracion: sirve el front HTML y expone los modelos reales.

El HTML (demo/triaje.html) consume este backend por fetch, asi la inferencia
corre sobre los pipelines de scikit-learn entrenados (unica fuente de verdad;
sin logica de modelo duplicada en JavaScript).

Levantar:
    uv run python demo/server.py
Luego abrir:  http://127.0.0.1:8000        (la sala de triaje)
Docs API:     http://127.0.0.1:8000/docs   (Swagger interactivo)
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from tp_mod6.modelo import predecir_diagnostico, predecir_riesgo
from tp_mod6.contratos import Diagnostico

DEMO_DIR = Path(__file__).resolve().parent

NOTA_DIAGNOSTICO = (
    "Orientacion diagnostica (modelo sintetico, POC). No es un "
    "diagnostico; requiere revision del medico."
)

# etiqueta corta para la UI
CLASE_CORTA = {
    Diagnostico.NEUMONIA.value: "Neumonía",
    Diagnostico.INSUFICIENCIA_CARDIACA.value: "Insuf. cardíaca",
    Diagnostico.ACV.value: "ACV",
    Diagnostico.NINGUNA.value: "Ninguna",
}

app = FastAPI(
    title="Sala de Triaje · API",
    description="Ejecuta el modelo de triaje (riesgo de mortalidad) y el de "
    "orientación diagnóstica sobre los datos del paciente. Demo académica.",
    version="1.0.0",
)


class Paciente(BaseModel):
    """Datos del paciente al momento de la consulta (claves amigables)."""

    edad: float | None = None
    sexo: float | None = None
    frecuencia_cardiaca: float | None = None
    temperatura: float | None = None
    frecuencia_respiratoria: float | None = None
    saturacion_o2: float | None = None
    presion_sistolica: float | None = None
    presion_diastolica: float | None = None
    glasgow: float | None = None
    glucemia: float | None = None
    peso: float | None = None


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(DEMO_DIR / "triaje.html")


@app.post("/api/predecir")
def predecir(p: Paciente) -> dict[str, object]:
    """Devuelve triaje (banda + prioridad) y ranking diagnóstico del paciente."""
    datos = {k: v for k, v in p.model_dump().items() if v is not None}

    t = predecir_riesgo(datos)
    d = predecir_diagnostico(datos)

    ranking = sorted(
        (
            {
                "clase": clase.value,
                "corto": CLASE_CORTA[clase.value],
                "nombre": clase.nombre,
                "p": prob,
            }
            for clase, prob in d.probabilidades.items()
        ),
        key=lambda r: r["p"],
        reverse=True,
    )

    return {
        "triage": {
            "probabilidad": t["probabilidad"],
            "banda": t["banda"],
            "prioridad": t["prioridad"],
            "features_faltantes": t["features_faltantes"],
            "fuera_de_rango": t["fuera_de_rango"],
            "valido": t["valido"],
        },
        "diagnostico": {
            "prediccion": d.prediccion.nombre,
            "confianza": d.confianza,
            "ranking": ranking,
            "nota": NOTA_DIAGNOSTICO,
        },
    }


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()

"""Servidor de demostracion: sirve el front HTML y expone los modelos reales.

El HTML (demo/triaje.html) consume este backend por fetch, asi la inferencia
corre sobre los pipelines de scikit-learn entrenados (unica fuente de verdad;
sin logica de modelo duplicada en JavaScript). Tambien busca los antecedentes
del paciente con el RAG, que necesita Ollama corriendo.

Levantar:
    uv run python demo/server.py
Luego abrir:  http://127.0.0.1:8000        (la sala de triaje)
Docs API:     http://127.0.0.1:8000/docs   (Swagger interactivo)
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from tp_mod6.contratos import Diagnostico, FormularioPaciente
from tp_mod6.modelo import predecir_diagnostico, predecir_riesgo
from tp_mod6.rag.busqueda import Fuente, buscar_antecedentes, crear_indice
from tp_mod6.rag.datos import cargar_notas, cargar_pacientes

DEMO_DIR = Path(__file__).resolve().parent

# Provisorio: en los casos de prueba, con k=4, las notas relevantes sacan >= 0,370
# y las irrelevantes <= 0,330. Se revisa al diseñar el agente.
PUNTAJE_MINIMO = 0.35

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

INDICE = crear_indice(cargar_notas())

app = FastAPI(
    title="Sala de Triaje · API",
    description="Ejecuta el modelo de triaje (riesgo de mortalidad) y el de "
    "orientación diagnóstica sobre los datos del paciente, y busca sus "
    "antecedentes en el historial de notas clínicas. Demo académica.",
    version="1.0.0",
)


def _nombre_fuente(fuente: Fuente) -> str:
    if isinstance(fuente, Diagnostico):
        return fuente.nombre
    return "Motivo de consulta"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(DEMO_DIR / "triaje.html")


@app.get("/api/pacientes")
def pacientes() -> list[FormularioPaciente]:
    """Los pacientes de prueba (data/pacientes.json)."""
    return cargar_pacientes()


@app.post("/api/predecir")
def predecir(form: FormularioPaciente) -> dict[str, object]:
    """Devuelve triaje (banda + prioridad), ranking diagnóstico y antecedentes."""
    datos = form.datos_modelo()

    t = predecir_riesgo(datos)
    d = predecir_diagnostico(datos)
    recuperadas = buscar_antecedentes(
        INDICE,
        form.id_paciente,
        form.motivo_consulta,
        d.diagnosticos_a_buscar(),
        puntaje_minimo=PUNTAJE_MINIMO,
    )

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
        "antecedentes": [
            {
                "id_nota": r.nota.id_nota,
                "fecha": r.nota.fecha.isoformat(),
                "diagnostico": r.nota.diagnostico,
                "texto": r.nota.texto,
                "puntaje": r.puntaje,
                "encontrada_por": [_nombre_fuente(f) for f in r.encontrada_por],
            }
            for r in recuperadas
        ],
    }


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


if __name__ == "__main__":
    main()

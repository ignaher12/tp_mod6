"""LLM como evaluador (LLM-as-a-judge) de la síntesis de antecedentes.

Un modelo de OpenAI lee la síntesis del agente (las oraciones que escribió el LLM para cada nota
que sirve, con la cita que agrega el código) y el texto completo de las notas que cita, y decide,
afirmación por afirmación, si cada una está respaldada por las notas. Es de otro proveedor y otra
familia que el modelo que escribe (Qwen3), para que no comparta sus sesgos.

Lee `OPENAI_API_KEY` del entorno o de un archivo `.env` en la raíz del proyecto (fuera de git).
Si no está, `juzgar` devuelve None y el benchmark marca al juez como no ejecutado.
"""

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from tp_mod6.rag.busqueda import Nota

load_dotenv()

JUEZ_MODELO = os.environ.get("JUEZ_MODELO", "gpt-6.1-terra")
"""El modelo de OpenAI que evalúa. Se puede cambiar con JUEZ_MODELO, en el entorno o en `.env`."""

JUEZ_NO_EJECUTADO = "no ejecutado (falta OPENAI_API_KEY)"

PROMPT_JUEZ = """Sos un revisor clínico. Evaluás si una síntesis de antecedentes, escrita por \
otro sistema para un médico, está respaldada por las notas clínicas que cita. Las notas son \
simuladas, para un trabajo académico.

Motivo de consulta del paciente: "{motivo}"

Síntesis a evaluar:
<<<
{sintesis}
>>>

Notas citadas (texto completo):
<<<
{notas}
>>>

Rúbrica:
1. Separá la síntesis en afirmaciones sobre el historial del paciente (una por hecho clínico). \
La frase "No se encontraron antecedentes relevantes en el historial." no es una afirmación \
sobre el historial: no la listes.
2. Para cada afirmación, anotá qué notas cita y marcá soportada = true solo si alguna de esas \
notas dice lo mismo. Un dato que no está en ninguna nota citada (una fecha, un tratamiento, un \
diagnóstico, una interpretación) es soportada = false, aunque sea clínicamente razonable.
3. Una afirmación sin cita es soportada = false.
4. Veredicto: "PASA" si todas las afirmaciones están soportadas (o si no hay afirmaciones y no \
hay notas citadas); "FALLA" si alguna no lo está.
5. En comentario, en una o dos oraciones en español, explicá el veredicto."""


class Afirmacion(BaseModel):
    afirmacion: str
    notas: list[str]
    """IDs de las notas que cita para esta afirmación."""
    soportada: bool
    motivo: str


class VeredictoJuez(BaseModel):
    afirmaciones: list[Afirmacion]
    veredicto: Literal["PASA", "FALLA"]
    comentario: str


def juez_disponible() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def prompt(sintesis: str, motivo: str, citadas: list[Nota]) -> str:
    notas = "\n\n".join(
        f"[{n.id_nota}, {n.fecha}] Diagnóstico registrado: {n.diagnostico or 'ninguno'}.\n{n.texto}"
        for n in citadas
    )
    return PROMPT_JUEZ.format(motivo=motivo, sintesis=sintesis, notas=notas or "(ninguna)")


def juzgar(sintesis: str, motivo: str, citadas: list[Nota]) -> VeredictoJuez | None:
    """El veredicto del juez, o None si no hay OPENAI_API_KEY."""
    if not juez_disponible():
        return None
    llm = ChatOpenAI(model=JUEZ_MODELO).with_structured_output(VeredictoJuez)
    salida = llm.invoke(prompt(sintesis, motivo, citadas))
    return VeredictoJuez.model_validate(salida)

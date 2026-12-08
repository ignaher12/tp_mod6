"""Índice de notas clínicas y búsqueda de antecedentes de un paciente.

La búsqueda puede usar el motivo de consulta, los diagnósticos posibles, o ambos.
Así se puede evaluar cada fuente por separado y combinadas.
"""

from datetime import date
from typing import Literal, override

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from pydantic import BaseModel

from tp_mod6.contratos import Diagnostico
from tp_mod6.rag.consultas import texto_busqueda

MODELO_EMBEDDINGS = "qwen3-embedding:4b"
INSTRUCCION_BUSQUEDA = (
    "Dada la consulta de un paciente, recuperar las notas clínicas de su historial "
    "relevantes para la consulta"
)

PUNTAJE_MINIMO = 0.35
"""Puntaje desde el cual una nota cuenta como antecedente. Lo usan la demo y la evaluación.

Provisorio: en los casos de prueba, con k=4, las notas relevantes sacan >= 0,370 y las
irrelevantes <= 0,330. Se revisa al diseñar el agente.
"""

type Fuente = Literal["motivo_consulta"] | Diagnostico
"""Qué búsqueda encontró una nota: el motivo de consulta o un diagnóstico."""


class Nota(BaseModel):
    id_nota: str
    id_paciente: str
    fecha: date
    texto: str
    diagnostico: str | None = None
    """Diagnóstico que registró el médico en esa visita, en texto libre."""

    def texto_indexado(self) -> str:
        """Texto con el que se calcula el embedding: la nota más su diagnóstico, si tiene."""
        if self.diagnostico is None:
            return self.texto
        return f"{self.texto}\nDiagnóstico: {self.diagnostico}"


class NotaRecuperada(BaseModel):
    nota: Nota
    puntaje: float
    """Similitud coseno con la consulta. Si varias búsquedas la encontraron, la más alta."""
    encontrada_por: list[Fuente]


class _EmbeddingsQwen(OllamaEmbeddings):
    """Qwen3-Embedding espera que la consulta lleve una instrucción con la tarea.

    Las notas se indexan sin prefijo.
    """

    @override
    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"Instruct: {INSTRUCCION_BUSQUEDA}\nQuery: {text}")


def crear_indice(notas: list[Nota]) -> InMemoryVectorStore:
    """Calcula el embedding de cada nota y las guarda en un índice en memoria."""
    indice = InMemoryVectorStore(_EmbeddingsQwen(model=MODELO_EMBEDDINGS))
    indice.add_documents(
        [Document(page_content=n.texto_indexado(), metadata=n.model_dump()) for n in notas],
        ids=[n.id_nota for n in notas],
    )
    return indice


def buscar_antecedentes(
    indice: InMemoryVectorStore,
    id_paciente: str,
    motivo_consulta: str | None = None,
    diagnosticos: list[Diagnostico] | None = None,
    k: int = 4,
    puntaje_minimo: float = 0.0,
) -> list[NotaRecuperada]:
    """Busca notas del paciente relevantes para el motivo de consulta y/o los diagnósticos.

    Hace una búsqueda por el motivo de consulta (si se pasa) y una por cada diagnóstico,
    siempre solo entre las notas del paciente. Junta los resultados sin repetir notas y
    los ordena de mayor a menor puntaje.
    """
    consultas: list[tuple[Fuente, str]] = []
    if motivo_consulta is not None:
        consultas.append(("motivo_consulta", motivo_consulta))
    for diagnostico in diagnosticos or []:
        texto = texto_busqueda(diagnostico)
        if texto is not None:
            consultas.append((diagnostico, texto))

    def es_del_paciente(doc: Document) -> bool:
        return doc.metadata["id_paciente"] == id_paciente

    encontradas: dict[str, NotaRecuperada] = {}
    for fuente, consulta in consultas:
        resultados = indice.similarity_search_with_score(
            consulta, k=k, filter=es_del_paciente
        )
        for doc, puntaje in resultados:
            if puntaje < puntaje_minimo:
                continue
            nota = Nota.model_validate(doc.metadata)
            previa = encontradas.get(nota.id_nota)
            if previa is None:
                encontradas[nota.id_nota] = NotaRecuperada(
                    nota=nota, puntaje=puntaje, encontrada_por=[fuente]
                )
            else:
                previa.puntaje = max(previa.puntaje, puntaje)
                previa.encontrada_por.append(fuente)

    return sorted(encontradas.values(), key=lambda r: r.puntaje, reverse=True)

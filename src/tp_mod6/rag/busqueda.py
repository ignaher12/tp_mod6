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


class NotaPuntuada(BaseModel):
    """Una nota del historial del paciente, con su puntaje aunque no haya quedado como antecedente."""

    nota: Nota
    puntaje: float
    usada: bool
    """True si `buscar_antecedentes` la devolvió como antecedente."""
    encontrada_por: list[Fuente]
    """Qué búsquedas la devolvieron. Vacía si no se usó."""
    descarte: str | None
    """Por qué no se usó. None si se usó."""


class Consulta(BaseModel):
    fuente: Fuente
    texto: str
    """El texto con que se calcula el embedding de la consulta."""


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


def consultas(
    motivo_consulta: str | None, diagnosticos: list[Diagnostico] | None
) -> list[Consulta]:
    """Las búsquedas que hace `buscar_antecedentes`: el motivo, si hay, y una por diagnóstico."""
    resultado: list[Consulta] = []
    if motivo_consulta is not None:
        resultado.append(Consulta(fuente="motivo_consulta", texto=motivo_consulta))
    for diagnostico in diagnosticos or []:
        texto = texto_busqueda(diagnostico)
        if texto is not None:
            resultado.append(Consulta(fuente=diagnostico, texto=texto))
    return resultado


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
    def es_del_paciente(doc: Document) -> bool:
        return doc.metadata["id_paciente"] == id_paciente

    encontradas: dict[str, NotaRecuperada] = {}
    for consulta in consultas(motivo_consulta, diagnosticos):
        fuente = consulta.fuente
        resultados = indice.similarity_search_with_score(
            consulta.texto, k=k, filter=es_del_paciente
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


def puntuar_historial(
    indice: InMemoryVectorStore,
    id_paciente: str,
    motivo_consulta: str | None,
    diagnosticos: list[Diagnostico] | None,
    usadas: list[NotaRecuperada],
    k: int,
    puntaje_minimo: float,
) -> list[NotaPuntuada]:
    """Todas las notas del paciente con su puntaje, marcando cuáles son antecedentes.

    `usadas` es lo que devolvió `buscar_antecedentes` con esos `k` y `puntaje_minimo`.
    Repite la búsqueda sin límite de notas ni puntaje mínimo para conocer el puntaje de las
    demás. Sirve para mostrar qué se descartó y por qué.
    """
    todas = buscar_antecedentes(
        indice, id_paciente, motivo_consulta, diagnosticos, k=len(indice.store), puntaje_minimo=-1.0
    )
    por_id = {r.nota.id_nota: r for r in usadas}
    puntuadas: list[NotaPuntuada] = []
    for r in todas:
        usada = por_id.get(r.nota.id_nota)
        if usada is not None:
            puntuadas.append(
                NotaPuntuada(
                    nota=usada.nota,
                    puntaje=usada.puntaje,
                    usada=True,
                    encontrada_por=usada.encontrada_por,
                    descarte=None,
                )
            )
            continue
        if r.puntaje < puntaje_minimo:
            descarte = "puntaje menor al mínimo"
        else:
            descarte = f"no quedó entre las {k} más parecidas de ninguna búsqueda"
        puntuadas.append(
            NotaPuntuada(nota=r.nota, puntaje=r.puntaje, usada=False, encontrada_por=[], descarte=descarte)
        )
    return sorted(puntuadas, key=lambda n: n.puntaje, reverse=True)

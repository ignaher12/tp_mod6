"""Índice de notas clínicas y búsqueda de antecedentes de un paciente.

La búsqueda puede usar el motivo de consulta, los diagnósticos posibles, o ambos.
Así se puede evaluar cada fuente por separado y combinadas.

Tiene dos etapas. Primero, cada búsqueda trae las notas más parecidas por embeddings
(`buscar_candidatos`). Después, un reranker revisa las notas que solo trajo el motivo de
consulta y descarta las que no son relevantes (`revisar_con_reranker`).
"""

from datetime import date
from typing import Literal, override

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from pydantic import BaseModel

from tp_mod6.contratos import Diagnostico
from tp_mod6.rag.consultas import texto_busqueda
from tp_mod6.rag.reranker import UMBRAL_RERANKER, Reranker

MODELO_EMBEDDINGS = "qwen3-embedding:4b"
INSTRUCCION_BUSQUEDA = (
    "Dada la consulta de un paciente, recuperar las notas clínicas de su historial "
    "relevantes para la consulta"
)

PUNTAJE_MINIMO = 0.35
"""Puntaje desde el cual una nota cuenta como candidata. Lo usan la demo, la evaluación y el agente.

Se eligió con el historial corto; con los negativos difíciles ningún valor separa relevantes de
irrelevantes, y eso lo resuelve el reranker (docs/diseno.md, secciones 6.1 y 6.2).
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
    puntaje_reranker: float | None = None
    """Relevancia según el reranker, de 0 a 1. None si no pasó por el reranker: la encontró una
    búsqueda por diagnóstico, o se buscó sin reranker."""

    def queda(self, umbral_reranker: float) -> bool:
        """Si la nota queda como antecedente después del reranker."""
        return self.puntaje_reranker is None or self.puntaje_reranker >= umbral_reranker


class NotaPuntuada(BaseModel):
    """Una nota del historial del paciente, con su puntaje aunque no haya quedado como antecedente."""

    nota: Nota
    puntaje: float
    puntaje_reranker: float | None
    """None si no pasó por el reranker."""
    usada: bool
    """True si quedó como antecedente."""
    encontrada_por: list[Fuente]
    """Qué búsquedas la trajeron como candidata. Vacía si ninguna."""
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
    reranker: Reranker | None = None,
    umbral_reranker: float = UMBRAL_RERANKER,
) -> list[NotaRecuperada]:
    """Busca notas del paciente relevantes para el motivo de consulta y/o los diagnósticos.

    Sin `reranker`, devuelve los candidatos de `buscar_candidatos`. Con `reranker`, descarta
    los que solo trajo el motivo de consulta y el reranker puntúa debajo de `umbral_reranker`.
    """
    candidatos = buscar_candidatos(
        indice, id_paciente, motivo_consulta, diagnosticos, k, puntaje_minimo
    )
    if reranker is None or motivo_consulta is None:
        return candidatos
    revisados = revisar_con_reranker(reranker, motivo_consulta, candidatos)
    return [n for n in revisados if n.queda(umbral_reranker)]


def revisar_con_reranker(
    reranker: Reranker, motivo_consulta: str, candidatos: list[NotaRecuperada]
) -> list[NotaRecuperada]:
    """Puntúa con el reranker las notas que solo encontró la búsqueda por motivo de consulta.

    Las que encontró una búsqueda por diagnóstico no se puntúan: el reranker juzga si la nota
    habla de lo mismo que la consulta, y un factor de riesgo (tabaquismo, hipertensión) no
    habla de lo mismo que una lista de síntomas. En los casos de prueba los puntuaba casi en 0.
    """
    solo_motivo = [c for c in candidatos if c.encontrada_por == ["motivo_consulta"]]
    puntajes = reranker.puntuar(motivo_consulta, [c.nota.texto_indexado() for c in solo_motivo])
    por_id = {c.nota.id_nota: p for c, p in zip(solo_motivo, puntajes, strict=True)}
    return [
        c.model_copy(update={"puntaje_reranker": por_id.get(c.nota.id_nota)}) for c in candidatos
    ]


def buscar_candidatos(
    indice: InMemoryVectorStore,
    id_paciente: str,
    motivo_consulta: str | None,
    diagnosticos: list[Diagnostico] | None,
    k: int,
    puntaje_minimo: float,
) -> list[NotaRecuperada]:
    """Primera etapa: las notas del paciente más parecidas por embeddings.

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
    candidatos: list[NotaRecuperada],
    k: int,
    puntaje_minimo: float,
    umbral_reranker: float,
) -> list[NotaPuntuada]:
    """Todas las notas del paciente con su puntaje, marcando cuáles son antecedentes.

    `candidatos` es lo que devolvió `buscar_candidatos` con esos `k` y `puntaje_minimo`, ya
    pasado por `revisar_con_reranker` si se usó. Repite la búsqueda sin límite de notas ni
    puntaje mínimo para conocer el puntaje de las demás. Sirve para mostrar qué se descartó
    y por qué.
    """
    todas = buscar_candidatos(
        indice, id_paciente, motivo_consulta, diagnosticos, k=len(indice.store), puntaje_minimo=-1.0
    )
    por_id = {c.nota.id_nota: c for c in candidatos}
    puntuadas: list[NotaPuntuada] = []
    for r in todas:
        c = por_id.get(r.nota.id_nota)
        if c is None:
            if r.puntaje < puntaje_minimo:
                descarte = "similitud menor a la mínima"
            else:
                descarte = f"no quedó entre las {k} más parecidas de ninguna búsqueda"
            puntuadas.append(
                NotaPuntuada(
                    nota=r.nota, puntaje=r.puntaje, puntaje_reranker=None, usada=False,
                    encontrada_por=[], descarte=descarte,
                )
            )
            continue
        usada = c.queda(umbral_reranker)
        puntuadas.append(
            NotaPuntuada(
                nota=c.nota,
                puntaje=c.puntaje,
                puntaje_reranker=c.puntaje_reranker,
                usada=usada,
                encontrada_por=c.encontrada_por,
                descarte=None if usada else "el reranker la juzgó no relevante",
            )
        )
    return sorted(puntuadas, key=lambda n: n.puntaje, reverse=True)

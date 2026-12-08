"""Reranker: un segundo modelo que lee la consulta y la nota juntas y estima si la nota es relevante.

El embedding de la consulta y el de la nota se calculan por separado, así que solo miden si los
dos textos hablan de lo mismo. Un cross-encoder lee los dos textos a la vez, y puede notar que
una fisura de costilla con dolor al respirar no explica una fiebre con tos.

Corre en la computadora. La primera vez descarga el modelo de Hugging Face (unos 2,3 GB).
"""

from functools import cache

import numpy as np
import torch
from sentence_transformers import CrossEncoder

MODELO_RERANKER = "BAAI/bge-reranker-v2-m3"

UMBRAL_RERANKER = 0.46
"""Puntaje del reranker desde el cual una nota que solo encontró el motivo de consulta queda.

Se eligió con los 9 casos de prueba: es el centro del rango de umbrales con mejor F1 en el modo
"ambos" (de 0,31 a 0,62). Ver docs/diseno.md, sección 6.2.
"""


class Reranker:
    def __init__(self) -> None:
        dispositivo = "mps" if torch.backends.mps.is_available() else "cpu"
        self._modelo = CrossEncoder(MODELO_RERANKER, device=dispositivo, max_length=1024)

    def puntuar(self, consulta: str, textos: list[str]) -> list[float]:
        """Probabilidad, de 0 a 1, de que cada texto sea relevante para la consulta."""
        if not textos:
            return []
        puntajes = self._modelo.predict(
            [(consulta, t) for t in textos], activation_fn=torch.nn.Sigmoid()
        )
        return [float(x) for x in np.asarray(puntajes, dtype=np.float64)]


@cache
def cargar_reranker() -> Reranker:
    """El reranker, cargado una sola vez por proceso."""
    return Reranker()

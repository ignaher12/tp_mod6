"""Reranker: un segundo modelo que lee la consulta y la nota juntas y estima si la nota es relevante.

El embedding de la consulta y el de la nota se calculan por separado, así que solo miden si los
dos textos hablan de lo mismo. El reranker lee los dos textos a la vez, y puede notar que una
fisura de costilla con dolor al respirar no explica una fiebre con tos.

Es Qwen3-Reranker, un modelo de lenguaje que responde "yes" o "no" a si el documento cumple lo
que pide la instrucción. El puntaje es la probabilidad de "yes". El formato del pedido es el de
la ficha del modelo en Hugging Face.

Corre en la computadora. La primera vez descarga el modelo de Hugging Face (1,2 GB).
"""

from functools import cache

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

MODELO_RERANKER = "Qwen/Qwen3-Reranker-0.6B"

UMBRAL_RERANKER = 0.64
"""Puntaje del reranker desde el cual una nota que solo encontró el motivo de consulta queda.

Se eligió con los 9 casos de prueba: es el centro del rango de umbrales con mejor F1 en el modo
"ambos" (de 0,34 a 0,95). Ver docs/diseno.md, sección 6.2.
"""

INSTRUCCION = (
    "Given a patient's reason for today's visit or a suspected diagnosis, decide whether this past "
    "clinical note of the same patient is relevant: a previous episode of the same illness, a risk "
    "factor for it, or a recent related treatment"
)
"""Qué tiene que juzgar el reranker. En inglés, como recomienda la ficha del modelo."""

_PREFIJO = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and "
    'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
_SUFIJO = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Reranker:
    def __init__(self) -> None:
        mps = torch.backends.mps.is_available()
        self._dispositivo = torch.device("mps" if mps else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(MODELO_RERANKER, padding_side="left")
        assert isinstance(tokenizer, PreTrainedTokenizerBase)  # los tipos de transformers incluyen None
        self._tokenizer = tokenizer
        self._modelo = AutoModelForCausalLM.from_pretrained(
            MODELO_RERANKER, dtype=torch.float16 if mps else torch.float32
        ).to(self._dispositivo)
        self._modelo.eval()
        si, no = tokenizer.convert_tokens_to_ids("yes"), tokenizer.convert_tokens_to_ids("no")
        assert isinstance(si, int) and isinstance(no, int)  # un token da un id, no una lista
        self._si, self._no = si, no

    @torch.no_grad()
    def puntuar(self, consulta: str, textos: list[str]) -> list[float]:
        """Probabilidad, de 0 a 1, de que cada texto sea relevante para la consulta."""
        if not textos:
            return []
        pedidos = [
            f"{_PREFIJO}<Instruct>: {INSTRUCCION}\n<Query>: {consulta}\n<Document>: {t}{_SUFIJO}"
            for t in textos
        ]
        lote = self._tokenizer(
            pedidos, padding=True, truncation=True, max_length=2048, return_tensors="pt"
        ).to(self._dispositivo)
        ultimo: torch.Tensor = self._modelo(**lote).logits[:, -1, :]
        no_si = torch.stack([ultimo[:, self._no], ultimo[:, self._si]], dim=1).float()
        return [float(p) for p in torch.softmax(no_si, dim=1)[:, 1]]


@cache
def cargar_reranker() -> Reranker:
    """El reranker, cargado una sola vez por proceso."""
    return Reranker()

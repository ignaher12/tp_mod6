"""Verificacion automatica del benchmark de la salida de los modelos."""

from __future__ import annotations

import pytest

from tp_mod6.clasificador.benchmark import CASOS, Caso, evaluar


@pytest.mark.parametrize("caso", CASOS, ids=[c.id for c in CASOS])
def test_caso(caso: Caso) -> None:
    r = evaluar(caso.entrada)
    assert caso.check(r), f"{caso.categoria}: esperado '{caso.esperado}', salida {r}"

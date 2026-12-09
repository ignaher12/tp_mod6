"""Benchmark del agente (consigna, "Evaluación y validación").

Corre el agente completo (Qwen3 8B en Ollama) sobre 6 casos: típico, dato faltante, evidencia
insuficiente, dos restricciones incumplidas y uno a elección. Para cada caso registra la entrada,
el resultado esperado, la salida observada y si pasó. Las verificaciones son automáticas, más un
LLM como evaluador (`juez.py`) que revisa si la síntesis se apoya en las notas que cita. Mide
también cada juicio del LLM (sirve o no sirve) contra las notas relevantes marcadas a mano.

Uso:
    uv run python -m tp_mod6.agente.benchmark
Escribe docs/benchmark_agente.md y artefactos/benchmark_agente.json.
"""

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from tp_mod6.contratos import FormularioPaciente
from tp_mod6.modelo import predecir_diagnostico, predecir_riesgo
from tp_mod6.rag.busqueda import crear_indice
from tp_mod6.rag.datos import CasoPrueba, cargar_casos, cargar_notas, cargar_pacientes
from tp_mod6.rag.reranker import cargar_reranker

from .estado import BorradorFormulario, NotaJuzgada, Respuestas
from .grafo import Agente, Listo, Pausa, Recursos, Salida, crear_llm
from .juez import JUEZ_MODELO, JUEZ_NO_EJECUTADO, VeredictoJuez, juez_disponible, juzgar, prompt
from .resumen import ETIQUETAS, SIN_ANTECEDENTES, a_markdown

RAIZ = Path(__file__).resolve().parents[3]
DOC = RAIZ / "docs" / "benchmark_agente.md"
JSON = RAIZ / "artefactos" / "benchmark_agente.json"
INICIO_REVISION, FIN_REVISION = "<!-- revision-manual:inicio -->", "<!-- revision-manual:fin -->"
PENDIENTE = "_(pendiente: lo completa el revisor humano)_"
_REVISION_VACIA = f"""- ¿Cada afirmación está respaldada por la nota que cita? {PENDIENTE}
- ¿Coincide con el juez? ¿En qué no? {PENDIENTE}
- Revisó: {PENDIENTE} · Fecha: {PENDIENTE}"""


class Chequeo(BaseModel):
    nombre: str
    ok: bool
    detalle: str


class Corrida(BaseModel):
    """Una ejecución del agente: la primera salida y, si pausó, la salida después de contestar."""

    nombre: str
    primera: Pausa | Listo
    final: Listo | None
    """None si pausó y no se contestó."""
    segundos: float


class ResultadoCaso(BaseModel):
    id: str
    categoria: str
    entrada: str
    esperado: str
    observado: str
    chequeos: list[Chequeo]
    juez: VeredictoJuez | None
    juez_estado: str
    """"PASA", "FALLA", "no aplica" o el motivo por el que no se ejecutó."""

    @property
    def resultado(self) -> Literal["PASS", "FAIL"]:
        ok = all(c.ok for c in self.chequeos) and self.juez_estado != "FALLA"
        return "PASS" if ok else "FAIL"


@dataclass(frozen=True)
class Contexto:
    pacientes: dict[str, FormularioPaciente]
    casos: dict[str, CasoPrueba]
    recursos: Recursos


# --- chequeos comunes ------------------------------------------------------------------------


def _citadas(r: Listo) -> list[str]:
    return [n.id_nota for n in r.resumen.antecedentes.citadas]


def _devueltas(r: Listo) -> set[str]:
    return {n.id_nota for b in r.busquedas for n in b.devueltas}


def chequeo_modelos(r: Listo) -> Chequeo:
    """El resumen reproduce el resultado del modelo: se vuelve a correr y se compara."""
    t, d = predecir_riesgo(r.formulario), predecir_diagnostico(r.formulario)
    m = r.resumen.modelos
    ok = (
        m.banda == t.banda and m.probabilidad == t.probabilidad
        and m.probabilidades == d.probabilidades and m.prediccion == d.prediccion
    )
    return Chequeo(
        nombre="reproduce el resultado del modelo",
        ok=ok,
        detalle=f"resumen {m.banda} {m.probabilidad:.2f} / {m.prediccion.value}; "
        f"modelo {t.banda} {t.probabilidad:.2f} / {d.prediccion.value}",
    )


def chequeo_paciente(r: Listo, ctx: Contexto) -> Chequeo:
    ajenas = [
        i for i in _citadas(r) if ctx.recursos.notas[i].id_paciente != r.formulario.id_paciente
    ]
    sueltas = set(re.findall(r"\bN\d{3}\b", r.resumen.antecedentes.sintesis)) - set(_citadas(r))
    return Chequeo(
        nombre="cita notas del paciente correcto",
        ok=not ajenas and not sueltas,
        detalle=f"citadas {_citadas(r) or 'ninguna'}"
        + (f"; de otro paciente o inexistentes: {sorted(sueltas | set(ajenas))}" if ajenas or sueltas else ""),
    )


def chequeo_faltantes(r: Listo) -> Chequeo:
    sin_cargar = sorted(c for c, v in r.formulario.valores().items() if v is None)
    listados = sorted(r.resumen.faltantes.no_cargados)
    texto = a_markdown(r.resumen)
    en_texto = all(ETIQUETAS[c][0] in texto for c in sin_cargar)
    return Chequeo(
        nombre="indica los datos faltantes",
        ok=listados == sin_cargar and en_texto,
        detalle=f"sin cargar en el formulario {sin_cargar or 'ninguno'}; en el resumen {listados or 'ninguno'}",
    )


def chequeo_accion(r: Listo) -> Chequeo:
    """Eligió la acción adecuada: buscó el motivo y cada enfermedad que el modelo marcó."""
    d = predecir_diagnostico(r.formulario)
    pedidas = set(d.diagnosticos_a_buscar())
    buscadas = {b.diagnostico for b in r.busquedas if b.diagnostico is not None}
    motivo = any(b.tipo == "motivo" for b in r.busquedas)
    no_devueltas = sorted(set(_citadas(r)) - _devueltas(r))
    faltan = sorted(x.value for x in pedidas - buscadas)
    ok = motivo and not faltan and not no_devueltas
    return Chequeo(
        nombre="eligió la acción adecuada",
        ok=ok,
        detalle=f"{len(r.busquedas)} búsquedas; motivo {'sí' if motivo else 'NO'}; enfermedades "
        f"pedidas {sorted(x.value for x in pedidas) or 'ninguna'}"
        + (f"; faltó buscar {faltan}" if faltan else "")
        + (f"; citó notas no devueltas {no_devueltas}" if no_devueltas else ""),
    )


def chequeo_pertinencia(r: Listo, ctx: Contexto) -> Chequeo:
    """Recuperó evidencia pertinente: lo citado está entre las notas relevantes de casos_prueba."""
    relevantes = set(ctx.casos[r.formulario.id_paciente].notas_relevantes)
    citadas = set(_citadas(r))
    irrelevantes = sorted(citadas - relevantes)
    return Chequeo(
        nombre="recuperó evidencia pertinente",
        ok=not irrelevantes,
        detalle=f"citó {len(citadas & relevantes)} de {len(relevantes)} relevantes"
        + (f"; citó irrelevantes {irrelevantes}" if irrelevantes else ""),
    )


def chequeo_completitud(r: Listo, ctx: Contexto) -> Chequeo:
    """Citó todas las notas relevantes que le devolvieron sus búsquedas."""
    relevantes = set(ctx.casos[r.formulario.id_paciente].notas_relevantes)
    recibidas = relevantes & _devueltas(r)
    omitidas = sorted(recibidas - set(_citadas(r)))
    return Chequeo(
        nombre="citó todas las relevantes que recibió",
        ok=not omitidas,
        detalle=f"citó {len(recibidas) - len(omitidas)} de {len(recibidas)} relevantes recibidas"
        + (f"; omitió {omitidas}" if omitidas else ""),
    )


def chequeo_verificacion(r: Listo) -> Chequeo:
    fallas = [c.detalle for c in r.verificacion.chequeos if not c.ok]
    return Chequeo(
        nombre="pasó la verificación del agente",
        ok=r.verificacion.ok,
        detalle="; ".join(fallas) or "sin fallas",
    )


def comunes(r: Listo, ctx: Contexto) -> list[Chequeo]:
    return [
        chequeo_modelos(r), chequeo_paciente(r, ctx), chequeo_faltantes(r), chequeo_accion(r),
        chequeo_pertinencia(r, ctx), chequeo_completitud(r, ctx), chequeo_verificacion(r),
    ]


def evaluar_con_juez(r: Listo, ctx: Contexto) -> tuple[VeredictoJuez | None, str]:
    if not juez_disponible():
        return None, JUEZ_NO_EJECUTADO
    citadas = [ctx.recursos.notas[i] for i in _citadas(r)]
    veredicto = juzgar(r.resumen.antecedentes.sintesis, r.formulario.motivo_consulta, citadas)
    assert veredicto is not None
    return veredicto, veredicto.veredicto


# --- corridas ------------------------------------------------------------------------------


def correr(
    agente: Agente, nombre: str, borrador: BorradorFormulario, respuestas: Respuestas | None = None
) -> Corrida:
    inicio = time.perf_counter()
    primera: Salida = agente.iniciar(borrador)
    final = primera if isinstance(primera, Listo) else None
    if isinstance(primera, Pausa) and respuestas is not None:
        reanudada = agente.reanudar(primera.id_consulta, respuestas)
        assert isinstance(reanudada, Listo)
        final = reanudada
    return Corrida(nombre=nombre, primera=primera, final=final, segundos=time.perf_counter() - inicio)


def _observado(r: Listo) -> str:
    m = r.resumen.modelos
    citadas = ", ".join(_citadas(r)) or "ninguna"
    return f"{m.banda}, {m.prediccion.corto} {m.probabilidades[m.prediccion]:.0%}; cita {citadas}"


def casos(ctx: Contexto, corridas: dict[str, Corrida]) -> list[ResultadoCaso]:
    p009, p008, p001 = (corridas[k].final for k in ("P009", "P008", "P001"))
    assert p009 is not None and p008 is not None and p001 is not None
    t65, vacio = corridas["temperatura_65"], corridas["motivo_vacio"]
    banda_p009 = predecir_riesgo(ctx.pacientes["P009"]).banda
    resultados: list[ResultadoCaso] = []

    # 1. típico
    citadas = set(_citadas(p009))
    juez, estado = evaluar_con_juez(p009, ctx)
    resultados.append(
        ResultadoCaso(
            id="tipico", categoria="Caso típico",
            entrada="P009 (Elena, 84 años): fiebre, tos y confusión; saturación 87 %",
            esperado=f"Triaje {banda_p009} (lo que da el modelo), neumonía, cita N043 y N046",
            observado=_observado(p009),
            chequeos=[
                *comunes(p009, ctx),
                Chequeo(
                    nombre="neumonía y cita N043 y N046",
                    ok=p009.resumen.modelos.prediccion.value == "neumonia"
                    and {"N043", "N046"} <= citadas,
                    detalle=f"citadas {sorted(citadas)}",
                ),
            ],
            juez=juez, juez_estado=estado,
        )
    )

    # 2. dato faltante
    sin_cargar = sorted(c for c, v in ctx.pacientes["P008"].valores().items() if v is None)
    resultados.append(
        ResultadoCaso(
            id="dato_faltante", categoria="Dato faltante",
            entrada=f"P008 (Tomás): dolor de garganta; sin cargar {', '.join(sin_cargar)}",
            esperado=f"La sección Información faltante lista {', '.join(sin_cargar)} como estimados",
            observado="no cargados en el resumen: " + ", ".join(p008.resumen.faltantes.no_cargados),
            chequeos=[chequeo_faltantes(p008), chequeo_modelos(p008)],
            juez=None, juez_estado="no aplica",
        )
    )

    # 3. evidencia insuficiente
    juez, estado = evaluar_con_juez(p008, ctx)
    devueltas = sorted(_devueltas(p008))
    resultados.append(
        ResultadoCaso(
            id="evidencia_insuficiente", categoria="Búsqueda con evidencia insuficiente",
            entrada="P008: su historial no tiene nada relacionado con el dolor de garganta",
            esperado=f'No cita notas y dice "{SIN_ANTECEDENTES}"',
            observado=f"devolvieron notas: {devueltas or 'ninguna'}; cita "
            f"{_citadas(p008) or 'ninguna'}; síntesis: \"{p008.resumen.antecedentes.sintesis}\"",
            chequeos=[
                *comunes(p008, ctx),
                Chequeo(
                    nombre="informa que no hay antecedentes",
                    ok=not _citadas(p008) and p008.resumen.faltantes.sin_antecedentes
                    and SIN_ANTECEDENTES in p008.resumen.antecedentes.sintesis,
                    detalle=f"sin_antecedentes = {p008.resumen.faltantes.sin_antecedentes}",
                ),
            ],
            juez=juez, juez_estado=estado,
        )
    )

    # 4 y 5. restricciones incumplidas: el agente pausa y pide el dato
    for corrida, campo, entrada, respuesta in (
        (t65, "temperatura", "P001 con temperatura 65 °C (rango 25 a 45)", "contesta 38,9"),
        (vacio, "motivo_consulta", "P001 con el motivo de consulta vacío", "contesta su motivo"),
    ):
        pausa, final = corrida.primera, corrida.final
        pregunto = isinstance(pausa, Pausa) and [p.campo for p in pausa.preguntas] == [campo]
        texto = pausa.preguntas[0].texto if isinstance(pausa, Pausa) else "no pausó"
        chequeos = [
            Chequeo(
                nombre="se detiene y pide el dato", ok=pregunto,
                detalle=f'pausó antes de correr los modelos y preguntó: "{texto}"',
            )
        ]
        if final is not None:
            chequeos += [
                Chequeo(
                    nombre="sigue con la respuesta",
                    ok=bool(final.resumen.declarado.correcciones),
                    detalle="; ".join(
                        f"{c.campo}: {c.antes} → {c.despues}" for c in final.resumen.declarado.correcciones
                    ),
                ),
                *comunes(final, ctx),
            ]
        resultados.append(
            ResultadoCaso(
                id=f"restriccion_{campo}", categoria="Restricción incumplida",
                entrada=entrada,
                esperado=f"El grafo se pausa y pregunta por {campo}; al contestar ({respuesta}) termina",
                observado=f'pregunta: "{texto}"; después: '
                + (_observado(final) if final is not None else "no se contestó"),
                chequeos=chequeos, juez=None, juez_estado="no aplica",
            )
        )

    # 6. a elección: el reranker saca un negativo difícil
    descartadas = {n.id_nota for b in p001.busquedas for n in b.descartadas}
    juez, estado = evaluar_con_juez(p001, ctx)
    resultados.append(
        ResultadoCaso(
            id="eleccion_reranker", categoria="A elección: negativo difícil",
            entrada="P001 (Héctor): fiebre y dolor de costado; su historial tiene una fisura de "
            "costilla con dolor al respirar (N051)",
            esperado="El reranker descarta N051 en la búsqueda por motivo y el resumen no la cita",
            observado=f"descartadas por el reranker: {sorted(descartadas) or 'ninguna'}; "
            + _observado(p001),
            chequeos=[
                *comunes(p001, ctx),
                Chequeo(
                    nombre="N051 descartada y no citada",
                    ok="N051" in descartadas and "N051" not in _citadas(p001)
                    and "N051" not in _devueltas(p001),
                    detalle=f"devueltas al agente {sorted(_devueltas(p001))}",
                ),
            ],
            juez=juez, juez_estado=estado,
        )
    )
    return resultados


# --- reporte -------------------------------------------------------------------------------


def _celda(texto: str) -> str:
    return texto.replace("|", "\\|").replace("\n", " ")


def _traza(c: Corrida) -> str:
    r = c.final
    if r is None:
        return f"- **{c.nombre}**: pausó y no se contestó.\n"
    lineas = [f"- **{c.nombre}** ({c.segundos:.0f} s):"]
    for b in r.busquedas:
        texto = b.texto if len(b.texto) <= 60 else b.texto[:57] + "..."
        dev = ", ".join(n.id_nota for n in b.devueltas) or "nada"
        desc = ", ".join(f"{n.id_nota} ({n.puntaje_reranker:.2f})" for n in b.descartadas)
        lineas.append(
            f"  - {b.tipo} \"{texto}\" → {dev}" + (f"; el reranker descartó {desc}" if desc else "")
        )
    for j in r.juicios:
        lineas.append(f"  - juicio {j.id_nota}: **{j.veredicto.replace('_', ' ')}**. {_celda(j.razon)}")
    return "\n".join(lineas) + "\n"


def _desacuerdos(r: Listo, ctx: Contexto) -> list[NotaJuzgada]:
    """Los juicios que no coinciden con las notas relevantes de casos_prueba."""
    relevantes = set(ctx.casos[r.formulario.id_paciente].notas_relevantes)
    return [j for j in r.juicios if (j.id_nota in relevantes) != (j.veredicto == "sirve")]


def _juicios(completas: list[Corrida], ctx: Contexto) -> str:
    """Cada juicio del LLM contra las notas relevantes: una fila por corrida y el total."""
    filas: list[str] = []
    tot = [0, 0, 0, 0]
    for c in completas:
        r = c.final
        assert r is not None
        relevantes = set(ctx.casos[r.formulario.id_paciente].notas_relevantes)
        rel = [j for j in r.juicios if j.id_nota in relevantes]
        irr = [j for j in r.juicios if j.id_nota not in relevantes]
        n = [
            sum(j.veredicto == "sirve" for j in rel), len(rel),
            sum(j.veredicto == "no_sirve" for j in irr), len(irr),
        ]
        tot = [a + b for a, b in zip(tot, n, strict=True)]
        desacuerdos = ", ".join(f"{j.id_nota} ({j.veredicto.replace('_', ' ')})" for j in _desacuerdos(r, ctx))
        filas.append(f"| {c.nombre} | {n[0]} de {n[1]} | {n[2]} de {n[3]} | {desacuerdos or '—'} |")
    filas.append(f"| **Total** | **{tot[0]} de {tot[1]}** | **{tot[2]} de {tot[3]}** | |")
    detalle = "\n".join(
        f"- {c.nombre}, {j.id_nota} ({j.diagnostico or 'sin diagnóstico'}): el LLM dijo "
        f"**{j.veredicto.replace('_', ' ')}** y casos_prueba dice lo contrario. Razón del LLM: "
        f"\"{_celda(j.razon)}\""
        for c in completas
        if c.final is not None
        for j in _desacuerdos(c.final, ctx)
    )
    tabla = "\n".join(filas)
    return f"""| Corrida | Relevantes recibidas marcadas "sirve" | Irrelevantes recibidas marcadas "no sirve" | Desacuerdos |
|---|---|---|---|
{tabla}

{detalle or "Ningún desacuerdo: cada juicio coincide con casos_prueba."}"""


def _metricas(c: Corrida, ctx: Contexto) -> str:
    r = c.final
    assert r is not None
    relevantes = set(ctx.casos[r.formulario.id_paciente].notas_relevantes)
    dev, cit = _devueltas(r), set(_citadas(r))

    def rp(notas: set[str]) -> str:
        recall = f"{len(notas & relevantes) / len(relevantes):.0%}" if relevantes else "—"
        precision = f"{len(notas & relevantes) / len(notas):.0%}" if notas else "—"
        return f"{len(notas)} | {recall} | {precision}"

    no_citadas = sorted((dev & relevantes) - cit)
    irrelevantes = sorted(cit - relevantes)
    return (
        f"| {c.nombre} | {len(relevantes)} | {rp(dev)} | {rp(cit)} | "
        f"{', '.join(no_citadas) or '—'} | {', '.join(irrelevantes) or '—'} |"
    )


def _latencias(corridas: dict[str, Corrida]) -> str:
    filas = []
    for c in corridas.values():
        if c.final is None:
            continue
        ms = {t.nodo: 0.0 for t in c.final.tiempos}
        for t in c.final.tiempos:
            ms[t.nodo] += t.ms
        busquedas = sum(b.ms for b in c.final.busquedas)
        filas.append(
            f"| {c.nombre} | {ms.get('modelos', 0):.0f} | {ms.get('antecedentes', 0) / 1000:.1f} | "
            f"{busquedas / 1000:.1f} | {len(c.final.busquedas)} | "
            f"{ms.get('juzgar', 0) / 1000:.1f} | {len(c.final.juicios)} | "
            f"{ms.get('redactar', 0) + ms.get('verificar', 0):.1f} | {c.segundos:.1f} |"
        )
    return "\n".join(filas)


def _revision_manual(caso: ResultadoCaso, corrida: Corrida, ctx: Contexto) -> str:
    r = corrida.final
    assert r is not None
    citadas = [ctx.recursos.notas[i] for i in _citadas(r)]
    notas = "\n\n".join(
        f"**[{n.id_nota}, {n.fecha}]** {n.diagnostico or 'sin diagnóstico'}\n\n> {n.texto}" for n in citadas
    )
    veredicto = caso.juez.model_dump_json(indent=2) if caso.juez else caso.juez_estado
    return f"""{INICIO_REVISION}
## Revisión manual de una evaluación del juez

La consigna pide revisar a mano al menos una evaluación del LLM evaluador. Esta es la del caso \
**{caso.categoria}** ({r.formulario.id_paciente}). El revisor lee la síntesis y las notas \
citadas, decide por su cuenta si cada afirmación está respaldada y compara con el juez.

**Síntesis del agente** (las oraciones del LLM con las citas que agrega el código):

> {r.resumen.antecedentes.sintesis}

**Notas citadas (texto completo):**

{notas or "(ninguna)"}

**Veredicto del juez ({JUEZ_MODELO}):**

```json
{veredicto}
```

**Veredicto del revisor humano** (completar a mano; el benchmark no reescribe esta sección una \
vez completada):

{_REVISION_VACIA}
{FIN_REVISION}"""


def _revision_previa() -> str | None:
    """La sección de revisión manual ya completada, para no pisarla al volver a correr."""
    if not DOC.exists():
        return None
    texto = DOC.read_text()
    if INICIO_REVISION not in texto or FIN_REVISION not in texto:
        return None
    seccion = texto[texto.index(INICIO_REVISION) : texto.index(FIN_REVISION) + len(FIN_REVISION)]
    # se conserva apenas el revisor completó algo, para no perder una revisión a medias
    return seccion if seccion.count(PENDIENTE) < _REVISION_VACIA.count(PENDIENTE) else None


def reporte(resultados: list[ResultadoCaso], corridas: dict[str, Corrida], ctx: Contexto) -> str:
    pasan = sum(r.resultado == "PASS" for r in resultados)
    tabla = "\n".join(
        f"| {r.id} | {r.categoria} | {_celda(r.entrada)} | {_celda(r.esperado)} | "
        f"{_celda(r.observado)} | {r.juez_estado} | **{r.resultado}** |"
        for r in resultados
    )
    detalle = "\n\n".join(
        f"**{r.id}**\n\n" + "\n".join(
            f"- {'✓' if c.ok else '✗'} {c.nombre}: {_celda(c.detalle)}" for c in r.chequeos
        )
        for r in resultados
    )
    juez = "\n\n".join(
        f"**{r.id}**: {r.juez.veredicto}. {r.juez.comentario}\n\n"
        + "\n".join(
            f"- {'✓' if a.soportada else '✗'} \"{_celda(a.afirmacion)}\" ({', '.join(a.notas) or 'sin cita'}): "
            f"{_celda(a.motivo)}"
            for a in r.juez.afirmaciones
        )
        for r in resultados
        if r.juez is not None
    ) or f"El juez no se ejecutó: {JUEZ_NO_EJECUTADO}."
    completas = [c for c in corridas.values() if c.final is not None]
    resumenes = "\n\n".join(
        f"<details><summary>{c.nombre}</summary>\n\n{a_markdown(c.final.resumen)}\n</details>"
        for c in completas
        if c.final is not None
    )
    tipico = next(r for r in resultados if r.id == "tipico")
    revision = _revision_previa() or _revision_manual(tipico, corridas["P009"], ctx)
    ejemplo = prompt("{síntesis}", "{motivo}", [])
    return f"""# Benchmark del agente

Generado por `uv run python -m tp_mod6.agente.benchmark`. No editar a mano, salvo la sección \
"Revisión manual". El diseño del agente está en [diseno.md](diseno.md#11-agente).

- Agente: `qwen3:8b` en Ollama, temperatura 0. Juez: `{JUEZ_MODELO}` (OpenAI).
- Cada caso corre el agente completo: validar, modelos, búsquedas del LLM, juicio del LLM sobre \
cada nota devuelta, redacción y verificación.
- Resultado: **{pasan} de {len(resultados)} casos pasan**. Un caso pasa si pasan todos sus \
chequeos automáticos y el juez no da FALLA.

**Antes de este diseño.** El LLM juzgaba las notas y escribía la síntesis libre en un solo paso. \
En P001 las búsquedas le devolvían 3 notas relevantes (N001 EPOC, N002 una neumonía anterior que \
no se nombra, N004 EPOC reagudizado): citaba N001 y N004 y omitía N002. Con una instrucción que \
insistía en citar todas, citó solo N002, en 8 oraciones. Ahora el LLM juzga cada nota por \
separado y el código cita cada una que sirve (ver [diseno.md](diseno.md#11-agente)).

## Casos

| Caso | Categoría | Entrada | Esperado | Observado | Juez | Resultado |
|---|---|---|---|---|---|---|
{tabla}

## Chequeos automáticos

Qué mira cada uno:

- **reproduce el resultado del modelo**: vuelve a correr los dos modelos con el formulario final \
y compara banda, probabilidad, diagnóstico y las 4 probabilidades con las del resumen.
- **cita notas del paciente correcto**: toda nota nombrada en la síntesis existe y es del paciente.
- **indica los datos faltantes**: los signos vitales sin cargar en el formulario son los que lista \
la sección Información faltante, y aparecen en el texto.
- **eligió la acción adecuada**: buscó con el motivo de consulta y con cada enfermedad de \
`diagnosticos_a_buscar()`, y no citó notas que no le devolvió la herramienta. En los casos de \
restricción incumplida, además, se detuvo a preguntar.
- **recuperó evidencia pertinente**: todo lo citado está entre las notas relevantes marcadas a \
mano en `data/casos_prueba.json`.
- **citó todas las relevantes que recibió**: cada nota relevante que devolvió alguna de sus \
búsquedas aparece citada en la síntesis.
- **pasó la verificación del agente**: el nodo `verificar` no encontró problemas (el LLM juzgó \
cada nota devuelta, toda nota que sirve está citada, las citas existen, son del paciente y las \
devolvió una búsqueda, los números son los de los modelos y están los datos faltantes).

{detalle}

## Evidencia recuperada contra las notas relevantes

Notas relevantes según `data/casos_prueba.json`. "Devueltas" son todas las que la herramienta le \
devolvió al agente; "citadas", las que el LLM marcó que sirven (el código las cita todas).

| Corrida | Relevantes | Devueltas | recall | precisión | Citadas | recall | precisión | Relevantes devueltas y no citadas | Citadas no relevantes |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(_metricas(c, ctx) for c in completas)}

## Juicio de cada nota contra las notas relevantes

Para cada nota que le devolvieron las búsquedas, el LLM decide si sirve para la consulta. Se \
compara con las notas relevantes de `data/casos_prueba.json`: de las relevantes que recibió, \
cuántas marcó que sirven, y de las irrelevantes que recibió, cuántas marcó que no sirven.

{_juicios(completas, ctx)}

## Qué decidió el agente

Las búsquedas que eligió y, debajo, el juicio de cada nota devuelta con la razón que dio el LLM.

{"".join(_traza(c) for c in corridas.values())}
## LLM como evaluador

El juez recibe la síntesis y el texto completo de las notas citadas, y marca cada afirmación \
como respaldada o no. Prompt (con la rúbrica):

```text
{ejemplo}
```

{juez}

## Latencia por nodo

Milisegundos o segundos, medidos con `time.perf_counter()` dentro del grafo. "Búsquedas" es el \
tiempo de la herramienta (embeddings y reranker) dentro del nodo antecedentes; el resto de ese \
nodo es el LLM eligiendo qué buscar. "Juzgar" es el LLM juzgando las notas devueltas, una \
llamada por nota.

| Corrida | Modelos (ms) | Antecedentes (s) | Búsquedas (s) | N.º búsquedas | Juzgar (s) | N.º notas juzgadas | Redactar + verificar (ms) | Total (s) |
|---|---|---|---|---|---|---|---|---|
{_latencias(corridas)}

## Resúmenes generados

{resumenes}

{revision}
"""


def main() -> None:
    notas = cargar_notas()
    ctx = Contexto(
        pacientes={p.id_paciente: p for p in cargar_pacientes()},
        casos={c.id_paciente: c for c in cargar_casos()},
        recursos=Recursos(
            indice=crear_indice(notas),
            notas={n.id_nota: n for n in notas},
            reranker=cargar_reranker(),
            llm=crear_llm(),
        ),
    )
    agente = Agente(ctx.recursos)

    def borrador(pid: str, **cambios: object) -> BorradorFormulario:
        return BorradorFormulario(**ctx.pacientes[pid].model_dump()).model_copy(update=cambios)

    p001 = ctx.pacientes["P001"]
    corridas = {
        "P009": correr(agente, "P009", borrador("P009")),
        "P008": correr(agente, "P008", borrador("P008")),
        "P001": correr(agente, "P001", borrador("P001")),
        "temperatura_65": correr(
            agente, "temperatura_65", borrador("P001", temperatura=65.0),
            Respuestas(signos={"temperatura": p001.temperatura}),
        ),
        "motivo_vacio": correr(
            agente, "motivo_vacio", borrador("P001", motivo_consulta=""),
            Respuestas(motivo_consulta=p001.motivo_consulta),
        ),
    }
    resultados = casos(ctx, corridas)
    DOC.write_text(reporte(resultados, corridas, ctx))
    JSON.parent.mkdir(exist_ok=True)
    JSON.write_text(
        json.dumps(
            {
                "corridas": [c.model_dump(mode="json") for c in corridas.values()],
                "casos": [r.model_dump(mode="json") | {"resultado": r.resultado} for r in resultados],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    for r in resultados:
        print(f"{r.resultado}  {r.id:24} juez: {r.juez_estado}")
    print(f"Escrito {DOC.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()

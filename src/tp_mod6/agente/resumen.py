"""Redacción y verificación del resumen. Código, sin LLM.

El LLM solo escribe la síntesis de los antecedentes. Todo lo demás del resumen (lo declarado,
los números de los modelos, la lista de notas citadas, la información faltante) lo copia el
código de los datos, así no puede quedar mal copiado.
"""

import re

from tp_mod6.contratos import CampoVital
from tp_mod6.rag.busqueda import Nota

from .estado import (
    Antecedentes,
    Chequeo,
    Declarado,
    EstadoConsulta,
    Faltantes,
    NotaCitada,
    Resumen,
    ResultadoModelos,
    Verificacion,
)

CITA = re.compile(r"\[(N\d{3}),\s*(\d{4}-\d{2}-\d{2})\]")
"""Una cita bien escrita: [N043, 2023-05-01]."""
ID_NOTA = re.compile(r"\bN\d{3}\b")
PORCENTAJE = re.compile(r"\d\s*%")

SIN_ANTECEDENTES = "No se encontraron antecedentes relevantes en el historial."

ETIQUETAS: dict[CampoVital, tuple[str, str]] = {
    "edad": ("Edad", "años"),
    "sexo": ("Sexo", ""),
    "frecuencia_cardiaca": ("Frecuencia cardíaca", "lpm"),
    "temperatura": ("Temperatura", "°C"),
    "frecuencia_respiratoria": ("Frecuencia respiratoria", "rpm"),
    "saturacion_o2": ("Saturación de O₂", "%"),
    "presion_sistolica": ("Presión sistólica", "mmHg"),
    "presion_diastolica": ("Presión diastólica", "mmHg"),
    "glasgow": ("Glasgow", "/15"),
    "glucemia": ("Glucemia", "mg/dL"),
    "peso": ("Peso", "kg"),
}


def ids_citados(sintesis: str) -> list[str]:
    """Los IDs de nota que aparecen en la síntesis, sin repetir, en orden de aparición."""
    return list(dict.fromkeys(ID_NOTA.findall(sintesis)))


def redactar(estado: EstadoConsulta, notas: dict[str, Nota]) -> Resumen:
    """Arma las 4 secciones del resumen con el formulario, los modelos y la síntesis del agente."""
    form, modelos = estado.formulario, estado.modelos
    assert form is not None and modelos is not None  # el grafo corre validar y modelos antes
    t, d = modelos.triaje, modelos.diagnostico

    citadas = [
        NotaCitada(id_nota=n.id_nota, fecha=n.fecha, diagnostico=n.diagnostico)
        for i in ids_citados(estado.sintesis)
        if (n := notas.get(i)) is not None and n.id_paciente == form.id_paciente
    ]
    no_cargados = list(dict.fromkeys([*t.features_faltantes, *d.features_faltantes]))
    fuera = list({f.campo: f for f in [*t.fuera_de_rango, *d.fuera_de_rango]}.values())

    return Resumen(
        id_paciente=form.id_paciente,
        nombre=form.nombre,
        declarado=Declarado(
            motivo_consulta=form.motivo_consulta,
            signos=form.valores(),
            correcciones=estado.correcciones,
        ),
        modelos=ResultadoModelos(
            banda=t.banda,
            probabilidad=t.probabilidad,
            puntaje_triaje=modelos.puntaje_triaje,
            prioridad=t.prioridad,
            probabilidades=d.probabilidades,
            prediccion=d.prediccion,
        ),
        antecedentes=Antecedentes(sintesis=estado.sintesis, citadas=citadas),
        faltantes=Faltantes(
            no_cargados=no_cargados,
            fuera_de_rango=fuera,
            sin_antecedentes=not citadas,
            verificacion=[],
        ),
    )


def verificar(estado: EstadoConsulta, notas: dict[str, Nota]) -> Verificacion:
    """Revisa el resumen contra las fuentes: notas citadas, números de los modelos y faltantes."""
    form, modelos, resumen = estado.formulario, estado.modelos, estado.resumen
    assert form is not None and modelos is not None and resumen is not None
    return Verificacion(
        chequeos=[
            _chequear_citas(estado, notas, form.id_paciente),
            _chequear_sintesis(estado.sintesis),
            _chequear_modelos(resumen, estado),
            _chequear_faltantes(resumen, estado),
        ]
    )


def _chequear_citas(estado: EstadoConsulta, notas: dict[str, Nota], id_paciente: str) -> Chequeo:
    devueltas = {n.id_nota for b in estado.busquedas for n in b.devueltas}
    bien_escritas = {i: f for i, f in CITA.findall(estado.sintesis)}
    problemas: list[str] = []
    for i in ids_citados(estado.sintesis):
        nota = notas.get(i)
        if nota is None:
            problemas.append(f"{i} no existe")
        elif nota.id_paciente != id_paciente:
            problemas.append(f"{i} es de otro paciente")
        elif i not in devueltas:
            problemas.append(f"{i} no la devolvió ninguna búsqueda")
        elif i not in bien_escritas:
            problemas.append(f"{i} no está citada como [{i}, {nota.fecha}]")
        elif bien_escritas[i] != nota.fecha.isoformat():
            problemas.append(f"{i} tiene fecha {nota.fecha}, no {bien_escritas[i]}")
    citadas = ids_citados(estado.sintesis)
    if problemas:
        return Chequeo(tipo="citas", ok=False, detalle="; ".join(problemas))
    if not citadas:
        return Chequeo(tipo="citas", ok=True, detalle="No cita notas.")
    return Chequeo(
        tipo="citas",
        ok=True,
        detalle=f"Las {len(citadas)} notas citadas existen, son del paciente y las devolvió una "
        "búsqueda del agente.",
    )


def _chequear_sintesis(sintesis: str) -> Chequeo:
    if not sintesis.strip():
        return Chequeo(tipo="sintesis", ok=False, detalle="La síntesis está vacía.")
    if PORCENTAJE.search(sintesis):
        return Chequeo(
            tipo="sintesis",
            ok=False,
            detalle="La síntesis repite porcentajes: los resultados de los modelos los escribe el "
            "código.",
        )
    if not ids_citados(sintesis) and SIN_ANTECEDENTES not in sintesis:
        return Chequeo(
            tipo="sintesis",
            ok=False,
            detalle=f'No cita notas y no dice "{SIN_ANTECEDENTES}".',
        )
    return Chequeo(tipo="sintesis", ok=True, detalle="No repite resultados de los modelos.")


def _chequear_modelos(resumen: Resumen, estado: EstadoConsulta) -> Chequeo:
    modelos = estado.modelos
    assert modelos is not None
    r, t, d = resumen.modelos, modelos.triaje, modelos.diagnostico
    iguales = (
        r.banda == t.banda
        and r.probabilidad == t.probabilidad
        and r.prioridad == t.prioridad
        and r.puntaje_triaje == modelos.puntaje_triaje
        and r.probabilidades == d.probabilidades
        and r.prediccion == d.prediccion
    )
    if not iguales:
        return Chequeo(tipo="modelos", ok=False, detalle="Los números no coinciden con los modelos.")
    return Chequeo(
        tipo="modelos",
        ok=True,
        detalle="Banda, probabilidad, puntaje y las 4 probabilidades coinciden con los modelos.",
    )


def _chequear_faltantes(resumen: Resumen, estado: EstadoConsulta) -> Chequeo:
    form, modelos = estado.formulario, estado.modelos
    assert form is not None and modelos is not None
    sin_cargar = {c for c, v in form.valores().items() if v is None}
    fuera = {f.campo for f in [*modelos.triaje.fuera_de_rango, *modelos.diagnostico.fuera_de_rango]}
    f = resumen.faltantes
    problemas: list[str] = []
    if set(f.no_cargados) != sin_cargar:
        problemas.append("los datos sin cargar no coinciden con el formulario")
    if {x.campo for x in f.fuera_de_rango} != fuera:
        problemas.append("los datos fuera de rango no coinciden con los modelos")
    if f.sin_antecedentes != (not resumen.antecedentes.citadas):
        problemas.append('"sin antecedentes" no coincide con las citas')
    if problemas:
        return Chequeo(tipo="faltantes", ok=False, detalle="; ".join(problemas))
    return Chequeo(
        tipo="faltantes",
        ok=True,
        detalle=f"Lista {len(f.no_cargados)} dato(s) sin cargar, {len(f.fuera_de_rango)} fuera de "
        f"rango{' y la falta de antecedentes' if f.sin_antecedentes else ''}.",
    )


def devolucion(verificacion: Verificacion) -> str:
    """Lo que se le dice al agente para el segundo intento."""
    fallas = "; ".join(c.detalle for c in verificacion.fallas_del_agente())
    return (
        f"La síntesis anterior no pasó la verificación: {fallas}. Escribila de nuevo. Citá solo "
        "notas que devolvió la herramienta en esta conversación, con el formato [N000, AAAA-MM-DD], "
        "y no repitas porcentajes."
    )


def _valor(campo: CampoVital, valor: float | None) -> str:
    if valor is None:
        return "no cargado"
    if campo == "sexo":
        return "hombre" if valor == 1 else "mujer"
    _, unidad = ETIQUETAS[campo]
    texto = f"{valor:g}".replace(".", ",")
    return f"{texto} {unidad}".strip()


def a_markdown(resumen: Resumen) -> str:
    """El resumen como texto, para el benchmark y para leerlo fuera de la página."""
    m, f = resumen.modelos, resumen.faltantes
    signos = ", ".join(
        f"{ETIQUETAS[c][0].lower()} {_valor(c, v)}"
        for c, v in resumen.declarado.signos.items()
        if v is not None
    )
    correcciones = "".join(
        f"\n- Corrigió {c.campo}: {c.antes} → {c.despues}" for c in resumen.declarado.correcciones
    )
    probabilidades = ", ".join(
        f"{d.corto} {p:.0%}" for d, p in sorted(m.probabilidades.items(), key=lambda x: -x[1])
    )
    citadas = "".join(
        f"\n- [{n.id_nota}, {n.fecha}] {n.diagnostico or 'sin diagnóstico cargado'}"
        for n in resumen.antecedentes.citadas
    )
    faltan = [f"{ETIQUETAS[c][0]}: no cargado, el modelo lo estimó." for c in f.no_cargados]
    faltan += [
        f"{ETIQUETAS[x.campo][0]} {_valor(x.campo, x.valor)}: fuera de rango "
        f"({x.minimo:g} a {x.maximo:g})."
        for x in f.fuera_de_rango
    ]
    if f.sin_antecedentes:
        faltan.append(SIN_ANTECEDENTES)
    faltan += [f"Verificación fallida: {v}" for v in f.verificacion]
    return f"""### Lo declarado por el paciente

"{resumen.declarado.motivo_consulta}"

Signos vitales: {signos}.{correcciones}

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: {m.banda}, puntaje {m.puntaje_triaje:.0f}/100, probabilidad {m.probabilidad:.0%}, prioridad {m.prioridad}.
- Diagnóstico más probable: {m.prediccion.nombre}. Probabilidades: {probabilidades}.

### Antecedentes recuperados

{resumen.antecedentes.sintesis}
{citadas}

### Información faltante

{"".join(f"- {x}\n" for x in faltan) or "- Nada.\n"}"""

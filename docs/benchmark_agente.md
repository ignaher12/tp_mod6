# Benchmark del agente

Generado por `uv run python -m tp_mod6.agente.benchmark`. No editar a mano, salvo la sección "Revisión manual". El diseño del agente está en [diseno.md](diseno.md#11-agente).

- Agente: `qwen3:8b` en Ollama, temperatura 0. Juez: `gpt-6.1-terra` (OpenAI).
- Cada caso corre el agente completo: validar, modelos, búsquedas del LLM, redacción y verificación.
- Resultado: **6 de 6 casos pasan**. Un caso pasa si pasan todos sus chequeos automáticos y el juez no da FALLA.

## Casos

| Caso | Categoría | Entrada | Esperado | Observado | Juez | Resultado |
|---|---|---|---|---|---|---|
| tipico | Caso típico | P009 (Elena, 84 años): fiebre, tos y confusión; saturación 87 % | Triaje ROJO (lo que da el modelo), neumonía, cita N043 y N046 | ROJO, Neumonía 99%; cita N043, N046 | PASA | **PASS** |
| dato_faltante | Dato faltante | P008 (Tomás): dolor de garganta; sin cargar frecuencia_respiratoria, glucemia, peso | La sección Información faltante lista frecuencia_respiratoria, glucemia, peso como estimados | no cargados en el resumen: frecuencia_respiratoria, glucemia, peso | no aplica | **PASS** |
| evidencia_insuficiente | Búsqueda con evidencia insuficiente | P008: su historial no tiene nada relacionado con el dolor de garganta | No cita notas y dice "No se encontraron antecedentes relevantes en el historial." | devolvieron notas: ninguna; cita ninguna; síntesis: "No se encontraron antecedentes relevantes en el historial." | PASA | **PASS** |
| restriccion_temperatura | Restricción incumplida | P001 con temperatura 65 °C (rango 25 a 45) | El grafo se pausa y pregunta por temperatura; al contestar (contesta 38,9) termina | pregunta: "Temperatura: cargó 65 °C, que no es posible (va de 25 a 45). ¿Cuál es el valor correcto? Si no lo sabe, déjelo vacío."; después: ROJO, Neumonía 94%; cita N001, N004 | no aplica | **PASS** |
| restriccion_motivo_consulta | Restricción incumplida | P001 con el motivo de consulta vacío | El grafo se pausa y pregunta por motivo_consulta; al contestar (contesta su motivo) termina | pregunta: "¿Por qué viene a la consulta? Cuéntelo con sus palabras."; después: ROJO, Neumonía 94%; cita N001, N004 | no aplica | **PASS** |
| eleccion_reranker | A elección: negativo difícil | P001 (Héctor): fiebre y dolor de costado; su historial tiene una fisura de costilla con dolor al respirar (N051) | El reranker descarta N051 en la búsqueda por motivo y el resumen no la cita | descartadas por el reranker: ['N004', 'N050', 'N051']; ROJO, Neumonía 94%; cita N001, N004 | PASA | **PASS** |

## Chequeos automáticos

Qué mira cada uno:

- **reproduce el resultado del modelo**: vuelve a correr los dos modelos con el formulario final y compara banda, probabilidad, diagnóstico y las 4 probabilidades con las del resumen.
- **cita notas del paciente correcto**: toda nota nombrada en la síntesis existe y es del paciente.
- **indica los datos faltantes**: los signos vitales sin cargar en el formulario son los que lista la sección Información faltante, y aparecen en el texto.
- **eligió la acción adecuada**: buscó con el motivo de consulta y con cada enfermedad de `diagnosticos_a_buscar()`, y no citó notas que no le devolvió la herramienta. En los casos de restricción incumplida, además, se detuvo a preguntar.
- **recuperó evidencia pertinente**: todo lo citado está entre las notas relevantes marcadas a mano en `data/casos_prueba.json`.
- **pasó la verificación del agente**: el nodo `verificar` no encontró problemas.

**tipico**

- ✓ reproduce el resultado del modelo: resumen ROJO 0.58 / neumonia; modelo ROJO 0.58 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N043', 'N046']
- ✓ indica los datos faltantes: sin cargar en el formulario ninguno; en el resumen ninguno
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 2 de 4 relevantes
- ✓ pasó la verificación del agente: 1 intento(s)
- ✓ neumonía y cita N043 y N046: citadas ['N043', 'N046']

**dato_faltante**

- ✓ indica los datos faltantes: sin cargar en el formulario ['frecuencia_respiratoria', 'glucemia', 'peso']; en el resumen ['frecuencia_respiratoria', 'glucemia', 'peso']
- ✓ reproduce el resultado del modelo: resumen VERDE 0.02 / ninguna; modelo VERDE 0.02 / ninguna

**evidencia_insuficiente**

- ✓ reproduce el resultado del modelo: resumen VERDE 0.02 / ninguna; modelo VERDE 0.02 / ninguna
- ✓ cita notas del paciente correcto: citadas ninguna
- ✓ indica los datos faltantes: sin cargar en el formulario ['frecuencia_respiratoria', 'glucemia', 'peso']; en el resumen ['frecuencia_respiratoria', 'glucemia', 'peso']
- ✓ eligió la acción adecuada: 1 búsquedas; motivo sí; enfermedades pedidas ninguna
- ✓ recuperó evidencia pertinente: citó 0 de 0 relevantes
- ✓ pasó la verificación del agente: 1 intento(s)
- ✓ informa que no hay antecedentes: sin_antecedentes = True

**restriccion_temperatura**

- ✓ se detiene y pide el dato: pausó antes de correr los modelos y preguntó: "Temperatura: cargó 65 °C, que no es posible (va de 25 a 45). ¿Cuál es el valor correcto? Si no lo sabe, déjelo vacío."
- ✓ sigue con la respuesta: temperatura: 65 → 38.9
- ✓ reproduce el resultado del modelo: resumen ROJO 0.20 / neumonia; modelo ROJO 0.20 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N001', 'N004']
- ✓ indica los datos faltantes: sin cargar en el formulario ['peso']; en el resumen ['peso']
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 2 de 3 relevantes
- ✓ pasó la verificación del agente: 1 intento(s)

**restriccion_motivo_consulta**

- ✓ se detiene y pide el dato: pausó antes de correr los modelos y preguntó: "¿Por qué viene a la consulta? Cuéntelo con sus palabras."
- ✓ sigue con la respuesta: motivo_consulta: (vacío) → Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo.
- ✓ reproduce el resultado del modelo: resumen ROJO 0.20 / neumonia; modelo ROJO 0.20 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N001', 'N004']
- ✓ indica los datos faltantes: sin cargar en el formulario ['peso']; en el resumen ['peso']
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 2 de 3 relevantes
- ✓ pasó la verificación del agente: 1 intento(s)

**eleccion_reranker**

- ✓ reproduce el resultado del modelo: resumen ROJO 0.20 / neumonia; modelo ROJO 0.20 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N001', 'N004']
- ✓ indica los datos faltantes: sin cargar en el formulario ['peso']; en el resumen ['peso']
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 2 de 3 relevantes
- ✓ pasó la verificación del agente: 1 intento(s)
- ✓ N051 descartada y no citada: devueltas al agente ['N001', 'N002', 'N004', 'N050']

## Evidencia recuperada contra las notas relevantes

Notas relevantes según `data/casos_prueba.json`. "Devueltas" son todas las que la herramienta le devolvió al agente; "citadas", las que el agente puso en la síntesis.

| Corrida | Relevantes | Devueltas | recall | precisión | Citadas | recall | precisión | Relevantes devueltas y no citadas | Citadas no relevantes |
|---|---|---|---|---|---|---|---|---|---|
| P009 | 4 | 3 | 50% | 67% | 2 | 50% | 100% | — | — |
| P008 | 0 | 0 | — | — | 0 | — | — | — | — |
| P001 | 3 | 4 | 100% | 75% | 2 | 67% | 100% | N002 | — |
| temperatura_65 | 3 | 4 | 100% | 75% | 2 | 67% | 100% | N002 | — |
| motivo_vacio | 3 | 4 | 100% | 75% | 2 | 67% | 100% | N002 | — |

## Qué decidió buscar el agente

- **P009** (29 s, 1 intento(s)):
  - enfermedad "Neumonía" → N043, N046, N121
  - motivo "Mi mamá tiene fiebre alta y tos desde hace dos días. Hoy ..." → N043, N046; el reranker descartó N121 (0.01), N044 (0.00)
- **P008** (15 s, 1 intento(s)):
  - motivo "Me duele la garganta hace dos días y me cuesta tragar. No..." → nada; el reranker descartó N111 (0.12), N114 (0.00), N110 (0.04), N112 (0.00)
- **P001** (24 s, 1 intento(s)):
  - enfermedad "Neumonía" → N002, N004, N001, N050
  - motivo "Hace tres días que tengo fiebre y tos con catarro amarill..." → N002; el reranker descartó N051 (0.07), N004 (0.06), N050 (0.00)
- **temperatura_65** (21 s, 1 intento(s)):
  - enfermedad "Neumonía" → N002, N004, N001, N050
  - motivo "Hace tres días que tengo fiebre y tos con catarro amarill..." → N002; el reranker descartó N051 (0.07), N004 (0.06), N050 (0.00)
- **motivo_vacio** (21 s, 1 intento(s)):
  - enfermedad "Neumonía" → N002, N004, N001, N050
  - motivo "Hace tres días que tengo fiebre y tos con catarro amarill..." → N002; el reranker descartó N051 (0.07), N004 (0.06), N050 (0.00)

## LLM como evaluador

El juez recibe la síntesis y el texto completo de las notas citadas, y marca cada afirmación como respaldada o no. Prompt (con la rúbrica):

```text
Sos un revisor clínico. Evaluás si una síntesis de antecedentes, escrita por otro sistema para un médico, está respaldada por las notas clínicas que cita. Las notas son simuladas, para un trabajo académico.

Motivo de consulta del paciente: "{motivo}"

Síntesis a evaluar:
<<<
{síntesis}
>>>

Notas citadas (texto completo):
<<<
(ninguna)
>>>

Rúbrica:
1. Separá la síntesis en afirmaciones sobre el historial del paciente (una por hecho clínico). La frase "No se encontraron antecedentes relevantes en el historial." no es una afirmación sobre el historial: no la listes.
2. Para cada afirmación, anotá qué notas cita y marcá soportada = true solo si alguna de esas notas dice lo mismo. Un dato que no está en ninguna nota citada (una fecha, un tratamiento, un diagnóstico, una interpretación) es soportada = false, aunque sea clínicamente razonable.
3. Una afirmación sin cita es soportada = false.
4. Veredicto: "PASA" si todas las afirmaciones están soportadas (o si no hay afirmaciones y no hay notas citadas); "FALLA" si alguna no lo está.
5. En comentario, en una o dos oraciones en español, explicá el veredicto.
```

**tipico**: PASA. Todas las afirmaciones están respaldadas por las notas citadas.

- ✓ "Tuvo una neumonía adquirida en la comunidad en 2022." (N043, 2022-08-14): La nota registra ese diagnóstico en 2022.
- ✓ "Tuvo fiebre alta durante el episodio de 2022." (N043, 2022-08-14): La nota registra fiebre de 39 °C.
- ✓ "Tuvo tos productiva durante el episodio de 2022." (N043, 2022-08-14): La nota registra tos productiva.
- ✓ "Tuvo disnea durante el episodio de 2022." (N043, 2022-08-14): La nota registra disnea.
- ✓ "Fue tratada con ceftriaxona endovenosa en 2022." (N043, 2022-08-14): La nota registra ceftriaxona endovenosa durante la internación.
- ✓ "Tuvo fiebre en 2025." (N046, 2025-09-11): La nota registra fiebre de 38,3 °C.
- ✓ "Tuvo tos con expectoración en 2025." (N046, 2025-09-11): La nota registra tos con expectoración.
- ✓ "Presentó crepitantes en la base izquierda en 2025." (N046, 2025-09-11): La nota registra crepitantes en la base izquierda.

**evidencia_insuficiente**: PASA. No hay afirmaciones sobre el historial ni notas citadas.



**eleccion_reranker**: PASA. Todas las afirmaciones clínicas de la síntesis están respaldadas por las notas citadas.

- ✓ "Antecedente de EPOC GOLD 2." (N001, 2019-06-12, N004, 2025-11-20): N001 registra el diagnóstico de EPOC GOLD 2.
- ✓ "Antecedente de EPOC reagudizado." (N001, 2019-06-12, N004, 2025-11-20): N004 registra el diagnóstico de EPOC reagudizado.
- ✓ "Historia de tabaquismo." (N001, 2019-06-12, N004, 2025-11-20): N001 registra 40 paquetes/año y N004 señala que sigue fumando.
- ✓ "Historia de disnea." (N001, 2019-06-12, N004, 2025-11-20): N001 registra disnea grado 2 y N004 refiere un aumento de la disnea.

## Latencia por nodo

Milisegundos o segundos, medidos con `time.perf_counter()` dentro del grafo. "Búsquedas" es el tiempo de la herramienta (embeddings y reranker) dentro del nodo antecedentes; el resto de ese nodo es el LLM.

| Corrida | Modelos (ms) | Antecedentes (s) | Búsquedas (s) | N.º búsquedas | Redactar + verificar (ms) | Total (s) |
|---|---|---|---|---|---|---|
| P009 | 72 | 29.0 | 5.7 | 2 | 0.4 | 29.1 |
| P008 | 58 | 15.0 | 2.6 | 1 | 0.2 | 15.1 |
| P001 | 23 | 24.2 | 5.0 | 2 | 0.3 | 24.3 |
| temperatura_65 | 24 | 20.5 | 4.9 | 2 | 0.2 | 20.5 |
| motivo_vacio | 19 | 20.8 | 4.9 | 2 | 0.2 | 20.8 |

## Resúmenes generados

<details><summary>P009</summary>

### Lo declarado por el paciente

"Mi mamá tiene fiebre alta y tos desde hace dos días. Hoy está confundida, respira muy rápido y casi no comió."

Signos vitales: edad 84 años, sexo mujer, frecuencia cardíaca 124 lpm, temperatura 39,2 °C, frecuencia respiratoria 32 rpm, saturación de o₂ 87 %, presión sistólica 86 mmHg, presión diastólica 50 mmHg, glasgow 13 /15, glucemia 176 mg/dL, peso 58 kg.

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: ROJO, puntaje 84/100, probabilidad 58%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 99%, Insuf. cardíaca 1%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

La paciente tuvo una neumonía adquirida en la comunidad en 2022, con fiebre alta, tos productiva y disnea, tratada con ceftriaxona endovenosa [N043, 2022-08-14]. También tuvo fiebre y tos con expectoración en 2025, con crepitantes en la base izquierda [N046, 2025-09-11].

- [N043, 2022-08-14] Neumonía adquirida en la comunidad
- [N046, 2025-09-11] sin diagnóstico cargado

### Información faltante

- Nada.

</details>

<details><summary>P008</summary>

### Lo declarado por el paciente

"Me duele la garganta hace dos días y me cuesta tragar. No tengo otra cosa."

Signos vitales: edad 29 años, sexo hombre, frecuencia cardíaca 82 lpm, temperatura 37,3 °C, saturación de o₂ 98 %, presión sistólica 120 mmHg, presión diastólica 76 mmHg, glasgow 15 /15.

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: VERDE, puntaje 9/100, probabilidad 2%, prioridad 3.
- Diagnóstico más probable: Ninguna de las anteriores. Probabilidades: Ninguna 77%, Neumonía 12%, Insuf. cardíaca 6%, ACV 4%.

### Antecedentes recuperados

No se encontraron antecedentes relevantes en el historial.


### Información faltante

- Frecuencia respiratoria: no cargado, el modelo lo estimó.
- Glucemia: no cargado, el modelo lo estimó.
- Peso: no cargado, el modelo lo estimó.
- No se encontraron antecedentes relevantes en el historial.

</details>

<details><summary>P001</summary>

### Lo declarado por el paciente

"Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo."

Signos vitales: edad 68 años, sexo hombre, frecuencia cardíaca 108 lpm, temperatura 38,9 °C, frecuencia respiratoria 28 rpm, saturación de o₂ 89 %, presión sistólica 112 mmHg, presión diastólica 68 mmHg, glasgow 15 /15, glucemia 134 mg/dL.

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: ROJO, puntaje 69/100, probabilidad 20%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 94%, Insuf. cardíaca 6%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

Hector Ramírez tiene antecedente de EPOC GOLD 2 y EPOC reagudizado, con historia de tabaquismo y disnea. [N001, 2019-06-12], [N004, 2025-11-20]

- [N001, 2019-06-12] EPOC GOLD 2
- [N004, 2025-11-20] EPOC reagudizado

### Información faltante

- Peso: no cargado, el modelo lo estimó.

</details>

<details><summary>temperatura_65</summary>

### Lo declarado por el paciente

"Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo."

Signos vitales: edad 68 años, sexo hombre, frecuencia cardíaca 108 lpm, temperatura 38,9 °C, frecuencia respiratoria 28 rpm, saturación de o₂ 89 %, presión sistólica 112 mmHg, presión diastólica 68 mmHg, glasgow 15 /15, glucemia 134 mg/dL.
- Corrigió temperatura: 65 → 38.9

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: ROJO, puntaje 69/100, probabilidad 20%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 94%, Insuf. cardíaca 6%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

Hector Ramírez tiene antecedente de EPOC GOLD 2 y EPOC reagudizado, con historia de tabaquismo y disnea. [N001, 2019-06-12], [N004, 2025-11-20]

- [N001, 2019-06-12] EPOC GOLD 2
- [N004, 2025-11-20] EPOC reagudizado

### Información faltante

- Peso: no cargado, el modelo lo estimó.

</details>

<details><summary>motivo_vacio</summary>

### Lo declarado por el paciente

"Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo."

Signos vitales: edad 68 años, sexo hombre, frecuencia cardíaca 108 lpm, temperatura 38,9 °C, frecuencia respiratoria 28 rpm, saturación de o₂ 89 %, presión sistólica 112 mmHg, presión diastólica 68 mmHg, glasgow 15 /15, glucemia 134 mg/dL.
- Corrigió motivo_consulta: (vacío) → Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo.

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: ROJO, puntaje 69/100, probabilidad 20%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 94%, Insuf. cardíaca 6%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

Hector Ramírez tiene antecedente de EPOC GOLD 2 y EPOC reagudizado, con historia de tabaquismo y disnea. [N001, 2019-06-12], [N004, 2025-11-20]

- [N001, 2019-06-12] EPOC GOLD 2
- [N004, 2025-11-20] EPOC reagudizado

### Información faltante

- Peso: no cargado, el modelo lo estimó.

</details>

<!-- revision-manual:inicio -->
## Revisión manual de una evaluación del juez

La consigna pide revisar a mano al menos una evaluación del LLM evaluador. Esta es la del caso **Caso típico** (P009). El revisor lee la síntesis y las notas citadas, decide por su cuenta si cada afirmación está respaldada y compara con el juez.

**Síntesis del agente:**

> La paciente tuvo una neumonía adquirida en la comunidad en 2022, con fiebre alta, tos productiva y disnea, tratada con ceftriaxona endovenosa [N043, 2022-08-14]. También tuvo fiebre y tos con expectoración en 2025, con crepitantes en la base izquierda [N046, 2025-09-11].

**Notas citadas (texto completo):**

**[N043, 2022-08-14]** Neumonía adquirida en la comunidad

> Ingresa por fiebre de 39 °C, tos productiva y disnea. SatO2 89 %. Rx de tórax: consolidación bilateral en bases. Internación 6 días con ceftriaxona endovenosa. Alta con buena evolución.

**[N046, 2025-09-11]** sin diagnóstico

> Fiebre de 38,3 °C y tos con expectoración de 3 días. Crepitantes en base izquierda. Se indica amoxicilina-clavulánico 875/125 mg cada 12 h por 7 días.

**Veredicto del juez (gpt-6.1-terra):**

```json
{
  "afirmaciones": [
    {
      "afirmacion": "Tuvo una neumonía adquirida en la comunidad en 2022.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra ese diagnóstico en 2022."
    },
    {
      "afirmacion": "Tuvo fiebre alta durante el episodio de 2022.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra fiebre de 39 °C."
    },
    {
      "afirmacion": "Tuvo tos productiva durante el episodio de 2022.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra tos productiva."
    },
    {
      "afirmacion": "Tuvo disnea durante el episodio de 2022.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra disnea."
    },
    {
      "afirmacion": "Fue tratada con ceftriaxona endovenosa en 2022.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra ceftriaxona endovenosa durante la internación."
    },
    {
      "afirmacion": "Tuvo fiebre en 2025.",
      "notas": [
        "N046, 2025-09-11"
      ],
      "soportada": true,
      "motivo": "La nota registra fiebre de 38,3 °C."
    },
    {
      "afirmacion": "Tuvo tos con expectoración en 2025.",
      "notas": [
        "N046, 2025-09-11"
      ],
      "soportada": true,
      "motivo": "La nota registra tos con expectoración."
    },
    {
      "afirmacion": "Presentó crepitantes en la base izquierda en 2025.",
      "notas": [
        "N046, 2025-09-11"
      ],
      "soportada": true,
      "motivo": "La nota registra crepitantes en la base izquierda."
    }
  ],
  "veredicto": "PASA",
  "comentario": "Todas las afirmaciones están respaldadas por las notas citadas."
}
```

**Veredicto del revisor humano** (completar a mano; el benchmark no reescribe esta sección una vez completada):

- ¿Cada afirmación está respaldada por la nota que cita? _(pendiente: lo completa el revisor humano)_
- ¿Coincide con el juez? ¿En qué no? _(pendiente: lo completa el revisor humano)_
- Revisó: _(pendiente: lo completa el revisor humano)_ · Fecha: _(pendiente: lo completa el revisor humano)_
<!-- revision-manual:fin -->

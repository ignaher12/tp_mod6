# Benchmark del agente

Generado por `uv run python -m tp_mod6.agente.benchmark`. No editar a mano, salvo la sección "Revisión manual". El diseño del agente está en [diseno.md](diseno.md#11-agente).

- Agente: `qwen3:8b` en Ollama, temperatura 0. Juez: `gpt-6.1-terra` (OpenAI).
- Cada caso corre el agente completo: validar, modelos, búsquedas del LLM, juicio del LLM sobre cada nota devuelta, redacción y verificación.
- Resultado: **6 de 6 casos pasan**. Un caso pasa si pasan todos sus chequeos automáticos y el juez no da FALLA.

**Antes de este diseño.** El LLM juzgaba las notas y escribía la síntesis libre en un solo paso. En P001 las búsquedas le devolvían 3 notas relevantes (N001 EPOC, N002 una neumonía anterior que no se nombra, N004 EPOC reagudizado): citaba N001 y N004 y omitía N002. Con una instrucción que insistía en citar todas, citó solo N002, en 8 oraciones. Ahora el LLM juzga cada nota por separado y el código cita cada una que sirve (ver [diseno.md](diseno.md#11-agente)).

## Casos

| Caso | Categoría | Entrada | Esperado | Observado | Juez | Resultado |
|---|---|---|---|---|---|---|
| tipico | Caso típico | P009 (Elena, 84 años): fiebre, tos y confusión; saturación 87 % | Triaje ROJO (lo que da el modelo), neumonía, cita N043 y N046 | ROJO, Neumonía 99%; cita N043, N046 | PASA | **PASS** |
| dato_faltante | Dato faltante | P008 (Tomás): dolor de garganta; sin cargar frecuencia_respiratoria, glucemia, peso | La sección Información faltante lista frecuencia_respiratoria, glucemia, peso como estimados | no cargados en el resumen: glucemia, peso, frecuencia_respiratoria | no aplica | **PASS** |
| evidencia_insuficiente | Búsqueda con evidencia insuficiente | P008: su historial no tiene nada relacionado con el dolor de garganta | No cita notas y dice "No se encontraron antecedentes relevantes en el historial." | devolvieron notas: ninguna; cita ninguna; síntesis: "No se encontraron antecedentes relevantes en el historial." | PASA | **PASS** |
| restriccion_temperatura | Restricción incumplida | P001 con temperatura 65 °C (rango 25 a 45) | El grafo se pausa y pregunta por temperatura; al contestar (contesta 38,9) termina | pregunta: "Temperatura: cargó 65 °C, que no es posible (va de 25 a 45). ¿Cuál es el valor correcto? Si no lo sabe, déjelo vacío."; después: ROJO, Neumonía 94%; cita N001, N002, N004 | no aplica | **PASS** |
| restriccion_motivo_consulta | Restricción incumplida | P001 con el motivo de consulta vacío | El grafo se pausa y pregunta por motivo_consulta; al contestar (contesta su motivo) termina | pregunta: "¿Por qué viene a la consulta? Cuéntelo con sus palabras."; después: ROJO, Neumonía 94%; cita N001, N002, N004 | no aplica | **PASS** |
| eleccion_reranker | A elección: negativo difícil | P001 (Héctor): fiebre y dolor de costado; su historial tiene una fisura de costilla con dolor al respirar (N051) | El reranker descarta N051 en la búsqueda por motivo y el resumen no la cita | descartadas por el reranker: ['N004', 'N050', 'N051']; ROJO, Neumonía 94%; cita N001, N002, N004 | PASA | **PASS** |

## Chequeos automáticos

Qué mira cada uno:

- **reproduce el resultado del modelo**: vuelve a correr los dos modelos con el formulario final y compara banda, probabilidad, diagnóstico y las 4 probabilidades con las del resumen.
- **cita notas del paciente correcto**: toda nota nombrada en la síntesis existe y es del paciente.
- **indica los datos faltantes**: los signos vitales sin cargar en el formulario son los que lista la sección Información faltante, y aparecen en el texto.
- **eligió la acción adecuada**: buscó con el motivo de consulta y con cada enfermedad de `diagnosticos_a_buscar()`, y no citó notas que no le devolvió la herramienta. En los casos de restricción incumplida, además, se detuvo a preguntar.
- **recuperó evidencia pertinente**: todo lo citado está entre las notas relevantes marcadas a mano en `data/casos_prueba.json`.
- **citó todas las relevantes que recibió**: cada nota relevante que devolvió alguna de sus búsquedas aparece citada en la síntesis.
- **pasó la verificación del agente**: el nodo `verificar` no encontró problemas (el LLM juzgó cada nota devuelta, toda nota que sirve está citada, las citas existen, son del paciente y las devolvió una búsqueda, los números son los de los modelos y están los datos faltantes).

**tipico**

- ✓ reproduce el resultado del modelo: resumen ROJO 0.67 / neumonia; modelo ROJO 0.67 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N043', 'N046']
- ✓ indica los datos faltantes: sin cargar en el formulario ninguno; en el resumen ninguno
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 2 de 4 relevantes
- ✓ citó todas las relevantes que recibió: citó 2 de 2 relevantes recibidas
- ✓ pasó la verificación del agente: sin fallas
- ✓ neumonía y cita N043 y N046: citadas ['N043', 'N046']

**dato_faltante**

- ✓ indica los datos faltantes: sin cargar en el formulario ['frecuencia_respiratoria', 'glucemia', 'peso']; en el resumen ['frecuencia_respiratoria', 'glucemia', 'peso']
- ✓ reproduce el resultado del modelo: resumen VERDE 0.04 / ninguna; modelo VERDE 0.04 / ninguna

**evidencia_insuficiente**

- ✓ reproduce el resultado del modelo: resumen VERDE 0.04 / ninguna; modelo VERDE 0.04 / ninguna
- ✓ cita notas del paciente correcto: citadas ninguna
- ✓ indica los datos faltantes: sin cargar en el formulario ['frecuencia_respiratoria', 'glucemia', 'peso']; en el resumen ['frecuencia_respiratoria', 'glucemia', 'peso']
- ✓ eligió la acción adecuada: 1 búsquedas; motivo sí; enfermedades pedidas ninguna
- ✓ recuperó evidencia pertinente: citó 0 de 0 relevantes
- ✓ citó todas las relevantes que recibió: citó 0 de 0 relevantes recibidas
- ✓ pasó la verificación del agente: sin fallas
- ✓ informa que no hay antecedentes: sin_antecedentes = True

**restriccion_temperatura**

- ✓ se detiene y pide el dato: pausó antes de correr los modelos y preguntó: "Temperatura: cargó 65 °C, que no es posible (va de 25 a 45). ¿Cuál es el valor correcto? Si no lo sabe, déjelo vacío."
- ✓ sigue con la respuesta: temperatura: 65 → 38.9
- ✓ reproduce el resultado del modelo: resumen ROJO 0.30 / neumonia; modelo ROJO 0.30 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N001', 'N002', 'N004']
- ✓ indica los datos faltantes: sin cargar en el formulario ['peso']; en el resumen ['peso']
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 3 de 3 relevantes
- ✓ citó todas las relevantes que recibió: citó 3 de 3 relevantes recibidas
- ✓ pasó la verificación del agente: sin fallas

**restriccion_motivo_consulta**

- ✓ se detiene y pide el dato: pausó antes de correr los modelos y preguntó: "¿Por qué viene a la consulta? Cuéntelo con sus palabras."
- ✓ sigue con la respuesta: motivo_consulta: (vacío) → Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo.
- ✓ reproduce el resultado del modelo: resumen ROJO 0.30 / neumonia; modelo ROJO 0.30 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N001', 'N002', 'N004']
- ✓ indica los datos faltantes: sin cargar en el formulario ['peso']; en el resumen ['peso']
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 3 de 3 relevantes
- ✓ citó todas las relevantes que recibió: citó 3 de 3 relevantes recibidas
- ✓ pasó la verificación del agente: sin fallas

**eleccion_reranker**

- ✓ reproduce el resultado del modelo: resumen ROJO 0.30 / neumonia; modelo ROJO 0.30 / neumonia
- ✓ cita notas del paciente correcto: citadas ['N001', 'N002', 'N004']
- ✓ indica los datos faltantes: sin cargar en el formulario ['peso']; en el resumen ['peso']
- ✓ eligió la acción adecuada: 2 búsquedas; motivo sí; enfermedades pedidas ['neumonia']
- ✓ recuperó evidencia pertinente: citó 3 de 3 relevantes
- ✓ citó todas las relevantes que recibió: citó 3 de 3 relevantes recibidas
- ✓ pasó la verificación del agente: sin fallas
- ✓ N051 descartada y no citada: devueltas al agente ['N001', 'N002', 'N004', 'N050']

## Evidencia recuperada contra las notas relevantes

Notas relevantes según `data/casos_prueba.json`. "Devueltas" son todas las que la herramienta le devolvió al agente; "citadas", las que el LLM marcó que sirven (el código las cita todas).

| Corrida | Relevantes | Devueltas | recall | precisión | Citadas | recall | precisión | Relevantes devueltas y no citadas | Citadas no relevantes |
|---|---|---|---|---|---|---|---|---|---|
| P009 | 4 | 3 | 50% | 67% | 2 | 50% | 100% | — | — |
| P008 | 0 | 0 | — | — | 0 | — | — | — | — |
| P001 | 3 | 4 | 100% | 75% | 3 | 100% | 100% | — | — |
| temperatura_65 | 3 | 4 | 100% | 75% | 3 | 100% | 100% | — | — |
| motivo_vacio | 3 | 4 | 100% | 75% | 3 | 100% | 100% | — | — |

## Juicio de cada nota contra las notas relevantes

Para cada nota que le devolvieron las búsquedas, el LLM decide si sirve para la consulta. Se compara con las notas relevantes de `data/casos_prueba.json`: de las relevantes que recibió, cuántas marcó que sirven, y de las irrelevantes que recibió, cuántas marcó que no sirven.

| Corrida | Relevantes recibidas marcadas "sirve" | Irrelevantes recibidas marcadas "no sirve" | Desacuerdos |
|---|---|---|---|
| P009 | 2 de 2 | 1 de 1 | — |
| P008 | 0 de 0 | 0 de 0 | — |
| P001 | 3 de 3 | 1 de 1 | — |
| temperatura_65 | 3 de 3 | 1 de 1 | — |
| motivo_vacio | 3 de 3 | 1 de 1 | — |
| **Total** | **11 de 11** | **4 de 4** | |

Ningún desacuerdo: cada juicio coincide con casos_prueba.

## Qué decidió el agente

Las búsquedas que eligió y, debajo, el juicio de cada nota devuelta con la razón que dio el LLM.

- **P009** (26 s):
  - enfermedad "Neumonía" → N043, N046, N121
  - motivo "Mi mamá tiene fiebre alta y tos desde hace dos días. Hoy ..." → N043, N046; el reranker descartó N121 (0.01), N044 (0.00)
  - juicio N043: **sirve**. La nota menciona fiebre, tos y disnea, que son síntomas compatibles con neumonía, y describe una evolución con tratamiento y alta, lo cual es relevante para la consulta actual.
  - juicio N046: **sirve**. La nota menciona fiebre, tos y tratamiento con antibiótico, lo cual es relevante para evaluar neumonía.
  - juicio N121: **no sirve**. La nota no menciona fiebre, tos, confusión, dificultad respiratoria ni antecedentes de neumonía. No hay factores de riesgo ni tratamiento relacionado con la neumonía.
- **P008** (7 s):
  - motivo "Me duele la garganta hace dos días y me cuesta tragar. No..." → nada; el reranker descartó N111 (0.12), N114 (0.00), N110 (0.04), N112 (0.00)
- **P001** (35 s):
  - enfermedad "Neumonía" → N002, N004, N001, N050
  - motivo "Hace tres días que tengo fiebre y tos con catarro amarill..." → N002; el reranker descartó N051 (0.07), N004 (0.06), N050 (0.00)
  - juicio N002: **sirve**. La nota menciona fiebre, tos productiva, crepitantes en base derecha y consolidación en lóbulo inferior derecho, que son signos compatibles con neumonía, además de un tratamiento con antibiótico.
  - juicio N004: **sirve**. La nota menciona EPOC reagudizado, que es un factor de riesgo para neumonía, y también incluye síntomas como disnea y expectoración purulenta, que son relevantes para el diagnóstico.
  - juicio N001: **sirve**. La nota menciona EPOC, que es un factor de riesgo para neumonía, y el tabaquismo, lo cual también incrementa el riesgo.
  - juicio N050: **no sirve**. La nota no menciona fiebre, tos, catarro ni dificultad respiratoria, ni factores de riesgo como EPOC o tabaquismo. No hay relación con la neumonía.
- **temperatura_65** (39 s):
  - enfermedad "Neumonía" → N002, N004, N001, N050
  - motivo "Hace tres días que tengo fiebre y tos con catarro amarill..." → N002; el reranker descartó N051 (0.07), N004 (0.06), N050 (0.00)
  - juicio N002: **sirve**. La nota menciona fiebre, tos productiva, crepitantes en base derecha y consolidación en lóbulo inferior derecho, que son signos compatibles con neumonía, además de un tratamiento con antibiótico.
  - juicio N004: **sirve**. La nota menciona EPOC reagudizado, que es un factor de riesgo para neumonía, y también incluye síntomas como disnea y expectoración purulenta, que son relevantes para el diagnóstico.
  - juicio N001: **sirve**. La nota menciona EPOC, que es un factor de riesgo para neumonía, y el tabaquismo, lo cual también incrementa el riesgo.
  - juicio N050: **no sirve**. La nota no menciona fiebre, tos, catarro ni dificultad respiratoria, ni factores de riesgo como EPOC o tabaquismo. No hay relación con la neumonía.
- **motivo_vacio** (42 s):
  - enfermedad "Neumonía" → N002, N004, N001, N050
  - motivo "Hace tres días que tengo fiebre y tos con catarro amarill..." → N002; el reranker descartó N051 (0.07), N004 (0.06), N050 (0.00)
  - juicio N002: **sirve**. La nota menciona fiebre, tos productiva, crepitantes en base derecha y consolidación en lóbulo inferior derecho, que son signos compatibles con neumonía, además de un tratamiento con antibiótico.
  - juicio N004: **sirve**. La nota menciona EPOC reagudizado, que es un factor de riesgo para neumonía, y también incluye síntomas como disnea y expectoración purulenta, que son relevantes para el diagnóstico.
  - juicio N001: **sirve**. La nota menciona EPOC, que es un factor de riesgo para neumonía, y el tabaquismo, lo cual también incrementa el riesgo.
  - juicio N050: **no sirve**. La nota no menciona fiebre, tos, catarro ni dificultad respiratoria, ni factores de riesgo como EPOC o tabaquismo. No hay relación con la neumonía.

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

**tipico**: PASA. Todas las afirmaciones de la síntesis están respaldadas por las notas citadas.

- ✓ "Tuvo fiebre." (N043, 2022-08-14): La nota registra fiebre de 39 °C.
- ✓ "Tuvo tos." (N043, 2022-08-14): La nota registra tos productiva.
- ✓ "Tuvo disnea." (N043, 2022-08-14): La nota registra disnea.
- ✓ "Recibió ceftriaxona endovenosa." (N043, 2022-08-14): La nota registra internación con ceftriaxona endovenosa.
- ✓ "Fue dado de alta." (N043, 2022-08-14): La nota registra el alta.
- ✓ "Tuvo buena evolución al alta." (N043, 2022-08-14): La nota registra alta con buena evolución.
- ✓ "Tuvo fiebre." (N046, 2025-09-11): La nota registra fiebre de 38,3 °C.
- ✓ "Tuvo tos con expectoración." (N046, 2025-09-11): La nota registra tos con expectoración.
- ✓ "Se le indicó amoxicilina-clavulánico 875/125 mg cada 12 horas por 7 días." (N046, 2025-09-11): La nota registra el mismo tratamiento, dosis, frecuencia y duración.

**evidencia_insuficiente**: PASA. Según la rúbrica, no hay afirmaciones para evaluar ni notas citadas.



**eleccion_reranker**: PASA. Todas las afirmaciones de la síntesis están respaldadas por las notas que citan.

- ✓ "Tuvo EPOC." (N001, 2019-06-12): La nota registra EPOC GOLD 2.
- ✓ "Era tabaquista." (N001, 2019-06-12): La nota registra tabaquismo de 40 paquetes/año y consumo de 15 cigarrillos diarios.
- ✓ "Tuvo fiebre." (N002, 2023-07-03): La nota registra fiebre de 38,5 °C.
- ✓ "Tuvo tos productiva." (N002, 2023-07-03): La nota registra tos productiva de cuatro días.
- ✓ "Tuvo crepitantes en la base derecha." (N002, 2023-07-03): La nota describe crepitantes en base derecha.
- ✓ "Tuvo consolidación en el lóbulo inferior derecho." (N002, 2023-07-03): La radiografía descrita en la nota muestra esa consolidación.
- ✓ "Se le indicó amoxicilina-clavulánico 875/125 mg cada 12 horas por 7 días." (N002, 2023-07-03): La nota registra el mismo tratamiento, dosis, frecuencia y duración.
- ✓ "Tuvo aumento de la disnea." (N004, 2025-11-20): La nota registra aumento de la disnea.
- ✓ "Tuvo expectoración purulenta." (N004, 2025-11-20): La nota registra expectoración purulenta.
- ✓ "Se le indicó prednisona." (N004, 2025-11-20): La nota indica prednisona 40 mg/día por 5 días.
- ✓ "Se le indicó azitromicina." (N004, 2025-11-20): La nota indica azitromicina 500 mg/día por 3 días.
- ✓ "Seguía fumando." (N004, 2025-11-20): La nota dice que sigue fumando.

## Latencia por nodo

Milisegundos o segundos, medidos con `time.perf_counter()` dentro del grafo. "Búsquedas" es el tiempo de la herramienta (embeddings y reranker) dentro del nodo antecedentes; el resto de ese nodo es el LLM eligiendo qué buscar. "Juzgar" es el LLM juzgando las notas devueltas, una llamada por nota.

| Corrida | Modelos (ms) | Antecedentes (s) | Búsquedas (s) | N.º búsquedas | Juzgar (s) | N.º notas juzgadas | Redactar + verificar (ms) | Total (s) |
|---|---|---|---|---|---|---|---|---|
| P009 | 170 | 9.6 | 2.0 | 2 | 16.6 | 3 | 12.1 | 26.4 |
| P008 | 204 | 6.8 | 3.4 | 1 | 0.0 | 0 | 0.2 | 7.0 |
| P001 | 57 | 10.3 | 2.0 | 2 | 24.1 | 4 | 9.1 | 34.5 |
| temperatura_65 | 134 | 13.6 | 5.8 | 2 | 25.3 | 4 | 6.3 | 39.2 |
| motivo_vacio | 129 | 17.2 | 8.5 | 2 | 24.9 | 4 | 7.7 | 42.3 |

## Resúmenes generados

<details><summary>P009</summary>

### Lo declarado por el paciente

"Mi mamá tiene fiebre alta y tos desde hace dos días. Hoy está confundida, respira muy rápido y casi no comió."

Signos vitales: edad 84 años, sexo mujer, frecuencia cardíaca 124 lpm, temperatura 39,2 °C, frecuencia respiratoria 32 rpm, saturación de o₂ 87 %, presión sistólica 86 mmHg, presión diastólica 50 mmHg, glasgow 13 /15, glucemia 176 mg/dL, peso 58 kg.

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: ROJO, puntaje 86/100, probabilidad 67%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 99%, Insuf. cardíaca 1%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

Tuvo fiebre, tos y disnea; se le indicó ceftriaxona endovenosa y fue dado de alta con buena evolución [N043, 2022-08-14]. Tuvo fiebre y tos con expectoración; se le indicó amoxicilina-clavulánico 875/125 mg cada 12 h por 7 días [N046, 2025-09-11].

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

- Triaje: VERDE, puntaje 10/100, probabilidad 4%, prioridad 3.
- Diagnóstico más probable: Ninguna de las anteriores. Probabilidades: Ninguna 77%, Neumonía 12%, Insuf. cardíaca 6%, ACV 4%.

### Antecedentes recuperados

No se encontraron antecedentes relevantes en el historial.


### Información faltante

- Glucemia: no cargado, el modelo lo estimó.
- Peso: no cargado, el modelo lo estimó.
- Frecuencia respiratoria: no cargado, el modelo lo estimó.
- No se encontraron antecedentes relevantes en el historial.

</details>

<details><summary>P001</summary>

### Lo declarado por el paciente

"Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo."

Signos vitales: edad 68 años, sexo hombre, frecuencia cardíaca 108 lpm, temperatura 38,9 °C, frecuencia respiratoria 28 rpm, saturación de o₂ 89 %, presión sistólica 112 mmHg, presión diastólica 68 mmHg, glasgow 15 /15, glucemia 134 mg/dL.

### Resultado de los modelos (orientación, no diagnóstico)

- Triaje: ROJO, puntaje 71/100, probabilidad 30%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 94%, Insuf. cardíaca 6%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

Tuvo EPOC y es tabaquista [N001, 2019-06-12]. Tuvo fiebre, tos productiva, crepitantes en base derecha y consolidación en lóbulo inferior derecho; se le indicó amoxicilina-clavulánico 875/125 mg cada 12 h por 7 días [N002, 2023-07-03]. Tuvo aumento de disnea y expectoración purulenta; se le indicó prednisona y azitromicina. Sigue fumando [N004, 2025-11-20].

- [N001, 2019-06-12] EPOC GOLD 2
- [N002, 2023-07-03] sin diagnóstico cargado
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

- Triaje: ROJO, puntaje 71/100, probabilidad 30%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 94%, Insuf. cardíaca 6%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

Tuvo EPOC y es tabaquista [N001, 2019-06-12]. Tuvo fiebre, tos productiva, crepitantes en base derecha y consolidación en lóbulo inferior derecho; se le indicó amoxicilina-clavulánico 875/125 mg cada 12 h por 7 días [N002, 2023-07-03]. Tuvo aumento de disnea y expectoración purulenta; se le indicó prednisona y azitromicina. Sigue fumando [N004, 2025-11-20].

- [N001, 2019-06-12] EPOC GOLD 2
- [N002, 2023-07-03] sin diagnóstico cargado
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

- Triaje: ROJO, puntaje 71/100, probabilidad 30%, prioridad 1.
- Diagnóstico más probable: Neumonía. Probabilidades: Neumonía 94%, Insuf. cardíaca 6%, ACV 0%, Ninguna 0%.

### Antecedentes recuperados

Tuvo EPOC y es tabaquista [N001, 2019-06-12]. Tuvo fiebre, tos productiva, crepitantes en base derecha y consolidación en lóbulo inferior derecho; se le indicó amoxicilina-clavulánico 875/125 mg cada 12 h por 7 días [N002, 2023-07-03]. Tuvo aumento de disnea y expectoración purulenta; se le indicó prednisona y azitromicina. Sigue fumando [N004, 2025-11-20].

- [N001, 2019-06-12] EPOC GOLD 2
- [N002, 2023-07-03] sin diagnóstico cargado
- [N004, 2025-11-20] EPOC reagudizado

### Información faltante

- Peso: no cargado, el modelo lo estimó.

</details>

<!-- revision-manual:inicio -->
## Revisión manual de una evaluación del juez

La consigna pide revisar a mano al menos una evaluación del LLM evaluador. Esta es la del caso **Caso típico** (P009). El revisor lee la síntesis y las notas citadas, decide por su cuenta si cada afirmación está respaldada y compara con el juez.

**Síntesis del agente** (las oraciones del LLM con las citas que agrega el código):

> Tuvo fiebre, tos y disnea; se le indicó ceftriaxona endovenosa y fue dado de alta con buena evolución [N043, 2022-08-14]. Tuvo fiebre y tos con expectoración; se le indicó amoxicilina-clavulánico 875/125 mg cada 12 h por 7 días [N046, 2025-09-11].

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
      "afirmacion": "Tuvo fiebre.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra fiebre de 39 °C."
    },
    {
      "afirmacion": "Tuvo tos.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra tos productiva."
    },
    {
      "afirmacion": "Tuvo disnea.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra disnea."
    },
    {
      "afirmacion": "Recibió ceftriaxona endovenosa.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra internación con ceftriaxona endovenosa."
    },
    {
      "afirmacion": "Fue dado de alta.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra el alta."
    },
    {
      "afirmacion": "Tuvo buena evolución al alta.",
      "notas": [
        "N043, 2022-08-14"
      ],
      "soportada": true,
      "motivo": "La nota registra alta con buena evolución."
    },
    {
      "afirmacion": "Tuvo fiebre.",
      "notas": [
        "N046, 2025-09-11"
      ],
      "soportada": true,
      "motivo": "La nota registra fiebre de 38,3 °C."
    },
    {
      "afirmacion": "Tuvo tos con expectoración.",
      "notas": [
        "N046, 2025-09-11"
      ],
      "soportada": true,
      "motivo": "La nota registra tos con expectoración."
    },
    {
      "afirmacion": "Se le indicó amoxicilina-clavulánico 875/125 mg cada 12 horas por 7 días.",
      "notas": [
        "N046, 2025-09-11"
      ],
      "soportada": true,
      "motivo": "La nota registra el mismo tratamiento, dosis, frecuencia y duración."
    }
  ],
  "veredicto": "PASA",
  "comentario": "Todas las afirmaciones de la síntesis están respaldadas por las notas citadas."
}
```

**Veredicto del revisor humano** (completar a mano; el benchmark no reescribe esta sección una vez completada):

- ¿Cada afirmación está respaldada por la nota que cita? _(pendiente: lo completa el revisor humano)_
- ¿Coincide con el juez? ¿En qué no? _(pendiente: lo completa el revisor humano)_
- Revisó: _(pendiente: lo completa el revisor humano)_ · Fecha: _(pendiente: lo completa el revisor humano)_
<!-- revision-manual:fin -->

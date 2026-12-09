# Informe

Resumen del trabajo. Cada sección enlaza al documento con el detalle: el diseño y las decisiones en [diseno.md](docs/diseno.md), los modelos de ML en [clasificadores.md](docs/clasificadores.md) e [informe_modelo.md](docs/informe_modelo.md), y los resultados en [benchmark_resultados.md](docs/benchmark_resultados.md) y [benchmark_agente.md](docs/benchmark_agente.md).

## Problema y usuarios

Antes de una consulta, el paciente completa un formulario con su motivo de consulta y sus signos vitales. El sistema ordena la sala de espera por riesgo y le prepara al médico un resumen que separa lo que declaró el paciente, lo que estiman los modelos y los antecedentes de su historia clínica, con cada nota citada y la información que falta.

- **Paciente:** carga y corrige sus datos. Si falta el motivo o un valor es imposible (temperatura 65 °C), el sistema se lo pregunta.
- **Médico:** recibe el triaje, la orientación diagnóstica y el resumen. Decide siempre él: el sistema no diagnostica.

## Alcance

Es un trabajo académico. Los pacientes y sus 126 notas clínicas son inventados; el modelo de diagnóstico se entrenó con datos sintéticos. Se cubren los casos que pide la consigna y no más.

- **Condiciones:** neumonía, insuficiencia cardíaca, ACV, o ninguna de las tres.
- **Variables:** solo las que se conocen al llegar: edad, sexo, frecuencia cardíaca, temperatura, frecuencia respiratoria, saturación, presión sistólica y diastólica, Glasgow, glucemia y peso, más el motivo de consulta en texto libre ([diseno.md §7](docs/diseno.md#7-formulario-del-paciente)).

## Flujo

```mermaid
flowchart LR
    F[Formulario] --> V{validar}
    V -->|falta el motivo o hay un dato imposible| P([pregunta al paciente])
    P --> V
    V --> T[Modelo de triaje<br/>riesgo → banda]
    V --> D[Modelo de diagnóstico<br/>probabilidad de cada clase]
    D -->|enfermedades ≥ 20 %| A[LLM con una herramienta<br/>busca antecedentes]
    F -->|motivo de consulta| A
    H[(Notas del paciente<br/>índice de embeddings)] --> A
    A -->|notas devueltas| J[LLM juzga cada nota]
    T --> R[Resumen: lo arma el código<br/>y lo verifica]
    D --> R
    J -->|notas que sirven| R
```

El esqueleto es un grafo de LangGraph escrito en código. El LLM (Qwen3 8B, local con Ollama) decide solo dos cosas: con qué textos buscar y si cada nota devuelta sirve para la consulta. Correr los modelos, copiar sus números, poner las citas y verificar el resumen lo hace el código ([diseno.md §11](docs/diseno.md#11-agente)).

## Fuentes de datos

| Datos | Origen |
|---|---|
| Triaje | PhysioNet/CinC Challenge 2012, 3.600 pacientes de terapia intensiva, datos reales anonimizados (vía Kaggle, licencia ODC-By). Objetivo: muerte en el hospital. `data/raw/` |
| Diagnóstico | 3.000 casos sintéticos con distribuciones solapadas basadas en guías clínicas (NEWS2, CURB-65, AHA/ASA, ESC). `data/synthetic/` |
| Pacientes, notas y casos de prueba | Inventados: 9 pacientes, 126 notas con antecedentes relevantes, ruido y negativos difíciles. `data/*.json` |

## Decisiones de implementación

- **Frameworks.** LangGraph orquesta el flujo, guarda el estado y pausa para preguntar (`interrupt` y checkpointer en memoria). LangChain conecta el LLM, la herramienta de búsqueda, los embeddings y el índice vectorial. DeepAgents no se usa: el flujo es fijo y no necesita planificar tareas ni subagentes ([diseno.md §11.6](docs/diseno.md#116-frameworks)). No hay base NoSQL: el estado de una consulta pausada vive en memoria mientras el servidor está prendido ([diseno.md §12](docs/diseno.md#12-datos-y-persistencia)).
- **Modelos de ML.** Dos regresiones logísticas, interpretables y con probabilidades. El triaje usa splines y Glasgow por categorías, con probabilidades calibradas; las bandas salen de dos umbrales calculados sobre el entrenamiento. Su explicación es exacta: los aportes de cada dato suman el puntaje del modelo ([clasificadores.md](docs/clasificadores.md)).
- **RAG.** Una nota es un documento con su ID y su fecha. Se filtra por paciente antes de comparar. Se busca por el motivo de consulta y por cada enfermedad probable, por separado; un reranker revisa lo que trae el motivo ([diseno.md §13](docs/diseno.md#13-rag-corpus-y-estrategia-de-recuperación)).
- **Resumen.** El LLM juzga cada nota en una llamada aparte y escribe una oración por cada nota que sirve; el código le agrega la cita. Así ninguna nota que sirve queda sin citar y las descartadas se muestran con su razón.
- **Interfaz.** Una página web con la sala de espera y un panel de 7 pasos que muestra dónde actúa cada modelo, el RAG y el agente, y una API con documentación interactiva ([demo/README.md](demo/README.md)).

## Técnicas adicionales y cómo se verificaron

| Técnica | Qué aporta | Cómo se verificó |
|---|---|---|
| Reranker (Qwen3-Reranker 0.6B) | Descarta notas con los mismos síntomas por otra causa | Recall y precisión sin y con reranker, con el umbral elegido dejando un paciente afuera ([diseno.md §6.2](docs/diseno.md#62-evaluación-búsqueda-sin-reranker-vs-con-reranker)) |
| Splines y Glasgow por categorías | Riesgo en U de los signos vitales sin perder la explicación exacta | 18 intentos con validación cruzada 5×5 y tests pareados ([experimentos/triaje](experimentos/triaje/README.md)) |
| Explicación de cada predicción | El médico ve qué dato subió o bajó el riesgo | Test: los aportes reconstruyen la probabilidad en 69 pacientes (`tests/test_explicacion.py`) |
| Fairness por sexo | Compara el recall de mujeres y hombres | Validación cruzada con 5 semillas y la prueba ([informe_modelo.md](docs/informe_modelo.md)) |
| LLM como evaluador | Juzga si cada afirmación del resumen está en las notas citadas | Rúbrica y prompt en [benchmark_agente.md](docs/benchmark_agente.md), con una evaluación revisada a mano |

## Casos evaluados y resultados

**Modelos de ML sobre datos de evaluación** (20 % de prueba):

| Modelo | Métricas |
|---|---|
| Triaje | ROC-AUC 0,73 (0,69 en validación cruzada). En rojo detecta el 43 % de los que mueren, con precisión 0,32; en amarillo o rojo, el 71 %, con 0,25 |
| Diagnóstico | Accuracy 0,78, F1 macro 0,76, AUC 0,91 |

**Benchmark de los modelos:** 5 de 5 casos pasan ([benchmark_resultados.md](docs/benchmark_resultados.md)).

**Búsqueda de antecedentes** (9 pacientes, notas relevantes marcadas a mano): con el motivo y los diagnósticos, recall 92 % y precisión 51 % sin reranker; 88 % y 84 % con reranker. Con reranker, P008 da "no se encontraron antecedentes relevantes".

**Benchmark del agente:** 6 de 6 casos pasan, y el juez da PASA en los 3 que evalúa ([benchmark_agente.md](docs/benchmark_agente.md)).

| Caso | Entrada | Esperado | Resultado |
|---|---|---|---|
| Típico | P009, neumonía grave | Banda del modelo (ROJO), neumonía, cita N043 y N046 | Pasa |
| Dato faltante | P008 sin frecuencia respiratoria, glucemia ni peso | "Información faltante" los lista | Pasa |
| Evidencia insuficiente | P008, dolor de garganta | No cita notas y lo dice | Pasa |
| Restricción incumplida | P001 con temperatura 65 °C | Se detiene, pregunta y sigue con la respuesta | Pasa |
| Restricción incumplida | P001 sin motivo de consulta | Se detiene, pregunta y sigue con la respuesta | Pasa |
| A elección | P001, con una fisura de costilla en su historial | El reranker la descarta y el resumen no la cita | Pasa |

En cada caso se verifica que el resumen reproduce el resultado de los modelos, cita notas del paciente correcto, indica los datos faltantes, eligió las búsquedas adecuadas y citó toda nota relevante que recibió.

## Hallazgos

- **La similitud de embeddings no alcanza.** Con negativos difíciles, la mitad de lo que devuelve la búsqueda no sirve, y ningún puntaje mínimo separa las notas relevantes de las irrelevantes. El reranker sube la precisión de 51 % a 84 %, pero solo si revisa lo que trae el motivo de consulta: si revisa todo, borra los factores de riesgo (recall 58 %).
- **Un juicio por nota cita todo lo relevante.** Cuando el LLM juzgaba y redactaba en un solo paso, omitía una neumonía anterior que la nota no nombra (N002). Juzgando cada nota por separado, la cita.
- **El juez encontró interpretaciones.** En la primera versión, el resumen decía "lo que incrementa el riesgo de neumonía", algo que la nota no dice. Se cambió la instrucción y el juez pasó a aprobar.
- **El indicador de "no se midió" no se traslada al formulario.** En la terapia intensiva, no tener anotada la frecuencia respiratoria predecía la muerte; el formulario siempre la pide, así que el modelo le bajaba el riesgo a todos. Se sacó, aunque la AUC bajó ([informe_modelo.md](docs/informe_modelo.md#hallazgo)).

## Archivos de validación

| Qué | Archivo | Cómo se corre |
|---|---|---|
| Tests (modelos, RAG, agente con un LLM falso) | `tests/` | `uv run pytest` |
| Benchmark de los modelos | `src/tp_mod6/modelo/benchmark.py` → `docs/benchmark_resultados.md` | `uv run python -m tp_mod6.modelo.benchmark` |
| Evaluación del RAG | `src/tp_mod6/rag/evaluacion.py`, con `data/casos_prueba.json` | `uv run python -m tp_mod6.rag.evaluacion` |
| Benchmark del agente y juez | `src/tp_mod6/agente/benchmark.py` y `juez.py` → `docs/benchmark_agente.md` y `artefactos/benchmark_agente.json` | `uv run python -m tp_mod6.agente.benchmark` |
| Experimentos del triaje | `experimentos/triaje/` | ver su README |
| Métricas de los modelos | `artefactos/metrics.json`, `artefactos/diagnostico_metrics.json` | se escriben al entrenar |

## Limitaciones

- Pocos casos, inventados y conocidos: los umbrales y las instrucciones se ajustaron mirándolos ([diseno.md §15](docs/diseno.md#15-limitaciones)).
- Cuatro negativos difíciles pasan la búsqueda por diagnóstico, que el reranker no revisa; el juicio del agente los descarta.
- La razón que da el LLM al descartar una nota puede ser falsa, aunque la decisión sea correcta, y nada la verifica.
- El triaje está calibrado para una terapia intensiva, no para una sala de espera: sirve para ordenar, no como probabilidad literal. El diagnóstico es sintético y no es una herramienta clínica.
- Una consulta tarda de 7 a 50 segundos, porque el LLM corre en la computadora.

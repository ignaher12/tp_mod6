# Demo · Sala de Triaje

Front-end HTML que consume los **modelos reales** (triaje + orientación
diagnóstica) y la **búsqueda de antecedentes** (RAG) a través de un backend
FastAPI. La inferencia y la búsqueda corren en Python: no hay lógica de modelo
duplicada en el navegador.

Además del resultado, la página muestra qué pasa detrás de escena: qué validó,
qué predijo cada modelo y por qué, qué buscó el RAG y qué notas descartó. Está
pensada para que quien la corrija encuentre rápido cada punto de la consigna.

El último paso es el resumen para el médico, que arma el agente
(`src/tp_mod6/agente/`, ver `docs/diseno.md`, sección 11).

## Cómo levantarlo

Hace falta:

- Los dos modelos entrenados en `artefactos/`. Ya vienen en el repo; para volver a entrenarlos, ver `docs/clasificadores.md`.
- Ollama corriendo, con el modelo de embeddings y el LLM del agente descargados:

```bash
ollama pull qwen3-embedding:4b
ollama pull qwen3:8b
```

- El reranker `Qwen/Qwen3-Reranker-0.6B`. No hay que instalarlo: la primera vez que
  arranca el servidor lo descarga de Hugging Face (1,2 GB).

Desde la raíz del repo (`tp_mod6/`):

```bash
uv run python demo/server.py          # puerto 8000
uv run python demo/server.py 8765     # otro puerto
```

Al arrancar, el servidor calcula el embedding de las 126 notas de `data/notas.json`,
carga el reranker y corre la evaluación del RAG, sin y con reranker. Tarda menos de
un minuto (más la primera vez, por la descarga). Si Ollama no está corriendo, el
servidor no arranca.

Luego abrir en el navegador:

- **http://127.0.0.1:8000**: la Sala de Triaje (la interfaz).
- **http://127.0.0.1:8000/docs**: documentación interactiva de la API (Swagger),
  con el esquema de cada pedido y cada respuesta.

> El HTML necesita el servidor corriendo. Abrirlo con doble clic (`file://`) no
> funciona porque no habría backend.

## Qué muestra la página

Arriba hay dos pestañas, **Demo** y **Evaluación**, y una **guía rápida** plegada
que dice dónde ver cada punto de la consigna.

### Demo

- **La sala.** Los 9 pacientes de prueba esperan en la entrada. Se atiende a
  cualquiera tocándolo, o con "Llamar al siguiente". Al confirmar, se sienta en la
  sala de espera, ordenada por el riesgo que da el modelo de triaje, con el color
  de su banda.
- **Mostrador.** Sin nadie en el mostrador, lista los pacientes con el caso que
  muestra cada uno ("Caso grave", "Sin antecedentes · falta un dato"...). Con un
  paciente, muestra su formulario prellenado y editable:
  - El motivo de consulta dice que es obligatorio. Si se borra, no se envía y
    aparece un aviso.
  - Un signo vital vacío se marca con borde punteado: "no cargado · el modelo
    usará un valor estimado".
  - Un valor fuera de rango (por ejemplo, temperatura 65) pone el campo en rojo y
    un aviso arriba: se puede confirmar, pero el resultado no es confiable. Los
    rangos vienen del servidor.
  - Glucemia y peso dicen "lo usa solo el triaje", porque el modelo de diagnóstico no los usa.
    La frecuencia respiratoria dice "lo usa solo el diagnóstico", porque el triaje no la usa.
- **Detrás de escena.** Para el paciente seleccionado, siete pasos. Cada uno dice
  qué parte del sistema es (Formulario, Modelo ML, RAG o Agente), su
  resultado en una línea y cuánto tardó en el servidor. Un clic abre el detalle.
  "Abrir todo" los abre todos.
  1. **Validación del formulario.** Qué datos faltaron y con qué valor los estimó cada
     modelo, y qué datos están fuera de rango.
  2. **Modelo de triaje.** El puntaje de 0 a 100 sobre una barra con las tres
     bandas, un tercio cada una: amarillo desde el umbral de Youden y rojo desde el
     20 % de mayor riesgo del entrenamiento. "¿Por qué?": el aporte de cada dato, con barras hacia arriba o hacia
     abajo, y la cuenta que muestra que los aportes suman el puntaje del modelo.
     "Ficha del modelo": datos, objetivo, muestras, métricas y fairness por sexo.
  3. **Modelo de diagnóstico.** La probabilidad de cada diagnóstico, con una línea en el
     20 % y la marca "se busca" en las enfermedades que se buscan. "¿Por qué?" para
     el diagnóstico más probable, y su ficha.
  4. **Qué se busca y por qué.** El motivo de consulta, más cada enfermedad que
     llega al 20 %. Muestra el texto exacto de cada búsqueda.
  5. **Búsqueda en el historial.** "Se buscó solo en las N notas de este paciente
     (de 126 en total)". Todas sus notas, de mayor a menor similitud de embeddings, con
     la línea de la similitud mínima. Las candidatas dicen qué búsqueda las encontró y
     si las revisa el reranker. Las descartadas aparecen en gris, con el motivo.
     Cada nota se abre para leerla.
  6. **Reranker.** Las candidatas que trajo solo el motivo de consulta, de mayor a
     menor puntaje del reranker, con una barra y la línea del umbral (0,64). Cada
     una dice si quedó o se descartó, y su similitud de embeddings al lado. Debajo, las
     candidatas que pasaron directo porque las encontró una búsqueda por enfermedad.
     El resultado del paso son los antecedentes, o "No se encontraron antecedentes
     relevantes".
  7. **Resumen para el médico.** Lo arma el agente después de los pasos 1 a 6 y
     tarda de 7 a 50 segundos (el LLM corre en la computadora): mientras tanto
     muestra una ruedita y los segundos. Tiene 4 secciones con un color cada una:
     lo declarado por el paciente (gris), el resultado de los modelos (violeta,
     marcado como orientación), los antecedentes (azul: una oración del LLM por
     cada nota que sirve, con la cita como botón que abre la nota) y la
     información faltante (amarillo). "Qué decidió el agente" lista cada búsqueda
     que eligió el LLM y qué volvió; "Notas que el LLM juzgó que no sirven", cada nota
     devuelta que el LLM marcó "no sirve", con su razón; "Verificación", cada
     chequeo del resumen. Si el motivo está vacío o un dato es
     imposible (temperatura 65), el agente se detiene antes de correr los modelos y
     el paso muestra la pregunta con un campo para contestar; al contestar, sigue y
     la página vuelve a calcular los pasos 1 a 6 con el dato corregido.

### Evaluación

- **Ficha de cada modelo**, con las métricas sobre los datos de evaluación. Se leen
  de `artefactos/metrics.json` y `artefactos/diagnostico_metrics.json`, así que
  siempre corresponden al modelo entrenado.
- **Evaluación del RAG** sobre los 9 casos de `data/casos_prueba.json`, con la
  misma configuración que la demo (k = 4, puntaje mínimo 0,35), en tres variantes:
  solo el motivo, solo los diagnósticos que predice el modelo, y los dos. Cada una
  sin reranker, con reranker y el umbral elegido sin mirar al paciente evaluado (la
  estimación honesta), y con reranker y el umbral elegido con los 9 pacientes.
  Recall y precisión totales, si P008 devuelve nada, y el detalle por paciente con
  lo que descartó el reranker. Las decisiones y los números están en
  `docs/diseno.md`, sección 6.2.

La misma evaluación se corre desde la terminal:

```bash
uv run python -m tp_mod6.rag.evaluacion
```

## La API

Cada endpoint declara su respuesta con modelos de Pydantic. El esquema completo
está en `/docs`.

| Endpoint | Devuelve |
|---|---|
| `GET /api/pacientes` | `list[PacienteDemo]`: el `FormularioPaciente` de cada paciente de prueba más la `descripcion` de su caso. |
| `GET /api/sistema` | `Sistema`: la ficha de cada modelo, el rango válido de cada dato, el nombre de cada diagnóstico y la configuración de la búsqueda. |
| `GET /api/evaluacion` | `list[ResultadoModo]`: la evaluación del RAG, sin y con reranker. Se calcula al arrancar. |
| `POST /api/predecir` | `Resultado`, a partir de un `FormularioPaciente`. |
| `POST /api/agente` | `Pausa` o `Listo`, a partir de un `BorradorFormulario` (como el formulario, pero acepta el motivo vacío). `Pausa` trae las preguntas; `Listo`, el resumen, la verificación, las búsquedas del agente y el tiempo de cada nodo. |
| `POST /api/agente/{id_consulta}/reanudar` | `Pausa` o `Listo`, a partir de las `Respuestas` del paciente a una consulta pausada. |

`POST /api/predecir` recibe un `FormularioPaciente` (`src/tp_mod6/contratos.py`).
`id_paciente`, `nombre` y `motivo_consulta` son obligatorios. Los signos vitales
son opcionales. Por ejemplo, P001:

```json
{"id_paciente":"P001","nombre":"Héctor Ramírez",
 "motivo_consulta":"Hace tres días que tengo fiebre y tos con catarro amarillo. Me cuesta respirar y me duele el costado derecho cuando respiro hondo.",
 "edad":68,"sexo":1,"frecuencia_cardiaca":108,"temperatura":38.9,
 "frecuencia_respiratoria":28,"saturacion_o2":89,"presion_sistolica":112,
 "presion_diastolica":68,"glasgow":15,"glucemia":134}
```

La respuesta (`Resultado`, en `demo/server.py`) tiene cuatro partes:

- `triaje`: la `PrediccionRiesgo`, los umbrales de las bandas y la `Explicacion`.
- `diagnostico`: la `PrediccionDiagnostico`, la `Explicacion` de la clase más
  probable y un aviso.
- `busqueda`: las enfermedades buscadas, las `Consulta` (fuente y texto), cuántas
  notas tiene el paciente, todas sus notas puntuadas (`NotaPuntuada`, con el
  puntaje de embeddings y el del reranker si la revisó) y los `antecedentes`
  (`NotaRecuperada`, las notas que quedan después del reranker).
- `tiempos_ms`: cuánto tardó cada paso, con la búsqueda por embeddings y el
  reranker por separado.

Sobre los antecedentes:

- Están ordenados de mayor a menor `puntaje`. Solo incluyen notas con puntaje de
  al menos `PUNTAJE_MINIMO` (0,35, en `src/tp_mod6/rag/busqueda.py`).
- Si solo la encontró la búsqueda por motivo, `puntaje_reranker` es el puntaje del
  reranker, y es de al menos `UMBRAL_RERANKER` (0,64, en `reranker.py`). Si la
  encontró una búsqueda por diagnóstico, es `null`.
- `encontrada_por` dice qué búsqueda encontró la nota: `"motivo_consulta"` o el
  valor de un diagnóstico (`"neumonia"`).
- Una lista vacía significa que no se encontraron antecedentes relevantes.

Caso exitoso: el ejemplo de arriba devuelve banda **ROJO** (0,30), **Neumonía** como
diagnóstico más probable y las notas N002, N004, N001 y N050. El reranker descartó
N051, una fisura de costilla.

Caso problemático (dato fuera de rango): enviar p.ej. `"temperatura":65` devuelve
`valido = false` en las dos predicciones, y `fuera_de_rango` trae
`{"campo":"temperatura","valor":65.0,"minimo":25.0,"maximo":45.0}`.

Caso sin antecedentes: P008 (dolor de garganta) devuelve `antecedentes: []`.

Un `motivo_consulta` vacío se rechaza con error 422.

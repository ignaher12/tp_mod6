# Demo · Sala de Triaje

Front-end HTML que consume los **modelos reales** (triaje + orientación
diagnóstica) y la **búsqueda de antecedentes** (RAG) a través de un backend
FastAPI. La inferencia y la búsqueda corren en Python: no hay lógica de modelo
duplicada en el navegador.

La página todavía no arma el resumen para el médico. Eso lo va a hacer el agente,
que no está escrito.

## Cómo levantarlo

Hace falta:

- Los dos modelos entrenados en `artefactos/` (ver `docs/clasificadores.md`).
- Ollama corriendo, con el modelo de embeddings descargado:

```bash
ollama pull qwen3-embedding:4b
```

Desde la raíz del repo (`tp_mod6/`):

```bash
uv run python demo/server.py
```

Al arrancar, el servidor calcula el embedding de las 47 notas de `data/notas.json`.
Tarda unos segundos. Si Ollama no está corriendo, el servidor no arranca.

Luego abrir en el navegador:

- **http://127.0.0.1:8000**: la Sala de Triaje (la interfaz).
- **http://127.0.0.1:8000/docs**: documentación interactiva de la API (Swagger).

> El HTML necesita el servidor corriendo: hace `fetch` a `/api/pacientes` y a `/api/predecir`.
> Abrirlo con doble clic (`file://`) no funciona porque no habría backend.

## Flujo

1. La página pide los pacientes de prueba (P001 a P009, `data/pacientes.json`) y
   los pone en la **sala de llegada**, con su nombre.
2. "Llamar al siguiente" lo pasa al **mostrador** con el formulario prellenado y
   editable: el motivo de consulta y los signos vitales. El motivo es obligatorio.
3. Al **confirmar**, el front envía el formulario al servidor. El servidor ejecuta
   los dos modelos y busca los antecedentes del paciente.
4. El paciente entra en la **lista de espera** ordenado por la probabilidad de
   riesgo del triaje, con su banda (rojo/amarillo/verde).
5. Al tocar un paciente sentado, el panel de detalle muestra las probabilidades de
   cada diagnóstico y sus **antecedentes**: cada nota encontrada con su ID y su
   fecha, su diagnóstico si tiene, qué búsqueda la encontró y su texto. Si no hay
   notas relevantes, muestra "No se encontraron antecedentes relevantes en el
   historial del paciente."

## La API

`GET /api/pacientes` devuelve la lista de formularios de `data/pacientes.json`.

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

La respuesta tiene tres partes:

```json
{"triage":{"probabilidad":0.2939,"banda":"AMARILLO","prioridad":2,
           "features_faltantes":["peso"],"fuera_de_rango":[],"valido":true},
 "diagnostico":{"prediccion":"Neumonía","confianza":0.9406,"ranking":[...],"nota":"..."},
 "antecedentes":[{"id_nota":"N002","fecha":"2023-07-03","diagnostico":null,
                  "texto":"Consulta por fiebre de 38,5 °C y tos productiva...",
                  "puntaje":0.609,"encontrada_por":["Motivo de consulta","Neumonía"]},
                 ...]}
```

- `antecedentes` está ordenado de mayor a menor `puntaje`. Solo incluye notas con
  puntaje de al menos `PUNTAJE_MINIMO` (0,35, en `src/tp_mod6/rag/busqueda.py`).
- `encontrada_por` dice qué búsqueda encontró la nota: "Motivo de consulta" o el
  nombre de un diagnóstico.
- Una lista vacía significa que no se encontraron antecedentes relevantes.

Caso exitoso: el ejemplo de arriba devuelve banda **AMARILLO**, **Neumonía** como
diagnóstico más probable y las notas N002, N004 y N001.

Caso problemático (dato fuera de rango): enviar p.ej. `"temperatura":65`
devuelve `triage.valido = false` y lista el campo en `fuera_de_rango`.

Caso sin antecedentes: P008 (dolor de garganta) devuelve `antecedentes: []`.

Un `motivo_consulta` vacío se rechaza con error 422.

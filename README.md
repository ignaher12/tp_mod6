# Asistente para preparar una consulta médica

Trabajo práctico: ver [CONSIGNA.md](CONSIGNA.md). El diseño y las decisiones están en [docs/diseno.md](docs/diseno.md).

## Instalación

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

El RAG calcula los embeddings en la computadora con [Ollama](https://ollama.com/). Instalarlo y descargar el modelo:

```bash
ollama pull qwen3-embedding:4b
```

La búsqueda también usa un reranker local, `Qwen/Qwen3-Reranker-0.6B`. No hay que
instalarlo aparte: la primera vez que corre la demo, la evaluación o los tests, se
descarga solo de Hugging Face (1,2 GB, queda en `~/.cache/huggingface`). Corre en la
GPU de Apple (MPS) si está, y si no en el procesador.

## Puesta en marcha

1. **Datos del modelo de triaje:** descargar el dataset de Kaggle
   [`death-classification-icu`](https://www.kaggle.com/datasets/fdemoribajolin/death-classification-icu)
   y descomprimir `X_train_2025.csv` e `y_train_2025.csv` en `data/raw/`.
2. **Entrenar los modelos** (se guardan en `artefactos/`, fuera de git):

   ```bash
   uv run python -m tp_mod6.modelo.train                 # triaje (riesgo de mortalidad)
   uv run python -m tp_mod6.modelo.diagnostico.generate  # dataset sintético de diagnóstico
   uv run python -m tp_mod6.modelo.diagnostico.train     # orientación diagnóstica
   ```

## Correr la demo (sala de triaje)

Levanta un servidor FastAPI que ejecuta los modelos reales, busca los antecedentes
de cada paciente y sirve el front. Necesita Ollama corriendo con
`qwen3-embedding:4b`. La primera vez descarga el reranker (ver Instalación).

```bash
uv run python demo/server.py
```

- **http://127.0.0.1:8000** — la sala de triaje (interfaz)
- **http://127.0.0.1:8000/docs** — API con documentación interactiva (Swagger)

Caso exitoso: llamar al paciente #1 (Héctor, P001) y confirmar → banda
**AMARILLO**, orientación **Neumonía** y los antecedentes N002, N004, N001 y N050.
El paso "Reranker" muestra que descartó la fisura de costilla (N051).
Caso problemático: editar su temperatura a `65` → el sistema marca el valor
fuera de rango (`valido=false`). Caso sin antecedentes: el paciente #8 (Tomás,
P008). Más detalle en [demo/README.md](demo/README.md).

## Tests y evaluación

```bash
uv run pytest                               # 5 casos de validación + guardas del modelo
uv run python -m tp_mod6.modelo.benchmark   # regenera docs/benchmark_resultados.md
uv run python scripts/graficos_eval.py      # regenera los gráficos de docs/img/
uv run python -m tp_mod6.rag.evaluacion     # búsqueda de antecedentes, sin y con reranker
```

Evaluación documentada en [docs/benchmark_resultados.md](docs/benchmark_resultados.md)
e [docs/informe_modelo.md](docs/informe_modelo.md).

## Integración con el RAG

El modelo expone interfaces estables en `src/tp_mod6/modelo/`:

```python
from tp_mod6.modelo import predecir_diagnostico
from tp_mod6.rag.busqueda import buscar_antecedentes
from tp_mod6.rag.reranker import cargar_reranker

p = predecir_diagnostico(formulario) # recibe SignosVitales; FormularioPaciente lo es
p.probabilidades                     # {Diagnostico.NEUMONIA: 0.92, ...}
p.prediccion, p.confianza            # Diagnostico.NEUMONIA, 0.92

buscar_antecedentes(
    indice, id_paciente, motivo_consulta,
    diagnosticos=p.diagnosticos_a_buscar(),
    reranker=cargar_reranker(),      # sin reranker devuelve las candidatas
)
```

- `predecir_diagnostico()` devuelve un `PrediccionDiagnostico`, definido en
  `src/tp_mod6/contratos.py`. Las probabilidades usan `Diagnostico` como clave.
- `diagnosticos_a_buscar()` devuelve las enfermedades con probabilidad de al menos
  20 %, de más a menos probable, sin incluir `NINGUNA`. Es la entrada del RAG.
- `predecir(signos)` devuelve triaje + diagnóstico juntos (lo que consume el agente).

La demo muestra el triaje, el diagnóstico y los antecedentes de cada paciente.
Falta el resumen para el médico, que va a armar el agente.

## Organización

| Carpeta | Contenido | Responsable |
|---|---|---|
| `src/tp_mod6/modelo/` | Modelo de predicción (`predecir()`) | Modelo |
| `src/tp_mod6/rag/` | Búsqueda de antecedentes (`buscar_antecedentes()`) | RAG |
| `data/` | Datos simulados compartidos (pacientes, notas clínicas) | Ambos |
| `artefactos/` | Modelo entrenado, índices. No se sube a git | Cada uno localmente |

Cada parte se desarrolla en su propia rama (`modelo` y `rag`) y se integra en `main` con un pull request.

## Dependencias

- Agregar paquetes con `uv add <paquete>` y avisar al resto del equipo: el comando modifica `pyproject.toml` y `uv.lock`.
- Si al integrar hay conflicto en `uv.lock`, no editarlo a mano. Resolver primero `pyproject.toml`, quedarse con cualquiera de las dos versiones de `uv.lock` y regenerarlo:

  ```bash
  git checkout --theirs uv.lock
  uv lock
  git add uv.lock
  ```

## Tipos

- **En ejecución:** los datos que entran al sistema (formulario del paciente, notas clínicas, salida del modelo) se definen como modelos de [Pydantic](https://docs.pydantic.dev/). Pydantic rechaza los datos con campos faltantes o de tipo incorrecto.
- **Estáticos:** todo el código lleva anotaciones de tipo y se revisa con [Pyrefly](https://pyrefly.org/) en modo estricto. Toda función tiene que declarar el tipo de cada parámetro y del valor que devuelve.

Antes de subir cambios, correr:

```bash
uv run pyrefly check
```

Tiene que terminar con `0 errors`. Para ver los errores en el editor, instalar la extensión de Pyrefly (VS Code y Cursor).

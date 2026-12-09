# Asistente para preparar una consulta médica

Trabajo práctico: ver [CONSIGNA.md](CONSIGNA.md). El diseño y las decisiones están en [docs/diseno.md](docs/diseno.md).

## Instalación

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

El RAG calcula los embeddings en la computadora con [Ollama](https://ollama.com/). Instalarlo y descargar los modelos:

```bash
ollama pull qwen3-embedding:4b
ollama pull qwen3:8b             # el LLM del agente (5,2 GB)
```

La búsqueda también usa un reranker local, `Qwen/Qwen3-Reranker-0.6B`. No hay que
instalarlo aparte: la primera vez que corre la demo, la evaluación o los tests, se
descarga solo de Hugging Face (1,2 GB, queda en `~/.cache/huggingface`). Corre en la
GPU de Apple (MPS) si está, y si no en el procesador.

## Modelos entrenados

Los modelos entrenados y sus métricas están en `artefactos/`, en git: la demo, la
evaluación y los benchmarks funcionan sin entrenar nada.

Para volver a entrenarlos (opcional):

1. **Datos del modelo de triaje:** descargar el dataset de Kaggle
   [`death-classification-icu`](https://www.kaggle.com/datasets/fdemoribajolin/death-classification-icu)
   y descomprimir `X_train_2025.csv` e `y_train_2025.csv` en `data/raw/`. No está en
   git porque no se redistribuye. También lo necesitan `scripts/graficos_eval.py`, los
   experimentos de `experimentos/triaje/` y el test `tests/test_explicacion.py`, que
   comprueba la explicación con 60 pacientes de la prueba.
2. **Entrenar los modelos** (sobrescriben los archivos de `artefactos/`):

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
**ROJO**, orientación **Neumonía** y los antecedentes N002, N004, N001 y N050.
El paso "Reranker" muestra que descartó la fisura de costilla (N051). El paso 7
muestra el resumen para el médico que arma el agente: cita N001, N002 y N004, y
descarta la infección urinaria (N050) con su razón. Tarda de 7 a 50 segundos,
porque el LLM corre en la computadora.
Caso problemático: editar su temperatura a `65` → el sistema marca el valor
fuera de rango (`valido=false`) y el agente se detiene a preguntar el valor
correcto. Caso sin antecedentes: el paciente #8 (Tomás, P008). Más detalle en
[demo/README.md](demo/README.md).

## Tests y evaluación

```bash
uv run pytest                               # modelos, RAG, agente (con un LLM falso) y los 5 casos de validación
uv run python -m tp_mod6.modelo.benchmark   # regenera docs/benchmark_resultados.md
uv run python scripts/graficos_eval.py      # regenera los gráficos de docs/img/
uv run python -m tp_mod6.rag.evaluacion     # búsqueda de antecedentes, sin y con reranker
uv run python -m tp_mod6.agente.benchmark   # benchmark del agente: regenera docs/benchmark_agente.md
```

El benchmark del agente corre el agente completo sobre 6 casos (unos 3 minutos) y
necesita Ollama con `qwen3-embedding:4b` y `qwen3:8b`. Usa un modelo de OpenAI como
juez (`gpt-6.1-terra`). Para el juez, copiar [`.env.example`](.env.example) a `.env`
y completar `OPENAI_API_KEY` (`.env` está en `.gitignore`, nunca se sube):

```bash
cp .env.example .env
```

`.env.example` documenta las dos variables: `OPENAI_API_KEY` y, opcional,
`JUEZ_MODELO` para usar otro modelo de OpenAI como juez. La demo, la evaluación del
RAG y los tests no necesitan ninguna variable de entorno.

Sin la clave, el benchmark corre igual todos los chequeos automáticos y marca al
juez como "no ejecutado (falta OPENAI_API_KEY)". Las notas que se mandan al juez son
simuladas.

Evaluación documentada en [docs/benchmark_resultados.md](docs/benchmark_resultados.md),
[docs/informe_modelo.md](docs/informe_modelo.md) y, la del agente, en
[docs/benchmark_agente.md](docs/benchmark_agente.md).

## Uso desde el código

Los modelos y la búsqueda se pueden usar sin la demo:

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

La demo muestra el triaje, el diagnóstico, los antecedentes y el resumen para el
médico que arma el agente (`src/tp_mod6/agente/`, ver
[docs/diseno.md](docs/diseno.md#11-agente)).

## Organización

| Carpeta | Contenido |
|---|---|
| `src/tp_mod6/contratos.py` | Tipos compartidos: formulario, signos vitales, diagnósticos y salida de los modelos |
| `src/tp_mod6/modelo/` | Modelos de triaje y de diagnóstico (`predecir()`) |
| `src/tp_mod6/rag/` | Búsqueda de antecedentes (`buscar_antecedentes()`) y su evaluación |
| `src/tp_mod6/agente/` | Agente: grafo de LangGraph que arma el resumen, y su benchmark |
| `demo/` | Servidor FastAPI y página de la sala de triaje |
| `data/` | Pacientes, notas clínicas y casos de prueba inventados; dataset sintético de diagnóstico |
| `docs/` | Diseño, informe de los modelos y resultados de los benchmarks |
| `experimentos/triaje/` | Experimentos con validación cruzada que llevaron al modelo de triaje final |
| `tests/` | Tests (`uv run pytest`) |
| `artefactos/` | Modelos entrenados, sus métricas y el resultado completo del benchmark del agente |

## Tipos

- **En ejecución:** los datos que entran al sistema (formulario del paciente, notas clínicas, salida del modelo) se definen como modelos de [Pydantic](https://docs.pydantic.dev/). Pydantic rechaza los datos con campos faltantes o de tipo incorrecto.
- **Estáticos:** todo el código lleva anotaciones de tipo y se revisa con [Pyrefly](https://pyrefly.org/) en modo estricto. Toda función tiene que declarar el tipo de cada parámetro y del valor que devuelve.

Para revisar los tipos:

```bash
uv run pyrefly check
```

Termina con `0 errors`.

# Asistente para preparar una consulta médica

Antes de la consulta, el paciente completa un formulario. El sistema valida los
datos, corre dos modelos de ML (triaje por riesgo y orientación diagnóstica), busca
antecedentes en sus notas clínicas con RAG y un agente arma un resumen para el
médico, con cada nota citada y la información que falta.

- Consigna: [CONSIGNA.md](CONSIGNA.md)
- **Informe breve** (problema, usuarios, flujo, casos evaluados, resultados y
  limitaciones): [INFORME.md](INFORME.md)
- Diseño completo y por qué de cada decisión: [docs/diseno.md](docs/diseno.md)

## Requisitos

| | Qué | Para qué |
|---|---|---|
| Python | 3.13 (fijado en `.python-version`; `uv` lo instala si falta) | Todo |
| Bibliotecas | Declaradas en `pyproject.toml`, versiones exactas en `uv.lock` | Todo |
| [uv](https://docs.astral.sh/uv/) | Gestor del entorno | Instalar y correr |
| [Ollama](https://ollama.com/) corriendo, con `qwen3-embedding:4b` y `qwen3:8b` | Embeddings del RAG y LLM del agente, en la computadora | Demo, evaluación del RAG, benchmark del agente |
| Hugging Face (internet, solo la primera vez) | Descarga el reranker `Qwen/Qwen3-Reranker-0.6B` (1,2 GB, queda en `~/.cache/huggingface`) | Demo, evaluación del RAG |
| API de OpenAI (opcional) | El juez del benchmark del agente (`gpt-6.1-terra`) | Solo el benchmark del agente |

Se probó en una Mac con Apple M4 y 16 GB de memoria. El reranker usa la GPU de Apple
(MPS) si está, y si no el procesador. La demo no necesita credenciales; la clave de
OpenAI va en un `.env` fuera del repo (ver [Repetir la validación](#repetir-la-validación)).

## Desde una copia limpia hasta el primer caso

```bash
git clone https://github.com/ignaher12/tp_mod6.git
cd tp_mod6
uv sync                            # instala Python 3.13 y las bibliotecas de uv.lock
ollama pull qwen3-embedding:4b     # embeddings (2,5 GB)
ollama pull qwen3:8b               # LLM del agente (5,2 GB)
uv run python demo/server.py       # con Ollama abierto (la app, o `ollama serve`)
```

Al arrancar, el servidor prepara todo solo, sin pasos manuales:

1. Carga los dos modelos entrenados de `artefactos/` (están en git).
2. **Construye el índice RAG:** calcula el embedding de las 126 notas de
   `data/notas.json` y las guarda en un índice en memoria.
3. Carga el reranker (la primera vez lo descarga).
4. Corre la evaluación del RAG que muestra la pestaña Evaluación.

Tarda alrededor de un minuto (más la primera vez, por la descarga). Cuando termina,
abrir:

- **http://127.0.0.1:8000**: la sala de triaje (la interfaz).
- **http://127.0.0.1:8000/docs**: la API con documentación interactiva (Swagger).

### Qué entradas usar

Los 9 pacientes de prueba ya están cargados; la guía rápida de la página dice dónde
ver cada punto de la consigna.

- **Caso exitoso:** tocar al paciente #1 (Héctor, P001) y confirmar el formulario.
  Da banda **ROJO**, orientación **Neumonía** y los antecedentes N002, N004, N001 y
  N050. El paso "Reranker" muestra que descartó la fisura de costilla (N051). El paso
  7 muestra el resumen para el médico: cita N001, N002 y N004, y descarta la infección
  urinaria (N050) con su razón. Tarda de 7 a 50 segundos, porque el LLM corre en la
  computadora.
- **Caso problemático:** en el formulario de Héctor, cambiar la temperatura a `65` y
  confirmar. El formulario marca el valor fuera de rango, los modelos devuelven
  `valido=false` y el agente se detiene a preguntar el valor correcto antes de seguir.
  También: borrar el motivo de consulta (el agente lo pregunta).
- **Caso sin antecedentes:** el paciente #8 (Tomás, P008): el resumen dice "No se
  encontraron antecedentes relevantes en el historial."

Más detalle de la página y de la API en [demo/README.md](demo/README.md).

## Datos

| Datos | Dónde | Cómo se preparan |
|---|---|---|
| Pacientes, notas clínicas y casos de prueba (inventados) | `data/pacientes.json`, `data/notas.json`, `data/casos_prueba.json` | Vienen en el repo |
| Índice RAG de las notas | En memoria | Lo construye el servidor al arrancar (paso 2 de arriba) |
| Modelos entrenados y métricas | `artefactos/` | Vienen en el repo |
| Dataset sintético del modelo de diagnóstico | `data/synthetic/diagnostico.csv` | Viene en el repo |
| Dataset del modelo de triaje (PhysioNet 2012, datos reales anonimizados) | `data/raw/` | Viene en el repo, con su fuente, licencia (ODC-By) y cita en [data/raw/README.md](data/raw/README.md) |

Para volver a entrenar los modelos (opcional; sobrescribe los archivos de `artefactos/`):

```bash
uv run python -m tp_mod6.modelo.train                 # triaje (riesgo de mortalidad)
uv run python -m tp_mod6.modelo.diagnostico.generate  # dataset sintético de diagnóstico
uv run python -m tp_mod6.modelo.diagnostico.train     # orientación diagnóstica
```

## Repetir la validación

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

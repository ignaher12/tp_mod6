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

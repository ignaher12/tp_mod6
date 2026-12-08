# Asistente para preparar una consulta médica

Trabajo práctico: ver [CONSIGNA.md](CONSIGNA.md).

## Instalación

Requiere [uv](https://docs.astral.sh/uv/).

```bash
uv sync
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

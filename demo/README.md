# Demo · Sala de Triaje

Front-end HTML que consume los **modelos reales** (triaje + orientación
diagnóstica) a través de un backend FastAPI. La inferencia corre en Python
sobre los pipelines de scikit-learn entrenados: no hay lógica de modelo
duplicada en el navegador.

## Cómo levantarlo

Desde la raíz del repo (`tp_mod6/`):

```bash
# requiere los modelos entrenados en artefactos/ (ver docs/clasificadores.md)
uv run python demo/server.py
```

Luego abrir en el navegador:

- **http://127.0.0.1:8000** — la Sala de Triaje (la interfaz)
- **http://127.0.0.1:8000/docs** — documentación interactiva de la API (Swagger)

> El HTML necesita el servidor corriendo: hace `fetch` a `/api/predecir`.
> Abrirlo con doble clic (`file://`) no funciona porque no habría backend.

## Flujo

1. Los pacientes de demostración llegan a la **sala de llegada** (avatares numerados).
2. "Llamar al siguiente" lo pasa al **mostrador** con el formulario prellenado y editable.
3. Al **confirmar**, el front envía los datos al servidor, que ejecuta los dos modelos.
4. El paciente entra en la **lista de espera** ordenado por la probabilidad de
   riesgo del triaje, con su banda (rojo/amarillo/verde) y las probabilidades de
   cada condición.

## La API

`POST /api/predecir` — body: datos del paciente (claves amigables), por ejemplo:

```json
{"edad":82,"sexo":1,"frecuencia_cardiaca":125,"temperatura":39.1,
 "frecuencia_respiratoria":32,"saturacion_o2":88,"presion_sistolica":88,
 "presion_diastolica":52,"glasgow":13,"glucemia":184,"peso":70}
```

Respuesta: `{triage:{probabilidad,banda,prioridad,...}, diagnostico:{prediccion,confianza,ranking,...}}`.

Caso exitoso (riesgo alto): el ejemplo de arriba devuelve banda **ROJO** y
**Neumonía** como diagnóstico más probable.
Caso problemático (dato fuera de rango): enviar p.ej. `"temperatura":65`
devuelve `triage.valido = false` y lista el campo en `fuera_de_rango`.

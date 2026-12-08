# Benchmark de la salida de los modelos

Resultado: **5/5 casos PASS**.

## Modelo sobre datos de evaluación
- **Triaje** (test): ROC-AUC 0.7006, recall(fallece) 0.6238, mortalidad base 0.1397
- **Diagnóstico** (test): accuracy 0.7833, f1-macro 0.757, AUC-ovr 0.9136

## Casos de validación

| Caso | Categoría | Entrada | Esperado | Observado | Resultado |
|---|---|---|---|---|---|
| tipico | Caso típico | 82, 125lpm, 39.1°C, 32rpm, 88%, 88sis, 13GCS | Triaje ROJO (alta prioridad) y orientación = Neumonía | triaje=58% ROJO, dx=Neumonía (99%) | **PASS** |
| dato_faltante | Dato faltante | 82, 125lpm, 39.1°C, 88sis, 13GCS | Devuelve predicción e informa los datos faltantes (FR y SpO2) | triaje=82% ROJO, dx=Neumonía (98%), faltan=['frecuencia_respiratoria', 'saturacion_o2'] | **PASS** |
| evidencia_insuficiente | Evidencia insuficiente (análogo del modelo) | 29, 72lpm, 36.7°C, 15rpm, 99%, 120sis, 15GCS | Sin orientación específica (predice 'Ninguna') y triaje VERDE | triaje=9% VERDE, dx=Ninguna de las anteriores (94%) | **PASS** |
| restriccion_incumplida | Restricción incumplida | 82, 125lpm, 65°C, 32rpm, 88%, 88sis, 13GCS | valido=False y 'temperatura' listada en fuera_de_rango | triaje=22% VERDE, dx=Neumonía (100%), valido=False, fuera=['temperatura=65.0 (rango 25-45)'] | **PASS** |
| discriminacion_acv | Caso adicional · discriminación de condición | 77, 92lpm, 36.8°C, 20rpm, 95%, 198sis, 9GCS | HTA severa + conciencia reducida → orientación = ACV | triaje=25% VERDE, dx=Accidente cerebrovascular (ACV) (100%) | **PASS** |

> La verificación es automática (aserciones sobre la salida de `predecir_riesgo` y `predecir_diagnostico`). Se reejecuta con `uv run pytest` o `uv run python -m tp_mod6.clasificador.benchmark`.

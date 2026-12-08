# Informe breve · Parte de Machine Learning

Sección del informe correspondiente a los **modelos** del asistente de
preconsulta (Tema 1). Las partes de RAG, agente y resumen final son del resto
del equipo; aquí se documenta lo que depende del ML. El detalle técnico está en
[clasificadores.md](clasificadores.md) y los resultados en
[benchmark_resultados.md](benchmark_resultados.md).

## Problema y usuarios

Antes de una consulta, el paciente carga sus signos vitales. El sistema debe
**priorizar la atención** según el riesgo y **orientar al profesional** sobre la
posible condición, para que el médico revise con más contexto. Usuarios: el
paciente (carga/corrige datos en el mostrador) y el médico (recibe el triaje y
la orientación diagnóstica como insumo, no como decisión).

## Alcance de esta parte

Dos modelos independientes, cada uno con una interfaz estable que el agente
consume como *tool* (`predecir_riesgo`, `predecir_diagnostico`):

1. **Triaje** — estima el riesgo de mortalidad y asigna banda y prioridad de
   turno. Ordena la fila.
2. **Orientación diagnóstica** — estima la probabilidad de cada condición
   {Neumonía, Insuficiencia cardíaca, ACV, Ninguna} para revisión del médico.

Fuera de alcance de esta parte: recuperación de notas (RAG), orquestación del
agente y redacción del resumen final.

## Fuentes de datos

| Modelo | Fuente | Target |
|---|---|---|
| Triaje | **PhysioNet/CinC Challenge 2012** (vía Kaggle `death-classification-icu`), 3.600 pacientes de UCI | `In-hospital_death` (0/1) |
| Diagnóstico | **Dataset sintético** (3.000 muestras) fundamentado en guías clínicas | `condicion` (4 clases del contrato `Diagnostico`) |

Guías que fundamentan las distribuciones del dataset sintético: **NEWS2** (RCP),
**CURB-65 / IDSA-ATS** (neumonía), **AHA/ASA 2019** (ACV), **ESC 2021**
(insuficiencia cardíaca).

## Decisiones de implementación

- **Solo variables disponibles al momento de la consulta.** En triaje se usan
  los signos vitales que captura el formulario; se **excluye `time`** (período de
  seguimiento) por ser fuga de información.
- **Imputación MICE + indicador de faltante.** Las vitales respiratorias (FR,
  SpO₂) faltan seguido; se imputan con `IterativeImputer` y se conserva un
  indicador de "no medido", que resultó predictivo.
- **Umbral y bandas de triaje.** El umbral se elige por el índice de Youden
  (prioriza capturar la clase "fallece"); de ahí salen las bandas ROJO/AMARILLO/VERDE.
- **Diagnóstico sintético, no tautológico.** No existe dataset real con las 4
  clases y las vitales de la UI; taguear datos reales con reglas habría dado un
  target circular. Se generan datos con **distribuciones solapadas + ruido de
  etiqueta** para que la clasificación tenga incertidumbre genuina.
- **Contrato compartido.** Las clases provienen del enum `tp_mod6.contratos.Diagnostico`,
  acordado con la parte de RAG.

## Diagrama del flujo (parte ML)

```mermaid
flowchart LR
    F["Formulario<br/>(signos vitales)"] --> V{"Validación<br/>rango + faltantes"}
    V -->|datos| A["Modelo A · Triaje<br/>(LogReg, datos reales)"]
    V -->|datos| B["Modelo B · Diagnóstico<br/>(LogReg, sintético)"]
    A --> P["probabilidad → banda<br/>y prioridad de turno"]
    B --> C["probabilidades por<br/>condición"]
    P --> Q["Orden de la cola"]
    C -.->|condición probable| R["RAG + resumen<br/>(resto del equipo)"]
    Q -.-> R
```

## Evaluación

**Modelo sobre datos de evaluación** (test 20 %):

- Triaje: ROC-AUC ≈ 0.70, recall(fallece) ≈ 0.62 (umbral Youden); fairness por
  sexo (recall mujer ≈ 0.64 / hombre ≈ 0.60).
- Diagnóstico: accuracy ≈ 0.78, F1-macro ≈ 0.76, AUC-ovr ≈ 0.91.

**Benchmark de la salida (5 casos, 5/5 PASS):** caso típico, dato faltante,
evidencia insuficiente (análogo del modelo), restricción incumplida y
discriminación de condición. Entrada/esperado/observado/resultado en
[benchmark_resultados.md](benchmark_resultados.md).

**Archivos usados para validar:**

- `tests/test_benchmark.py` — verifica los 5 casos.
- `tests/test_modelo.py` — umbrales de métricas, guarda anti-fuga (`time`), determinismo.
- `src/tp_mod6/clasificador/benchmark.py` — genera el reporte.
- `models/metrics.json`, `models/diagnostico_metrics.json` — métricas sobre test.

Reproducir: `uv run pytest` y `uv run python -m tp_mod6.clasificador.benchmark`.

## Hallazgo concreto

Al quitar la **frecuencia respiratoria** de un paciente, el riesgo estimado
**subió de 58 % a 82 %**. No es un error: el indicador `faltante_RespRate_first`
es el predictor más fuerte del modelo. Es un caso de **missingness informativa**
—en los datos de UCI, *no medir* una vital correlaciona con mayor gravedad—, y
muestra por qué conviene modelar la ausencia del dato, no solo su valor.

## Técnicas adicionales (qué aportan y cómo se verificaron)

- **Imputación MICE + indicador de faltante:** permite predecir con datos
  incompletos y aprovecha la señal de la ausencia. Verificado: el caso "dato
  faltante" del benchmark devuelve predicción y reporta los campos ausentes.
- **Clasificación multiclase sintética:** agrega la orientación diagnóstica que
  alimenta al RAG. Verificado: métricas sobre test (no trivial, ~0.78) y el caso
  de discriminación de condición (ACV) del benchmark.
- **Análisis de fairness:** recall por subgrupo de sexo, reportado en `metrics.json`.

## Limitaciones

- El modelo de triaje se entrenó en **población de UCI**: sus probabilidades
  absolutas no están calibradas para preconsulta ambulatoria. Se usa para el
  **ordenamiento relativo** de la cola, no como probabilidad literal de muerte.
- El modelo de diagnóstico es **sintético**: válido como prueba de concepto y
  para demostrar el flujo, pero **no es una herramienta clínica**. Su salida es
  orientación para el médico, nunca un diagnóstico.

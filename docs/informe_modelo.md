# Informe · parte de Machine Learning

Esta es la parte del informe que nos toca a nosotros, los modelos. El RAG, el
agente y el resumen final los hace el resto del equipo, así que acá va solo lo
que depende del ML. El detalle técnico está en [clasificadores.md](clasificadores.md)
y la evaluación completa en [benchmark_resultados.md](benchmark_resultados.md).

## El problema y para quién

Antes de la consulta el paciente carga sus signos vitales. Con eso buscamos dos
cosas: ordenar la fila por riesgo, para que el más grave no quede esperando, y
darle al médico una orientación de qué podría tener, para que revise con más
contexto. Los usuarios son el paciente, que carga y corrige sus datos en el
mostrador, y el médico, que recibe el triaje y la orientación como insumo. La
decisión la toma siempre el médico; el sistema no diagnostica.

## Qué hicimos

Son dos modelos separados, cada uno con una función estable que el agente usa
como tool:

- `predecir_riesgo`: estima el riesgo de mortalidad y asigna una banda y una
  prioridad de turno. Es lo que ordena la cola.
- `predecir_diagnostico`: estima la probabilidad de cada condición (Neumonía,
  Insuficiencia cardíaca, ACV, Ninguna) para que el médico la use de orientación.

Lo que queda afuera de esta parte: la búsqueda de notas (RAG), la orquestación
del agente y el armado del resumen.

## De dónde salen los datos

| Modelo | Fuente | Target |
|---|---|---|
| Triaje | PhysioNet/CinC Challenge 2012 (Kaggle `death-classification-icu`), 3.600 pacientes de UCI | `In-hospital_death` (0/1) |
| Diagnóstico | Dataset sintético (3.000 muestras) fundamentado en guías clínicas | `condicion` (4 clases) |

Para armar el dataset sintético nos basamos en NEWS2 (rangos normales y
anormales), CURB-65 e IDSA-ATS (neumonía), AHA/ASA 2019 (ACV) y ESC 2021
(insuficiencia cardíaca).

## Decisiones que tomamos

En triaje usamos solo las variables que están al momento de la consulta.
Sacamos la columna `time` (el período de seguimiento), porque no está
disponible todavía y correlaciona de forma tramposa con la muerte: dejarla
inflaba las métricas.

Las vitales respiratorias (FR y SpO₂) faltan seguido en el dataset, así que las
imputamos con MICE y además guardamos un indicador de "no se midió". Ese
indicador terminó siendo lo más predictivo del modelo (ver el hallazgo).

El umbral de corte lo elegimos con el índice de Youden, que prioriza capturar la
clase "fallece", y de ahí salen las bandas ROJO, AMARILLO y VERDE.

El diagnóstico lo hicimos con datos sintéticos a propósito. No encontramos un
dataset real que tuviera las 4 clases con las vitales que capturamos, y taguear
datos reales con reglas clínicas nos daba un target circular (el modelo
re-aprende la regla y las métricas salen infladas). Generamos entonces datos con
distribuciones que se solapan y con ruido de etiqueta, para que la clasificación
tenga incertidumbre de verdad. Las clases salen del enum compartido
`Diagnostico` (`src/tp_mod6/contratos.py`), que acordamos con la parte de RAG.

## El flujo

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

En los dos modelos usamos regresión logística como modelo principal, y
comparamos contra otro algoritmo para ver si convenía algo más complejo. La
logística nos sirve además porque es interpretable (los coeficientes dicen qué
pesa) y da probabilidades, que es lo que necesitamos para las bandas y para la
orientación.

### Triaje (test: 720 pacientes, 14 % muertes)

| Modelo | Recall (muere) | Precisión | ROC-AUC |
|---|---|---|---|
| LogReg, umbral 0.5 | 0.66 | 0.22 | 0.70 |
| LogReg, umbral Youden (0.52) | 0.62 | 0.23 | 0.70 |
| HistGradientBoosting (comparación) | 0.26 | 0.27 | 0.69 |

La métrica que miramos es el recall de la clase "muere": el error caro es mandar
a casa a alguien grave. Con el umbral de Youden capturamos el 62 % de los que
mueren, a costa de muchos falsos positivos (precisión 0.23), que para un triaje
está bien: preferimos sobre-priorizar. El HistGradientBoosting tiene mejor
precisión pero un recall malo (0.26), por eso nos quedamos con la logística. El
AUC de 0.70 es modesto, pero es honesto: usamos solo vitales, sin análisis de
laboratorio.

![Curva ROC del triaje](img/triaje_roc.png)

![Matriz de confusión del triaje](img/triaje_confusion.png)

También miramos fairness: el recall por sexo da 0.64 en mujeres y 0.60 en
hombres, una brecha chica.

### Diagnóstico (test: 600 muestras)

| Modelo | Accuracy | F1-macro | AUC-ovr |
|---|---|---|---|
| LogReg multinomial | 0.78 | 0.76 | 0.91 |
| Random Forest (comparación) | 0.79 | 0.77 | 0.90 |

Recall por clase: Ninguna 0.89, Neumonía 0.76, ACV 0.70, Insuficiencia cardíaca
0.68. La logística y el Random Forest dan casi igual, así que nos quedamos con la
logística por interpretabilidad.

![Matriz de confusión del diagnóstico](img/diagnostico_confusion.png)

![Recall por clase](img/diagnostico_recall.png)

La confusión más grande es entre insuficiencia cardíaca y neumonía (13 insuf.
que da como neumonía y 19 al revés). Tiene sentido clínico: las dos cursan con
taquipnea e hipoxia, y se separan sobre todo por la fiebre. Que el modelo se
confunda ahí confirma que el dataset sintético no es trivial.

### Con qué validamos

- `tests/test_benchmark.py`: los 5 casos de validación.
- `tests/test_modelo.py`: umbrales de métricas, que `time` no esté entre las
  features, y determinismo.
- `src/tp_mod6/modelo/benchmark.py`: genera el reporte de casos.
- `artefactos/metrics.json` y `artefactos/diagnostico_metrics.json`: las
  métricas sobre test.
- `scripts/graficos_eval.py`: genera los gráficos de arriba.

Se reproduce con `uv run pytest` y `uv run python -m tp_mod6.modelo.benchmark`.

## Hallazgo

Cuando le sacamos la frecuencia respiratoria a un paciente, el riesgo estimado
subió de 58 % a 82 %. No es un error: el indicador `faltante_RespRate_first`
es el predictor más fuerte del modelo. Es un caso de missingness informativa, o
sea que en los datos de UCI el hecho de no medir una vital correlaciona con que
el paciente esté más grave. Nos pareció un buen ejemplo de por qué conviene
modelar la ausencia del dato y no solo su valor.

## Técnicas adicionales

Metimos imputación MICE con indicador de faltante, que deja predecir con datos
incompletos y encima aprovecha la señal de la ausencia. Lo verificamos con el
caso "dato faltante" del benchmark, que devuelve predicción y reporta los campos
que faltan.

La clasificación multiclase sintética suma la orientación diagnóstica que después
alimenta al RAG. La verificamos con las métricas sobre test (0.78, no trivial) y
con el caso de discriminación de condición del benchmark.

Y agregamos el análisis de fairness por sexo, que está en `metrics.json`.

## Limitaciones

El modelo de triaje se entrenó con pacientes de UCI, donde la mortalidad de base
es alta. Por eso sus probabilidades absolutas no están calibradas para una
población de preconsulta, y conviene usarlas para ordenar la fila (el ranking
relativo) más que como probabilidad literal de muerte.

El modelo de diagnóstico es sintético. Sirve como prueba de concepto y para
mostrar el flujo, pero no es una herramienta clínica: su salida es orientación
para el médico, nunca un diagnóstico.

# Informe · parte de Machine Learning

El detalle técnico está en [clasificadores.md](clasificadores.md)
y la evaluación completa en [benchmark_resultados.md](benchmark_resultados.md).

## El problema y para quién

Antes de la consulta el paciente carga sus signos vitales. Con eso buscamos dos
cosas: ordenar la fila por riesgo, para que el más grave no quede esperando, y
darle al médico una orientación de qué podría tener, para que revise con más
contexto. Los usuarios son el paciente, que carga y corrige sus datos en el
mostrador, y el médico, que recibe el triaje y la orientación como insumo. La
decisión la toma siempre el médico; el sistema no diagnostica.

## Qué hicimos

Son dos modelos separados, cada uno con una función que el agente llama en su nodo
`modelos`:

- `predecir_riesgo`: estima el riesgo de mortalidad y asigna una banda y una
  prioridad de turno. Es lo que ordena la cola.
- `predecir_diagnostico`: estima la probabilidad de cada condición (Neumonía,
  Insuficiencia cardíaca, ACV, Ninguna) para que el médico la use de orientación.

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
disponible todavía y correlaciona con la muerte: dejarla
inflaba las métricas.

Las vitales respiratorias (FR y SpO₂) faltan seguido en el dataset, así que las
completábamos con la mediana del entrenamiento. Hoy el triaje solo usa la SpO₂: la FR
la sacamos (ver el hallazgo), y la sigue usando el diagnóstico. Primero usamos MICE, que estima cada
dato a partir de los demás, pero en combinaciones poco comunes inventaba valores
absurdos (un peso de 189 kg) sin predecir mejor, así que pasamos a la mediana. Durante
un tiempo guardamos también un indicador de "no se midió", que resultó lo más
predictivo del modelo. Al final lo sacamos (ver el hallazgo).

Después mejoramos la forma del modelo con experimentos de validación cruzada
([experimentos/triaje/README.md](../experimentos/triaje/README.md)). Sigue siendo una
regresión logística y una suma de aportes, uno por dato, pero:

- cada signo vital pasa por un spline cúbico (una curva suave con 3 nudos), porque la
  frecuencia cardíaca, la temperatura y la presión tienen riesgo en U: sube cuando el
  valor es muy bajo y cuando es muy alto;
- el Glasgow va en 5 categorías (3, 4-8, 9-12, 13-14, 15), porque el riesgo no es
  monótono: un Glasgow 3 es casi siempre un paciente sedado tras una cirugía (11 % de
  mortalidad) y un 5, un daño neurológico grave (44 %);
- la penalización es más fuerte (C = 0,02), para que los splines no sobreajusten;
- sacamos `class_weight="balanced"`. Ese peso subía todas las probabilidades unos 32
  puntos por encima de la tasa real. Sin él, las probabilidades están calibradas: de
  cada 100 pacientes con 20 %, mueren unos 20.

Las bandas salen de dos umbrales, que se recalculan en cada entrenamiento con
predicciones fuera de pliegue sobre el entrenamiento (nunca con la prueba). El
amarillo es el umbral de Youden (0,13): el punto que mejor equilibra sensibilidad y
especificidad, desde donde el paciente tiene más riesgo que el esperado. El rojo es el
percentil 80 del riesgo (0,19): el 20 % de los pacientes con más riesgo. Antes el rojo
era el de Youden y el amarillo su mitad. Con probabilidades calibradas, Youden cae cerca
de la mortalidad media de la UCI (14 %), y siete de los nueve pacientes de la demo
quedaban en rojo: la banda no separaba a nadie. El umbral de Youden además es plano
cerca de su máximo (0,143 o 0,133 según cómo se armen los pliegues, en el mismo
modelo), así que no tiene sentido leer el tercer decimal. Como las probabilidades
están calibradas, los porcentajes que muestra la página son más bajos que con el
modelo anterior: el modelo no cambió de opinión sobre quién está más grave, solo dejó
de inflar los números.

El diagnóstico lo hicimos con datos sintéticos a propósito. No encontramos un
dataset real que tuviera las 4 clases con las vitales que capturamos, y taguear
datos reales con reglas clínicas nos daba un target circular (el modelo
re-aprende la regla y las métricas salen infladas). Generamos entonces datos con
distribuciones que se solapan y con ruido de etiqueta, para que la clasificación
tenga incertidumbre de verdad. Las clases salen del enum compartido
`Diagnostico`.

## El flujo

```mermaid
flowchart LR
    F["Formulario<br/>(signos vitales)"] --> V{"Validación<br/>rango + faltantes"}
    V -->|datos| A["Modelo A · Triaje<br/>(LogReg, datos reales)"]
    V -->|datos| B["Modelo B · Diagnóstico<br/>(LogReg, sintético)"]
    A --> P["probabilidad → banda<br/>y prioridad de turno"]
    B --> C["probabilidades por<br/>condición"]
    P --> Q["Orden de la cola"]
    C -.->|condición probable| R["RAG + resumen del agente<br/>(diseno.md)"]
    Q -.-> R
```

## Evaluación

En los dos modelos usamos regresión logística como modelo principal, y
comparamos contra otro algoritmo para ver si convenía algo más complejo. La
logística nos sirve además porque es interpretable y da probabilidades,
que es lo que necesitamos para las bandas y para la orientación.

### Triaje (test: 720 pacientes, 14 % muertes)

| Modelo | Recall (muere) | Precisión | ROC-AUC | Brier |
|---|---|---|---|---|
| LogReg, en rojo (umbral 0.19) | 0.43 | 0.32 | 0.73 | 0.112 |
| LogReg, en amarillo o rojo (umbral de Youden, 0.13) | 0.71 | 0.25 | 0.73 | 0.112 |
| LogReg, umbral 0.5 | 0.04 | 0.67 | 0.73 | 0.112 |
| Con la FR (c17, descartado), rojo / amarillo o rojo | 0.44 / 0.70 | 0.32 / 0.25 | 0.73 | 0.112 |
| Con indicadores de "no se midió" (descartado), rojo / amarillo o rojo | 0.48 / 0.80 | 0.32 / 0.23 | 0.75 | 0.109 |
| Modelo anterior, rojo / amarillo o rojo | 0.50 / 0.62 | 0.33 / 0.24 | 0.70 | 0.225 |
| HistGradientBoosting (comparación), umbral 0.5 | 0.25 | 0.26 | 0.66 | |

La métrica que miramos es el recall de la clase "muere": el error que tenemos que evitar
es mandar al fondo de la fila a alguien con mucho riesgo de mortalidad.
Fuera del verde (amarillo o rojo) queda el 71 % de los que mueren, a costa de muchos
falsos positivos (precisión 0.25), que para un triaje está bien: preferimos
sobre-priorizar. En rojo queda el 43 %, con precisión 0.32: es el 20 % de mayor riesgo,
así que es más chico a propósito. Con umbral 0.5 el modelo casi no marca a nadie,
porque con probabilidades calibradas pocos pacientes de UCI llegan al 50 %. El
HistGradientBoosting tiene un recall malo (0.25), por eso nos quedamos con la logística.
El AUC subió de 0.70 a 0.73 (IC 95 % de la diferencia: −0.026 a 0.076). Con 101 muertes
en la prueba es un número ruidoso; en validación cruzada la mejora es de 0.680 a 0.693,
y eso es lo que esperamos para pacientes nuevos. Con los indicadores de "no se midió" el
AUC era 0.75 en la prueba y 0.716 en validación cruzada; los sacamos igual (ver el
hallazgo). El número de la prueba del modelo final es una tercera mirada a la prueba:
las decisiones de sacar los indicadores, sacar la FR y cambiar los umbrales las
tomamos antes, con la validación cruzada y por validez. Sigue siendo un AUC modesto,
aceptable dado que usamos solo signos vitales, sin análisis de laboratorio.

El Brier (error cuadrático de la probabilidad) bajó a la mitad, por la calibración:

![Calibración del triaje](img/triaje_calibracion.png)

Y el modelo nuevo no sobreajusta más que el anterior: con todo el entrenamiento, la
AUC de entrenamiento queda 0.023 por encima de la de validación (antes, 0.022).

![Curva de aprendizaje del triaje](img/triaje_curva_aprendizaje.png)

![Curva ROC del triaje](img/triaje_roc.png)

![Matriz de confusión del triaje](img/triaje_confusion.png)

También miramos fairness, y acá la mejora no es pareja. En la prueba, fuera del verde
queda el 68 % de las mujeres que mueren (53 muertes) y el 75 % de los hombres (48
muertes); en rojo, el 45 % y el 40 %. Con tan pocas muertes, una muerte de más o de menos
mueve el recall 0.02, así que miramos también la validación cruzada (cinco semillas):
fuera del verde, 0.63 en mujeres y 0.67 en hombres; en rojo, 0.38 y 0.43. La ROC-AUC
sube de 0.69 a 0.72 en hombres y baja de 0.67 a 0.65 en mujeres. Sacar los indicadores
le costó más a las mujeres (con ellos, la ROC-AUC en mujeres era 0.68), y sacar la FR
la bajó un poco más (de 0.659 a 0.652).
No encontramos qué dato explica la diferencia; queda como trabajo futuro en
[experimentos/triaje/README.md](../experimentos/triaje/README.md#qué-probaríamos-después).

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
que da como neumonía y 19 al revés). Tiene sentido clínicamente: las dos tienen síntomas de
taquipnea e hipoxia, y se separan sobre todo por fiebre. Que el modelo se
confunda ahí confirma que el dataset sintético no es trivial.

### Con qué validamos

- `tests/test_benchmark.py`: los 5 casos de validación.
- `tests/test_modelo.py`: umbrales de métricas, que `time` no esté entre las
  features, que el triaje no use la frecuencia respiratoria, y determinismo.
- `tests/test_explicacion.py`: que los aportes de cada dato reconstruyan la
  probabilidad del modelo, en los 9 pacientes de la demo y en 60 de la prueba.
- `experimentos/triaje/`: la validación cruzada de cada cambio al triaje, las curvas
  de aprendizaje y la calibración.
- `src/tp_mod6/modelo/benchmark.py`: genera el reporte de casos.
- `artefactos/metrics.json` y `artefactos/diagnostico_metrics.json`: las
  métricas sobre test.
- `scripts/graficos_eval.py`: genera los gráficos de arriba.

Se reproduce con `uv run pytest` y `uv run python -m tp_mod6.modelo.benchmark`.

## Hallazgo

Cuando le sacamos la frecuencia respiratoria a un paciente (P009), el riesgo
estimado subió de 58 % a 73 %. No era un error: el indicador `faltante_RespRate_first`
era el predictor más fuerte del modelo, a la par de la edad. Es un caso de MNAR
(*missing not at random*): que falte el dato tiene que ver con el resultado. En el
entrenamiento, la frecuencia respiratoria falta en el 72 % de los pacientes, y esos
pacientes murieron más: 16,5 % contra 7,5 % de los que la tenían anotada.

Al principio nos pareció un buen ejemplo de por qué conviene modelar la ausencia del
dato. Después vimos el problema. Esa diferencia describe cómo anotaba la frecuencia
respiratoria esa terapia intensiva, no al paciente. Nuestro formulario siempre la pide,
así que todos los pacientes de la demo la tenían "anotada" y el modelo les bajaba el
riesgo a todos. Es un cambio de población (*dataset shift*): una relación que vale en
los datos de entrenamiento y no donde se usa el modelo.

Por eso sacamos los indicadores, aunque el AUC en validación cruzada bajó de 0.716 a
0.697 (el modelo con indicadores ganaba en 22 de los 25 pliegues). Los datos que faltan
se siguen completando con la mediana. Preferimos un modelo que acierta un poco menos en
la UCI a uno que se equivoca siempre en la misma dirección con nuestro formulario.

Quedaba algo del mismo problema. Sin el indicador, la curva de la frecuencia
respiratoria se aprendía solo con el 28 % de los pacientes que la tenían anotada, y
tenía la forma contraria a la que uno espera: frente a 18 rpm, 32 rpm restaba 0,28 al
logit y 40 rpm, 0,52. Un paciente que respira rápido recibía un descuento. Así que
sacamos la FR del triaje (la sigue usando el diagnóstico, y el formulario la sigue
pidiendo). En validación cruzada el AUC baja de 0.6967 a 0.6932, una diferencia de
0.0035 con un desvío de 0.005 entre pliegues: es ruido. En la prueba queda igual (0.728).

Con los dos cambios y los umbrales nuevos, las bandas de la demo separan a los
pacientes: en rojo Elena (P009, 67 %) y Héctor (P001, 30 %); en amarillo P003, P005,
P004, P002 y P006 (15 % a 19 %); en verde P007 y P008 (4 %).

## Técnicas adicionales

Metimos imputación por mediana, que deja predecir con datos incompletos. Probamos
también un indicador de faltante y lo sacamos (ver el hallazgo). Y splines con penalización, que dejan
que el riesgo suba en los dos extremos de un signo vital sin perder la explicación
exacta: cada aporte sigue saliendo de un solo dato. Lo verificamos con el
caso "dato faltante" del benchmark, que devuelve predicción y reporta los campos
que faltan.

La clasificación multiclase sintética suma el diagnóstico que después
alimenta al RAG. La verificamos con las métricas sobre test (0.78, no trivial) y
con el caso de discriminación de condición del benchmark.

Y agregamos el análisis de fairness por sexo, con los dos umbrales, que está en
`metrics.json`.

## Limitaciones

El modelo de triaje se entrenó con pacientes de UCI, donde la mortalidad de base
es alta (14 %). Sus probabilidades están calibradas para esa población, no para una
de preconsulta, así que conviene usarlas para ordenar la fila (el ranking
relativo) más que como probabilidad literal de muerte. Los splines extrapolan en
línea recta fuera de los datos de entrenamiento: un valor imposible (temperatura 65)
da un riesgo muy alto. El sistema lo marca como fuera de rango y no confiable, pero
el modelo lo usa igual.

El modelo de diagnóstico es sintético: es una prueba de concepto para mostrar el flujo,
no una herramienta clínica.

# Diseño del sistema

Este documento describe cómo está pensado el sistema, cómo funciona y por qué se tomó cada decisión. No describe el código línea por línea: para eso están los archivos que se citan en cada sección.

Es un trabajo práctico de la facultad, no un sistema para uso real. Cuando hay que elegir, se elige la solución más simple que cumple la [consigna](../CONSIGNA.md), y solo se cubren los casos especiales que la consigna pide.

## 1. Qué hace el sistema

Antes de una consulta médica, el paciente completa un formulario. Con esos datos el sistema:

1. **Predice un diagnóstico posible** con un modelo de machine learning entrenado sobre datos tabulares.
2. **Busca antecedentes** en el historial de notas clínicas del paciente, usando lo que el paciente escribió y el diagnóstico predicho.
3. **Arma un resumen para el médico** que separa lo que declaró el paciente, lo que predijo el modelo y los antecedentes encontrados, citando cada nota con su identificador y su fecha.

```mermaid
flowchart LR
    F[Formulario del paciente] -->|datos tabulares| M[Modelo de predicción]
    F -->|motivo de consulta| R[Búsqueda de antecedentes]
    M -->|diagnósticos posibles| R
    H[(Historial de notas clínicas)] --> R
    F --> S[Resumen para el médico]
    M --> S
    R -->|notas citadas| S
```

Todas las historias clínicas son inventadas.

## 2. Organización del trabajo

El trabajo se divide en dos partes que se desarrollan por separado y se integran al final:

| Parte | Responsable | Rama | Carpeta |
|---|---|---|---|
| Modelo de predicción | Responsable del modelo | `modelo` | `src/tp_mod6/modelo/` |
| Búsqueda de antecedentes (RAG) | Responsable del RAG | `rag` | `src/tp_mod6/rag/` |
| Tipos compartidos | Los dos | `main` | `src/tp_mod6/contratos.py` |

- **Por qué carpetas y ramas separadas:** así cada uno trabaja sin tocar los archivos del otro, y git no marca conflictos mientras desarrollan.
- **Por qué un archivo de tipos compartido:** las dos partes se comunican a través de datos (el diagnóstico, las notas). Si ese formato se define una sola vez y los dos lo importan, cualquier diferencia aparece como error apenas se corre el código, y no recién al integrar.
- **Datos:** los datos inventados que usan las dos partes van en `data/`. El modelo entrenado y otros archivos que se pueden regenerar van en `artefactos/`, que no se sube a git.
- **Integración:** la parte del modelo está terminada y ya está en `main`. Desde ese momento cualquiera puede modificar cualquier parte, incluido el modelo, para integrarlas. El primer cambio fue alinear la salida del modelo con lo que necesita el RAG (sección 4.1).

## 3. Entorno y herramientas

| Decisión | Por qué |
|---|---|
| **uv** para el entorno y las dependencias | Un solo comando (`uv sync`) instala exactamente las mismas versiones en las dos computadoras, gracias a `uv.lock`. |
| **Python 3.13** | Se empezó con 3.14, pero `ragas` depende de `scikit-network`, que no tiene versión compilada para 3.14 y no se puede compilar. |
| **Pydantic** para validar datos en ejecución | Los datos que pasan de una parte a otra se definen como modelos de Pydantic, que rechazan campos faltantes o de tipo incorrecto. |
| **Pyrefly** en modo estricto para revisar tipos sin ejecutar | Exige que cada función declare los tipos de sus parámetros y de lo que devuelve, y detecta errores de tipos antes de correr el código. Se configura en `pyproject.toml` y se corre con `uv run pyrefly check`. |
| **transformers** y **torch** para el reranker | Corren el reranker de la búsqueda en la computadora, con la GPU de Apple (MPS) si está, o con el procesador (sección 6.2). |
| **ipykernel** como dependencia de desarrollo | Para usar el entorno del proyecto desde notebooks. El código del proyecto no lo necesita. |

Si dos ramas agregan dependencias a la vez, git marca conflicto en `uv.lock`. El [README](../README.md#dependencias) explica cómo resolverlo.

## 4. Diagnósticos que predice el modelo

El modelo es multiclase y predice una de cuatro clases, definidas en `Diagnostico` (`src/tp_mod6/contratos.py`):

| Clase | Valor en el código |
|---|---|
| Neumonía | `neumonia` |
| Insuficiencia cardíaca | `insuficiencia_cardiaca` |
| Accidente cerebrovascular (ACV) | `acv` |
| Ninguna de las tres enfermedades | `ninguna` |

**Decisiones:**

- **Insuficiencia cardíaca en vez de paro cardíaco.** La primera propuesta era "paro cardíaco". Se descartó porque una persona en paro cardíaco está inconsciente y no puede completar un formulario, así que no tiene sentido predecirlo con esos datos. La insuficiencia cardíaca sí es un motivo de consulta, y como dura años deja muchos antecedentes en el historial.
- **Una sola definición de las clases.** Los nombres se escriben una vez, en minúscula y sin tildes, para que nunca falle una comparación entre "neumonía" y "neumonia". El nombre para mostrar al médico, con tildes, se obtiene con `Diagnostico.nombre`. Si alguien agrega una clase y no le da nombre para mostrar, Pyrefly marca error.

Además del clasificador de diagnóstico, la parte del modelo incluye un segundo modelo, `predecir_riesgo()`, que estima el riesgo de mortalidad para ordenar la fila de pacientes. El RAG no lo usa. El detalle de los dos modelos está en [clasificadores.md](clasificadores.md) y en [informe_modelo.md](informe_modelo.md).

- **El triaje completa los datos faltantes con la mediana, no con MICE.** El modelo original usaba `IterativeImputer` (MICE), que estima cada dato faltante con fórmulas lineales a partir de los demás, sin límites. En combinaciones poco comunes inventaba valores absurdos: a Héctor (P001), que respira rápido y satura bajo, le estimaba un peso de 122 kg, y de 189 kg si su frecuencia respiratoria fuera 19. Ese peso cambiaba su riesgo de 29 % a 37 %. Con la mediana (79 kg para el peso), el modelo predice igual sobre los pacientes de evaluación (AUC 0,703 contra 0,701; en validación cruzada 0,678 contra 0,674, con un desvío de 0,02) y la página puede explicar el valor usado en una frase. En ese momento se mantuvo el indicador de "no se midió", porque predice la mortalidad. Después se sacó (ver más abajo).
- **El triaje usa splines, el Glasgow por categorías y probabilidades calibradas.** Se probaron 16 cambios con validación cruzada 5×5 sobre el entrenamiento ([experimentos/triaje/README.md](../experimentos/triaje/README.md)). Se quedaron: cada signo vital continuo pasa por un spline cúbico de 3 nudos, porque el riesgo de la frecuencia cardíaca, la temperatura y la presión tiene forma de U; el Glasgow va en 5 categorías, porque un Glasgow 3 suele ser un paciente sedado y tiene menos mortalidad que un 5; la penalización sube (C = 0,02); y se saca `class_weight="balanced"`, que inflaba todas las probabilidades. Ese modelo (c15) todavía tenía el indicador de "no se midió" para 5 datos: la ROC-AUC subía de 0,680 a 0,716 en validación cruzada y de 0,703 a 0,747 en la prueba. Sin los indicadores y sin la frecuencia respiratoria (puntos siguientes), queda en 0,693 y 0,728. Sigue siendo una regresión logística donde cada columna depende de un solo dato, así que la explicación sigue siendo exacta. El pipeline está en `src/tp_mod6/modelo/pipeline_triaje.py`, y los experimentos lo importan de ahí. Como las probabilidades ahora están calibradas, los porcentajes de la página son más bajos.
- **El triaje no usa si un dato se midió o no (c17).** En los datos de PhysioNet, la frecuencia respiratoria no está anotada en el 72 % de los pacientes del entrenamiento, y esos pacientes murieron más: 16,5 % contra 7,5 % de los que la tenían anotada. Con una columna de "no se midió", el modelo aprendió que una frecuencia respiratoria anotada baja el riesgo. Eso describe cómo se anotaba en esa terapia intensiva, no al paciente. Nuestro formulario siempre pide la frecuencia respiratoria, así que todos los pacientes de la demo recibían ese descuento. Es un cambio de población: una relación que vale en los datos de entrenamiento y no donde se usa el modelo. Se sacaron las cinco columnas de "no se midió". Los datos que faltan se siguen completando con la mediana. La decisión cuesta ROC-AUC: en validación cruzada baja de 0,716 a 0,697 (el modelo con indicadores gana en 22 de los 25 pliegues) y en la prueba, de 0,747 a 0,728. Esa fue una segunda mirada a la prueba, después de decidir con la validación cruzada. El recall de los que mueren baja de 0,74 a 0,68, y la brecha entre sexos crece: 0,62 en mujeres y 0,75 en hombres (con indicadores, 0,70 y 0,79). Se acepta porque la AUC perdida medía una costumbre de registro que el formulario no repite. Sin el descuento, los pacientes de la demo subieron, y con los umbrales de entonces (rojo desde 0,143, el de Youden) siete de los nueve quedaban en ROJO. Los dos puntos siguientes lo corrigen. Los detalles están en [experimentos/triaje/README.md](../experimentos/triaje/README.md#por-qué-se-sacaron-los-indicadores-de-no-se-midió-c17).
- **El triaje no usa la frecuencia respiratoria (c18).** Sin la columna de "no se midió", al 72 % que no la tenía anotada se le pone la mediana (19 rpm), y la curva de la frecuencia respiratoria se aprende solo del 28 % que sí la tenía. En esos pacientes, los que respiraban rápido murieron menos, por algo de cómo trabajaba esa terapia intensiva. El modelo aprendió eso: frente a 18 rpm, 32 rpm le restaba 0,28 al logit y 40 rpm le restaba 0,52. Es lo contrario de lo que espera un médico, y con nuestro formulario, que siempre pide el dato, un paciente que respira rápido recibía un descuento. Se sacó la frecuencia respiratoria del triaje. El modelo de diagnóstico la sigue usando y el formulario la sigue pidiendo; la página la marca "solo diagnóstico", como marca "solo triaje" a la glucemia y al peso. Cuesta poco: en validación cruzada la ROC-AUC baja de 0,6967 a 0,6932, una diferencia de 0,0035 con un desvío de 0,005 en los mismos 25 pliegues, y el modelo sin la frecuencia respiratoria gana en 5 de ellos. Es ruido. En la prueba, tercera mirada después de decidir con la validación cruzada, queda igual: 0,728 (el intervalo de la diferencia va de −0,008 a 0,008). Los detalles están en [experimentos/triaje/README.md](../experimentos/triaje/README.md#por-qué-se-sacó-la-frecuencia-respiratoria-c18).
- **Amarillo desde el umbral de Youden, rojo para el 20 % de mayor riesgo.** Antes el rojo empezaba en el umbral de Youden y el amarillo en su mitad. Con probabilidades calibradas, Youden cae cerca de la mortalidad media de la terapia intensiva (14 %), así que un paciente con valores comunes quedaba en rojo y la banda no separaba a nadie. Ahora el amarillo empieza en el umbral de Youden (0,132): el punto que mejor equilibra sensibilidad y especificidad, desde donde el paciente tiene más riesgo que el esperado. El rojo empieza en el percentil 80 del riesgo (0,192): ahí queda el 20 % de los pacientes con más riesgo. Los dos se recalculan en cada entrenamiento con predicciones fuera de pliegue sobre el 80 % de entrenamiento, nunca con la prueba, usando 5 pliegues estratificados y mezclados. El umbral de Youden es plano cerca de su máximo: con pliegues sin mezclar daba 0,143 y con mezclados 0,133 en el mismo modelo (c17), y el índice queda a menos de 0,01 de su máximo entre 0,11 y 0,15. Por eso el tercer decimal no importa. En la prueba, el rojo detecta el 43 % de los que mueren con una precisión de 0,32, y amarillo o rojo detecta el 71 % con 0,25. Por sexo, en validación cruzada el rojo detecta 0,38 de las mujeres que mueren y 0,43 de los hombres. Con c18, los pacientes de la demo quedan así: ROJO P009 (67 %) y P001 (30 %); AMARILLO P003 (19 %), P005 (17 %), P004 (17 %), P002 (16 %) y P006 (15 %); VERDE P007 y P008 (4 %).
- **La página muestra un puntaje de triaje de 0 a 100, con un tercio por banda.** Con probabilidades calibradas, el verde va de 0 a 13 %, el amarillo de 13 a 19 % y el rojo de 19 a 100 %. Mostradas tal cual, los pacientes graves quedan amontonados al principio de una banda roja enorme, y un 20 % parece un riesgo bajo. El puntaje reescala la probabilidad en línea recta dentro de cada banda: el umbral amarillo pasa a 33, el rojo a 67 y el 100 % a 100. Así Elena (67 %) tiene 86 y Héctor (30 %) tiene 71. Solo cambia lo que se muestra: el modelo, las bandas y el orden de la sala siguen usando la probabilidad real, y la página la muestra al lado del puntaje y aclara que el puntaje no es una probabilidad. Por eso no lleva el signo %.

### 4.1 Salida del modelo

`predecir_diagnostico()` devuelve un `PrediccionDiagnostico`, definido en `contratos.py`:

- `probabilidades`: la probabilidad de cada una de las 4 clases, con `Diagnostico` como clave.
- `features_faltantes`: los datos del formulario que faltaron, como `CampoVital`.
- `fuera_de_rango`: los datos con valores imposibles, cada uno un `DatoFueraDeRango` con el campo, el valor y el rango válido.
- `prediccion`, `confianza` y `valido` se calculan a partir de los campos anteriores: la clase más probable, su probabilidad, y si todos los datos están dentro de rango.
- `diagnosticos_a_buscar()` devuelve las enfermedades que el RAG tiene que buscar (sección 5.3).

**Decisiones:**

- **Las probabilidades usan `Diagnostico` como clave, no el nombre para mostrar.** La primera versión del modelo devolvía un diccionario con claves como `"Neumonía"`. El RAG trabaja con `Diagnostico`, así que habría que traducir de un formato al otro. Con `Diagnostico` como clave, la salida del modelo pasa directo a la búsqueda.
- **Un modelo de Pydantic en vez de un diccionario.** Con un diccionario, Pyrefly no puede detectar si el código lee una clave que no existe o un valor de otro tipo. Al pasar a `PrediccionDiagnostico`, Pyrefly marcó todos los lugares que leían la salida vieja, y así se actualizaron todos.
- **Se devuelven las 4 probabilidades, no solo la más alta.** El RAG necesita saber si hay más de una enfermedad probable.

## 5. Búsqueda de antecedentes (RAG)

El código está en `src/tp_mod6/rag/`: `busqueda.py` arma el índice y hace las búsquedas, `consultas.py` tiene el texto de búsqueda de cada diagnóstico y `reranker.py`, el modelo que revisa las notas que trae el motivo de consulta.

### 5.1 Entradas

La búsqueda recibe:

- **El ID del paciente.** Solo se buscan notas de ese paciente.
- **El motivo de consulta**, un campo de texto libre del formulario. Es obligatorio. El modelo de predicción no lo usa, porque trabaja con columnas de una tabla.
- **Los diagnósticos posibles** que devuelve el modelo.

**Por qué agregar el motivo de consulta:** aporta información que la tabla del modelo no tiene (por ejemplo, "me falta el aire cuando subo escaleras y se me hinchan los tobillos"), y permite buscar antecedentes aunque el modelo prediga "ninguna".

### 5.2 Cómo se guardan las notas

Cada nota tiene `id_nota`, `id_paciente`, `fecha`, `texto` y, de forma opcional, `diagnostico` (modelo `Nota` en `busqueda.py`).

- **Diagnóstico opcional, en texto libre.** Es el diagnóstico que anotó el médico en esa visita, como hacen las historias clínicas electrónicas. Es texto libre ("lumbalgia mecánica", "EPOC reagudizado") y no una de las 4 clases del modelo: si solo aceptara esas clases, una nota de lumbalgia quedaría igual que una nota sin diagnóstico. Es opcional porque no todas las visitas terminan en un diagnóstico.
- **El diagnóstico se suma al texto que se busca, no se usa como filtro.** El embedding de cada nota se calcula sobre su texto más su diagnóstico. Un filtro exacto por diagnóstico perdería las notas relevantes por otros motivos, como una nota de EPOC cuando se busca neumonía.
- **Una nota es un documento.** Las notas se indexan enteras, sin dividirlas en pedazos. Así cada resultado ya trae su identificador y su fecha, y el resumen la puede citar directamente.
- **El ID del paciente se guarda aparte del texto**, como metadato. Eso permite filtrar por paciente sin depender de que el texto lo mencione.
- **Índice en memoria** (`InMemoryVectorStore` de LangChain). Para la cantidad de notas de un trabajo práctico no hace falta una base de datos vectorial.

### 5.3 Cómo se busca

`buscar_antecedentes()` hace búsquedas separadas, junta los resultados y después los revisa con un reranker:

1. **Una búsqueda por el motivo de consulta**, si se pasa.
2. **Una búsqueda por cada diagnóstico** que se pase, usando su texto de búsqueda. Para `ninguna` no se busca nada.
3. **En cada búsqueda, primero se descartan las notas de otros pacientes** y recién después se comparan los textos.
4. **Se juntan los resultados.** Si dos búsquedas encuentran la misma nota, aparece una sola vez, con el puntaje más alto de los dos, y en `encontrada_por` figuran las dos búsquedas.
5. **Se ordenan de mayor a menor puntaje** y se descartan las notas por debajo de `puntaje_minimo`. Estas son las candidatas (`buscar_candidatos()`).
6. **El reranker revisa las candidatas que trajo solo la búsqueda por motivo** y descarta las que puntúa debajo de `UMBRAL_RERANKER` (0,64, en `reranker.py`). Las demás pasan directo. Por qué y cómo se eligió el umbral está en la sección 6.2.

**Decisiones:**

- **Filtrar por paciente antes de comparar textos.** La consigna exige que no se mezclen pacientes. Una búsqueda solo por similitud podría devolver una nota de otro paciente con síntomas parecidos.
- **Búsquedas separadas, no un solo texto combinado.** Si el motivo y el diagnóstico se pegan en una sola consulta, el embedding mezcla los dos temas y no se puede saber por qué apareció cada nota. Con búsquedas separadas, `encontrada_por` dice qué búsqueda encontró cada nota. Eso sirve al médico para entender el resumen y sirve para evaluar cada búsqueda por separado.
- **Se puede buscar solo por motivo, solo por diagnóstico o por ambos.** Se pidió así para poder comparar las tres variantes en la evaluación. Basta con pasar o no pasar cada argumento.
- **Se buscan todas las enfermedades probables, no solo la más probable.** Si el modelo da 40 % insuficiencia cardíaca y 35 % neumonía, se buscan las dos. `PrediccionDiagnostico.diagnosticos_a_buscar()` devuelve las enfermedades con probabilidad de al menos 20 % (`PROBABILIDAD_MINIMA_BUSQUEDA` en `contratos.py`), de más a menos probable, y nunca incluye `ninguna`. El 20 % es un valor inicial; se puede ajustar con la evaluación. `buscar_antecedentes()` recibe la lista como argumento, así que para evaluar se le puede pasar cualquier otra.
- **"No se encontraron antecedentes relevantes."** La consigna pide informar este caso. Ocurre cuando no queda ninguna nota: ninguna supera `puntaje_minimo`, o el reranker descarta todas. Con P008 pasa lo segundo (sección 6.2).
- **Las dos etapas se pueden correr por separado.** `buscar_antecedentes()` sin `reranker` devuelve las candidatas, que es la búsqueda que había antes del reranker. Así la evaluación compara las dos sobre las mismas candidatas, y la página mide el tiempo de cada etapa.

### 5.4 Texto de búsqueda de cada diagnóstico

La búsqueda por diagnóstico no usa solo el nombre de la enfermedad. `texto_busqueda()` (`consultas.py`) devuelve, para cada una, una lista de síntomas, estudios, tratamientos y factores de riesgo. Por ejemplo, para neumonía: fiebre, tos con expectoración, consolidación en radiografía, amoxicilina, EPOC, tabaquismo.

**Por qué:** una nota puede describir una neumonía sin nombrarla ("consolidación en base derecha, se indica amoxicilina"). El embedding de la palabra "neumonía" sola queda lejos de esa nota; un texto con síntomas y tratamientos queda más cerca.

**Alternativa a evaluar:** escribir para cada enfermedad una nota clínica inventada, redactada como las notas reales (técnica conocida como HyDE). Una lista de términos sueltos mezcla temas y puede acercarse a notas de otras enfermedades (por ejemplo, el tabaquismo aparece en neumonía y en ACV). Se decidirá con la evaluación cuál funciona mejor: el nombre solo, la lista de términos o la nota inventada.

### 5.5 Modelo de embeddings

Se usa **`qwen3-embedding:4b`**, que corre en la computadora con **Ollama**.

- **Por qué local:** no hace falta una API key y las notas no salen de la computadora.
- **Por qué este modelo:** toma en cuenta hasta 40.960 tokens por texto, así que no hay que acortar las notas. Primero se usó `nomic-embed-text-v2-moe`, que solo toma en cuenta los primeros 512 tokens (unas 350 palabras).
- **Instrucción en las consultas:** Qwen3-Embedding espera que cada consulta empiece con una instrucción que describe la tarea, y que las notas se indexen sin agregarles nada. El código agrega la instrucción automáticamente (`INSTRUCCION_BUSQUEDA` en `busqueda.py`). En una prueba con tres notas, la instrucción no cambió el orden de los resultados pero separó más la nota correcta de las incorrectas: al buscar "neumonía", la nota de neumonía y la de dolor lumbar sacaron 0,50 y 0,19 con instrucción, contra 0,44 y 0,25 sin ella.
- **Los puntajes dependen del modelo.** Si se cambia de modelo, hay que volver a ajustar `puntaje_minimo`.

### 5.6 Prueba inicial

Con cuatro notas inventadas de dos pacientes:

- El motivo "me falta el aire y tengo las piernas hinchadas" trajo primero la nota de insuficiencia cardíaca.
- El diagnóstico neumonía trajo primero la nota de la radiografía con consolidación, aunque la nota no dice "neumonía".
- Con las dos entradas, ninguna nota apareció repetida y se marcó qué búsqueda encontró cada una.
- Buscando para un paciente, nunca aparecieron notas del otro.

Es una prueba de que el código funciona, no una evaluación. La evaluación se describe en la sección siguiente.

## 6. Evaluación del RAG

1. **Historial inventado con casos de prueba.** Al escribir las notas en `data/`, se marca para cada consulta de prueba qué notas debería encontrar la búsqueda. Esas marcas van en un archivo aparte, que solo se usa para medir: la búsqueda no lo lee, porque en un hospital real las notas no vienen etiquetadas con la enfermedad. El diagnóstico de la nota tampoco sirve como respuesta correcta: si se usara, la evaluación solo mediría si la búsqueda encuentra el nombre de la enfermedad, y no premiaría encontrar notas relevantes por factores de riesgo.
2. **Criterio de relevancia acordado antes de escribir las notas.** Para neumonía, por ejemplo, es relevante una neumonía anterior, pero también factores de riesgo como EPOC o tabaquismo, o un antibiótico reciente.
3. **Historiales de distinto largo.** Algunos pacientes con muchas notas sobre otros problemas de salud mezcladas, para que la búsqueda tenga que separar lo relevante. Algunos pacientes sin antecedentes relevantes, para probar el caso "no se encontraron antecedentes".
4. **Medir las tres variantes:** solo motivo, solo diagnóstico y ambos. Para cada una: de las notas que debía encontrar, cuántas encontró, y de las que devolvió, cuántas eran correctas.
5. **Ajustar con los resultados** el texto de búsqueda de cada diagnóstico (sección 5.4), el `puntaje_minimo` y el umbral del reranker (sección 6.2).
6. **Evaluar el resumen final con `ragas`**, para medir si lo que dice el resumen está respaldado por las notas que cita.

### 6.1 Resultados de la búsqueda

Los puntos 1 a 4 están hechos. `src/tp_mod6/rag/evaluacion.py` corre la búsqueda para cada caso de prueba con la configuración de la página (`k=4`, `PUNTAJE_MINIMO`) y mide recall y precisión, en total y por paciente. Se corre con `uv run python -m tp_mod6.rag.evaluacion`, y la página la muestra en la pestaña Evaluación. Esta sección mide la búsqueda por embeddings sola, sin reranker; la sección 6.2 la compara con el reranker.

La primera medición se hizo con historiales de 3 a 10 notas. Después se agregaron notas irrelevantes, muchas parecidas a la consulta actual (sección 8), y se volvió a medir sin cambiar nada de la búsqueda:

| Con qué se busca | Historial corto (47 notas): recall | precisión | Historial largo (126 notas): recall | precisión | P008, historial largo |
|---|---|---|---|---|---|
| Solo el motivo de consulta | 75 % | 100 % | 62 % | 42 % | devuelve 4 notas |
| Solo los diagnósticos que predice el modelo | 79 % | 100 % | 79 % | 83 % | no devuelve nada |
| Los dos | 100 % | 100 % | 92 % | 51 % | devuelve 4 notas |

- **Con el historial corto, la prueba era demasiado fácil.** Las notas irrelevantes eran de otros temas (lunares, vacunas, cataratas) y quedaban lejos de cualquier consulta. Por eso se agregaron las notas parecidas.
- **Con el historial largo, la mitad de lo que devuelve la búsqueda no sirve.** Con los dos tipos de búsqueda, devuelve 43 notas y 21 son irrelevantes. Las 21 son negativos difíciles: ninguna nota de ruido común pasó. Las que sacan más puntaje son la fisura de costilla con dolor al respirar de P001 (N051, 0,541), el vértigo posicional de P006 (N092, 0,539) y la voz ronca de P008 (N111, 0,504). Las tres sacan más que muchas notas relevantes.
- **Las notas irrelevantes las trae la búsqueda por motivo.** El motivo describe síntomas, y la búsqueda encuentra notas con los mismos síntomas aunque la causa sea otra: fiebre por infección urinaria (N050) para una neumonía, cansancio por duelo (N076) para una insuficiencia cardíaca, dolor de la cara por sinusitis (N093) para un ACV. La búsqueda por diagnósticos deja pasar solo 4, todas con fiebre o cansancio (N050, N059, N076, N121).
- **P008 ya no da "no se encontraron antecedentes".** Consulta por dolor de garganta y la búsqueda por motivo le devuelve una gastroenteritis con fiebre, una disfonía, una herida con ganglio y una tortícolis, todas con más de 0,42. El caso que pide la consigna ya no aparece con la configuración actual.
- **El recall también baja, por el límite de 4 notas por búsqueda.** En P003, el infarto (N012, 0,457) y en P009, el deterioro cognitivo (N047, 0,370) superan el puntaje mínimo, pero las notas irrelevantes los sacan de las 4 más parecidas.
- **Ningún puntaje mínimo separa las relevantes de las irrelevantes.** En todo el historial, la nota relevante con menos puntaje saca 0,370 (N047) y la irrelevante con más saca 0,541 (N051). Ni siquiera paciente por paciente alcanza: en 6 de los 8 pacientes con notas relevantes, alguna irrelevante saca más que la relevante más baja. Recall y precisión con los dos tipos de búsqueda, para otros valores:

| Puntaje mínimo | k=4: recall | precisión | k=6: recall | precisión |
|---|---|---|---|---|
| 0,30 | 92 % | 49 % | 100 % | 39 % |
| 0,33 | 92 % | 50 % | 100 % | 42 % |
| 0,35 (actual) | 92 % | 51 % | 100 % | 44 % |
| 0,37 | 92 % | 52 % | 96 % | 50 % |
| 0,40 | 83 % | 56 % | 88 % | 55 % |
| 0,45 | 71 % | 71 % | 75 % | 72 % |

  Subir el mínimo pierde notas relevantes al mismo ritmo que descarta irrelevantes. Con `k=6` vuelven N012 y N047, pero entran más irrelevantes. No se cambió `PUNTAJE_MINIMO` ni `k`.
- **Qué significa.** La similitud entre embeddings mide si dos textos hablan de los mismos síntomas, no si una nota anterior importa para la consulta de hoy. La búsqueda sirve para no perder antecedentes (recall alto), pero sus resultados necesitan otro filtro antes de llegar al resumen. Ese filtro es el reranker de la sección 6.2.
- **Los motivos y los diagnósticos siguen complementándose.** Juntos encuentran más notas relevantes que cada uno por separado. En P006 el motivo no encuentra ninguna de las dos notas relevantes (fibrilación auricular, colesterol), y en P007 solo el motivo encuentra los dolores de espalda anteriores, porque el modelo predice "ninguna".
- **Los números con el historial corto eran optimistas.** El puntaje mínimo se eligió mirando esos mismos 9 casos, y el texto de búsqueda de cada diagnóstico se escribió conociendo las notas. Las notas nuevas se escribieron sin mirar los puntajes, y por eso muestran mejor cómo rendiría la búsqueda con historiales reales.
- **Recall y precisión totales cuentan las notas de todos los pacientes juntas.** Si se promediara por paciente, P008 (sin notas relevantes) no tendría recall definido.

### 6.2 Evaluación: búsqueda sin reranker vs con reranker

La sección 6.1 muestra que la similitud entre embeddings no separa las notas relevantes de los negativos difíciles. Se probó agregar un **reranker**: un segundo modelo que lee la consulta y la nota juntas y estima, de 0 a 1, si la nota es relevante. Los embeddings se calculan por separado para cada texto, así que solo miden si los dos hablan de los mismos síntomas. El reranker puede notar que una fisura de costilla con dolor al respirar no explica una fiebre con tos. La pregunta era si vale la pena: se adoptaba solo si mejoraba el modo "ambos" (más precisión sin perder mucho recall, y P008 de nuevo sin antecedentes).

**Cómo se midió.**

- Los mismos 9 pacientes y las mismas notas relevantes marcadas a mano (`data/casos_prueba.json`).
- Las mismas candidatas: cada búsqueda trae sus `k=4` notas más parecidas con puntaje de al menos 0,35, como en la sección 6.1. El reranker solo puede sacar notas, nunca agregar. Con `k=6` el resultado con reranker fue el mismo, así que se dejó `k=4`.
- El reranker tiene un umbral: debajo, la nota se descarta. Se elige el umbral con mejor F1 (el promedio armónico de recall y precisión). Varios umbrales seguidos dan el mismo F1, y se toma el centro de ese rango (`elegir_umbral()` en `evaluacion.py`).
- **El umbral se elige mirando los mismos pacientes que se evalúan, y eso es optimista.** Por eso se mide también dejando un paciente afuera: para cada paciente, el umbral se elige con los otros 8 y se aplica a él (*leave-one-patient-out*). Ese número es la estimación honesta. Después, el umbral de la demo se fija con los 9 pacientes.
- Todo se corre con un comando, que imprime la tabla y el detalle por paciente: `uv run python -m tp_mod6.rag.evaluacion`. La pestaña Evaluación de la página muestra la misma tabla.

**Qué revisa el reranker.** El primer diseño pasaba por el reranker todas las candidatas. Falló: el reranker puntúa casi en 0 los factores de riesgo, porque una nota de tabaquismo o de hipertensión no habla de lo mismo que "neumonía" ni que "me duele el costado". En el modo "ambos", dejando un paciente afuera, el recall bajó de 92 % a 58 % con Qwen y a 67 % con bge. Pero los factores de riesgo los trae la búsqueda por diagnóstico, y el ruido lo trae la búsqueda por motivo (sección 6.1). Por eso **el reranker revisa solo las candidatas que trajo únicamente la búsqueda por motivo**, comparándolas con el motivo de consulta. Las que encontró una búsqueda por diagnóstico pasan directo (`revisar_con_reranker()` en `busqueda.py`).

**Resultados.** Recall / precisión, sobre todas las notas de los 9 pacientes:

| Con qué se busca | Sin reranker | Con reranker, umbral elegido con los otros 8 (honesto) | Con reranker, umbral elegido con los 9 (optimista) | P008 sin reranker | P008 con reranker |
|---|---|---|---|---|---|
| Solo el motivo de consulta | 62 % / 42 % | 38 % / 38 % | 62 % / 44 % | 4 notas | 4 notas |
| Solo los diagnósticos | 79 % / 83 % | igual: no hay notas que revisar | igual | nada | nada |
| Los dos (la demo) | 92 % / 51 % | **88 % / 84 %** | 88 % / 84 % (umbral 0,64) | 4 notas | **nada** |

- **En "ambos", el reranker sube la precisión de 51 % a 84 % y P008 vuelve a "no se encontraron antecedentes".** Sin reranker devuelve 43 notas, 21 irrelevantes. Con reranker devuelve 25, 4 irrelevantes. Descarta 17 negativos difíciles, entre ellos la fisura costal de P001 (N051: embeddings 0,54, reranker 0,07), el vértigo de P006 (N092: 0,54 y 0,11) y las cuatro notas de P008 (la más alta, la disfonía N111, saca 0,12).
- **Pierde una nota relevante: la disfagia con aspiración de P009 (N044).** Es un factor de riesgo de neumonía que solo encontró la búsqueda por motivo, y el reranker le da 0,000. Siguen faltando N012 y N047, que no llegan a ser candidatas (sección 6.1).
- **Siguen pasando 4 negativos difíciles**, todos traídos por la búsqueda por diagnóstico, que el reranker no revisa: la infección urinaria con fiebre de P001 (N050), la pielonefritis de P002 (N059), el cansancio por duelo de P004 (N076) y la erisipela con fiebre de P009 (N121).
- **El número honesto es igual al optimista en "ambos", pero la evidencia es poca.** El umbral queda entre la irrelevante revisada más alta (la presbicia de P006, N094, con 0,34) y la relevante revisada más baja que queda (el lumbago anterior de P007, N034, con 0,95). Todo el rango de 0,34 a 0,95 da el mismo resultado, y por eso el umbral elegido con 8 pacientes casi no cambia. Pero las únicas notas relevantes que dependen del reranker son las dos de P007: si un paciente nuevo tuviera un antecedente relevante que el reranker puntúa 0,5, se perdería.
- **Con solo el motivo, el reranker empeora** (de 62 % / 42 % a 38 % / 38 %): descarta los factores de riesgo que la búsqueda por motivo había encontrado. Por eso no se usa en ese modo.

**Modelos comparados.** Los dos corren en la computadora (Apple M4, con la GPU por MPS). Latencia medida puntuando los 226 pares consulta-nota de los 9 pacientes:

| Modelo | Tamaño | Cómo puntúa | Latencia por par | "Ambos", umbral elegido con los otros 8 | "Ambos", con los 9 |
|---|---|---|---|---|---|
| `BAAI/bge-reranker-v2-m3` | 568 M parámetros, 2,3 GB | cross-encoder (XLM-RoBERTa) | 40-70 ms | 83 % / 83 % | 88 % / 84 % |
| `Qwen/Qwen3-Reranker-0.6B` (elegido) | 0,6 B parámetros, 1,2 GB | modelo de lenguaje que responde "yes" o "no" a una instrucción | 150-220 ms | 88 % / 84 % | 88 % / 84 % |

Con los 9 pacientes dan lo mismo. Dejando un paciente afuera, bge pierde además N034: le da 0,62, y sin P007 el umbral queda en 0,66. Qwen le da 0,95. Qwen separa mejor las notas relevantes del ruido (0,95 contra 0,34; bge, 0,62 contra 0,31), y por eso se eligió aunque es unas 3 veces más lento. Qwen recibe una instrucción en inglés con el criterio de relevancia de la sección 6 (episodio anterior, factor de riesgo o tratamiento reciente), con el formato de su ficha en Hugging Face (`INSTRUCCION` en `reranker.py`). Se probó también reescribir las consultas en lenguaje natural ("Hoy se sospecha neumonía. Antecedentes que importan: ..."): no mejoró ninguno de los dos modelos.

**Latencia.** El reranker revisa de 0 a 4 notas por paciente y tarda de 0,1 a 0,5 s (mediana 0,4 s), menos que la búsqueda por embeddings (unos 0,6 s). La primera vez descarga el modelo (1,2 GB); después tarda unos 4 segundos en cargarse al arrancar el servidor.

**Veredicto.** El reranker vale la pena en el modo que usa la demo. Con el umbral elegido sin mirar al paciente evaluado, la precisión sube de 51 % a 84 %, el recall baja de 92 % a 88 % (una nota de 24) y P008 vuelve a ser el caso "no se encontraron antecedentes relevantes" que pide la consigna. Funciona porque se usa solo donde ayuda: revisa lo que trae la búsqueda por motivo, que es la que trae notas con los mismos síntomas por otra causa, y no toca los factores de riesgo que trae la búsqueda por diagnóstico. Los límites: son 9 pacientes inventados, las dos notas que confirman que el umbral no descarta antecedentes reales son del mismo paciente, y los 4 negativos difíciles que trae la búsqueda por diagnóstico siguen pasando.

## 7. Formulario del paciente

El formulario es `FormularioPaciente`, en `contratos.py`. Hereda los signos vitales de `SignosVitales` y agrega los datos del paciente. Tiene:

- `id_paciente`: con este ID se buscan las notas del paciente.
- `nombre`: solo para mostrar en la página. Ningún modelo lo usa.
- `motivo_consulta`: texto libre, obligatorio y no vacío. Es la entrada de la búsqueda por motivo (sección 5.1).
- Los signos vitales que usan los dos modelos: `edad`, `sexo`, `frecuencia_cardiaca`, `temperatura`, `saturacion_o2`, `presion_sistolica`, `presion_diastolica` y `glasgow`.
- `frecuencia_respiratoria`: solo la usa el modelo de diagnóstico, `predecir_diagnostico()` (sección 4, c18).
- `glucemia` y `peso`: solo los usa el modelo de triaje, `predecir_riesgo()`.

`predecir_riesgo()` y `predecir_diagnostico()` reciben un `SignosVitales`. Como `FormularioPaciente` hereda de `SignosVitales`, el formulario se pasa tal cual.

**Decisiones:**

- **Los signos vitales son un tipo aparte, `SignosVitales`, y el formulario hereda de él.** Los modelos reciben solo lo que usan, y el formulario pasa directo, sin traducir nombres. Al heredar, los campos siguen en el mismo nivel, así `data/pacientes.json` y el JSON del pedido no cambiaron.
- **Los signos vitales son opcionales.** Si falta uno, el modelo lo completa con un valor típico y lo informa en `features_faltantes`. La consigna pide señalar la información faltante, y eso solo es posible si el formulario admite datos sin cargar.
- **`sexo` es 0 o 1.** 0 es mujer y 1 es hombre, igual que en los datos del modelo. Otro valor lo rechaza Pydantic.
- **El formulario no revisa rangos.** Una temperatura de 65 °C se acepta en el formulario y el modelo la informa en `fuera_de_rango`. Los rangos se definen en un solo lugar, la configuración del modelo.
- **Un solo formulario para los dos modelos.** `glucemia` y `peso` van en el mismo formulario aunque el modelo de diagnóstico no los use. Ese modelo no los lee, así que sus predicciones no cambian. Con un solo formulario, la página arma un solo pedido.

## 8. Datos de prueba

Los datos inventados están en `data/` y se cargan con las funciones de `src/tp_mod6/rag/datos.py`:

| Archivo | Contenido | Función |
|---|---|---|
| `pacientes.json` | 9 formularios, P001 a P009 | `cargar_pacientes()` |
| `notas.json` | 126 notas clínicas, N001 a N126 | `cargar_notas()` |
| `casos_prueba.json` | Para cada paciente, el diagnóstico esperado, las notas que la búsqueda debería encontrar y una `descripcion` corta del caso que muestra | `cargar_casos()` |

| Paciente | Diagnóstico esperado | Notas | Relevantes | Irrelevantes parecidas a la consulta |
|---|---|---|---|---|
| P001 | Neumonía | 14 | EPOC con tabaquismo, una neumonía anterior que no se nombra, EPOC reagudizado con antibiótico reciente | Tos por enalapril, fiebre por infección urinaria, fisura costal con dolor al respirar, Rx de tórax normal prequirúrgica |
| P002 | Neumonía | 13 | Asma, infección respiratoria alta hace dos semanas | Rx de tórax normal preocupacional, pielonefritis con fiebre y escalofríos, cansancio por anemia resuelta, falta de aire por crisis de ansiedad |
| P003 | Insuficiencia cardíaca | 18 | Hipertensión, infarto, ecocardiograma con fracción de eyección baja, control y una internación por descompensación | Edema por esguince de tobillo, insomnio sin falta de aire, nicturia por próstata, pierna hinchada por celulitis |
| P004 | Insuficiencia cardíaca | 13 | Fibrilación auricular, hipertensión mal controlada, ecocardiograma reciente con edemas | Párpados hinchados por alergia, cansancio por duelo, muñeca hinchada por fractura, dedos hinchados por artrosis |
| P005 | ACV | 14 | Hipertensión y diabetes, un episodio transitorio que no se nombra como AIT, tabaquismo | Cara hinchada por absceso dentario, cefalea tensional, hombro derecho que no levanta, hormigueo por túnel carpiano, voz ronca por laringitis |
| P006 | ACV | 13 | Fibrilación auricular sin anticoagular, colesterol alto | Vértigo posicional benigno, dolor de un lado de la cara por sinusitis, visión borrosa por presbicia, hormigueo en la pierna por ciática |
| P007 | Ninguna | 14 | Dos episodios anteriores de lumbalgia, el mismo motivo de la consulta actual | Contractura cervical, muñeca dolorida por cargar cajas, rodilla que duele al agacharse, bursitis de cadera |
| P008 | Ninguna | 12 | Ninguna | Fiebre por gastroenteritis, voz ronca sin dolor de garganta, ganglio por herida en el pie, pericoronaritis con muela extraída, tortícolis |
| P009 | Neumonía | 15 | Neumonía anterior con internación, disfagia con aspiración, un episodio reciente tratado con antibiótico que no se nombra, deterioro cognitivo previo | Fiebre por infección urinaria, fiebre por erisipela, dolor de costado por herpes zóster, Rx de tórax normal prequirúrgica |

**Decisiones:**

- **Dos pacientes por clase, más un caso grave.** Dos por clase alcanza para mostrar cada caso de la consigna, y los datos se pueden escribir y revisar a mano. P009 se agregó para que la demo tenga un paciente con triaje ROJO: con los primeros 8, el primer modelo de triaje no le daba riesgo alto a ninguno. Con el modelo actual quedan en ROJO P009 y P001 (ver la sección 4), y P009 es el más grave por lejos. Es una mujer de 84 años con neumonía grave (saturación 87 %, presión 86/50, Glasgow 13). El triaje le da 0,67 y el diagnóstico, neumonía con 0,99.
- **En P009, el deterioro cognitivo previo cuenta como relevante.** La familia consulta porque hoy está confundida. Para interpretar esa confusión, el médico necesita saber que ya tenía un deterioro leve. Con el historial corto, la búsqueda la encontraba por el motivo de consulta (0,37). Con el historial largo queda fuera de las 4 más parecidas (sección 6.1).
- **Los signos vitales se eligieron para que el modelo prediga la clase esperada.** Se tomaron valores típicos de cada clase según las distribuciones del modelo (`DISTRIBUCIONES` en la configuración del diagnóstico) y se comprobó con `predecir_diagnostico()`. Las confianzas van de 0,77 a 0,94. Un test vuelve a comprobarlo, para detectar si un cambio en el modelo cambia las predicciones.
- **El motivo de consulta está escrito como lo diría el paciente**, sin palabras técnicas ("me falta el aire cuando camino media cuadra"). Las notas, en cambio, usan el lenguaje del médico. Así la búsqueda por motivo tiene que unir los dos lenguajes, como pasaría en la realidad.
- **Las notas mezclan antecedentes relevantes con consultas que no tienen relación** (lumbalgia, vacunas, dermatología, controles). Si todas las notas fueran relevantes, la búsqueda no tendría nada que separar.
- **Historiales largos, con dos tipos de notas irrelevantes.** Al principio cada paciente tenía de 3 a 10 notas, y la búsqueda sacaba 100 % de recall y de precisión: era demasiado fácil para ser una prueba. Se agregaron 79 notas irrelevantes (N048 a N126), 8 o 9 por paciente, y ahora cada historial tiene de 12 a 18 notas. Un poco más de la mitad (41) son ruido común: odontología, oftalmología, dermatología, vacunas, controles. Las otras 38, 4 o 5 por paciente, son **negativos difíciles**: comparten palabras o síntomas con la consulta actual pero no tienen relación clínica con ella. Por ejemplo, a P001, que consulta por fiebre, tos y dolor en el costado derecho al respirar, se le agregó una fisura de costilla derecha con dolor al respirar hondo y una fiebre por infección urinaria. A P008, que consulta por dolor de garganta, una voz ronca con la faringe normal. La tabla de arriba los lista.
- **Por qué negativos difíciles.** El ruido común no prueba mucho: una nota de lunares queda lejos de cualquier consulta. Una búsqueda por similitud de texto falla con notas que hablan de los mismos síntomas por otra causa (sección 6.1), y esas son las que pueden confundir al médico si aparecen en el resumen.
- **Cómo se decidió que una nota nueva es irrelevante.** Con el criterio de la sección 6: no es un episodio anterior de la misma enfermedad, ni un factor de riesgo, ni un medicamento reciente relacionado. Se descartaron las notas dudosas. Por ejemplo, no se agregaron vacunas a los pacientes con neumonía (la vacuna antineumocócica es un dato que el médico querría ver), ni una parálisis facial anterior a P005 (al médico le serviría para interpretar la boca torcida), ni medicamentos que causan mareo o confusión a P006 y P009. Los antibióticos de las notas nuevas son de hace más de un año, así que no cuentan como antibiótico reciente.
- **Algunas notas relevantes no nombran la enfermedad** (N002, N014, N026) y otras no tienen diagnóstico cargado. Así se prueba que la búsqueda encuentra una nota por su contenido y no por el nombre de la enfermedad (sección 5.4).
- **Las notas relevantes se marcaron con el criterio de la sección 6**: un episodio anterior de la misma enfermedad, un factor de riesgo o un medicamento reciente relacionado. No se usó el campo `diagnostico` de la nota.
- **Los dos pacientes "ninguna" prueban cosas distintas.** P007 no tiene antecedentes de las tres enfermedades, pero consulta por un dolor de espalda que ya tuvo: prueba que la búsqueda por motivo encuentra antecedentes aunque el modelo prediga "ninguna". P008 consulta por dolor de garganta y su historial no tiene nada relacionado: es el caso "no se encontraron antecedentes relevantes" que pide la consigna.
- **Las fechas y los antecedentes son coherentes con la edad y los signos vitales** de cada paciente. Por ejemplo, P003 tiene 76 años y su historial de 18 notas va de la hipertensión en 2015 a la internación por insuficiencia cardíaca en 2024. Las notas nuevas siguen a las anteriores: por ejemplo, P003 tiene en 2021 el control de la cirugía de catarata que se había programado ese año.
- **Cada paciente tiene un nombre inventado** que coincide con su sexo y su edad. P005 es un hombre, y su motivo de consulta lo escribe su esposa ("Mi marido...").
- **Cada caso tiene una `descripcion`** ("Caso grave (triaje rojo)", "Sin antecedentes · falta un dato"). La página la muestra para que se sepa qué demuestra cada paciente antes de atenderlo. Va en `casos_prueba.json` y no en `pacientes.json` porque no es un dato del paciente: es información de la evaluación, y la búsqueda no la lee.
- **`glucemia` y `peso` se cargaron en algunos pacientes y en otros no.** Así el triaje también muestra datos faltantes. Los valores siguen las notas: P005 es diabético y tiene glucemia de 212, y P003 pesa 85 kg, más que los 79 kg con los que salió de su última internación.

## 9. Página de demostración

La página `demo/triaje.html` y su servidor, `demo/server.py`, juntan las dos partes. Se elige uno de los 9 pacientes de prueba, se revisa su formulario y, al confirmar, la página muestra el triaje, las probabilidades de cada diagnóstico y los antecedentes encontrados, y explica cómo se llegó a cada resultado (sección 10). El paso 7 muestra el resumen para el médico que arma el agente (sección 11.7). Cómo levantarla y el formato de la API están en el [README de la demo](../demo/README.md).

```mermaid
flowchart LR
    P[Página] -->|FormularioPaciente| S[POST /api/predecir]
    S --> T[predecir_riesgo]
    S --> D[predecir_diagnostico]
    D -->|diagnosticos_a_buscar| B[buscar_candidatos]
    S -->|motivo de consulta| B
    B -->|candidatas| R[revisar_con_reranker]
    T --> P
    D --> P
    R -->|antecedentes| P
```

**Decisiones:**

- **Los pacientes salen de `data/pacientes.json`.** La página tenía una lista de pacientes escrita en el JavaScript, sin motivo de consulta y sin notas. Ahora los pide a `GET /api/pacientes`. Así la página usa los mismos datos que los tests y la evaluación.
- **El servidor recibe un `FormularioPaciente`.** Antes recibía un modelo propio con los signos vitales. Con el formulario compartido, el servidor valida el pedido con las mismas reglas que el resto del código: por ejemplo, rechaza un motivo de consulta vacío.
- **El motivo de consulta se puede editar en el mostrador.** Llega prellenado, igual que los signos vitales. Así se puede probar en vivo cómo cambian los antecedentes con otro motivo.
- **Un solo pedido devuelve triaje, diagnóstico y antecedentes.** La búsqueda necesita los diagnósticos que predice el modelo, así que las tres cosas se calculan juntas en el servidor.
- **El índice de notas y el reranker se cargan una vez, al arrancar el servidor.** Calcular el embedding de las 126 notas y cargar el reranker tarda unos segundos. Hacerlo en cada pedido haría lenta la página.
- **Los antecedentes se muestran como notas citadas.** Cada nota aparece con su ID y su fecha ("N002 · 2023-07-03"), igual que las va a citar el resumen. También se muestra su diagnóstico, si tiene, y qué búsqueda la encontró, con el nombre para mostrar ("Motivo de consulta", "Neumonía"). El texto de la nota se despliega al tocarla, para que el panel no quede largo.
- **`PUNTAJE_MINIMO` de 0,35 y `UMBRAL_RERANKER` de 0,64** (en `busqueda.py` y `reranker.py`, para que la página y la evaluación usen los mismos valores). El puntaje mínimo se eligió con el historial corto (sección 6.1) y no se cambió. El umbral del reranker se eligió con los 9 pacientes (sección 6.2).

## 10. Página explicativa

La página no solo muestra el resultado: muestra qué hizo el sistema para llegar a él. Está pensada para que quien corrija el trabajo vea rápido dónde participa cada modelo y el RAG, y cómo se comporta el sistema en cada caso de la consigna. Qué muestra cada panel está en el [README de la demo](../demo/README.md#qué-muestra-la-página).

**Decisiones:**

- **Un panel "Detrás de escena" con siete pasos en orden.** Validación del formulario, modelo de triaje, modelo de diagnóstico, qué se busca y por qué, búsqueda en el historial, reranker y resumen. Es el mismo orden en que corre el servidor, así el panel es también el diagrama del sistema. Antes de atender a nadie, los siete pasos ya aparecen vacíos con una línea que dice qué hace cada uno.
- **Cada paso dice qué parte del sistema es** con una etiqueta: Formulario, Modelo ML, RAG o Agente. Así se ve de un vistazo dónde están los dos modelos y dónde el RAG.
- **Todo lo secundario está plegado.** Cada paso muestra su resultado en una línea, y el detalle se abre con un clic. La página tiene mucha información; plegada, la vista inicial sigue siendo simple.
- **Se mide el tiempo de cada paso en el servidor** con `time.perf_counter()`, solo alrededor de la llamada que hace el trabajo. La búsqueda tarda cientos de milisegundos porque calcula embeddings con Ollama, y el reranker de 0,1 a 0,5 s; los modelos, pocos milisegundos.
- **La sala de espera se mantuvo.** Ordenar a los pacientes por el riesgo que da el modelo es la forma más directa de ver qué hace el triaje.
- **Se puede atender a cualquier paciente, en cualquier orden.** Antes había que llamarlos en orden. Ahora el mostrador lista los pacientes con el caso que muestra cada uno, así se puede ir directo al caso grave o al que no tiene antecedentes.
- **El formulario marca los problemas mientras se escribe.** Un dato vacío dice que el modelo lo va a estimar; uno fuera de rango se pone en rojo con un aviso. Los rangos los manda el servidor desde la configuración de los dos modelos, así no hay dos copias. Cada dato que usa un solo modelo lo dice al lado: "solo triaje" (glucemia y peso) o "solo diagnóstico" (frecuencia respiratoria). La página igual confía en el servidor: el paso 1 muestra lo que informaron los modelos, no lo que calculó el navegador.
- **Explicación exacta de cada predicción.** Los dos modelos son una regresión logística sobre columnas que dependen de un solo dato. En el diagnóstico, cada dato es una columna (imputada y escalada); en el triaje, un dato puede dar varias (las 4 de su spline, o las 4 de las categorías del Glasgow). El puntaje de la regresión (logit) es una suma: el intercepto más coeficiente × columna escalada. El aporte de un dato es la suma de los términos de sus columnas, y la suma de los aportes da exactamente el puntaje del modelo; no es una aproximación como SHAP o LIME. El código está en `src/tp_mod6/modelo/explicacion.py`: `grupos()` sabe qué columnas salen de cada dato (en el triaje, por `output_indices_` del `ColumnTransformer`) y `explicar()` usa los pasos del propio pipeline para transformar y escalar. Un test comprueba con los 9 pacientes y con 60 pacientes de la prueba que los aportes reconstruyen la probabilidad que da el modelo. La página muestra una barra por dato. La página muestra los 6 aportes más grandes y la cuenta completa debajo.
- **En el diagnóstico se explica la clase más probable.** El modelo multinomial tiene un puntaje por clase, y la probabilidad sale de compararlos (softmax). Se explica el puntaje de la clase que ganó, que es la pregunta natural: ¿por qué neumonía?
- **Se muestran todas las notas del paciente, también las descartadas.** Ver solo las notas que quedaron no deja ver si la búsqueda filtra bien. Con todas las notas, ordenadas por puntaje, con la línea del puntaje mínimo y las descartadas en gris, se ve qué separa la búsqueda y con qué margen. `puntuar_historial()` (`busqueda.py`) repite la búsqueda sin límite de notas ni puntaje mínimo para conocer el puntaje de todas, y marca cuáles fueron candidatas y cuáles quedaron como antecedente. Una nota puede quedar arriba de la línea y descartada, si no estuvo entre las 4 más parecidas de ninguna búsqueda (pasa en P003); la página lo dice.
- **El reranker es un paso aparte, el 6.** Muestra cada nota que revisó, de mayor a menor puntaje del reranker, con una barra, la línea del umbral, su puntaje de embeddings y si quedó o se descartó. Debajo, las candidatas que pasaron directo y qué búsqueda las encontró. Así se ve qué negativos difíciles sacó: en P001, la fisura costal (N051) saca 0,54 de embeddings, casi lo mismo que la nota relevante N001 (0,55), y 0,07 de reranker. El paso 5 muestra las candidatas; los antecedentes son el resultado del paso 6.
- **Se muestran los textos con que se buscó.** El motivo de consulta y el texto de cada enfermedad que llegó al 20 %, con el 20 % marcado en el gráfico de probabilidades. Así se ve por qué se buscó cada enfermedad y con qué palabras.
- **Una ficha por modelo, leída de los archivos de métricas.** Cada ficha dice si los datos son reales o sintéticos, qué predice, cuántas muestras tiene y sus métricas sobre los datos de evaluación. Los números se leen de `artefactos/*metrics.json` (`src/tp_mod6/modelo/fichas.py`), así no quedan desactualizados si se vuelve a entrenar. La ficha del triaje incluye el recall en rojo por sexo, el análisis de fairness que pide la extensión, y el recall con los dos umbrales.
- **Una pestaña de Evaluación.** Junta las dos fichas y la evaluación del RAG (secciones 6.1 y 6.2): por modo, sin reranker, con reranker dejando un paciente afuera y con reranker con el umbral elegido con los 9, y si P008 devuelve algo; por paciente, cuántas notas relevantes encontró cada variante y qué descartó el reranker, con las relevantes perdidas en rojo. La evaluación se calcula una vez, al arrancar el servidor, con el mismo código que se corre desde la terminal.
- **El resumen es el paso 7 y lo arma el agente.** Está descrito en la sección 11.7.

### 10.1 Tipos de la API

Cada endpoint declara su pedido y su respuesta con modelos de Pydantic, y FastAPI los publica en `/docs`.

- **Los tipos del dominio van en su módulo.** `PrediccionRiesgo` y `PrediccionDiagnostico` en `contratos.py`; `Explicacion` y `FichaModelo` en `modelo/`; `Consulta`, `NotaPuntuada` y `ResultadoModo` (con los resultados sin y con reranker) en `rag/`. En `demo/server.py` quedan solo los tipos que arman la respuesta de la página (`Resultado`, `Sistema`, `PacienteDemo`).
- **La respuesta reusa los tipos existentes** en vez de copiarlos a diccionarios: los antecedentes son `NotaRecuperada` y cada nota trae su `Nota` completa. La página traduce los valores de `Diagnostico` a nombres con la tabla que manda `GET /api/sistema`.
- **`predecir_riesgo()` devuelve un `PrediccionRiesgo`.** Antes devolvía un diccionario, y quien lo leía tenía que suponer el tipo de cada valor (el benchmark usaba `cast`). Ahora Pyrefly revisa cada lectura.
- **Los predictores reciben `SignosVitales`, no un diccionario.** Antes recibían un `dict[str, object]`: aceptaban claves amigables o nombres de columna, y una clave mal escrita se tomaba como dato faltante sin avisar. Con `SignosVitales`, Pyrefly marca un nombre mal escrito o un valor de otro tipo en quien llama. Adentro, cada predictor lee los valores con `SignosVitales.valores()` y los pasa a columnas del modelo con `UI_TO_MODEL`, sin pasar por un diccionario sin tipo. Se borró `FormularioPaciente.datos_modelo()`.
- **Cada dato fuera de rango es un `DatoFueraDeRango`, no un texto.** Antes era un texto como `"temperatura=65.0 (rango 25-45)"`, y la página lo cortaba en el `=` para saber el campo. Ahora trae `campo`, `valor`, `minimo` y `maximo`: la página los lee directo y el benchmark compara `campo == "temperatura"`. Lo que ve el usuario no cambió.
- **Los archivos de métricas tienen un esquema de Pydantic.** `MetricasTriaje` (en `modelo/train.py`) describe `artefactos/metrics.json` y `MetricasDiagnostico` (en `modelo/diagnostico/train.py`) describe `artefactos/diagnostico_metrics.json`. El entrenamiento arma el modelo y lo escribe con `model_dump_json`; las fichas, el benchmark y los tests lo leen con `model_validate_json`. Antes se escribían y leían diccionarios, y quien leía tenía que acordarse de cada clave (las fichas usaban `dict[str, Any]` y el entrenamiento del diagnóstico, un `cast`). El esquema vive junto a quien escribe el archivo. Cambiaron algunas claves: `umbral_0.5` pasó a `umbral_05`, porque un nombre con punto no puede ser un campo; la comparación con HistGradientBoosting es directamente sus métricas, porque solo tiene un umbral; y el reporte por clase de scikit-learn se reemplazó por `por_clase`, con precisión, recall, f1 y cantidad de cada `Diagnostico`. Los valores son los mismos.
- **Los archivos de meta también tienen esquema.** `MetaTriaje` describe `artefactos/modelo_meta.json` y `MetaDiagnostico`, `artefactos/diagnostico_meta.json`. `_cargar_modelo()` del triaje devuelve un `MetaTriaje`, así que leer los umbrales de las bandas lo revisa Pyrefly. Los umbrales pasaron a ser campos, `umbral_amarillo` y `umbral_rojo`: antes estaban en `bandas._umbral_rojo`, y Pydantic no acepta campos que empiezan con guion bajo. Se borraron las copias en texto de las bandas y `umbral_decision`, que repetía el umbral rojo. `MetaTriaje` rechaza un umbral amarillo que no quede debajo del rojo. El diagnóstico no lee su archivo de meta al predecir, así que su `_cargar_modelo()` ya no lo abre; el archivo queda como documentación de cómo se generaron los datos.
- **`explicar()` recibe un `Pipeline` de scikit-learn y una clase precisa.** Antes recibía `Any` y `object`. Ahora `modelo` es `Pipeline` y `clase` es `Literal[1] | Diagnostico`: 1 en el triaje y un `Diagnostico` en el modelo de diagnóstico. scikit-learn casi no tiene tipos, así que lo que devuelve sin tipo se anota en el lugar donde se usa: `joblib.load()` se anota como `Pipeline` en `_cargar_modelo()`, y los pasos del pipeline como `SimpleImputer` y `LogisticRegression` al sacarlos de `named_steps`. `grupos()` distingue las dos formas de pipeline con `isinstance` sobre el primer paso (`ColumnTransformer` o `SimpleImputer`). Donde scikit-learn declara "arreglo o matriz dispersa" se usa `np.asarray`.
- **Los renglones del benchmark son un modelo, `Fila`.** `correr()` devolvía `list[dict[str, object]]` y el reporte leía cada clave sin saber su tipo. Ahora devuelve `list[Fila]`, y `resultado` solo puede ser `"PASS"` o `"FAIL"`.
- **El nombre de un signo vital es un tipo, `CampoVital`.** Es un `Literal` con los 11 nombres. Lo usan `features_faltantes`, `DatoFueraDeRango.campo`, `Aporte.campo`, los mapas `UI_TO_MODEL` y los rangos que manda `GET /api/sistema`. Un test comprueba que `CampoVital` y los campos de `SignosVitales` son los mismos.

## 11. Agente

El agente recibe el formulario del paciente, lo valida, corre los dos modelos, busca antecedentes y arma el resumen para el médico. El código está en `src/tp_mod6/agente/`: `grafo.py` tiene el grafo, la herramienta y el juicio de cada nota, `estado.py` los tipos y `resumen.py` el armado y la verificación del resumen.

```mermaid
flowchart LR
    F[Formulario] --> V[validar]
    V -->|falta el motivo o hay un dato imposible| P([pausa: pregunta al paciente])
    P -->|respuesta| V
    V --> M[modelos]
    M --> A[antecedentes · LLM con una herramienta]
    A --> J[juzgar · LLM, una nota por vez]
    J --> R[redactar]
    R --> X[verificar]
    X --> S[Resumen]
```

### 11.1 Qué decide el LLM y qué decide el código

El agente es un esqueleto fijo escrito en código, con dos pasos que decide un LLM.

| Nodo | Quién lo hace | Qué hace |
|---|---|---|
| `validar` | Código | Si el motivo está vacío o un signo vital está fuera de rango (por ejemplo, temperatura 65), pausa el grafo y se lo pregunta al paciente. Sigue cuando contesta. |
| `modelos` | Código | Corre siempre `predecir_riesgo` y `predecir_diagnostico`, con su explicación. |
| `antecedentes` | LLM (Qwen3 8B) | Elige qué buscar en el historial con la herramienta `buscar_antecedentes`. |
| `juzgar` | LLM (Qwen3 8B) | Para cada nota distinta que devolvieron las búsquedas, decide si sirve para la consulta, da la razón y, si sirve, escribe una oración para el médico. |
| `redactar` | Código | Arma las 4 secciones del resumen. La síntesis de antecedentes es la oración de cada nota que sirve, seguida de su cita. |
| `verificar` | Código | Revisa los juicios, las citas, los números y los datos faltantes. Lo que falla se agrega a "Información faltante". |

**Por qué así.** La consigna exige cosas que tienen que salir siempre: pedir los datos, correr el modelo, separar lo declarado de lo predicho y de los antecedentes, citar las notas y decir qué falta. Si eso lo decidiera un LLM, un día podría saltearse el modelo o copiar mal una probabilidad. Por eso es código, y el LLM solo hace lo que el código no sabe hacer bien: decidir con qué palabras buscar, y leer notas escritas en lenguaje libre para decidir si sirven y resumirlas.

- **El LLM no puede buscar en el historial de otro paciente.** La herramienta se arma por consulta, con el ID del paciente guardado adentro de la función (`crear_herramienta`). El único argumento que ve el LLM es el texto. Aunque el LLM se equivoque o el motivo de consulta tenga instrucciones escritas por alguien, no hay forma de pedir notas de otro paciente.
- **Los números de los modelos no pasan por el LLM.** La sección "Resultado de los modelos" la copia el código de la salida de los modelos. El LLM que busca recibe las probabilidades para saber qué buscar, pero lo que escribe no se usa. El LLM que juzga cada nota recibe solo los nombres de las enfermedades, sin porcentajes.
- **Las citas las pone el código.** El LLM escribe la oración de cada nota sin ID ni fecha; el código le agrega `[N043, 2023-05-01]` con los datos de la nota. La lista de notas citadas también sale del historial, así el ID, la fecha y el diagnóstico no dependen del texto del LLM.

**Por qué un juicio por nota.** Al principio el LLM juzgaba las notas y escribía la síntesis libre en un solo paso. Qwen3 8B no lograba las dos cosas a la vez: en P001 las búsquedas le devolvían 3 notas relevantes (N001, EPOC; N002, una neumonía anterior que la nota no nombra; N004, EPOC reagudizado) y citaba N001 y N004, sin N002. Una instrucción que insistía en citar todas las notas que sirven lo empeoró: citó solo N002, en 8 oraciones. Separar el trabajo resuelve tres cosas:

- **Una tarea chica por llamada.** Al modelo se le pide una sola decisión sobre una sola nota, con el criterio de relevancia de la sección 6 y un ejemplo de episodio que la nota no nombra. Juzgar cada nota por separado evita que una nota tape a otra.
- **Ninguna nota que sirve queda sin citar.** El código arma la síntesis con las notas marcadas "sirve" y les pone la cita, así toda nota que sirve queda citada por construcción. La verificación lo comprueba igual.
- **Las notas descartadas se ven.** Cada nota que el LLM marcó "no sirve" queda con su razón, y la página la muestra. Antes, una nota que el LLM no mencionaba desaparecía sin explicación.

**Por qué una llamada por nota y no una con todas.** Se probaron las dos con las notas que devuelve la búsqueda para los 9 pacientes de prueba (25 notas). Con todas en una llamada, el modelo marcó bien 20 de 21 relevantes y 3 de 4 irrelevantes, y en P001 devolvió el ID "N50" en vez de N050, así que esa nota quedó sin juicio. Con una llamada por nota, 20 de 21 relevantes y 4 de 4 irrelevantes, y el ID lo pone el código, así que no puede faltar ni sobrar un juicio. También fue más rápido: 149 segundos en total contra 178, porque cada pedido es corto. Con la instrucción final (la de la oración en pasado, más abajo), el juicio por nota marca bien 21 de 21 relevantes y 4 de 4 irrelevantes, a 6,7 segundos por nota. Si la salida de una llamada no es un juicio válido, se pregunta una vez más; si vuelve a fallar, la nota queda "sin juzgar", no se cita, la página la muestra y la verificación lo marca.

### 11.2 La herramienta

`buscar_antecedentes(texto)` usa la búsqueda de la sección 5, con el paciente fijo:

- **Si el texto es el nombre de una enfermedad** ("Neumonía", "insuficiencia cardiaca", "ACV"), busca con el texto de búsqueda de esa enfermedad (sección 5.4) y no pasa por el reranker, igual que la búsqueda por diagnóstico de `buscar_antecedentes()`.
- **Con cualquier otro texto** (el motivo de consulta copiado, o palabras del agente), busca por embeddings y pasa las candidatas por el reranker, igual que la búsqueda por motivo.
- Usa los mismos `k = 4`, `PUNTAJE_MINIMO` y `UMBRAL_RERANKER` que la demo y la evaluación.
- Devuelve al LLM cada nota con su ID, su fecha, su diagnóstico y su texto, o "No se encontraron notas relevantes para esta búsqueda".
- **Cada llamada queda anotada en el estado** (`Busqueda`): el texto que eligió el LLM, si fue el motivo, una enfermedad o texto propio, las notas que volvieron, las que descartó el reranker y cuánto tardó. Es la traza de lo que decidió el agente, y la página la muestra.

Con este diseño, las búsquedas que hace el agente son las mismas que la búsqueda evaluada en la sección 6.2, más las que el agente quiera agregar.

### 11.3 La instrucción del LLM

Son dos instrucciones, en `grafo.py`.

**Para buscar** (`prompt_sistema()`). Le da el motivo de consulta, las probabilidades del modelo de diagnóstico y las enfermedades de `diagnosticos_a_buscar()`, y le pide:

1. Buscar con el motivo de consulta copiado tal cual.
2. Buscar cada enfermedad de la lista, pasando solo su nombre.
3. Si lo que encontró sugiere otro antecedente, hacer más búsquedas con sus palabras (opcional).
4. Responder solo "Listo" al terminar: lo que escriba no se usa.

**Para juzgar cada nota** (`prompt_juicio()`). Le da el motivo de consulta, los nombres de las enfermedades a buscar (sin porcentajes) y la nota con su ID, su fecha y su diagnóstico. Le explica que una nota sirve si cuenta un episodio anterior de la misma enfermedad aunque no la nombre (con un ejemplo de insuficiencia cardíaca que no se nombra), un factor de riesgo o un tratamiento reciente relacionado, y que no sirve una nota sobre otro problema aunque comparta un síntoma. Pide una salida estructurada (`JuicioLLM`, de Pydantic): la razón, `sirve` (verdadero o falso) y, si sirve, una oración para el médico con lo que registró la nota, en pasado, solo con hechos de la nota y sin el ID ni la fecha. La razón va antes de la decisión, para que el modelo explique antes de decidir.

La primera versión pedía "una oración con lo que dice la nota, sin agregar interpretaciones". El juez del benchmark marcó dos afirmaciones que no estaban en las notas: el modelo copiaba la razón en la oración ("es tabaquista, lo que incrementa el riesgo de neumonía") y convertía "se indica" en "tratamiento iniciado". Además escribía en presente ("La paciente presenta fiebre") notas de hace años, y el médico podía leerlas como algo actual. La instrucción ahora pide el pasado, con un ejemplo ("Tuvo fiebre y tos; se le indicó amoxicilina."), y dice que el porqué va en la razón y no en la oración. El ejemplo es de otra enfermedad que la de los casos del benchmark, para no escribir en la instrucción la respuesta de P001.

**Por qué el LLM recibe las enfermedades a buscar en vez de decidirlas.** El umbral del 20 % y el texto de búsqueda de cada enfermedad ya están evaluados (secciones 5.3 y 6). El LLM decide si hacen falta búsquedas además de esas, y qué notas devueltas sirven.

**Por qué el juicio no recibe las probabilidades.** Solo necesita saber qué enfermedades se sospechan. Sin los porcentajes no los puede copiar en la oración; antes había que pedirle que no los repitiera y revisarlo.

### 11.4 Verificación

`verificar()` (`resumen.py`) revisa, sin LLM:

- **Juicios.** El LLM juzgó cada nota que devolvieron las búsquedas, una sola vez; ninguna quedó "sin juzgar".
- **Citas.** Toda nota marcada "sirve" está citada. Cada ID que aparece en la síntesis existe, es del paciente, lo devolvió alguna búsqueda del agente y está escrito como `[ID, fecha]` con la fecha correcta. Las citas las pone el código, así que esto falla solo si el LLM nombra otra nota dentro de una oración o si el armado tiene un error.
- **Modelos.** La banda, la probabilidad, el puntaje, la prioridad y las 4 probabilidades del resumen son las de los modelos.
- **Faltantes.** Los datos sin cargar y fuera de rango del resumen son los del formulario, y "sin antecedentes" coincide con las citas.

Lo que falla se agrega a "Información faltante", así el médico lo ve. Antes, si fallaban las citas, el grafo volvía a `antecedentes` para que el LLM reescribiera la síntesis. Con las citas puestas por el código ese error ya no puede pasar, así que la vuelta se borró. Los tests prueban cada chequeo con juicios armados a mano y un LLM falso (`tests/test_agente.py`).

### 11.5 La pausa para pedir datos

`validar` usa `interrupt()` de LangGraph. El grafo se detiene, guarda su estado con el checkpointer y devuelve las preguntas (`Pregunta`: el campo, el texto, el valor imposible y el rango). Cuando el paciente contesta, el grafo sigue con `Command(resume=...)`: LangGraph vuelve a correr `validar`, que esta vez recibe la respuesta, corrige el formulario y vuelve a revisar. Si el paciente no sabe un signo vital, lo deja vacío: queda sin cargar y el modelo lo estima, como cualquier dato faltante.

- **El agente pregunta antes de correr los modelos.** Con una temperatura de 65 °C los modelos devuelven un resultado que no es confiable (sección 7). Es mejor preguntar que avisar después.
- **El formulario de entrada es un `BorradorFormulario`**, que acepta un motivo vacío. `validar` lo convierte en un `FormularioPaciente`, que exige motivo. Así los nodos siguientes reciben un formulario que ya se sabe válido.
- **Lo que cambió el paciente queda en el resumen** ("Corrigió temperatura: 65 → 38,9").

### 11.6 Frameworks

La consigna recomienda LangChain, LangGraph y DeepAgents.

| Framework | Qué hace en este trabajo |
|---|---|
| **LangGraph** | Orquesta el flujo: el grafo de 6 nodos (`StateGraph`), el estado de la consulta (`EstadoConsulta`, un modelo de Pydantic), la pausa con `interrupt()` y el checkpointer que guarda el estado de cada consulta para retomarla (`InMemorySaver`, una consulta por `thread_id`). |
| **LangChain** | Integra el LLM y las herramientas: `ChatOllama` conecta con Qwen3 en Ollama, `create_agent` arma el ciclo en que el LLM llama a la herramienta y lee lo que devuelve, `tool` convierte la función de búsqueda en una herramienta y `with_structured_output` hace que el juicio de cada nota vuelva como un `JuicioLLM`. En el RAG, `OllamaEmbeddings` y `InMemoryVectorStore` (sección 5). En el benchmark, `ChatOpenAI` conecta con el juez. |
| **DeepAgents** | No se usa. Sirve para agentes que planifican tareas largas, escriben archivos y lanzan subagentes. Este agente tiene un flujo fijo y dos decisiones abiertas (qué buscar y qué nota sirve), así que un plan de tareas o un sistema de archivos no agregan nada y harían más difícil garantizar los pasos que pide la consigna. Está en las dependencias porque se agregó al empezar. |

### 11.7 La página

El paso 7 de "Detrás de escena" muestra el resumen, con la etiqueta Agente.

- **Los pasos 1 a 6 aparecen enseguida y el 7 después.** Al confirmar, la página pide `POST /api/predecir` como antes y, apenas llega, `POST /api/agente`. El agente tarda de 7 a 45 segundos, casi todo el LLM; mientras tanto el paso 7 muestra una ruedita y los segundos que van. Se mantuvo `/api/predecir` en vez de juntar todo en un pedido, porque si no la página quedaría en blanco medio minuto, y los pasos 1 a 6 muestran el detalle de la búsqueda (todas las notas con su puntaje) que el agente no necesita.
- **Las 4 secciones tienen un color cada una**: gris lo declarado, violeta los modelos (el mismo de las etiquetas Modelo ML), azul los antecedentes (el del RAG) y amarillo lo que falta. Cada sección dice de dónde sale: "copiado del formulario", "copiado de los modelos", "una oración del LLM por nota que sirve · citas y lista de notas puestas por el código".
- **Cada cita es un botón** que abre la nota citada debajo de la síntesis, con su texto completo.
- **"Qué decidió el agente"** lista cada búsqueda que eligió el LLM, qué volvió y qué descartó el reranker. **"Notas que el LLM juzgó que no sirven"** muestra, plegada, cada nota devuelta que el LLM marcó "no sirve" (o que quedó sin juzgar), con su razón y su texto. **"Verificación"** muestra cada chequeo.
- **Si el agente pausa**, el paso 7 se abre solo con la pregunta y un campo para contestar. Al contestar, el agente sigue y la página vuelve a pedir los pasos 1 a 6 con el formulario corregido, así toda la página muestra los mismos datos.
- **API.** `POST /api/agente` recibe un `BorradorFormulario` y `POST /api/agente/{id_consulta}/reanudar` recibe las `Respuestas`. Los dos devuelven `Pausa` (con las preguntas) o `Listo` (con el formulario final, el resumen, la verificación, las búsquedas, el juicio de cada nota y el tiempo de cada nodo), todos modelos de Pydantic.

### 11.8 Modelos de lenguaje

| Rol | Modelo | Dónde corre | Por qué |
|---|---|---|---|
| Agente (busca y juzga cada nota) | `qwen3:8b` | En la computadora, con Ollama | Llama herramientas de forma confiable, escribe bien en español y entra en 16 GB de memoria junto con el modelo de embeddings y el reranker. Devuelve salida estructurada con el esquema JSON de Ollama. Corre sin modo de razonamiento (`reasoning=False`) y con temperatura 0, para que sea más rápido y repita los resultados. Las notas no salen de la computadora. |
| Juez del benchmark | `gpt-6.1-terra` (OpenAI) | API de OpenAI | Es de otro proveedor y otra familia que el que escribe. Un juez de la misma familia tiende a aprobar los mismos errores que comete. Las notas que se le mandan son simuladas. |

## 12. Datos y persistencia

| Datos | De dónde salen | Dónde se guardan |
|---|---|---|
| Signos vitales y mortalidad para el triaje | PhysioNet/CinC Challenge 2012, descargado de Kaggle (`fdemoribajolin/death-classification-icu`). Datos reales y anonimizados. | `data/raw/`, fuera de git: no se redistribuyen ([clasificadores.md](clasificadores.md)). |
| Datos para el modelo de diagnóstico | Sintéticos, generados con distribuciones basadas en guías clínicas (`modelo/diagnostico/generate.py`). | `data/synthetic/diagnostico.csv`. |
| Modelos entrenados y sus métricas | Se generan al entrenar. | `artefactos/` (`.pkl` y `.json`), fuera de git. Se regeneran con los comandos del README. |
| Pacientes, notas clínicas y casos de prueba | Inventados para el trabajo (sección 8). | `data/pacientes.json`, `data/notas.json` y `data/casos_prueba.json`, en git. Se leen con `rag/datos.py`. |
| Índice de embeddings de las notas | Se calcula al arrancar con `qwen3-embedding:4b`. | En memoria (`InMemoryVectorStore`). Se pierde al cerrar y se vuelve a calcular. |
| Estado de cada consulta del agente | Lo escribe LangGraph en cada paso del grafo. | En memoria (`InMemorySaver`), una consulta por `thread_id`. Permite retomar una consulta pausada mientras el servidor está prendido. |
| Resultados del benchmark del agente | `agente/benchmark.py`. | `docs/benchmark_agente.md` (en git) y `artefactos/benchmark_agente.json`. |

**No se usa una base NoSQL.** Las operaciones que podría resolver son dos: guardar el estado de una conversación (aquí, una consulta pausada) y consultar el historial del paciente. Para la demo, el estado vive mientras dura el servidor, y el checkpointer en memoria alcanza. Si el servidor se reinicia con una consulta en pausa, se pierde y hay que volver a confirmar el formulario. En un sistema real se cambiaría `InMemorySaver` por un checkpointer persistente (LangGraph tiene para SQLite, Postgres o MongoDB) sin tocar el grafo. El historial son 126 notas que entran en un archivo JSON y un índice en memoria.

## 13. RAG: corpus y estrategia de recuperación

Resumen de las secciones 5, 6 y 8, como pide la consigna.

- **Corpus.** 126 notas clínicas inventadas de 9 pacientes (`data/notas.json`), de 12 a 18 por paciente. Cada nota tiene ID, paciente, fecha, texto y, a veces, el diagnóstico de esa visita. Mezclan antecedentes relevantes, ruido común y negativos difíciles (notas con los mismos síntomas por otra causa).
- **Indexado.** Una nota es un documento, sin dividir. El embedding (`qwen3-embedding:4b`) se calcula sobre el texto más el diagnóstico. El ID del paciente, el ID de la nota y la fecha van como metadatos.
- **Recuperación.** Se filtra por paciente antes de comparar. Se busca por el motivo de consulta y por cada enfermedad probable (con su lista de síntomas, tratamientos y factores de riesgo), cada una por separado, con las 4 más parecidas y puntaje de al menos 0,35. Un reranker revisa lo que trajo solo el motivo. En el agente, el LLM elige los textos de búsqueda (sección 11.2).
- **Fuentes que respaldan la respuesta.** Cada oración de la síntesis sale de una nota y el código le agrega su ID y su fecha. La verificación comprueba que la nota existe, es del paciente, la devolvió una búsqueda y que toda nota que sirve está citada. La lista de notas citadas, con fecha y diagnóstico, sale del historial.
- **Evidencia insuficiente.** Si ninguna búsqueda devuelve notas, o ninguna sirve, la síntesis dice "No se encontraron antecedentes relevantes en el historial." y la sección "Información faltante" lo repite. Con P008 pasa: el reranker descarta las 4 candidatas del motivo (la más alta saca 0,12) y el modelo no marca ninguna enfermedad (sección 14).
- **Evaluación.** Recall y precisión de la búsqueda sin y con reranker en la sección 6. Recall y precisión de lo que cita el agente en la sección 14.

## 14. Evaluación del agente

`uv run python -m tp_mod6.agente.benchmark` corre el agente completo sobre 6 casos y escribe [benchmark_agente.md](benchmark_agente.md), con la tabla de casos, cada chequeo, qué buscó el agente, los veredictos del juez y la latencia de cada nodo.

| Caso | Entrada | Qué se espera |
|---|---|---|
| Típico | P009 | La banda que da el modelo (ROJO), neumonía, cita N043 y N046 |
| Dato faltante | P008 | "Información faltante" lista la frecuencia respiratoria, la glucemia y el peso |
| Evidencia insuficiente | P008 | No cita notas y dice que no encontró antecedentes |
| Restricción incumplida | P001 con temperatura 65 | Se detiene, pregunta la temperatura y sigue con la respuesta |
| Restricción incumplida | P001 con el motivo vacío | Se detiene, pregunta el motivo y sigue con la respuesta |
| A elección | P001 | El reranker descarta la fisura costal (N051) y el resumen no la cita |

**Cómo se valida.** Con chequeos automáticos y con un LLM como evaluador:

- **Reproduce el resultado del modelo**: el benchmark vuelve a correr los dos modelos y compara.
- **Cita notas del paciente correcto** e **indica los datos faltantes**.
- **Eligió la acción adecuada**: buscó el motivo y cada enfermedad de `diagnosticos_a_buscar()`, no citó notas que no le devolvieron, y en los dos casos de restricción incumplida se detuvo a preguntar.
- **Recuperó evidencia pertinente**: lo citado está entre las notas relevantes de `data/casos_prueba.json`.
- **Citó todas las relevantes que recibió**: cada nota relevante que devolvió alguna búsqueda está citada.
- **Juicio de cada nota**: de las notas relevantes que recibió el agente, cuántas marcó "sirve"; de las irrelevantes, cuántas marcó "no sirve"; y cada desacuerdo con la razón que dio el LLM.
- **La respuesta se apoya en la evidencia**: lo juzga `gpt-6.1-terra` con la rúbrica de `juez.py` (el prompt completo está en benchmark_agente.md). Separa la síntesis en afirmaciones y marca cada una como respaldada o no por las notas citadas. Sin `OPENAI_API_KEY`, el benchmark corre igual y marca al juez como no ejecutado.
- **Revisión manual**: benchmark_agente.md muestra una evaluación del juez completa (P009), con un lugar para el veredicto del revisor humano.

**Resultados.** Pasan los 6 casos. El juez da PASA en los 3 que evalúa (P009, P008 y P001): todas las afirmaciones están respaldadas por las notas citadas. El LLM juzgó bien las 15 notas que recibió en las 5 corridas: 11 de 11 relevantes marcadas "sirve" y 4 de 4 irrelevantes marcadas "no sirve".

**Hallazgos.**

- **El agente ahora cita la neumonía anterior de P001 que la nota no nombra (N002).** Con la síntesis libre en un solo paso, citaba la EPOC (N001) y su reagudización (N004) y dejaba afuera N002, aunque las dos búsquedas se la devolvían: recall de lo citado 67 % (2 de 3) contra 100 % de lo devuelto. Una instrucción que insistía en citar todas las notas que sirven lo empeoró: citó solo N002, en 8 oraciones. Con el juicio por nota, el LLM marca las tres como "sirve" y el código las cita: recall de lo citado 100 %, igual que lo devuelto, en las tres corridas de P001. El chequeo "citó todas las relevantes que recibió" pasa en todos los casos.
- **El agente sigue filtrando bien los negativos difíciles que el reranker deja pasar.** La búsqueda por neumonía le devuelve la erisipela con fiebre de P009 (N121) y la infección urinaria de P001 (N050), que el reranker no revisa (sección 6.2). El LLM marca las dos "no sirve", con la razón ("habla de una infección urinaria, que no está relacionada con los síntomas actuales"), y la página las muestra. Precisión de lo citado 100 % en los tres pacientes, contra 67 % y 75 % de lo devuelto.
- **Fuera del benchmark, el juicio acierta en las 25 notas que devuelve la búsqueda para los 9 pacientes de prueba** (21 de 21 relevantes, 4 de 4 irrelevantes). Es una muestra chica, y el criterio y la instrucción se ajustaron mirando estos mismos casos, así que no mide cómo andaría con notas nuevas. El ejemplo de la instrucción es de insuficiencia cardíaca, no de neumonía, para no escribir en ella la respuesta de P001.
- **El juez encontró interpretaciones en la primera versión de la oración.** En P001 el modelo escribió "es tabaquista, lo que incrementa el riesgo de neumonía", y en P009 "tratamiento iniciado" donde la nota dice "se indica": el juez dio FALLA en los dos. También escribía en presente notas de hace años. Se cambió la instrucción (sección 11.3) y con la nueva el juez da PASA.
- **La razón que da el LLM no siempre es cierta, aunque el veredicto lo sea.** Para descartar la erisipela de P009 (N121) escribió "la nota no menciona fiebre", y la nota empieza con "Fiebre de 38,5 °C"; dijo lo mismo de la infección urinaria de P001 (N050), que empieza con "Fiebre de 38,4 °C". El veredicto ("no sirve") es correcto en los dos casos, pero nada verifica la razón: ni el código ni el juez, que solo lee las notas citadas. Por eso la página muestra la razón junto al texto completo de la nota, para que el médico pueda ver la contradicción.
- **El agente nunca hace búsquedas propias.** En los 5 casos hizo exactamente las búsquedas que pide la instrucción (motivo y enfermedades) y ninguna más. Por eso no recupera las notas que la búsqueda tampoco encuentra: la disfagia con aspiración (N044, descartada por el reranker) y el deterioro cognitivo (N047) de P009.
- **Latencia.** De 7 a 42 segundos por consulta, contra 15 a 29 con la síntesis libre. El nodo antecedentes ahora tarda de 7 a 17 segundos, porque el LLM ya no escribe la síntesis, pero se suma el nodo juzgar: unos 6 a 8 segundos por nota, 17 segundos con las 3 notas de P009 y 24 a 25 con las 4 de P001. P001 pasó de 24 a 35 segundos; P009 quedó igual (28 a 26); P008 bajó de 15 a 7, porque no hay notas que juzgar. Las llamadas van una detrás de otra; Ollama puede atender varias en paralelo (`OLLAMA_NUM_PARALLEL`), pero con 16 GB no se probó. Cada búsqueda tarda de 2 a 8 segundos, contra 0,6 en la demo: Ollama no mantiene cargados a la vez Qwen3 8B y el modelo de embeddings, y cambia de uno a otro. Los modelos de ML tardan menos de 0,2 segundos, y redactar y verificar menos de 15 milisegundos.

## 15. Pendientes

El formulario del paciente (sección 7), los pacientes, notas y casos de prueba (sección 8), la página de demostración (secciones 9 y 10) la evaluación de las tres variantes de búsqueda (sección 6.1), el reranker con su evaluación (sección 6.2), el agente (sección 11) y su benchmark (sección 14) ya están hechos.

| Tema | Qué falta | Quién |
|---|---|---|
| Agente | Revisión manual de la evaluación del juez: completar el veredicto del revisor en [benchmark_agente.md](benchmark_agente.md#revisión-manual-de-una-evaluación-del-juez). | Los dos |
| Ajustes | Elegir el texto de búsqueda de cada diagnóstico y el `puntaje_minimo` con los casos de prueba de la sección 8. Los 4 negativos difíciles que trae la búsqueda por diagnóstico (N050, N059, N076, N121) siguen pasando: el reranker no los revisa (sección 6.2). | Responsable del RAG |
| Evaluación | Evaluar el resumen con `ragas` (sección 6), o dejar el LLM como evaluador del benchmark del agente (sección 14), que ya mide si la síntesis se apoya en las notas. Probar la búsqueda con casos que no se usaron para elegir el puntaje mínimo ni el umbral del reranker, sobre todo antecedentes relevantes que solo encuentre el motivo de consulta: hoy solo P007 los tiene (sección 6.2). | Responsable del RAG |

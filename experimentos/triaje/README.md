# Experimentos para mejorar el modelo de triaje

Buscamos mejorar el modelo que ordena la sala de espera: una regresión logística que estima la
probabilidad de muerte en el hospital (PhysioNet/CinC 2012, 3600 pacientes de UCI, 14 % de muertes)
a partir de lo que el formulario pide al llegar. El resultado es un modelo que separa mejor a los
pacientes graves (ROC-AUC de 0,680 a 0,697 en validación cruzada y de 0,703 a 0,728 en la prueba),
da probabilidades calibradas y sigue siendo una suma de aportes, uno por dato del formulario.

El mejor modelo de la búsqueda (c15) llegaba a 0,716 y 0,747, pero parte de eso salía de si la UCI
había anotado o no cada signo vital. El formulario siempre pide los datos, así que esa señal no se
traslada a nuestro uso. El modelo final (c17) la saca y acepta la pérdida: ver
[Por qué se sacaron los indicadores](#por-qué-se-sacaron-los-indicadores-de-no-se-midió-c17).

## Cómo se reproduce

Desde la raíz del proyecto:

```bash
uv run python -m experimentos.triaje.ejecutar          # tabla de todos los candidatos (≈1 min)
uv run python -m experimentos.triaje.ejecutar c17_sin_indicadores    # uno, con su cadena de padres
uv run python -m experimentos.triaje.nota_campo_extra  # nota aparte: altura, IMC, presión invasiva
uv run python -m experimentos.triaje.sexo_cv           # recall por sexo en validación cruzada
uv run python -m experimentos.triaje.final             # curvas, calibración y la prueba (20 %), base, c15 y final
uv run pyrefly check experimentos/
```

| Archivo | Qué tiene |
|---|---|
| `protocolo.py` | Partición, validación cruzada, métricas y comparación pareada |
| `candidatos.py` | Cada intento, con su padre y su hipótesis |
| `decision.tsv` | Una fila por intento: hipótesis, cambio, antes, después, evidencia, veredicto |
| `final.py` | Curvas de aprendizaje, calibración, estabilidad y la evaluación sobre la prueba |
| `resultados_final.json` | Lo que escribió `final.py` |

## Qué datos se usan

Solo lo que el formulario pide al llegar: edad, sexo, frecuencia cardíaca, temperatura, frecuencia
respiratoria, saturación, presión sistólica y diastólica, Glasgow, glucemia y peso (las columnas
`_first` y estáticas de `config.MODEL_FEATURES`). Hasta c15 se usaba también si cada dato se había
anotado o no; el modelo final ya no lo usa (c17). No se usan
laboratorios, SAPS-I, SOFA, valores posteriores (`_last`, mínimos, máximos), la unidad de UCI,
`time` ni la ventilación mecánica: ninguno se conoce en el triaje.

## Cómo se evaluó

- **La misma partición 80/20 que `train.py`** (estratificada, semilla 42). El 20 % de prueba se miró
  dos veces. La primera, al final de la búsqueda, para la línea de base y c15. La segunda, para el
  modelo final (c17), después de decidir sacar los indicadores con la validación cruzada y por
  validez. Esa decisión no dependió de la prueba, pero el número de la prueba ya no es una medición
  a ciegas: ver [Límites](#límites).
- **Todo se eligió con validación cruzada sobre el 80 %**: 5 pliegues × 5 repeticiones, los mismos
  25 para todos los candidatos. La imputación, los splines y el escalado están dentro del pipeline,
  así que se ajustan solo con el pliegue de entrenamiento.
- **Ruido**: el desvío de la ROC-AUC entre pliegues es 0,023; el error de la media es
  0,023/√25 = 0,0046. Un cambio se conservaba si subía la AUC al menos 0,0092 (dos veces eso) o si
  el t pareado corregido de Nadeau y Bengio pasaba de 2. Ese t compara los 25 pliegues de a pares y
  corrige que los pliegues comparten pacientes (el t común exagera la evidencia).
- **Simplificaciones**: un cambio que saca columnas se conservaba si la AUC no bajaba más allá del
  ruido.
- **Siempre se miró también** PR-AUC, Brier, la calibración (pendiente de recalibración y diferencia
  entre la probabilidad media y la tasa observada) y la brecha entre la AUC de entrenamiento y la de
  validación.

Antes de probar nada se comprobó el arnés: armar la base con un transformador por dato da
exactamente la misma AUC en los 25 pliegues.

## Qué se probó

Las tablas de mortalidad por decil mostraron tres cosas. El Glasgow no es monótono: 3 tiene 11 % de
mortalidad (en esta UCI es sobre todo el paciente sedado tras una cirugía), 5 tiene 44 % y 15 tiene
11 %. La frecuencia cardíaca, la temperatura y la presión tienen riesgo en U o en J. El riesgo baja
con el peso hasta unos 70 kg y después se aplana.

| Intento | Cambio | ROC-AUC CV | Δ | Veredicto |
|---|---|---|---|---|
| base | `train.py` actual | 0,6804 | | |
| c1 | Glasgow en 5 categorías (3, 4-8, 9-12, 13-14, 15) | 0,6936 | +0,0132 | conservado |
| c2 | splines cúbicos en las 9 continuas, C=1 | 0,7005 | +0,0069 | revertido: sobreajusta (brecha 0,054) |
| c3 | ajustar C en el modelo lineal | 0,6937 | +0,0000 | revertido: la AUC no depende de C |
| c4 | los splines de c2 con C=0,01 | 0,7111 | +0,0175 (t 2,16) | conservado |
| c5 | sin `class_weight="balanced"` | 0,7118 | +0,0007 | conservado: Brier 0,211 → 0,112 |
| c6 | recortar a los rangos fisiológicos | 0,7116 | −0,0003 | revertido: neutro |
| c7 | un indicador de faltante por patrón (6 en vez de 11) | 0,7140 | +0,0022 | conservado: simplifica |
| c8 | distancia al rango normal en vez de splines | 0,7003 | −0,0137 (t −2,8) | revertido |
| c9 | 3 nudos en vez de 4 (5 y 6 empeoran) | 0,7135 | −0,0005 | conservado: simplifica |
| c10 | edad con una sola pendiente | 0,7143 | +0,0003 | conservado: simplifica |
| c11 | Glasgow con una columna por valor | 0,7115 | −0,0025 | revertido |
| c12 | elastic net y L1 | 0,7070 | −0,0071 | revertido |
| c13 | splines sobre el logaritmo de glucemia y peso | 0,7127 | −0,0013 | revertido |
| c14 | c9 + c10 juntos, C=0,02 | 0,7149 | +0,0014 | conservado |
| c15 | sacar el indicador de FC (50 pacientes) | 0,7157 | +0,0007 | conservado |
| c16 | peso con una sola pendiente | 0,7137 | −0,0012 | revertido: una recta bajaría el riesgo en pesos muy altos |
| c17 | sacar los 5 indicadores de "no se midió" | 0,6967 | −0,0189 (t −2,5) | conservado por validez: modelo final |

Fueron 17 intentos: 10 conservados y 7 revertidos. Los detalles y la evidencia pareada de cada uno
están en `decision.tsv`. Lo que más sumó fue tratar el Glasgow como categorías (+0,013) y los
splines con suficiente penalización (+0,018). Los splines solos, sin penalizar más, sobreajustaban.

### Techo de referencia (no se adopta)

Para saber cuánto pierde un modelo aditivo, se corrieron modelos con interacciones libres sobre los
mismos datos y pliegues: el mejor gradient boosting de una grilla chica da 0,700 y un random forest
0,709. Los dos quedan por debajo de c15 (0,716) y sobreajustan mucho más (brecha de 0,16 a 0,25).
Con 2880 pacientes, las interacciones no agregan nada medible. El random forest supera al modelo
final (0,697), pero no es una comparación justa: tiene indicadores de faltante, y el boosting
trata el dato faltante como un valor más. Los dos usan la señal que c17 saca.

### Nota aparte: un dato más del ingreso (no se adopta)

Sumar la altura (0,7150), usar el IMC en lugar del peso (0,7140) o usar la presión de la vía arterial
cuando falta la de manguito (0,7151) no mejora c15 (0,7157). Se midió antes de c17.

## Por qué se sacaron los indicadores de "no se midió" (c17)

Hasta c15, el modelo tenía cinco columnas que decían si faltaba la frecuencia respiratoria (FR),
la saturación, la presión, la glucemia o el peso. La de la FR movía el puntaje tanto como la
edad. El motivo está en cómo se anotaba en la UCI de PhysioNet, no en el paciente:

| Entrenamiento (2880 pacientes) | Pacientes | Murieron |
|---|---|---|
| FR sin anotar al ingreso | 72 % | 16,5 % |
| FR anotada | 28 % | 7,5 % |

El modelo aprendió que una FR anotada baja el riesgo. En esa UCI era cierto, por algo de cómo se
trabajaba ahí que los datos no explican. Nuestro formulario, en cambio, siempre pide la FR. Todos
los pacientes de la demo la tenían anotada y todos recibían ese descuento, aunque en una sala de
espera anotar la FR no dice nada del paciente. Es un cambio de población (*dataset shift*): una
relación que vale en los datos de entrenamiento y no vale donde se usa el modelo.

c17 saca los cinco indicadores. Los datos que faltan se siguen completando con la mediana del
entrenamiento, así que el modelo sigue funcionando si el paciente no carga algo. Lo único que
cambia es que "faltó" deja de contar como señal.

Lo que cuesta, medido en los mismos 25 pliegues:

| | c15 | c17 (final) |
|---|---|---|
| ROC-AUC | 0,7157 ± 0,020 | 0,6967 ± 0,024 |
| PR-AUC | 0,294 | 0,269 |
| Brier | 0,112 | 0,114 |
| Pendiente de calibración | 1,03 | 1,01 |
| Brecha entrenamiento − validación | 0,027 | 0,025 |

La diferencia de ROC-AUC es 0,019. c15 gana en 22 de los 25 pliegues; el t pareado común es 6,8 y
el corregido de Nadeau y Bengio es 2,5 (p 0,019). Es una pérdida real, no ruido. Se acepta porque
esa parte de la AUC medía cómo anotaba la UCI, y eso no se repite con el formulario: para nuestro
uso, el 0,716 de c15 era optimista. La calibración no cambia.

## El modelo final

```
por dato: mediana del entrenamiento → transformación
    edad, sexo                     el valor
    Glasgow                        4 columnas, una por categoría (3 es la referencia)
    FC, temperatura, FR, SpO2,
    PAS, PAD, glucemia, peso       spline cúbico, 3 nudos en cuantiles (4 columnas cada uno)
→ StandardScaler → LogisticRegression(C=0.02), sin pesos por clase
```

Son 38 columnas, y cada una depende de un solo dato. El código está en
`src/tp_mod6/modelo/pipeline_triaje.py`; los experimentos lo importan de ahí (es el candidato
`final`, idéntico a c17 en los 25 pliegues).

## Resultados

Validación cruzada sobre el 80 % (media ± desvío de los 25 pliegues):

| | Base | c15 | Final (c17) |
|---|---|---|---|
| ROC-AUC | 0,680 ± 0,023 | 0,716 ± 0,020 | 0,697 ± 0,024 |
| PR-AUC | 0,271 | 0,294 | 0,269 |
| Brier | 0,224 | 0,112 | 0,114 |
| Pendiente de calibración | 0,84 | 1,03 | 1,01 |
| Probabilidad media − tasa observada | +0,316 | 0,000 | 0,000 |
| AUC de entrenamiento | 0,703 | 0,743 | 0,722 |
| Brecha entrenamiento − validación | 0,022 | 0,027 | 0,025 |

Prueba, 720 pacientes y 101 muertes. El umbral es el de Youden sobre las predicciones de validación
cruzada en el 80 %, como en `train.py`. La columna del modelo final es la segunda mirada a la
prueba (ver [Cómo se evaluó](#cómo-se-evaluó)):

| | Base | c15 | Final (c17) |
|---|---|---|---|
| ROC-AUC (IC 95 % bootstrap) | 0,703 (0,644 a 0,761) | 0,747 (0,698 a 0,795) | 0,728 (0,673 a 0,779) |
| PR-AUC | 0,297 | 0,327 | 0,302 |
| Brier | 0,225 | 0,109 | 0,112 |
| Pendiente de calibración | 1,03 | 1,17 | 1,17 |
| Umbral de Youden | 0,519 | 0,134 | 0,143 |
| Recall (muere) | 0,653 | 0,743 | 0,683 |
| Precisión | 0,233 | 0,251 | 0,274 |
| Pacientes marcados | 283 | 299 | 252 |
| Recall mujeres (53 muertes) | 0,660 | 0,698 | 0,623 |
| Recall hombres (48 muertes) | 0,646 | 0,792 | 0,750 |

Con bootstrap pareado, la diferencia de ROC-AUC final − c15 tiene un IC 95 % de −0,046 a 0,006, y
final − base, de −0,024 a 0,073. En la prueba, el modelo final ya no le gana a la base con
claridad: con 101 muertes, el intervalo incluye el cero. En validación cruzada sí le gana (+0,016).
Ojo con esa comparación: la base también tiene indicadores de faltante, y el de la FR es su dato
que más pesa.

## Sobreajuste y calibración

![Curva de aprendizaje](../../docs/img/triaje_curva_aprendizaje.png)

Las curvas son sanas. En los tres modelos, la AUC de entrenamiento baja y la de validación sube a
medida que crece el entrenamiento, y se acercan. Con todo el entrenamiento, la brecha del modelo
final es 0,025, casi la misma que la de la base (0,022). El modelo final es más flexible que la
base, así que con pocos datos sobreajusta más: con 230 pacientes la brecha es 0,17. La validación
todavía sube un poco al final (0,693 → 0,697 en los últimos 230 pacientes), así que más datos
ayudarían, pero poco. La base está plana desde los 1200 pacientes en 0,68, con la AUC de
entrenamiento también baja: le falta forma (sesgo), no datos. La validación de c15 queda por encima de
la del final en todos los tamaños, entre 0,01 y 0,02: es la señal de los indicadores.

![Calibración](../../docs/img/triaje_calibracion.png)

La base sobreestima todo: `class_weight="balanced"` sube la probabilidad media 0,32 por encima de la
tasa real. c15 y el final quedan sobre la diagonal en validación cruzada. En la prueba, la pendiente
de los dos es 1,17: las probabilidades son un poco menos extremas de lo que podrían, dentro de lo
esperable con 720 pacientes.

**Estabilidad entre pliegues.** Para cada dato se midió cuánto mueve el logit (el desvío de su
aporte entre pacientes) en cada uno de los 25 pliegues. En el modelo final, ningún dato varía más
de 0,031 entre pliegues. En la base, los dos indicadores de presión idénticos varían mucho
(0,37 ± 0,15 y 0,27 ± 0,10), porque la penalización reparte un mismo efecto entre dos columnas
iguales. En c15, el indicador de la FR movía el logit 0,35, tanto como la edad; en el final, el
valor de la FR lo mueve 0,21. Esto está en `resultados_final.json`.

## Fairness por sexo

Sacar los indicadores le cuesta más a las mujeres. En validación cruzada (`sexo_cv.py`):

| | ROC-AUC mujeres | ROC-AUC hombres | Recall mujeres | Recall hombres |
|---|---|---|---|---|
| Base | 0,673 | 0,687 | 0,635 | 0,613 |
| c15 | 0,682 | 0,741 | 0,625 | 0,664 |
| Final (c17) | 0,659 | 0,725 | 0,600 | 0,663 |

El desvío del recall entre semillas es de 0,05. En los hombres, el final queda casi igual que c15.
En las mujeres, la ROC-AUC queda por debajo de la base y el recall baja de 0,625 a 0,600, así que
la brecha entre sexos crece. En la prueba, el recall de las mujeres baja de 0,698 a 0,623 (4
muertes menos detectadas de 53) y la brecha con los hombres pasa de 0,09 a 0,13. Conviene decirlo
en el informe.

## Cómo se llevó a `train.py`

1. `construir_pipeline_triaje()` está en `src/tp_mod6/modelo/pipeline_triaje.py` y reemplaza a
   `construir_pipeline_lr()`. Va en un módulo propio porque `modelo.pkl` guarda una referencia a
   `_categoria_glasgow`, que tiene que importarse igual al entrenar y al predecir. El umbral de
   Youden se recalcula solo y queda en 0,143, porque las probabilidades están calibradas.
2. `metrics.json` ya no trae un coeficiente por dato (`importancias_lr`), sino el aporte típico de
   cada dato (`aporte_tipico_lr`): el desvío de su aporte al logit en el entrenamiento.
3. `explicar()` agrupa las columnas por dato con `grupos()` de `explicacion.py`. En el triaje usa
   `variables.output_indices_`: el aporte de un dato es `coef_[cols] @ escalados[cols]`. En el
   diagnóstico, que sigue siendo imputador -> escalador -> regresión logística, cada dato tiene una
   columna. Ninguno de los dos modelos tiene indicadores, así que hay un aporte por dato y nada
   más. `final.py` comprueba la explicación con esa misma función.
4. La página muestra una barra por dato. Ya no hay barras de "se midió / no se midió".
5. Los pacientes de la demo suben, porque ya no tienen el descuento por la FR anotada:

   | Paciente | c15 | Banda | Final (c17) | Banda | Puntaje 0-100 |
   |---|---|---|---|---|---|
   | P009 | 57,9 % | ROJO | 61,8 % | ROJO | 84 → 85 |
   | P001 | 19,8 % | ROJO | 27,7 % | ROJO | 69 → 72 |
   | P005 | 9,6 % | AMARILLO | 18,1 % | ROJO | 47 → 68 |
   | P003 | 12,7 % | AMARILLO | 17,6 % | ROJO | 63 → 68 |
   | P004 | 5,2 % | VERDE | 16,0 % | ROJO | 26 → 67 |
   | P006 | 8,5 % | AMARILLO | 15,3 % | ROJO | 42 → 67 |
   | P002 | 5,0 % | VERDE | 15,2 % | ROJO | 25 → 67 |
   | P008 | 1,8 % | VERDE | 4,0 % | VERDE | 9 → 19 |
   | P007 | 0,9 % | VERDE | 4,2 % | VERDE | 5 → 20 |

   Los umbrales pasan de 6,7 % y 13,4 % a 7,2 % y 14,3 %. Siete de los nueve quedan en ROJO, cinco
   de ellos justo encima del umbral (15 % a 18 %). Un paciente con valores comunes queda cerca de
   la mortalidad media de la UCI (14 %), que es donde el índice de Youden pone el umbral rojo. Con
   el descuento, esos mismos pacientes quedaban en 5 % a 13 %. El orden también cambia (P005 y
   P004 suben más que el resto), porque al reentrenar sin indicadores cambian los demás
   coeficientes.

## Límites

- La prueba se miró dos veces. La decisión de c17 se tomó con validación cruzada y por validez,
  antes de mirar la prueba, y no se probó ninguna otra variante después. Aun así, el 0,728 de la
  prueba ya no es una medición a ciegas.
- Elegir C y la cantidad de nudos entre pocos valores con los mismos pliegues da un leve optimismo
  a la validación cruzada. La prueba no lo muestra, pero tiene un IC de ±0,05.
- Las probabilidades están calibradas para una UCI (14 % de muertes), no para una sala de
  preconsulta. Sirven para ordenar; como probabilidad literal, solo valen en esa población. Por
  eso el umbral rojo (14,3 %) deja en rojo a la mayoría de los pacientes de la demo.
- c17 saca la señal de "faltó el dato", pero el resto del modelo se sigue ajustando con pacientes de
  UCI. Pueden quedar otras diferencias entre la UCI y la sala de espera que los datos no muestran.
- Los splines extrapolan en línea recta fuera del rango del entrenamiento. Un valor imposible
  cargado en la página (por ejemplo, PAS 300) puede dar un aporte grande. El validador lo marca
  como fuera de rango, pero el modelo lo usa igual.

## Qué probaríamos después

- Penalizar la curvatura de los splines (P-splines) en lugar de las columnas, para poder usar más
  nudos sin sobreajustar.
- Extrapolación constante en los splines, o recortar a los rangos solo al predecir: en validación
  cruzada es neutro (c6), pero acota el caso de un valor imposible en la página.
- Revisar por qué la mejora es menor en mujeres: probar los splines por separado por sexo daría una
  interacción, así que primero habría que ver qué variable explica la diferencia.

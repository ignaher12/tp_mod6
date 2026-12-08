# Experimentos para mejorar el modelo de triaje

Buscamos mejorar el modelo que ordena la sala de espera: una regresión logística que estima la
probabilidad de muerte en el hospital (PhysioNet/CinC 2012, 3600 pacientes de UCI, 14 % de muertes)
a partir de lo que el formulario pide al llegar. El resultado es un modelo que separa mejor a los
pacientes graves (ROC-AUC de 0,680 a 0,716 en validación cruzada y de 0,703 a 0,747 en la prueba),
da probabilidades calibradas y sigue siendo una suma de aportes, uno por dato del formulario.

## Cómo se reproduce

Desde la raíz del proyecto:

```bash
uv run python -m experimentos.triaje.ejecutar          # tabla de todos los candidatos (≈1 min)
uv run python -m experimentos.triaje.ejecutar c15_sin_indicador_fc   # uno, con su cadena de padres
uv run python -m experimentos.triaje.nota_campo_extra  # nota aparte: altura, IMC, presión invasiva
uv run python -m experimentos.triaje.sexo_cv           # recall por sexo en validación cruzada
uv run python -m experimentos.triaje.final             # curvas, calibración y la prueba (20 %)
uv run pyrefly check experimentos/
```

| Archivo | Qué tiene |
|---|---|
| `protocolo.py` | Partición, validación cruzada, métricas y comparación pareada |
| `candidatos.py` | Cada intento, con su padre y su hipótesis |
| `decision.tsv` | Una fila por intento: hipótesis, cambio, antes, después, evidencia, veredicto |
| `pipeline_final.py` | `construir_pipeline_triaje()` y `aportes_por_variable()`, listos para llevar a `train.py` |
| `final.py` | Curvas de aprendizaje, calibración, estabilidad y la evaluación sobre la prueba |
| `resultados_final.json` | Lo que escribió `final.py` |

## Qué datos se usan

Solo lo que el formulario pide al llegar: edad, sexo, frecuencia cardíaca, temperatura, frecuencia
respiratoria, saturación, presión sistólica y diastólica, Glasgow, glucemia y peso (las columnas
`_first` y estáticas de `config.MODEL_FEATURES`), más si cada dato se midió o no. No se usan
laboratorios, SAPS-I, SOFA, valores posteriores (`_last`, mínimos, máximos), la unidad de UCI,
`time` ni la ventilación mecánica: ninguno se conoce en el triaje.

## Cómo se evaluó

- **La misma partición 80/20 que `train.py`** (estratificada, semilla 42). El 20 % de prueba se usó
  una sola vez, al final, para la línea de base y el modelo elegido.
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
| c15 | sacar el indicador de FC (50 pacientes) | 0,7157 | +0,0007 | conservado: modelo final |
| c16 | peso con una sola pendiente | 0,7137 | −0,0012 | revertido: una recta bajaría el riesgo en pesos muy altos |

Fueron 16 intentos: 9 conservados y 7 revertidos. Los detalles y la evidencia pareada de cada uno
están en `decision.tsv`. Lo que más sumó fue tratar el Glasgow como categorías (+0,013) y los
splines con suficiente penalización (+0,018). Los splines solos, sin penalizar más, sobreajustaban.

### Techo de referencia (no se adopta)

Para saber cuánto pierde un modelo aditivo, se corrieron modelos con interacciones libres sobre los
mismos datos y pliegues: el mejor gradient boosting de una grilla chica da 0,700 y un random forest
0,709. Los dos quedan por debajo del modelo final (0,716) y sobreajustan mucho más (brecha de 0,16 a
0,25). Con 2880 pacientes, las interacciones no agregan nada medible.

### Nota aparte: un dato más del ingreso (no se adopta)

Sumar la altura (0,7150), usar el IMC en lugar del peso (0,7140) o usar la presión de la vía arterial
cuando falta la de manguito (0,7151) no mejora el modelo final (0,7157).

## El modelo final

```
por dato: mediana del entrenamiento → transformación
    edad, sexo                     el valor
    Glasgow                        4 columnas, una por categoría (3 es la referencia)
    FC, temperatura, FR, SpO2,
    PAS, PAD, glucemia, peso       spline cúbico, 3 nudos en cuantiles (4 columnas cada uno)
indicadores "no se midió"          FR, SpO2, presión, glucemia, peso
→ StandardScaler → LogisticRegression(C=0.02), sin pesos por clase
```

Son 43 columnas, y cada una depende de un solo dato. El código está en `pipeline_final.py`.

## Resultados

Validación cruzada sobre el 80 % (media ± desvío de los 25 pliegues):

| | Base | Final |
|---|---|---|
| ROC-AUC | 0,680 ± 0,023 | 0,716 ± 0,020 |
| PR-AUC | 0,271 | 0,294 |
| Brier | 0,224 | 0,112 |
| Pendiente de calibración | 0,84 | 1,03 |
| Probabilidad media − tasa observada | +0,316 | 0,000 |
| AUC de entrenamiento | 0,703 | 0,743 |
| Brecha entrenamiento − validación | 0,022 | 0,027 |

Prueba, 720 pacientes y 101 muertes, evaluada una sola vez. El umbral es el de Youden sobre las
predicciones de validación cruzada en el 80 %, como en `train.py`:

| | Base | Final |
|---|---|---|
| ROC-AUC (IC 95 % bootstrap) | 0,703 (0,644 a 0,761) | 0,747 (0,698 a 0,795) |
| PR-AUC | 0,297 | 0,327 |
| Brier | 0,225 | 0,109 |
| Pendiente de calibración | 1,03 | 1,17 |
| Umbral de Youden | 0,519 | 0,134 |
| Recall (muere) | 0,653 | 0,743 |
| Precisión | 0,233 | 0,251 |
| Pacientes marcados | 283 | 299 |
| Recall mujeres (53 muertes) | 0,660 | 0,698 |
| Recall hombres (48 muertes) | 0,646 | 0,792 |

La diferencia de ROC-AUC (final − base), con bootstrap pareado, tiene un IC 95 % de 0,013 a 0,075.
La mejora en la prueba (+0,044) es mayor que en validación cruzada (+0,035). Con 101 muertes es
ruido a favor: lo esperable para pacientes nuevos es el número de validación cruzada.

## Sobreajuste y calibración

![Curva de aprendizaje](../../docs/img/triaje_curva_aprendizaje.png)

Las curvas son sanas. En los dos modelos, la AUC de entrenamiento baja y la de validación sube a
medida que crece el entrenamiento, y se acercan. Con todo el entrenamiento, la brecha del modelo
final es 0,027, casi la misma que la de la base (0,022). El modelo final es más flexible, así que
con pocos datos sobreajusta más: con 230 pacientes la brecha es 0,18. La validación todavía sube un
poco al final (0,713 → 0,716 en los últimos 460 pacientes), así que más datos ayudarían, pero poco.
La base está plana desde los 1200 pacientes en 0,68, con la AUC de entrenamiento también baja: le
falta forma (sesgo), no datos.

![Calibración](../../docs/img/triaje_calibracion.png)

La base sobreestima todo: `class_weight="balanced"` sube la probabilidad media 0,32 por encima de la
tasa real. El modelo final queda sobre la diagonal en validación cruzada. En la prueba su pendiente
es 1,17: las probabilidades son un poco menos extremas de lo que podrían, dentro de lo esperable con
720 pacientes.

**Estabilidad entre pliegues.** Para cada dato se midió cuánto mueve el logit (el desvío de su
aporte entre pacientes) en cada uno de los 25 pliegues. En el modelo final, ningún dato varía más
de 0,031 entre pliegues. En la base, los dos indicadores de presión idénticos varían mucho
(0,37 ± 0,15 y 0,27 ± 0,10), porque la penalización reparte un mismo efecto entre dos columnas
iguales. Esto está en `resultados_final.json`.

## Fairness por sexo

La mejora no es pareja. En validación cruzada (`sexo_cv.py`), la ROC-AUC sube de 0,687 a 0,741 en
hombres y de 0,673 a 0,682 en mujeres. El recall con el umbral de Youden pasa de 0,613 a 0,664 en
hombres y de 0,635 a 0,625 en mujeres (desvío ≈ 0,05). Las mujeres no pierden nada que se pueda
medir, pero la brecha entre sexos crece. En la prueba, la brecha de recall es de 0,09, es decir,
unas 4 muertes. Conviene decirlo en el informe.

## Cómo llevarlo a `train.py`

1. Reemplazar `construir_pipeline_lr()` por `construir_pipeline_triaje()` de `pipeline_final.py`,
   con `_categoria_glasgow` y las constantes. El resto de `main()` sirve igual: el umbral de Youden
   se recalcula solo y queda en ≈ 0,13, porque ahora las probabilidades están calibradas.
2. `_importancias_lr` ya no puede leer un coeficiente por dato. Conviene reportar el aporte típico de
   cada dato (el desvío de su aporte en el entrenamiento, como en `final.py`).
3. `explicar()` tiene que agrupar las columnas por transformador. Hoy toma `modelo[0]` como imputador
   y supone una columna por dato. Con el modelo nuevo, `modelo[0]` es el `ColumnTransformer`
   `variables`, y `variables.output_indices_` da, para cada nombre, las columnas que produjo:
   - `aporte` de un nombre = `coef_[cols] @ escalados[cols]`, con
     `escalados = modelo[:-1].transform(fila)[0]`. Así lo hace `aportes_por_variable()`.
   - Un nombre `faltante_<col>` es el aporte "se midió" (`medido=True`) del dato `<col>`. Los demás
     nombres son el aporte del valor.
   - `valor_usado` = `variables.named_transformers_[col][0].transform(fila[[col]])[0, 0]` (el
     `SimpleImputer` de ese dato).
   - Hay que saltear `remainder`, que tiene 0 columnas.

   Intercepto + suma de aportes = logit, con un error máximo de 9e-16 en los 720 pacientes de prueba.
4. Ahora la página muestra el aporte "se midió" solo para FR, SpO2, presión, glucemia y peso.
5. Los pacientes de la demo mantienen casi el mismo orden (P009 > P001 > P003 > P005 > P006 > …).
   Las bandas cambian con el umbral nuevo: P009 sigue en ROJO (0,58), P001 pasa a ROJO (0,20) y
   P003, P005 y P006 pasan a AMARILLO. Hay que actualizar lo que dice `docs/diseno.md` sobre P009 y
   los primeros 8 pacientes.

## Límites

- Elegir C y la cantidad de nudos entre pocos valores con los mismos pliegues da un leve optimismo
  a la validación cruzada. La prueba no lo muestra, pero tiene un IC de ±0,05.
- Las probabilidades están calibradas para una UCI (14 % de muertes), no para una sala de
  preconsulta. Sirven para ordenar; como probabilidad literal, solo valen en esa población.
- El "no se midió" sigue siendo el dato que más pesa (FR). En la UCI, no medir algo dice algo del
  paciente. En una preconsulta no tiene por qué significar lo mismo.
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

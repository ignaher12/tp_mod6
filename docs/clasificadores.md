# Clasificadores de la preconsulta médica

Documentación de la parte de Machine Learning del TP (Tema 1). Son **dos
modelos independientes**, cada uno con una función que el agente llama desde su
nodo `modelos` sin depender de scikit-learn.

| Modelo | Función | Datos | Interfaz |
|---|---|---|---|
| **A · Triaje** | Riesgo de mortalidad → banda y prioridad de turno | **Real** (ICU PhysioNet 2012) | `predecir_riesgo(SignosVitales)` |
| **B · Orientación diagnóstica** | Probabilidad de {Neumonía, Insuficiencia cardíaca, ACV, Ninguna} | **Sintético** (fundamentado en guías) | `predecir_diagnostico(SignosVitales)` |

Ambos reciben los mismos `SignosVitales` del formulario, así que el paciente
carga sus datos una sola vez.

---

## Modelo A · Triaje por riesgo de mortalidad

### Datos y variable objetivo
- **Fuente:** PhysioNet/CinC Challenge 2012, *Predicting Mortality of ICU
  Patients* (vía Kaggle: `fdemoribajolin/death-classification-icu`). Licencia
  ODC-By 1.0; los CSV están en `data/raw/` con la cita ([data/raw/README.md](../data/raw/README.md)).
- **Filas:** 3.600. **Variable objetivo:** `In-hospital_death` (0/1).
- **Balance:** 14,0 % fallecen / 86,0 % sobreviven (desbalanceado).

### Features
Se usan **solo las vitales disponibles al momento de la consulta** (variantes
`_first` = valor al ingreso), descartando los labs que no se toman en casa.
Esto alinea el modelo con lo que captura la UI de preconsulta:

`Age, Gender, HR_first, Temp_first, SaO2_first,
NISysABP_first, NIDiasABP_first, GCS_first, Glucose_first, Weight`

La frecuencia respiratoria (`RespRate_first`) no entra: ver el hallazgo. La usa el
modelo de diagnóstico.

> **Decisión clave:** se **excluyó la columna `time`** (período de seguimiento),
> que tiene fuga de información (no está disponible al momento de la consulta y
> correlaciona artificialmente con la muerte). Incluirla inflaría las métricas.

### Imputación
`SimpleImputer` con la **mediana** de cada vital en el entrenamiento (por ejemplo,
79 kg para el peso). Relevante porque **SpO₂ (43,9 %)** tiene bajo llenado. Primero se usó `IterativeImputer` (MICE), que estima cada vital faltante
a partir de las demás. Predice igual (AUC test 0,701 contra 0,703), pero sin límites
extrapola valores absurdos en combinaciones poco comunes: para un paciente de prueba
estimó un peso de 122 kg, y 189 kg con otra frecuencia respiratoria. Por eso se
cambió a la mediana, que es estable y fácil de explicar. **No hay indicador de "faltante"**:
que la UCI no haya anotado un dato predice la mortalidad, pero el formulario siempre pide
los datos, así que esa señal no se traslada (ver hallazgo).

### Modelo
`construir_pipeline_triaje()` en `src/tp_mod6/modelo/pipeline_triaje.py`. Se eligió con
validación cruzada 5×5 sobre el 80 % de entrenamiento; los 18 intentos están en
[experimentos/triaje/README.md](../experimentos/triaje/README.md).

| Dato | Transformación (después de la mediana) |
|---|---|
| Edad, sexo | el valor |
| Glasgow | 5 categorías (3, 4-8, 9-12, 13-14, 15): 4 columnas, 3 es la referencia |
| FC, temperatura, SpO₂, PAS, PAD, glucemia, peso | spline cúbico, 3 nudos en cuantiles (4 columnas) |

Después, `StandardScaler` y `LogisticRegression(C=0.02)` sin pesos por clase. Son 34
columnas y cada una depende de un solo dato, así que la explicación sigue siendo
exacta: el aporte de un dato es la suma de coeficiente × columna escalada sobre sus
columnas (`explicacion.py`).

- **Splines:** el riesgo de la FC, la temperatura y la presión tiene forma de U. Una
  recta no puede subir en los dos extremos; un spline sí.
- **Glasgow en categorías:** el riesgo no es monótono. Glasgow 3 tiene 11 % de
  mortalidad (en esta UCI es sobre todo el paciente sedado tras una cirugía), 5 tiene
  44 % y 15, 11 %.
- **C = 0,02:** con C = 1 los splines sobreajustaban (brecha entre entrenamiento y
  validación de 0,054); con C = 0,02, 0,025.
- **Sin `class_weight="balanced"`:** ese peso subía la probabilidad media 0,32 por
  encima de la tasa real. Sin él, las probabilidades están calibradas (pendiente de
  calibración 1,00 en validación cruzada) y el Brier baja de 0,224 a 0,114.

### Resultados (test, 20 %)
| Modelo | Umbral | Recall (fallece) | Precisión | ROC-AUC | Brier |
|---|---|---|---|---|---|
| Regresión Logística (primario) | rojo, percentil 80 (~0.19) | 0.43 | 0.32 | **0.73** | 0.112 |
| Regresión Logística (primario) | amarillo, Youden (~0.13) | 0.71 | 0.25 | **0.73** | 0.112 |
| Regresión Logística | 0.5 | 0.04 | 0.67 | 0.73 | 0.112 |
| Con la FR (c17, descartado) | rojo / amarillo (~0.19 / ~0.13) | 0.44 / 0.70 | 0.32 / 0.25 | 0.73 | 0.112 |
| Con indicadores de "no se midió" (c15, descartado) | rojo / amarillo (~0.20 / ~0.12) | 0.48 / 0.80 | 0.32 / 0.23 | 0.75 | 0.109 |
| Modelo anterior (imputación + escalado, clases balanceadas) | rojo / amarillo (~0.61 / ~0.53) | 0.50 / 0.62 | 0.33 / 0.24 | 0.70 | 0.225 |
| HistGradientBoosting (comparación) | 0.5 | 0.25 | 0.26 | 0.66 | |

Métrica priorizada: **recall de la clase "fallece"** (el error costoso es
mandar a casa a alguien grave). Números exactos en `artefactos/metrics.json`.
"Amarillo" cuenta como marcado a todo el que no quedó en verde; "rojo", solo a los de
la banda roja. Con umbral 0,5 casi no se marca a nadie, porque las probabilidades
están calibradas y pocos pacientes llegan al 50 %. En validación cruzada, la ROC-AUC
sube de 0,680 a 0,693; en la prueba, de 0,703 a 0,728 (IC 95 % de la diferencia,
−0,026 a 0,076). Con los indicadores de "no se midió" daba 0,716 y 0,747; se sacaron
por lo que explica el hallazgo. La prueba del modelo final es una tercera mirada,
después de decidir con la validación cruzada y por validez (sin los indicadores, c17;
sin la FR, c18; los umbrales nuevos).

Matriz de confusión (marcado = ROJO, test n=720):

| Real \ Predicho | Sobrevive | Fallece |
|---|---|---|
| **Sobrevive** | 528 | 91 |
| **Fallece** | 58 | 43 |

![Curva ROC del triaje](img/triaje_roc.png)
![Matriz de confusión del triaje](img/triaje_confusion.png)
![Calibración del triaje](img/triaje_calibracion.png)
![Curva de aprendizaje del triaje](img/triaje_curva_aprendizaje.png)

### Bandas de triaje
Dos umbrales, recalculados en cada entrenamiento con predicciones fuera de pliegue
sobre el 80 % de entrenamiento (`StratifiedKFold(5)` mezclado; nunca con la prueba):
- **ROJO** (prioridad 1): `proba ≥ umbral_rojo`, el percentil 80 del riesgo (~0,19):
  el 20 % de mayor riesgo del entrenamiento.
- **AMARILLO** (prioridad 2): `umbral_amarillo ≤ proba < umbral_rojo`. `umbral_amarillo`
  es el de Youden (~0,13): desde ahí el riesgo es mayor que el esperado.
- **VERDE** (prioridad 3): `proba < umbral_amarillo`

Antes el rojo era el de Youden y el amarillo su mitad; con probabilidades calibradas,
siete de los nueve pacientes de la demo quedaban en rojo. El umbral de Youden es plano
cerca de su máximo (con pliegues sin mezclar daba 0,143 y con mezclados 0,133, en el
mismo modelo), así que el tercer decimal no importa.

La fila se ordena por `probabilidad` descendente para el ordenamiento fino.

### Fairness (extensión)
Recall de la clase "fallece" por sexo en la prueba: en rojo, **mujer ≈ 0.45** (53
muertes) y **hombre ≈ 0.40** (48 muertes); en amarillo o rojo, 0.68 y 0.75. Con tan
pocas muertes, una muerte detectada mueve el recall 0.02, así que se mira también la
validación cruzada (cinco semillas, `sexo_cv.py`): en rojo, 0.38 en mujeres y 0.43 en
hombres; en amarillo o rojo, 0.63 y 0.67. La ROC-AUC de los hombres sube de 0.687 (modelo
anterior) a 0.723 y la de las mujeres baja de 0.673 a 0.652: sacar los indicadores y la
FR le costó más a las mujeres (con indicadores era 0.682). Se reporta como análisis de
subgrupos.

### Hallazgo concreto
Con un indicador de "no se midió" por dato, lo que más movía el puntaje era
**`faltante_RespRate_first`**, tanto como la edad. En el entrenamiento la frecuencia
respiratoria falta en el 72 % de los pacientes, y esos pacientes murieron más
(16,5 % contra 7,5 % de los que la tenían anotada). Es **missingness informativa**:
la decisión de anotar el dato correlaciona con la mortalidad. Pero describe cómo
anotaba esa UCI, no al paciente, y el formulario siempre pide la frecuencia
respiratoria: con el indicador, todo paciente de la demo recibía un descuento de
riesgo. Es un **cambio de población** (*dataset shift*), así que se sacaron los
indicadores aunque la ROC-AUC en validación cruzada bajó de 0,716 a 0,697.

Sin el indicador quedó un segundo efecto. A quien no tenía la FR anotada se le pone la
mediana (19 rpm), así que la curva de la FR sale solo del 28 % que la tenía, y en ellos
los que respiraban rápido murieron menos: frente a 18 rpm, 32 rpm restaba 0,28 al logit
y 40 rpm, 0,52. Un paciente que respira rápido recibía un descuento. Por eso el triaje
dejó de usar la FR (c18): la ROC-AUC en validación cruzada baja de 0,6967 a 0,6932, una
diferencia de 0,0035 con un desvío de 0,005 entre pliegues, que es ruido. Ahora lo que
más mueve el puntaje es la edad, después la FC y el Glasgow (`aporte_tipico_lr` en
`metrics.json`).

### Limitación importante
El modelo se entrenó sobre **población de UCI**, donde la mortalidad basal es
alta (14 %). Sus probabilidades están **calibradas para esa población**, no para
una de preconsulta ambulatoria (ahí tenderían a sobreestimar). **Se usa para
el *ordenamiento relativo* del triaje (ranking), no como probabilidad literal de
muerte.** Calibrarlo para la preconsulta requeriría datos de esa población. Los
splines extrapolan en línea recta fuera del rango de entrenamiento: un valor
imposible (temperatura 65) da un riesgo muy alto; se marca como fuera de rango.

---

## Modelo B · Orientación diagnóstica (multiclase)

### Por qué un dataset sintético (decisión documentada)
Las 4 clases provienen del contrato compartido con la parte de RAG
(`src/tp_mod6/contratos.py`, enum `Diagnostico`). No existe un dataset público
que cubra {neumonía, insuficiencia cardíaca, ACV, ninguna} con las vitales que
captura la UI.
Se evaluaron fuentes reales (MI/ECG, stroke/EEG, heart-disease) y **ninguna**
cubre las 4 clases con features compatibles; combinarlas haría que el modelo
aprenda *de qué fuente viene la fila*, no la condición.

Taguear un dataset real con **reglas clínicas** sobre las vitales produciría un
**target tautológico**: el modelo re-aprende la regla y las métricas son
artificialmente altas (antipatrón de *label leakage*). Además, 3 de las 4
condiciones (ACV, insuficiencia cardíaca, y en parte neumonía) **no son separables de vitales de
ingreso** de forma inequívoca.

Por eso se genera un dataset sintético con **distribuciones condicionales
solapadas y ruido**, fundamentadas en guías clínicas. Así la tarea de
clasificación es **no-trivial y honesta**, y las probabilidades sirven como
*orientación* (no como diagnóstico).

### Fundamentación clínica de las distribuciones
| Clase | Firma clínica (referencia) |
|---|---|
| **Ninguna** | Vitales dentro de rango normal (NEWS2). |
| **Neumonía** | Fiebre, taquipnea (FR ≥ 30), hipoxemia, taquicardia (CURB-65 / IDSA-ATS). |
| **ACV** | HTA (≈75 % de los ACV isquémicos), conciencia reducida; temp y SpO₂ normales; mayor edad (AHA/ASA 2019). |
| **Insuficiencia cardíaca** | Disnea/taquipnea, hipoxemia por congestión pulmonar, taquicardia compensadora, TAS normal-a-elevada, conciencia conservada, **sin fiebre** (clave vs neumonía) (ESC 2021). |

**Referencias:**
- NEWS2: Royal College of Physicians (2017).
- CURB-65: British Thoracic Society / NICE QS110; IDSA-ATS 2019 (AAFP).
- ACV: AHA/ASA 2019, *Early Management of Acute Ischemic Stroke*.
- Insuficiencia cardíaca: ESC 2021, *Guidelines for the diagnosis and
  treatment of acute and chronic heart failure*.

Las medias y desvíos exactos por clase están en
`src/tp_mod6/modelo/diagnostico/config.py` (`DISTRIBUCIONES`) y se copian
a `artefactos/diagnostico_meta.json`.

### Generación
- 3.000 muestras; proporciones: ninguna 40 %, neumonía 25 %, ACV 20 %,
  insuficiencia cardíaca 15 %.
- **Solapamiento deliberado** (desvíos amplios, medias cercanas).
- **Ruido de etiqueta:** 10 % de las filas con etiqueta cambiada al azar (simula
  ambigüedad diagnóstica y evita separabilidad artificial).
- **Faltantes simulados:** FR 15 %, SpO₂ 12 % (no siempre se miden).
- Semilla fija (`random_state=42`) → reproducible.

### Resultados (test, 20 %)
| Modelo | Accuracy | Balanced acc. | F1 macro | AUC (OvR) |
|---|---|---|---|---|
| Regresión Logística (primario) | 0.78 | 0.76 | 0.76 | 0.91 |
| Random Forest (comparación) | 0.79 | — | 0.77 | 0.90 |

Recall por clase (LR): ninguna 0.89, neumonía 0.76, ACV 0.70,
**insuficiencia cardíaca 0.68** (la más difícil: comparte taquipnea e hipoxia
con la neumonía y se distingue sobre todo por la ausencia de fiebre).

Matriz de confusión (test n=600):

| Real \ Predicho | Ninguna | Neumonía | Insuf. card. | ACV |
|---|---|---|---|---|
| **Ninguna** | 200 | 5 | 12 | 9 |
| **Neumonía** | 8 | 115 | 19 | 9 |
| **Insuf. card.** | 9 | 13 | 67 | 9 |
| **ACV** | 11 | 7 | 19 | 88 |

![Matriz de confusión del diagnóstico](img/diagnostico_confusion.png)
![Recall por clase](img/diagnostico_recall.png)

### Limitación
Modelo **sintético**: válido como prueba de concepto y para demostrar el flujo,
pero **no debe usarse clínicamente**. Su salida es orientación para el médico,
no un diagnóstico. Toda inferencia incluye esa nota.

---

## Interfaces

```python
from tp_mod6.contratos import SignosVitales
from tp_mod6.modelo import predecir_riesgo, predecir_diagnostico

datos = SignosVitales(
    edad=72, sexo=1,
    frecuencia_cardiaca=108, temperatura=38.9,
    frecuencia_respiratoria=30, saturacion_o2=89,
    presion_sistolica=118, presion_diastolica=70,
    glasgow=15, glucemia=160, peso=74,
)

predecir_riesgo(datos)
# PrediccionRiesgo(probabilidad=0.3323, banda='ROJO', prioridad=1,
#   features_faltantes=[], fuera_de_rango=[], valido=True)

predecir_riesgo(datos.model_copy(update={"temperatura": 65})).fuera_de_rango
# [DatoFueraDeRango(campo='temperatura', valor=65.0, minimo=25.0, maximo=45.0)]

predecir_diagnostico(datos)
# PrediccionDiagnostico(
#   probabilidades={Diagnostico.NINGUNA: .., Diagnostico.NEUMONIA: ..,
#                   Diagnostico.INSUFICIENCIA_CARDIACA: .., Diagnostico.ACV: ..},
#   features_faltantes=[], fuera_de_rango=[])
# Calculados: .prediccion (Diagnostico.NEUMONIA), .confianza (0.92), .valido (True)
```

`PrediccionRiesgo` y `PrediccionDiagnostico` están definidos en
`src/tp_mod6/contratos.py`, el archivo de tipos que comparten los modelos, el RAG y el agente.

Los dos reciben un `SignosVitales` (en `contratos.py`), con los campos `edad, sexo,
frecuencia_cardiaca, temperatura, frecuencia_respiratoria, saturacion_o2,
presion_sistolica, presion_diastolica, glasgow, glucemia, peso`. Todos son
opcionales: los que faltan se imputan y se listan en `features_faltantes`.
Un `FormularioPaciente` también sirve, porque hereda de `SignosVitales`. Cada
valor fuera de rango fisiológico se informa en `fuera_de_rango` como un
`DatoFueraDeRango` (campo, valor, mínimo y máximo), y pone `valido` en `False`.

---

## Reproducir

```bash
# 1. Los CSV de Kaggle ya están en data/raw/ (fuente, licencia y cita en data/raw/README.md)

# 2. Modelo A (triaje)
uv run python -m tp_mod6.modelo.train

# 3. Modelo B (diagnóstico): generar dataset sintético y entrenar
uv run python -m tp_mod6.modelo.diagnostico.generate
uv run python -m tp_mod6.modelo.diagnostico.train
```

Salidas en `artefactos/`: `modelo.pkl`, `modelo_meta.json`, `metrics.json`
(triaje) y `diagnostico_modelo.pkl`, `diagnostico_meta.json`,
`diagnostico_metrics.json` (diagnóstico).

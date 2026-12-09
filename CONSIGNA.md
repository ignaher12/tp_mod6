# Asistente para preparar una consulta médica

Antes de una consulta, el paciente completa un formulario o responde preguntas. El sistema valida los datos, ejecuta un modelo de predicción (ML), y recupera notas del historial para generar un resumen destinado a la revisión del profesional médico.

1. Recopilar y validar los datos. Elegir una condición, definir qué predice el modelo de ML y qué variables están disponibles al momento de la consulta.

2. Ejecutar el modelo. Entrenar o reutilizar un modelo y documentar el conjunto de datos, la variable objetivo y al menos una métrica obtenida sobre datos de evaluación.

3. Recuperar antecedentes mediante RAG o similar. Indexar notas clínicas simuladas, conservar su identificador y fecha, y restringir la recuperación al paciente seleccionado.

4. Generar un resumen para revisión profesional. Distinguir lo declarado por el paciente, el resultado del clasificador y los antecedentes recuperados. Citar las notas y señalar la información faltante. La demostración tendrá fines académicos y utilizará historias clínicas simuladas.

## Ejemplo

El agente solicita los datos iniciales al paciente, ejecuta un clasificador para determinar neumonía, y con ello prepara un resumen que cita dos notas pertinentes a dicha patología. En otro caso, informa que no encontró antecedentes relevantes.

## Extensión

Explicar una predicción individual, comparar errores entre subgrupos, analizar fairness, cuando los datos lo permitan.

## Requisitos

- Implementación. Desarrollar en Python. Se recomienda LangChain para integrar el LLM, las herramientas y el recuperador, LangGraph para orquestar el flujo y manejar el estado, y DeepAgents cuando sus capacidades sean pertinentes. Indicar qué función cumple cada framework utilizado y justificar brevemente cualquier alternativa.

- RAG. Documentar el corpus y la estrategia de recuperación. Identificar las fuentes que respaldan la respuesta y contemplar el caso en el que la evidencia sea insuficiente.

- Datos y persistencia. Documentar la procedencia y el almacenamiento de los datos. Si se usa una base NoSQL, mostrar qué operación concreta resuelve, como guardar el estado de una conversación o consultar el catálogo.

## Evaluación y validación

Aplicar un mecanismo de validación a por lo menos cinco casos. Por ejemplo, armar un benchmark que incluya: un caso típico, un dato faltante, una búsqueda con evidencia insuficiente, una restricción incumplida y un caso adicional a elección. Para cada uno, registrar la entrada, el resultado esperado, la salida observada y el resultado de la validación.

Se pueden utilizar verificaciones automáticas, métricas, una rúbrica manual, un LLM como evaluador (LLM-as-a-judge) o una combinación. Si se usa un LLM como evaluador, incluir el modelo y el prompt o la rúbrica, y revisar manualmente al menos una evaluación.
Evaluar si el agente recuperó evidencia pertinente, si la respuesta se apoya en esa evidencia y si eligió la acción adecuada. Informar al menos un hallazgo concreto de la evaluación.

Verificar que el resumen reproduzca el resultado del modelo de ML, cite notas del paciente correcto e indique qué datos faltan. Evaluar también el modelo de ML sobre datos de evaluación.
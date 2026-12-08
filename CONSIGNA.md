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
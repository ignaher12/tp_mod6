"""Textos de búsqueda de antecedentes para cada diagnóstico.

Una búsqueda con el nombre de la enfermedad sola no encuentra las notas que la describen
sin nombrarla. Cada texto reúne síntomas, estudios, tratamientos y factores de riesgo con
los que una nota clínica podría referirse a esa enfermedad.
"""

from tp_mod6.contratos import Diagnostico


def texto_busqueda(diagnostico: Diagnostico) -> str | None:
    """Devuelve el texto con el que se buscan antecedentes del diagnóstico.

    Devuelve None para Diagnostico.NINGUNA, porque no hay antecedentes que buscar.
    """
    match diagnostico:
        case Diagnostico.NEUMONIA:
            return (
                "neumonía, infección respiratoria baja, fiebre, tos con expectoración, "
                "dolor torácico al respirar, disnea, crepitantes, consolidación o "
                "infiltrado en radiografía de tórax, antibióticos, amoxicilina, "
                "internación por cuadro respiratorio, EPOC, asma, tabaquismo, "
                "inmunosupresión, vacuna antineumocócica"
            )
        case Diagnostico.INSUFICIENCIA_CARDIACA:
            return (
                "insuficiencia cardíaca, disnea de esfuerzo, ortopnea, edema en miembros "
                "inferiores, aumento de peso por retención de líquidos, cansancio, "
                "cardiomegalia, fracción de eyección reducida, ecocardiograma, BNP, "
                "diuréticos, furosemida, enalapril, betabloqueantes, hipertensión "
                "arterial, infarto previo, cardiopatía isquémica, fibrilación auricular"
            )
        case Diagnostico.ACV:
            return (
                "accidente cerebrovascular, ACV, ataque isquémico transitorio, AIT, "
                "pérdida de fuerza en un lado del cuerpo, hemiparesia, desviación de la "
                "comisura bucal, dificultad para hablar, afasia, pérdida de visión, "
                "tomografía o resonancia de cerebro, anticoagulantes, antiagregantes, "
                "aspirina, hipertensión arterial, fibrilación auricular, diabetes, "
                "colesterol alto, tabaquismo"
            )
        case Diagnostico.NINGUNA:
            return None

from tp_mod6.modelo import predecir_diagnostico
from tp_mod6.rag.datos import cargar_casos, cargar_notas, cargar_pacientes


def test_cada_nota_es_de_un_paciente_existente() -> None:
    ids_pacientes = {p.id_paciente for p in cargar_pacientes()}
    assert all(n.id_paciente in ids_pacientes for n in cargar_notas())


def test_notas_relevantes_son_del_paciente_del_caso() -> None:
    paciente_de_nota = {n.id_nota: n.id_paciente for n in cargar_notas()}
    for caso in cargar_casos():
        for id_nota in caso.notas_relevantes:
            assert paciente_de_nota[id_nota] == caso.id_paciente


def test_hay_un_caso_por_paciente() -> None:
    assert sorted(c.id_paciente for c in cargar_casos()) == sorted(
        p.id_paciente for p in cargar_pacientes()
    )


def test_el_modelo_predice_el_diagnostico_esperado() -> None:
    pacientes = {p.id_paciente: p for p in cargar_pacientes()}
    for caso in cargar_casos():
        prediccion = predecir_diagnostico(pacientes[caso.id_paciente].datos_modelo())
        assert prediccion.prediccion is caso.diagnostico_esperado, caso.id_paciente

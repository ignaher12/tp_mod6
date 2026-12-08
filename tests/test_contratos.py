from tp_mod6.contratos import Diagnostico, PrediccionDiagnostico


def _prediccion(neumonia: float, cardiaca: float, acv: float, ninguna: float) -> PrediccionDiagnostico:
    return PrediccionDiagnostico(
        probabilidades={
            Diagnostico.NEUMONIA: neumonia,
            Diagnostico.INSUFICIENCIA_CARDIACA: cardiaca,
            Diagnostico.ACV: acv,
            Diagnostico.NINGUNA: ninguna,
        },
        features_faltantes=[],
        fuera_de_rango=[],
    )


def test_busca_todas_las_enfermedades_probables_ordenadas() -> None:
    p = _prediccion(neumonia=0.35, cardiaca=0.40, acv=0.05, ninguna=0.20)
    assert p.prediccion is Diagnostico.INSUFICIENCIA_CARDIACA
    assert p.diagnosticos_a_buscar() == [Diagnostico.INSUFICIENCIA_CARDIACA, Diagnostico.NEUMONIA]


def test_nunca_busca_ninguna() -> None:
    p = _prediccion(neumonia=0.05, cardiaca=0.05, acv=0.05, ninguna=0.85)
    assert p.prediccion is Diagnostico.NINGUNA
    assert p.diagnosticos_a_buscar() == []

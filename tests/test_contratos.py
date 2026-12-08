from typing import get_args

from tp_mod6.contratos import CampoVital, Diagnostico, PrediccionDiagnostico, SignosVitales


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


def test_campo_vital_nombra_cada_signo_vital() -> None:
    campos = set(get_args(CampoVital.__value__))
    assert set(SignosVitales.model_fields) == campos
    assert set(SignosVitales().valores()) == campos

"""Tests de la prioridad de revisión del analista."""
from __future__ import annotations

from fraudguard import config
from fraudguard.revision import ALTA, NINGUNA, NORMAL, clave_orden, prioridad

U = config.rules()["revision_analista"]["umbral_prioridad"]


def test_prioridad_por_categoria_y_score():
    assert prioridad(config.CAT_FRAUDE, None) == ALTA
    assert prioridad(config.CAT_FP, 0.9) == NINGUNA
    assert prioridad(config.CAT_SEGUIMIENTO, U) == ALTA
    assert prioridad(config.CAT_SEGUIMIENTO, U / 2) == NORMAL


def test_prioridad_sin_score_es_normal():
    assert prioridad(config.CAT_SEGUIMIENTO, None) == NORMAL
    assert prioridad(config.CAT_SEGUIMIENTO, float("nan")) == NORMAL


def test_orden_fraude_alta_normal_fp_y_score_descendente():
    filas = [(config.CAT_FP, NINGUNA, 0.0), (config.CAT_SEGUIMIENTO, NORMAL, 0.01),
             (config.CAT_SEGUIMIENTO, ALTA, 0.05), (config.CAT_SEGUIMIENTO, ALTA, 0.40),
             (config.CAT_SEGUIMIENTO, NORMAL, float("nan")), (config.CAT_FRAUDE, ALTA, 0.9)]
    ordenadas = sorted(filas, key=lambda f: clave_orden(*f))
    assert [f[2] for f in ordenadas][:4] == [0.9, 0.40, 0.05, 0.01]
    assert ordenadas[-1][0] == config.CAT_FP

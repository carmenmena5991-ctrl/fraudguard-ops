"""Prioridad de revisión para el analista (Human-in-the-Loop).

El analista no revisa uno por uno los ~480 casos escalados por semana: revisa los de prioridad alta
y acepta el resto en bloque. La prioridad usa el score del modelo de riesgo, que separa el fraude
mejor que el segmento de volumen (Alto/Medio/Bajo). Ver docs/medicion_tiempo_analista.md.
"""
from __future__ import annotations

import math

from fraudguard import config

ALTA, NORMAL, NINGUNA = "Alta", "Normal", "—"
_ORDEN = {ALTA: 0, NORMAL: 1, NINGUNA: 2}


def prioridad(categoria: str, score_modelo: float | None) -> str:
    """Alta: Posible Fraude, o Seguimiento con score del modelo >= umbral_prioridad.
    Normal: el resto de Seguimiento. Ninguna: descartados como Falso Positivo."""
    if categoria == config.CAT_FRAUDE:
        return ALTA
    if categoria == config.CAT_FP:
        return NINGUNA
    umbral = config.rules()["revision_analista"]["umbral_prioridad"]
    return ALTA if _valido(score_modelo) and score_modelo >= umbral else NORMAL


def clave_orden(categoria: str, prioridad_: str, score_modelo: float | None) -> tuple:
    """Orden de la tabla: Posible Fraude, Seguimiento alta, Seguimiento normal, FP; dentro de cada
    grupo, score del modelo de mayor a menor."""
    cat = {config.CAT_FRAUDE: 0, config.CAT_SEGUIMIENTO: 1, config.CAT_FP: 2}[categoria]
    return (cat, _ORDEN[prioridad_], -score_modelo if _valido(score_modelo) else 0.0)


def _valido(x: float | None) -> bool:
    return x is not None and not math.isnan(x)

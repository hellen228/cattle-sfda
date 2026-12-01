"""Per-instance MORAL reliability weights for pseudo-labels."""

from __future__ import annotations

import math
from enum import StrEnum


class WeightMode(StrEnum):
    """Supported v0 reliability modes."""

    UNIFORM = "uniform"
    CONFIDENCE = "confidence"
    MORPHOLOGY = "morphology"
    COMBINED = "combined"


def _unit_interval(value: float | str, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} debe ser un número real.") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} debe ser finito y pertenecer a [0, 1].")
    return result


def compute_pseudo_weight(
    teacher_confidence: float | str | None,
    morphological_score: float | str | None,
    *,
    mode: str | WeightMode = WeightMode.COMBINED,
    alpha: float = 1.0,
    beta: float = 1.0,
    w_min: float = 0.05,
) -> float:
    """Calculate a strictly-positive weight from CSV score fields.

    The scores are reliability signals, not calibrated probabilities of a
    correct detection. ``uniform`` intentionally does not require scores.
    """
    try:
        mode = WeightMode(mode)
    except ValueError as exc:
        raise ValueError(f"Modo MORAL desconocido: {mode!r}.") from exc
    try:
        alpha, beta, w_min = float(alpha), float(beta), float(w_min)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha, beta y w_min deben ser numéricos.") from exc
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha debe ser finito y no negativo.")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta debe ser finito y no negativo.")
    if not math.isfinite(w_min) or not 0.0 < w_min <= 1.0:
        raise ValueError("w_min debe cumplir 0 < w_min <= 1.")
    if mode is WeightMode.UNIFORM:
        return 1.0

    confidence = None if teacher_confidence in (None, "") else _unit_interval(teacher_confidence, "teacher_confidence")
    morphology = None if morphological_score in (None, "") else _unit_interval(morphological_score, "morphological_score")
    if mode in (WeightMode.CONFIDENCE, WeightMode.COMBINED) and confidence is None:
        raise ValueError("Falta teacher_confidence para el modo seleccionado.")
    if mode in (WeightMode.MORPHOLOGY, WeightMode.COMBINED) and morphology is None:
        raise ValueError("Falta morphological_score para el modo seleccionado.")

    raw = 1.0
    if mode in (WeightMode.CONFIDENCE, WeightMode.COMBINED):
        raw *= confidence**alpha
    if mode in (WeightMode.MORPHOLOGY, WeightMode.COMBINED):
        raw *= morphology**beta
    if not math.isfinite(raw):
        raise ValueError("El peso MORAL calculado no es finito.")
    return min(1.0, max(w_min, raw))

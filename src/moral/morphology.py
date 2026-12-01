"""Geometry features and strict class-aware scoring for the legacy morphology model.

This module deliberately does not import Ultralytics or load joblib at import time,
so geometry and mapping can be tested on a lightweight development machine.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping

FEATURE_NAMES = ("height", "area", "aspect_ratio")
LEGACY_MORPHOLOGY_LABELS = {"lying_down": 0, "stand": 1}


def validate_normalized_box(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    tolerance: float = 1e-6,
) -> tuple[float, float, float, float]:
    """Validate and return a YOLO-normalized xywh box as Python floats."""
    values = tuple(float(value) for value in (x_center, y_center, width, height))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("La geometría contiene NaN o infinito.")
    xc, yc, w, h = values
    if w <= 0 or h <= 0:
        raise ValueError("La anchura y la altura deben ser positivas.")
    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and w <= 1.0 + tolerance and h <= 1.0 + tolerance):
        raise ValueError("Centro y dimensiones deben estar normalizados en [0, 1].")
    if xc - w / 2 < -tolerance or yc - h / 2 < -tolerance:
        raise ValueError("La caja normalizada comienza fuera de la imagen.")
    if xc + w / 2 > 1.0 + tolerance or yc + h / 2 > 1.0 + tolerance:
        raise ValueError("La caja normalizada termina fuera de la imagen.")
    return values


def normalize_xyxy(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert pixel xyxy coordinates to validated YOLO-normalized xywh."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Las dimensiones de la imagen deben ser positivas.")
    coords = tuple(float(value) for value in (x1, y1, x2, y2))
    if not all(math.isfinite(value) for value in coords):
        raise ValueError("Las coordenadas pixel contienen NaN o infinito.")
    left, top, right, bottom = coords
    if left < 0 or top < 0 or right > image_width or bottom > image_height:
        raise ValueError("La caja pixel excede los límites de la imagen.")
    if right <= left or bottom <= top:
        raise ValueError("La caja pixel tiene área no positiva.")
    return validate_normalized_box(
        ((left + right) / 2) / image_width,
        ((top + bottom) / 2) / image_height,
        (right - left) / image_width,
        (bottom - top) / image_height,
    )


def morphological_features(width: float, height: float) -> dict[str, float]:
    """Calculate legacy features from normalized YOLO box width and height."""
    w, h = float(width), float(height)
    if not math.isfinite(w) or not math.isfinite(h) or w <= 0 or h <= 0:
        raise ValueError("Anchura/altura inválidas para características morfológicas.")
    return {
        "height": h,
        "area": w * h,
        # Keep the legacy script's epsilon and feature definition exactly.
        "aspect_ratio": w / (h + 1e-6),
    }


def _normalized_yolo_names(names: Mapping | list | tuple) -> dict[int, str]:
    items = names.items() if isinstance(names, Mapping) else enumerate(names)
    normalized = {int(class_id): str(name).strip() for class_id, name in items}
    if not normalized:
        raise ValueError("No se proporcionaron nombres de clases YOLO.")
    return normalized


def validate_model_compatibility(
    model: Any,
    metadata: Mapping[str, Any] | None = None,
    yolo_class_names: Mapping | list | tuple | None = None,
) -> dict[int, int]:
    """Validate legacy label encoding and return YOLO class -> morphology class.

    Legacy posture encoding in entrenamiento_modelo_morfologico.py is
    lying_down=0 and stand=1. The detector encoding is stand=0,
    lying_down=1. The estimator's own ``classes_`` order is used later when
    selecting predict_proba columns; it is never assumed to equal [0, 1].
    """
    if not hasattr(model, "classes_"):
        raise ValueError("El modelo morfológico no expone classes_; codificación no verificable.")
    try:
        classes = [int(value) for value in model.classes_]
    except (TypeError, ValueError) as exc:
        raise ValueError("classes_ del modelo morfológico no es una lista de IDs enteros.") from exc
    if set(classes) != {0, 1} or len(classes) != 2:
        raise ValueError(f"Se esperaban clases morfológicas {{0, 1}}; se encontraron {classes}.")

    if metadata is not None:
        if metadata.get("positive_class") != "stand" or metadata.get("negative_class") != "lying_down":
            raise ValueError("Los metadatos no coinciden con el encoding legado stand=1, lying_down=0.")
        if tuple(metadata.get("features", ())) != FEATURE_NAMES:
            raise ValueError(
                f"Características incompatibles: {metadata.get('features')}; se esperaba {list(FEATURE_NAMES)}."
            )

    if yolo_class_names is None:
        yolo_names = {0: "stand", 1: "lying_down"}
    else:
        yolo_names = _normalized_yolo_names(yolo_class_names)
    morph_id_by_name = LEGACY_MORPHOLOGY_LABELS
    mapping: dict[int, int] = {}
    for yolo_id, posture_name in yolo_names.items():
        if posture_name not in morph_id_by_name:
            raise ValueError(f"Clase YOLO no reconocida por el modelo morfológico: {posture_name!r}.")
        mapping[yolo_id] = morph_id_by_name[posture_name]
    if set(mapping) != {0, 1}:
        raise ValueError("Se requieren exactamente las clases YOLO 0 y 1 para el mapeo legado.")
    return mapping


def load_morphology_model(
    model_path: Path,
    metadata_path: Path | None = None,
    yolo_class_names: Mapping | list | tuple | None = None,
) -> tuple[Any, dict[int, int], dict[str, Any] | None]:
    """Load the legacy joblib artifact on the execution host and validate it."""
    if not model_path.is_file():
        raise FileNotFoundError(f"No existe el modelo morfológico: {model_path}")
    metadata: dict[str, Any] | None = None
    if metadata_path is not None:
        if not metadata_path.is_file():
            raise FileNotFoundError(f"No existen los metadatos morfológicos: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    try:
        from joblib import load
    except ImportError as exc:
        raise RuntimeError("La inferencia requiere joblib y scikit-learn en el entorno remoto.") from exc
    model = load(model_path)
    mapping = validate_model_compatibility(model, metadata, yolo_class_names)
    return model, mapping, metadata


def score_morphology(
    model: Any,
    class_mapping: Mapping[int, int],
    yolo_class_id: int,
    width: float,
    height: float,
) -> tuple[dict[str, float], float]:
    """Return legacy morphology features and P(predicted posture | geometry)."""
    features = morphological_features(width, height)
    try:
        morphology_class_id = int(class_mapping[int(yolo_class_id)])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"No existe mapeo morfológico para clase YOLO {yolo_class_id}.") from exc
    classes = [int(value) for value in model.classes_]
    if morphology_class_id not in classes:
        raise ValueError(f"La clase {morphology_class_id} no aparece en model.classes_.")

    # The old sklearn pipeline was fitted on a DataFrame with named columns.
    try:
        import pandas as pd
        model_input = pd.DataFrame([[features[name] for name in FEATURE_NAMES],], columns=FEATURE_NAMES)
    except ImportError:
        model_input = [[features[name] for name in FEATURE_NAMES]]
    probabilities = model.predict_proba(model_input)
    try:
        probability = float(probabilities[0][classes.index(morphology_class_id)])
    except (IndexError, TypeError, ValueError) as exc:
        raise ValueError("predict_proba no devolvió columnas compatibles con classes_.") from exc
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"Probabilidad morfológica fuera de [0,1]: {probability}")
    return features, probability

"""Generate auditable YOLO-format pseudo-labels without copying source images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from src.audit_utils import image_files, load_config, read_csv, sha256_file
from src.moral.morphology import (
    load_morphology_model,
    normalize_xyxy,
    score_morphology,
    validate_normalized_box,
)

METADATA_FIELDS = [
    "image_id", "detection_id", "video_id", "class_id", "class_name",
    "x_center", "y_center", "width", "height", "teacher_confidence",
    "morphological_score", "morphological_status", "morphological_height",
    "morphological_area", "morphological_aspect_ratio", "source_model",
    "source_model_sha256", "morphology_model", "morphology_model_sha256",
    "image_sha256", "source_image", "source_relative_path", "label_path",
    "split", "split_source", "confidence_threshold", "nms_iou",
    "max_detections", "morphology_tau_reference", "morphology_threshold_applied",
    "geometry_status", "error_detail",
]
IMAGE_FIELDS = [
    "image_id", "video_id", "source_image", "source_relative_path", "image_sha256",
    "label_path", "detection_count", "valid_detection_count", "invalid_detection_count",
    "status", "split", "split_source",
]


def stable_image_id(relative_path: str | Path) -> str:
    """Stable path-derived identifier independent of the machine's absolute root."""
    key = Path(relative_path).as_posix()
    return "img_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]


def stable_detection_id(image_id: str, detection_index: int) -> str:
    if detection_index < 0:
        raise ValueError("detection_index debe ser no negativo.")
    return f"{image_id}:det{detection_index:05d}"


def format_yolo_label(class_id: int, box: Iterable[float]) -> str:
    xc, yc, width, height = validate_normalized_box(*box)
    if int(class_id) < 0:
        raise ValueError("class_id debe ser no negativo.")
    return f"{int(class_id)} {xc:.8f} {yc:.8f} {width:.8f} {height:.8f}"


def output_label_path(output_root: Path, relative_image: Path) -> Path:
    return output_root / "labels" / relative_image.with_suffix(".txt")


def write_label_file(path: Path, detections: Iterable[Mapping[str, Any]]) -> int:
    """Write YOLO normalized rows; zero detections is represented by an empty .txt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [format_yolo_label(int(det["class_id"]), det["box"]) for det in detections]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def _as_python_list(values: Any) -> list:
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        values = values.tolist()
    return values


def _class_names(names: Mapping | list | tuple) -> dict[int, str]:
    items = names.items() if isinstance(names, Mapping) else enumerate(names)
    return {int(key): str(value).strip() for key, value in items}


def _split_metadata(row: Mapping[str, str] | None) -> tuple[str, str]:
    if not row:
        return "unassigned", "not_available"
    values = [part for part in row.get("existing_split", "").split(";") if part]
    if len(values) == 1:
        return f"legacy_{values[0]}", row.get("split_source") or "legacy_inventory"
    if len(values) > 1:
        return "legacy_ambiguous", row.get("split_source") or "legacy_inventory"
    return "unassigned", "not_available"


def _read_exclusions(
    inventory_path: Path | None,
    test_manifest_paths: Iterable[Path],
    exclude_historical_pilot: bool,
    relative_roots: Iterable[Path] = (),
    inventory_excluded_splits: Iterable[str] = (),
) -> tuple[set[str], set[str], set[str], list[str]]:
    excluded_paths: set[str] = set()
    excluded_hashes: set[str] = set()
    excluded_videos: set[str] = set()
    warnings: list[str] = []
    if inventory_path and inventory_path.is_file():
        for row in read_csv(inventory_path):
            split_values = {value.strip().lower() for value in row.get("existing_split", "").split(";") if value.strip()}
            is_reserved_split = bool(split_values & {value.lower() for value in inventory_excluded_splits})
            is_historical_pilot = exclude_historical_pilot and row.get("historical_pilot_related", "").lower() == "true"
            if is_reserved_split or is_historical_pilot:
                if row.get("image_path"):
                    excluded_paths.add(str(Path(row["image_path"]).resolve(strict=False)))
                if row.get("sha256"):
                    excluded_hashes.add(row["sha256"])
    for manifest in test_manifest_paths:
        if not manifest.is_file():
            warnings.append(f"Manifiesto de exclusión no disponible (todavía no creado): {manifest}")
            continue
        for row in read_csv(manifest):
            split = (row.get("split") or "test").strip().lower()
            if split not in {"test", "test_final", "final_test"}:
                continue
            image = (row.get("image_path") or row.get("source_image") or row.get("image") or "").strip()
            if image:
                path = Path(image)
                if path.is_absolute():
                    excluded_paths.add(str(path.resolve(strict=False)))
                else:
                    excluded_paths.add(str((manifest.parent / path).resolve(strict=False)))
                    for root in relative_roots:
                        excluded_paths.add(str((root / path).resolve(strict=False)))
            video_id = (row.get("video_id") or "").strip()
            if video_id:
                excluded_videos.add(video_id)
            digest = (row.get("sha256") or row.get("image_sha256") or "").strip()
            if digest:
                excluded_hashes.add(digest)
    return excluded_paths, excluded_hashes, excluded_videos, warnings


def _inventory_by_path(path: Path, rows: list[dict[str, str]]) -> dict[str, str] | None:
    canonical = str(path.resolve(strict=False))
    for row in rows:
        if row.get("image_path") and str(Path(row["image_path"]).resolve(strict=False)) == canonical:
            return row
    return None


def _load_approved_training_images(
    manifest_path: Path,
    input_root: Path,
    inventory_rows: list[dict[str, str]],
) -> dict[str, dict[str, str]]:
    """Validate a complete, explicit train-only image allow-list before inference."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No existe el manifiesto explícito de train: {manifest_path}")
    raw_rows = read_csv(manifest_path)
    if not raw_rows:
        raise ValueError(f"El manifiesto de train está vacío: {manifest_path}")
    inventory_by_path = {
        str(Path(row["image_path"]).resolve(strict=False)): row
        for row in inventory_rows
        if row.get("source_set") == "dataset_b_raw" and row.get("image_path")
    }
    splits_by_video: dict[str, set[str]] = {}
    for row in inventory_by_path.values():
        video_id = row.get("video_id", "").strip()
        if not video_id:
            continue
        splits = {part.strip().lower() for part in row.get("existing_split", "").split(";") if part.strip()}
        splits_by_video.setdefault(video_id, set()).update(splits)
    conflicting_videos = {video: splits for video, splits in splits_by_video.items() if len(splits) > 1}
    if conflicting_videos:
        example, splits = sorted(conflicting_videos.items())[0]
        raise ValueError(f"El inventario contiene videos cruzados entre splits: {example} -> {sorted(splits)}")
    expected_train = {
        path for path, row in inventory_by_path.items()
        if {part.strip().lower() for part in row.get("existing_split", "").split(";") if part.strip()} == {"train"}
    }
    approved: dict[str, dict[str, str]] = {}
    seen_hashes: set[str] = set()
    for line, row in enumerate(raw_rows, start=2):
        raw_path = (row.get("source_image") or row.get("image_path") or "").strip()
        split = (row.get("split") or "").strip().lower()
        digest = (row.get("image_sha256") or row.get("sha256") or "").strip().lower()
        video_id = (row.get("video_id") or "").strip()
        if not raw_path or not digest or not video_id:
            raise ValueError(f"{manifest_path}:{line}: source_image, image_sha256 y video_id son obligatorios.")
        if split not in {"train", "legacy_train"}:
            raise ValueError(f"{manifest_path}:{line}: split={split!r}; el allow-list solo admite train.")
        image = Path(raw_path).expanduser()
        if not image.is_absolute():
            image = manifest_path.parent / image
        canonical = str(image.resolve(strict=True))
        if not Path(canonical).is_relative_to(input_root.resolve(strict=True)):
            raise ValueError(f"{manifest_path}:{line}: la imagen está fuera de Dataset B: {canonical}")
        if canonical in approved:
            raise ValueError(f"{manifest_path}:{line}: source_image duplicada: {canonical}")
        inventory_row = inventory_by_path.get(canonical)
        if inventory_row is None:
            raise ValueError(f"{manifest_path}:{line}: imagen ausente del inventario Dataset B raw: {canonical}")
        inventory_splits = {
            part.strip().lower() for part in inventory_row.get("existing_split", "").split(";") if part.strip()
        }
        if inventory_splits != {"train"}:
            raise ValueError(f"{manifest_path}:{line}: conflicto de split en inventario: {sorted(inventory_splits)}")
        if inventory_row.get("video_id", "").strip() != video_id:
            raise ValueError(f"{manifest_path}:{line}: video_id no coincide con el manifiesto auditado.")
        if inventory_row.get("historical_pilot_related", "").lower() == "true":
            raise ValueError(f"{manifest_path}:{line}: imagen relacionada con piloto histórico: {canonical}")
        actual_digest = sha256_file(Path(canonical))
        if digest != actual_digest or inventory_row.get("sha256", "").lower() != actual_digest:
            raise ValueError(f"{manifest_path}:{line}: SHA-256 no coincide; inventario/imagen desactualizado.")
        if actual_digest in seen_hashes:
            raise ValueError(f"{manifest_path}:{line}: contenido duplicado por SHA-256 en train: {actual_digest}")
        seen_hashes.add(actual_digest)
        approved[canonical] = {**row, "source_image": canonical, "image_sha256": actual_digest, "split": "legacy_train"}

    if set(approved) != expected_train:
        missing = sorted(expected_train - set(approved))
        extra = sorted(set(approved) - expected_train)
        raise ValueError(
            "El allow-list debe enumerar exactamente las imágenes Dataset B inventariadas como legacy_train; "
            f"faltan={len(missing)} {missing[:2]}, sobran={len(extra)} {extra[:2]}"
        )
    return approved


def _read_teacher_detections(result: Any, image_width: int, image_height: int) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = _as_python_list(boxes.xyxy)
    classes = _as_python_list(boxes.cls)
    confidences = _as_python_list(boxes.conf)
    if not (len(xyxy) == len(classes) == len(confidences)):
        raise ValueError("El Teacher devolvió cantidades distintas de cajas, clases y confianzas.")
    detections = []
    for index, (coords, class_value, confidence_value) in enumerate(zip(xyxy, classes, confidences)):
        class_id = int(class_value)
        confidence = float(confidence_value)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"Confianza del Teacher fuera de [0,1]: {confidence}")
        box = normalize_xyxy(*coords, image_width=image_width, image_height=image_height)
        detections.append({"class_id": class_id, "confidence": confidence, "box": box, "raw_index": index})
    detections.sort(key=lambda det: (
        det["class_id"], *(round(value, 8) for value in det["box"]), -round(det["confidence"], 8), det["raw_index"]
    ))
    return detections


def make_detection_row(
    *,
    image_id: str,
    detection_index: int,
    video_id: str,
    class_id: int,
    class_name: str,
    box: Iterable[float],
    confidence: float,
    morphology_features: Mapping[str, float] | None,
    morphology_score: float | None,
    morphology_status: str,
    source_model: str,
    source_model_sha256: str,
    morphology_model: str,
    morphology_model_sha256: str,
    image_sha256: str,
    source_image: str,
    source_relative_path: str,
    label_path: str,
    split: str,
    split_source: str,
    confidence_threshold: float,
    nms_iou: float,
    max_detections: int,
    morphology_tau_reference: float | None,
    geometry_status: str = "valid",
    error_detail: str = "",
) -> dict[str, str]:
    values = validate_normalized_box(*box) if geometry_status == "valid" else ("", "", "", "")
    features = morphology_features or {}
    return {
        "image_id": image_id,
        "detection_id": stable_detection_id(image_id, detection_index),
        "video_id": video_id,
        "class_id": str(int(class_id)),
        "class_name": class_name,
        "x_center": str(values[0]) if geometry_status == "valid" else "",
        "y_center": str(values[1]) if geometry_status == "valid" else "",
        "width": str(values[2]) if geometry_status == "valid" else "",
        "height": str(values[3]) if geometry_status == "valid" else "",
        "teacher_confidence": str(float(confidence)),
        "morphological_score": "" if morphology_score is None else str(float(morphology_score)),
        "morphological_status": morphology_status,
        "morphological_height": str(features.get("height", "")),
        "morphological_area": str(features.get("area", "")),
        "morphological_aspect_ratio": str(features.get("aspect_ratio", "")),
        "source_model": source_model,
        "source_model_sha256": source_model_sha256,
        "morphology_model": morphology_model,
        "morphology_model_sha256": morphology_model_sha256,
        "image_sha256": image_sha256,
        "source_image": source_image,
        "source_relative_path": source_relative_path,
        "label_path": label_path,
        "split": split,
        "split_source": split_source,
        "confidence_threshold": str(confidence_threshold),
        "nms_iou": str(nms_iou),
        "max_detections": str(max_detections),
        "morphology_tau_reference": "" if morphology_tau_reference is None else str(morphology_tau_reference),
        "morphology_threshold_applied": "false",
        "geometry_status": geometry_status,
        "error_detail": error_detail,
    }


def generate(
    *,
    config: dict[str, Any],
    project_root: Path,
    teacher: Any,
    morphology_model: Any | None,
    class_mapping: Mapping[int, int] | None,
    metadata: dict[str, Any] | None,
    output_dir: Path,
    max_images: int | None = None,
    training_manifest: Path | None = None,
    extra_exclusion_manifests: Iterable[Path] = (),
    device: str | None = None,
) -> dict[str, Any]:
    """Run inference via an injected Ultralytics-like model (also integration-testable)."""
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"La salida no está vacía; elija otra carpeta para no sobrescribir: {output_dir}")
    paths = config["models"]
    pseudo = config["pseudolabel_generation"]
    input_root = Path(config["data"]["dataset_b"]["root"])
    if not input_root.is_dir():
        raise FileNotFoundError(f"No existe la raíz de imágenes de Dataset B: {input_root}")
    source_model = Path(paths["teacher_best"])
    if not source_model.is_file():
        raise FileNotFoundError(f"No existe el Teacher: {source_model}")
    confidence_threshold = float(pseudo["teacher_confidence_threshold"])
    nms_iou = float(pseudo["nms_iou"])
    max_detections = int(pseudo.get("max_detections", 300))
    image_size = int(pseudo["image_size"])
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("teacher_confidence_threshold debe pertenecer a [0,1].")
    if not 0.0 < nms_iou <= 1.0:
        raise ValueError("nms_iou debe pertenecer a (0,1].")
    if image_size <= 0:
        raise ValueError("image_size debe ser positivo.")
    if max_detections <= 0:
        raise ValueError("max_detections debe ser positivo.")
    if (morphology_model is None) != (class_mapping is None):
        raise ValueError("El modelo morfológico y su mapeo de clases deben proporcionarse juntos.")
    if max_images is not None and max_images <= 0:
        raise ValueError("--limit debe ser positivo.")
    inventory_path = project_root / pseudo.get("inventory_manifest", "manifests/dataset_inventory.csv")
    inventory_rows = read_csv(inventory_path)
    approved_training = (
        _load_approved_training_images(training_manifest, input_root, inventory_rows)
        if training_manifest is not None
        else None
    )
    exclude_manifest = project_root / pseudo.get("exclude_test_manifest", "splits/test.csv")
    manifest_paths = [exclude_manifest, *extra_exclusion_manifests]
    excluded_paths, excluded_hashes, excluded_videos, warnings = _read_exclusions(
        inventory_path if inventory_path.is_file() else None,
        manifest_paths,
        bool(pseudo.get("exclude_historical_pilot_related", True)),
        relative_roots=(input_root, project_root),
        inventory_excluded_splits=pseudo.get("exclude_inventory_splits", ["val", "test"]),
    )

    discovered_image_paths = image_files(input_root)
    if not discovered_image_paths:
        raise RuntimeError(f"No se encontraron imágenes en {input_root}")
    image_paths = discovered_image_paths
    if approved_training is not None:
        image_paths = [path for path in discovered_image_paths if str(path.resolve(strict=False)) in approved_training]
        if len(image_paths) != len(approved_training):
            missing = sorted(set(approved_training) - {str(path.resolve(strict=False)) for path in image_paths})
            raise ValueError(f"{len(missing)} imágenes del allow-list no se descubrieron bajo Dataset B: {missing[:3]}")
    model_names = _class_names(getattr(teacher, "names", {}))
    configured_names = {int(k): str(v) for k, v in config["project"]["classes"].items()}
    if model_names != configured_names:
        raise ValueError(f"Clases del Teacher {model_names} no coinciden con config {configured_names}.")

    source_model_hash = sha256_file(source_model)
    morphology_value = paths.get("morphological")
    morphology_model_path = Path(morphology_value) if morphology_model is not None and morphology_value else None
    morphology_model_hash = (
        sha256_file(morphology_model_path)
        if morphology_model_path is not None and morphology_model_path.is_file()
        else ""
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    label_root = output_dir / "labels"
    label_root.mkdir(parents=True, exist_ok=True)
    metadata_rows: list[dict[str, str]] = []
    image_rows: list[dict[str, str]] = []
    skip_counts: Counter[str] = Counter()

    eligible = []
    for image_path in image_paths:
        canonical = str(image_path.resolve(strict=False))
        context = _inventory_by_path(image_path, inventory_rows)
        if canonical in excluded_paths:
            skip_counts["excluded_test_path"] += 1
            continue
        if context and context.get("historical_pilot_related", "").lower() == "true":
            skip_counts["historical_pilot_path"] += 1
            continue
        # Re-hash inputs instead of trusting a potentially stale inventory manifest.
        digest = sha256_file(image_path)
        if digest in excluded_hashes:
            skip_counts["excluded_test_or_pilot_hash"] += 1
            continue
        video_id = context.get("video_id", "") if context else ""
        if video_id and video_id in excluded_videos:
            skip_counts["excluded_test_video"] += 1
            continue
        eligible.append((image_path, context, digest))
        if max_images is not None and len(eligible) >= max_images:
            break

    if approved_training is not None and max_images is None:
        eligible_paths = {str(image_path.resolve(strict=False)) for image_path, _, _ in eligible}
        if eligible_paths != set(approved_training):
            raise ValueError(
                "Una exclusión omitió imágenes del allow-list; no se generarán pseudoetiquetas parcialmente. "
                f"omitidas={sorted(set(approved_training) - eligible_paths)[:3]}"
            )

    label_relatives = [image_path.relative_to(input_root).with_suffix(".txt") for image_path, _, _ in eligible]
    if len(label_relatives) != len(set(label_relatives)):
        raise ValueError("Hay imágenes con el mismo path de etiqueta YOLO tras cambiar la extensión a .txt.")

    for image_path, context, image_digest in eligible:
        relative = image_path.relative_to(input_root)
        relative_key = relative.as_posix()
        image_id = stable_image_id(relative_key)
        label_path = output_label_path(output_dir, relative)
        split, split_source = _split_metadata(context)
        video_id = context.get("video_id", "") if context else ""
        prediction_args = dict(
            source=str(image_path),
            conf=confidence_threshold,
            iou=nms_iou,
            max_det=max_detections,
            imgsz=image_size,
            verbose=False,
        )
        if device is not None:
            prediction_args["device"] = device
        results = teacher.predict(**prediction_args)
        result = results[0]
        orig_height, orig_width = map(int, result.orig_shape)
        raw_detections = _read_teacher_detections(result, orig_width, orig_height)
        yolo_labels: list[dict[str, Any]] = []
        invalid_count = 0
        for detection_index, detection in enumerate(raw_detections):
            class_id = detection["class_id"]
            if class_id not in model_names:
                raise ValueError(f"Predicción con class_id={class_id} fuera de names del Teacher.")
            box = detection["box"]
            features = None
            score = None
            morph_status = "model_not_loaded"
            if morphology_model is not None and class_mapping is not None:
                features, score = score_morphology(
                    morphology_model, class_mapping, class_id, width=box[2], height=box[3]
                )
                morph_status = "scored_not_thresholded"
            yolo_labels.append({"class_id": class_id, "box": box})
            metadata_rows.append(make_detection_row(
                image_id=image_id,
                detection_index=detection_index,
                video_id=video_id,
                class_id=class_id,
                class_name=model_names[class_id],
                box=box,
                confidence=detection["confidence"],
                morphology_features=features,
                morphology_score=score,
                morphology_status=morph_status,
                source_model=str(source_model),
                source_model_sha256=source_model_hash,
                morphology_model=str(morphology_model_path) if morphology_model_path else "",
                morphology_model_sha256=morphology_model_hash,
                image_sha256=image_digest,
                source_image=str(image_path.resolve()),
                source_relative_path=relative_key,
                label_path=str(label_path.relative_to(output_dir)),
                split=split,
                split_source=split_source,
                confidence_threshold=confidence_threshold,
                nms_iou=nms_iou,
                max_detections=max_detections,
                morphology_tau_reference=float(pseudo["morphology_tau"]) if "morphology_tau" in pseudo else None,
            ))
        written_count = write_label_file(label_path, yolo_labels)
        image_rows.append({
            "image_id": image_id,
            "video_id": video_id,
            "source_image": str(image_path.resolve()),
            "source_relative_path": relative_key,
            "image_sha256": image_digest,
            "label_path": str(label_path.relative_to(output_dir)),
            "detection_count": str(len(raw_detections)),
            "valid_detection_count": str(written_count),
            "invalid_detection_count": str(invalid_count),
            "status": "no_detections" if not raw_detections else "labels_written",
            "split": split,
            "split_source": split_source,
        })

    metadata_filename = Path(pseudo.get("audit_file", "pseudo_labels_audit.csv")).name
    metadata_file = output_dir / metadata_filename
    image_manifest_file = output_dir / Path(pseudo.get("image_manifest", "images.csv")).name
    with metadata_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(metadata_rows)
    with image_manifest_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=IMAGE_FIELDS)
        writer.writeheader()
        writer.writerows(image_rows)

    class_summary: dict[str, dict[str, Any]] = {}
    for class_id, class_name in sorted(model_names.items()):
        detections = [row for row in metadata_rows if int(row["class_id"]) == class_id]
        scores = [float(row["morphological_score"]) for row in detections if row["morphological_score"]]
        confidences = [float(row["teacher_confidence"]) for row in detections]
        class_summary[str(class_id)] = {
            "class_name": class_name,
            "detections": len(detections),
            "mean_teacher_confidence": statistics.mean(confidences) if confidences else None,
            "morphology_scores_available": len(scores),
            "mean_morphological_score": statistics.mean(scores) if scores else None,
        }
    summary = {
        "python_version": platform.python_version(),
        "ultralytics_version": _distribution_version("ultralytics"),
        "torch_version": _distribution_version("torch"),
        "input_root": str(input_root),
        "source_model": str(source_model),
        "source_model_sha256": source_model_hash,
        "morphology_model": str(morphology_model_path) if morphology_model_path else None,
        "morphology_model_sha256": morphology_model_hash or None,
        "morphology_model_metadata": metadata,
        "images_discovered": len(discovered_image_paths),
        "approved_training_manifest": str(training_manifest.resolve()) if training_manifest else None,
        "approved_training_images": len(approved_training) if approved_training is not None else None,
        "images_excluded": dict(skip_counts),
        "images_processed": len(image_rows),
        "images_without_detections": sum(row["status"] == "no_detections" for row in image_rows),
        "detections": len(metadata_rows),
        "confidence_threshold": confidence_threshold,
        "nms_iou": nms_iou,
        "max_detections": max_detections,
        "morphology_tau_reference": pseudo.get("morphology_tau"),
        "image_size": image_size,
        "morphology_threshold_applied": False,
        "class_summary": class_summary,
        "warnings": warnings,
        "metadata_csv": metadata_file.name,
        "image_manifest_csv": image_manifest_file.name,
        "label_directory": "labels/",
        "source_images_copied": False,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def _distribution_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Máximo de imágenes; para smoke test usar --limit 5.")
    parser.add_argument("--train-manifest", type=Path, default=None,
                        help="Allow-list CSV completo de imágenes legacy_train; obligatorio para generación completa.")
    parser.add_argument("--device", default=None, help="Dispositivo Ultralytics (p. ej. 0); por defecto elige Ultralytics.")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[],
                        help="Manifiesto adicional con filas split=test; puede repetirse.")
    args = parser.parse_args()
    if args.limit is None and args.train_manifest is None:
        parser.error("La generación completa requiere --train-manifest explícito; no se procesará Dataset B por descubrimiento.")
    if args.device == "cpu" and args.limit is not None and args.limit > 5:
        parser.error("Un smoke test CPU limitado admite --limit entre 1 y 5; quite --limit para usar el allow-list completo.")
    config = load_config(args.config)
    project_root = args.config.resolve().parent
    model_path = Path(config["models"]["teacher_best"])
    morphology_path = Path(config["models"]["morphological"])
    morphology_metadata_path = Path(config["models"]["morphological_metadata"])
    configured_output = project_root / config["pseudolabel_generation"]["output_dir"]
    requested_output = args.output_dir or configured_output
    output_dir = requested_output if requested_output.is_absolute() else project_root / requested_output
    results_root = (project_root / "results").resolve()
    output_dir = output_dir.resolve()
    if output_dir == results_root or not output_dir.is_relative_to(results_root):
        parser.error(f"La salida debe ser un subdirectorio de {results_root}; se recibió {output_dir}.")

    if not model_path.is_file():
        raise FileNotFoundError(f"No existe Teacher configurado: {model_path}")
    results_root = project_root / "results"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(results_root / "ultralytics_config"))
    os.environ.setdefault("MPLCONFIGDIR", str(results_root / "matplotlib_config"))
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("La generación real requiere Ultralytics y PyTorch en el entorno GPU remoto.") from exc
    teacher = YOLO(str(model_path))
    morphology_model, class_mapping, metadata = load_morphology_model(
        morphology_path,
        morphology_metadata_path,
        getattr(teacher, "names", None),
    )
    summary = generate(
        config=config,
        project_root=project_root,
        teacher=teacher,
        morphology_model=morphology_model,
        class_mapping=class_mapping,
        metadata=metadata,
        output_dir=output_dir,
        max_images=args.limit,
        training_manifest=(args.train_manifest if args.train_manifest is None or args.train_manifest.is_absolute()
                           else project_root / args.train_manifest),
        extra_exclusion_manifests=args.exclude_manifest,
        device=args.device,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

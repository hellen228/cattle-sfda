"""Validate generated metadata/YOLO labels and verify source-image integrity."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from src.audit_utils import load_config, read_csv, sha256_file
from src.generate_pseudolabels import IMAGE_FIELDS, METADATA_FIELDS, _read_exclusions


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    """Compact, deterministic descriptive statistics for score columns."""
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "mean": None, "p75": None, "max": None}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return ordered[lower]
        return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)

    return {
        "count": len(ordered), "min": ordered[0], "p25": percentile(0.25),
        "median": percentile(0.5), "mean": statistics.fmean(ordered),
        "p75": percentile(0.75), "max": ordered[-1],
    }


def _safe_output_path(output_root: Path, relative: str) -> Path:
    candidate = (output_root / relative).resolve()
    root = output_root.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Ruta de resultado fuera de la salida: {relative}")
    return candidate


def validate_results(
    output_dir: Path,
    *,
    excluded_paths: Iterable[str] = (),
    excluded_hashes: Iterable[str] = (),
    excluded_videos: Iterable[str] = (),
    verify_source_hashes: bool = True,
) -> dict:
    """Return a report; ``valid`` is false if any integrity check fails."""
    output_dir = output_dir.resolve()
    metadata_file = output_dir / "pseudo_labels_audit.csv"
    images_file = output_dir / "images.csv"
    summary_file = output_dir / "summary.json"
    errors: list[str] = []
    if not metadata_file.is_file() or not images_file.is_file():
        return {"valid": False, "errors": ["Faltan pseudo_labels_audit.csv o images.csv."], "checks": {}}

    with metadata_file.open(newline="", encoding="utf-8") as stream:
        metadata_reader = csv.DictReader(stream)
        metadata_fields = set(metadata_reader.fieldnames or [])
        metadata_rows = list(metadata_reader)
    with images_file.open(newline="", encoding="utf-8") as stream:
        image_reader = csv.DictReader(stream)
        image_fields = set(image_reader.fieldnames or [])
        image_rows = list(image_reader)
    if not set(METADATA_FIELDS).issubset(metadata_fields):
        errors.append(f"Faltan columnas de metadatos: {sorted(set(METADATA_FIELDS) - metadata_fields)}")
    if not set(IMAGE_FIELDS).issubset(image_fields):
        errors.append(f"Faltan columnas de images.csv: {sorted(set(IMAGE_FIELDS) - image_fields)}")
    generation_summary = {}
    if not summary_file.is_file():
        errors.append("Falta summary.json del generador.")
    else:
        try:
            generation_summary = json.loads(summary_file.read_text(encoding="utf-8"))
            if generation_summary.get("morphology_threshold_applied") is not False:
                errors.append("summary.json indica filtrado morfológico aplicado.")
            if generation_summary.get("images_processed") != len(image_rows):
                errors.append("images_processed de summary.json no coincide con images.csv.")
            if generation_summary.get("source_images_copied") is not False:
                errors.append("summary.json no confirma source_images_copied=false.")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"summary.json no se pudo leer: {exc}")

    image_by_id: dict[str, dict[str, str]] = {}
    for index, row in enumerate(image_rows, start=2):
        image_id = row.get("image_id", "")
        if not image_id:
            errors.append(f"images.csv:{index}: image_id vacío.")
        elif image_id in image_by_id:
            errors.append(f"images.csv:{index}: image_id repetido: {image_id}.")
        else:
            image_by_id[image_id] = row

    detection_ids: set[str] = set()
    by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    class_counts: Counter[str] = Counter()
    confidences: list[float] = []
    morphology_scores: list[float] = []
    for index, row in enumerate(metadata_rows, start=2):
        detection_id = row.get("detection_id", "")
        image_id = row.get("image_id", "")
        if not detection_id or detection_id in detection_ids:
            errors.append(f"pseudo_labels_audit.csv:{index}: detection_id vacío o repetido: {detection_id!r}.")
        detection_ids.add(detection_id)
        if not image_id or image_id not in image_by_id:
            errors.append(f"pseudo_labels_audit.csv:{index}: image_id sin fila en images.csv: {image_id!r}.")
        by_image[image_id].append(row)
        class_counts[row.get("class_id", "")] += 1
        if not detection_id.startswith(f"{image_id}:det"):
            errors.append(f"pseudo_labels_audit.csv:{index}: detection_id no pertenece a image_id {image_id}.")
        try:
            confidence = float(row["teacher_confidence"])
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError
            confidences.append(confidence)
        except (KeyError, ValueError):
            errors.append(f"pseudo_labels_audit.csv:{index}: teacher_confidence no es una probabilidad válida.")
        score_text = row.get("morphological_score", "")
        if score_text:
            try:
                score = float(score_text)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError
                morphology_scores.append(score)
            except ValueError:
                errors.append(f"pseudo_labels_audit.csv:{index}: morphological_score fuera de [0,1].")
        try:
            box = tuple(float(row[key]) for key in ("x_center", "y_center", "width", "height"))
            xc, yc, width, height = box
            if not all(math.isfinite(value) for value in box):
                raise ValueError
            if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError
            if xc - width / 2 < -1e-6 or yc - height / 2 < -1e-6 or xc + width / 2 > 1 + 1e-6 or yc + height / 2 > 1 + 1e-6:
                raise ValueError
        except (KeyError, ValueError):
            errors.append(f"pseudo_labels_audit.csv:{index}: caja no válida/normalizada.")
        if row.get("morphology_threshold_applied", "").lower() != "false":
            errors.append(f"pseudo_labels_audit.csv:{index}: se esperaba no aplicar umbral morfológico.")
        if row.get("split", "").lower().startswith("test"):
            errors.append(f"pseudo_labels_audit.csv:{index}: fila de test aparece en salida de pseudoetiquetas.")

    excluded_path_set = {str(Path(path).resolve(strict=False)) for path in excluded_paths}
    excluded_hash_set = set(excluded_hashes)
    excluded_video_set = set(excluded_videos)
    label_paths_seen: set[str] = set()
    processed_paths: set[str] = set()
    no_detection_images = 0
    images_with_lying_down = 0
    split_counts: Counter[str] = Counter()
    for image_id, row in image_by_id.items():
        split_counts[row.get("split", "")] += 1
        if any(detection.get("class_id") == "1" for detection in by_image.get(image_id, [])):
            images_with_lying_down += 1
        source_text = row.get("source_image", "")
        source_path = Path(source_text) if source_text else None
        label_text = row.get("label_path", "")
        try:
            label_path = _safe_output_path(output_dir, label_text)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        canonical_label = str(label_path)
        if canonical_label in label_paths_seen:
            errors.append(f"Dos imágenes apuntan al mismo archivo de etiqueta: {label_text}")
        label_paths_seen.add(canonical_label)
        if not label_path.is_file():
            errors.append(f"Falta el archivo de etiqueta: {label_path}")
            continue
        lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = by_image.get(image_id, [])
        if row.get("status") == "no_detections":
            no_detection_images += 1
            if rows or lines:
                errors.append(f"{image_id}: status=no_detections pero hay detecciones/etiquetas.")
        if len(lines) != len(rows):
            errors.append(f"{image_id}: {len(rows)} filas CSV no coincide con {len(lines)} líneas YOLO.")
        try:
            count = int(row.get("detection_count", "-1"))
            valid_count = int(row.get("valid_detection_count", "-1"))
            if count != len(rows) or valid_count != len(lines):
                errors.append(f"{image_id}: conteos de images.csv no coinciden con CSV/labels.")
        except ValueError:
            errors.append(f"{image_id}: conteos no enteros en images.csv.")
        ordered_rows = sorted(rows, key=lambda item: item.get("detection_id", ""))
        for line_index, (line, detection) in enumerate(zip(lines, ordered_rows), start=1):
            tokens = line.split()
            if len(tokens) != 5:
                errors.append(f"{label_path}:{line_index}: se esperan 5 campos YOLO.")
                continue
            try:
                label_class = int(tokens[0])
                label_box = [float(value) for value in tokens[1:]]
                csv_class = int(detection["class_id"])
                csv_box = [float(detection[key]) for key in ("x_center", "y_center", "width", "height")]
                if label_class != csv_class or any(abs(a - b) > 5.1e-9 for a, b in zip(label_box, csv_box)):
                    errors.append(f"{label_path}:{line_index}: etiqueta YOLO no coincide con la fila CSV.")
            except (KeyError, ValueError):
                errors.append(f"{label_path}:{line_index}: valores YOLO/CSV no válidos.")

        if not source_path or not source_path.is_file():
            errors.append(f"{image_id}: imagen fuente ausente: {source_text}")
        else:
            canonical_source = str(source_path.resolve())
            processed_paths.add(canonical_source)
            if canonical_source in excluded_path_set:
                errors.append(f"Imagen reservada para evaluación incluida: {canonical_source}")
            if row.get("video_id", "") and row["video_id"] in excluded_video_set:
                errors.append(f"Video reservado para evaluación incluido: {row['video_id']}")
            if verify_source_hashes:
                current_hash = sha256_file(source_path)
                if current_hash != row.get("image_sha256", ""):
                    errors.append(f"La imagen fuente cambió desde la generación: {canonical_source}")
                if current_hash in excluded_hash_set:
                    errors.append(f"Hash de imagen reservado para evaluación incluido: {canonical_source}")

    labels_root = output_dir / "labels"
    if labels_root.is_dir():
        actual_labels = {str(path.resolve()) for path in labels_root.rglob("*.txt") if path.is_file()}
        orphan_labels = actual_labels - label_paths_seen
        if orphan_labels:
            errors.append(f"Hay {len(orphan_labels)} archivos de etiqueta sin fila en images.csv.")

    return {
        "valid": not errors,
        "images": len(image_by_id),
        "detections": len(metadata_rows),
        "unique_image_ids": len(image_by_id),
        "unique_detection_ids": len(detection_ids),
        "images_without_detections": no_detection_images,
        "class_counts": dict(sorted(class_counts.items())),
        "images_with_lying_down": images_with_lying_down,
        "split_counts": dict(sorted(split_counts.items())),
        "teacher_confidence_distribution": _distribution(confidences),
        "morphological_score_distribution": _distribution(morphology_scores),
        "source_images_hash_checked": len(processed_paths) if verify_source_hashes else 0,
        "generation_summary": generation_summary,
        "errors": errors,
        "checks": {
            "ids_unique": len(image_by_id) == len(image_rows) and len(detection_ids) == len(metadata_rows),
            "coordinates_normalized": not any("caja no válida" in error for error in errors),
            "probabilities_valid": not any("probabilidad" in error or "morphological_score" in error for error in errors),
            "csv_matches_yolo_labels": not any("no coincide" in error for error in errors),
            "source_images_unchanged": not any("cambió desde" in error for error in errors),
            "evaluation_excluded": not any("reservada para evaluación" in error or "reservado para evaluación" in error for error in errors),
        },
    }


def validate_against_training_manifest(output_dir: Path, train_manifest: Path) -> dict:
    """Require output rows to equal the approved train allow-list by path and hash."""
    errors: list[str] = []
    expected: dict[str, str] = {}
    with train_manifest.open(newline="", encoding="utf-8-sig") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            source = (row.get("source_image") or row.get("image_path") or "").strip()
            digest = (row.get("image_sha256") or row.get("sha256") or "").strip().lower()
            split = (row.get("split") or "").strip().lower()
            if not source or not digest or split not in {"train", "legacy_train"}:
                errors.append(f"{train_manifest}:{line}: fila no es una imagen train con ruta y hash.")
                continue
            canonical = str(Path(source).resolve(strict=False))
            if canonical in expected:
                errors.append(f"{train_manifest}:{line}: ruta duplicada {canonical}.")
            expected[canonical] = digest

    images_file = output_dir / "images.csv"
    actual: dict[str, str] = {}
    if images_file.is_file():
        with images_file.open(newline="", encoding="utf-8-sig") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                source = (row.get("source_image") or "").strip()
                canonical = str(Path(source).resolve(strict=False)) if source else ""
                digest = (row.get("image_sha256") or "").strip().lower()
                split = (row.get("split") or "").strip().lower()
                if split not in {"train", "legacy_train"}:
                    errors.append(f"images.csv:{line}: split no train ({split!r}).")
                if not canonical or canonical in actual:
                    errors.append(f"images.csv:{line}: ruta de imagen vacía o duplicada.")
                actual[canonical] = digest

    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(path for path in set(expected) & set(actual) if expected[path] != actual[path])
    if missing:
        errors.append(f"Faltan {len(missing)} imágenes aprobadas; ejemplo: {missing[:2]}.")
    if extra:
        errors.append(f"Hay {len(extra)} imágenes fuera del allow-list; ejemplo: {extra[:2]}.")
    if changed:
        errors.append(f"Hay {len(changed)} hashes distintos del allow-list; ejemplo: {changed[:2]}.")
    return {
        "valid": not errors and len(expected) == 369 and len(actual) == 369,
        "expected_train_images": len(expected),
        "actual_images": len(actual),
        "missing": len(missing), "extra": len(extra), "hash_mismatch": len(changed),
        "errors": errors + ([] if len(expected) == 369 else [f"Se esperaban 369 filas train; manifiesto tiene {len(expected)}."]),
    }


def validate_moral_dataset_compatibility(output_dir: Path, train_manifest: Path, *, imgsz: int = 640) -> dict:
    """Instantiate the MORAL dataset and exercise formatting/collation on real rows."""
    import torch
    from ultralytics.utils import DEFAULT_CFG

    from src.moral.dataset import MoralYOLODataset

    with train_manifest.open(newline="", encoding="utf-8-sig") as stream:
        image_paths = [
            str(Path(row.get("source_image") or row.get("image_path")).resolve(strict=True))
            for row in csv.DictReader(stream)
        ]
    # Ultralytics treats every list item as either a directory or an image-list
    # file. Supply one temporary image-list file rather than individual JPGs.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt") as image_list:
        image_list.write("\n".join(image_paths) + "\n")
        image_list.flush()
        dataset = MoralYOLODataset(
            img_path=image_list.name,
            imgsz=imgsz,
            cache=False,
            augment=False,
            hyp=DEFAULT_CFG,
            prefix="MORAL validation: ",
            rect=False,
            batch_size=2,
            stride=32,
            pad=0.0,
            single_cls=False,
            classes=None,
            fraction=1.0,
            data={"nc": 2, "names": {0: "stand", 1: "lying_down"}, "channels": 3},
            metadata_csv=output_dir / "pseudo_labels_audit.csv",
            images_csv=output_dir / "images.csv",
            weight_mode="combined",
            alpha=1.0,
            beta=1.0,
            w_min=0.05,
            verify_image_hashes=True,
        )
    if len(dataset) != 369:
        raise ValueError(f"MoralYOLODataset devolvió {len(dataset)} imágenes; se esperaban 369.")
    first = dataset[0]
    last = dataset[len(dataset) - 1]
    samples = [first, last] if len(dataset) > 1 else [first]
    batch = dataset.collate_fn(samples)
    instance_count = int(batch["cls"].shape[0])
    if batch["pseudo_weight"].numel() != instance_count:
        raise ValueError("pseudo_weight no coincide con cls tras MoralYOLODataset/collate.")
    weights = batch["pseudo_weight"].float()
    if not torch.isfinite(weights).all() or (weights <= 0).any() or (weights > 1).any():
        raise ValueError("MoralYOLODataset produjo pesos fuera de (0,1].")
    return {
        "compatible": True,
        "dataset_class": type(dataset).__name__,
        "images_loaded": len(dataset),
        "real_samples_formatted_and_collated": len(samples),
        "instances_in_checked_samples": instance_count,
        "weight_alignment": True,
        "weight_range_valid": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, default=None,
                        help="Allow-list train aprobado; en fase 5 exige coincidencia exacta de 369 imágenes.")
    parser.add_argument("--report-path", type=Path, default=None,
                        help="Ruta del JSON; por defecto output-dir/validation.json. No sobrescribe archivos.")
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    args = parser.parse_args()
    project_root = args.config.resolve().parent
    output_dir = args.output_dir if args.output_dir.is_absolute() else project_root / args.output_dir
    output_dir = output_dir.resolve()
    results_root = (project_root / "results").resolve()
    if output_dir == results_root or not output_dir.is_relative_to(results_root):
        parser.error(f"La salida debe estar dentro de {results_root}.")
    config = load_config(args.config)
    pseudo = config["pseudolabel_generation"]
    input_root = Path(config["data"]["dataset_b"]["root"])
    inventory_path = project_root / pseudo.get("inventory_manifest", "manifests/dataset_inventory.csv")
    test_manifest = project_root / pseudo.get("exclude_test_manifest", "splits/test.csv")
    excluded_paths, excluded_hashes, excluded_videos, warnings = _read_exclusions(
        inventory_path if inventory_path.is_file() else None,
        [test_manifest, *args.exclude_manifest],
        bool(pseudo.get("exclude_historical_pilot_related", True)),
        relative_roots=(input_root, project_root),
        inventory_excluded_splits=pseudo.get("exclude_inventory_splits", ["val", "test"]),
    )
    report = validate_results(
        output_dir,
        excluded_paths=excluded_paths,
        excluded_hashes=excluded_hashes,
        excluded_videos=excluded_videos,
    )
    report["warnings"] = warnings
    if args.train_manifest is not None:
        train_manifest = args.train_manifest
        if not train_manifest.is_absolute():
            train_manifest = project_root / train_manifest
        allowlist_report = validate_against_training_manifest(output_dir, train_manifest)
        report["approved_train_manifest"] = allowlist_report
        if not allowlist_report["valid"]:
            report["valid"] = False
            report["errors"].extend(allowlist_report["errors"])
        else:
            try:
                moral_report = validate_moral_dataset_compatibility(output_dir, train_manifest)
                report["moral_dataset_compatibility"] = moral_report
            except Exception as exc:
                report["moral_dataset_compatibility"] = {
                    "compatible": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                report["valid"] = False
                report["errors"].append(f"MoralYOLODataset incompatibility: {type(exc).__name__}: {exc}")
    report_path = args.report_path or (output_dir / "validation.json")
    if not report_path.is_absolute():
        report_path = project_root / report_path
    if report_path.exists():
        raise FileExistsError(f"Se rehúsa sobrescribir el informe existente: {report_path}")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

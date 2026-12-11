"""Verify an extracted training bundle and write local, path-remapped runtime files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import yaml

from src.prepare_training_bundle import verify_extracted_bundle
from src.training_profiles import profile, verify_version

EXPERIMENTS = ("E1", "E3", "E4")
EXPECTED_IMAGE_COUNT = 369
EXPECTED_DETECTION_COUNT = 6878
EXPECTED_CLASSES = {"stand": 6842, "lying_down": 36}


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV sin cabecera: {path}")
        return list(reader.fieldnames), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_bundle_semantics(bundle_root: Path, dataset_version: str = "B0",
                             experiment_group: str | None = None, project_root: Path | None = None) -> dict[str, Any]:
    verified = verify_extracted_bundle(bundle_root)
    selected = profile(dataset_version, experiment_group)
    if verified["dataset_version"] != dataset_version:
        raise ValueError("El bundle no corresponde a la versión solicitada.")
    detection_count = EXPECTED_DETECTION_COUNT if dataset_version == "B0" else selected["detections"]
    expected_classes = EXPECTED_CLASSES if dataset_version == "B0" else selected["classes"]
    root = bundle_root.resolve(strict=True)
    train_fields, train = _read_csv(root / "manifests/phase5_train.csv")
    image_fields, images = _read_csv(root / "pseudolabels/images.csv")
    audit_fields, detections = _read_csv(root / "pseudolabels/pseudo_labels_audit.csv")
    del train_fields, image_fields, audit_fields
    if (len(train) != EXPECTED_IMAGE_COUNT or len(images) != EXPECTED_IMAGE_COUNT
            or len(detections) != detection_count):
        raise ValueError(f"El bundle no contiene {EXPECTED_IMAGE_COUNT} imágenes y {EXPECTED_DETECTION_COUNT} detecciones.")
    if any(row.get("split") != "legacy_train" for row in train + images + detections):
        raise ValueError("El bundle incluye filas de split distinto a legacy_train.")
    if (len({row["image_id"] for row in images}) != EXPECTED_IMAGE_COUNT
            or len({row["detection_id"] for row in detections}) != detection_count):
        raise ValueError("IDs de imágenes/detecciones no únicos.")
    counts: dict[str, int] = {}
    for row in detections:
        counts[row["class_name"]] = counts.get(row["class_name"], 0) + 1
    if counts != expected_classes:
        raise ValueError(f"Clases no aprobadas: {counts}")
    allowed_names = {row["image_name"] for row in train}
    image_names = {Path(row["source_image"]).name for row in images}
    if allowed_names != image_names or len(allowed_names) != EXPECTED_IMAGE_COUNT:
        raise ValueError("El bundle incluye imágenes fuera de la allow-list aprobada.")
    for row in images + detections:
        relative = PurePosixPath(row["label_path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "labels":
            raise ValueError("Ruta de etiqueta fuera del bundle autorizado.")
    summary = json.loads((root / "pseudolabels/summary.json").read_text(encoding="utf-8"))
    report = json.loads((root / "pseudolabels/validation_retry.json").read_text(encoding="utf-8"))
    if (summary.get("images_processed") != EXPECTED_IMAGE_COUNT or summary.get("detections") != detection_count
            or summary.get("morphology_threshold_applied") is not False):
        raise ValueError("summary.json no pasa validación de conteos/filtrado.")
    if not (report.get("valid") is True and report.get("images") == EXPECTED_IMAGE_COUNT
            and report.get("detections") == detection_count
            and report.get("moral_dataset_compatibility", {}).get("compatible") is True):
        raise ValueError("validation_retry.json no es un informe MORAL válido.")
    if dataset_version == "B1-r2":
        version = verify_version(project_root, images, detections, dataset_version)
        if version["version_id"] != verified["version_id"]:
            raise ValueError("Bundle no corresponde al freeze aprobado del repositorio.")
    return {**verified, "class_counts": counts, "train_rows": train, "image_fields": _read_csv(root / "pseudolabels/images.csv")[0],
            "image_rows": images, "audit_fields": _read_csv(root / "pseudolabels/pseudo_labels_audit.csv")[0],
            "audit_rows": detections, "train_fields": _read_csv(root / "manifests/phase5_train.csv")[0],
            "summary": summary, "validation": report}


def _check_moral_dataset(runtime_root: Path, images_csv: Path, audit_csv: Path, image_list: Path,
                         batch_size: int) -> dict[str, Any]:
    from ultralytics.utils import DEFAULT_CFG

    from src.moral.dataset import MoralYOLODataset

    hyp = SimpleNamespace(**vars(DEFAULT_CFG))
    dataset = MoralYOLODataset(
        img_path=str(image_list), imgsz=640, cache=False, augment=False, hyp=hyp,
        prefix="runtime-preflight: ", rect=False, batch_size=batch_size, stride=32, pad=0.0,
        single_cls=False, classes=None,
        data={"nc": 2, "names": {0: "stand", 1: "lying_down"}, "channels": 3},
        metadata_csv=audit_csv, images_csv=images_csv, weight_mode="combined",
        alpha=1.0, beta=1.0, w_min=0.05,
    )
    if len(dataset) != EXPECTED_IMAGE_COUNT:
        raise ValueError(f"MoralYOLODataset cargó {len(dataset)} imágenes, se esperaban {EXPECTED_IMAGE_COUNT}.")
    first = dataset[0]
    if "pseudo_weight" not in first or first["img"].numel() == 0:
        raise ValueError("MoralYOLODataset no produjo una muestra utilizable.")
    return {"images_loaded": len(dataset), "sample_shape": list(first["img"].shape),
            "sample_detections": int(first["cls"].shape[0])}


def prepare_runtime(project_root: Path, bundle_root: Path, *, runtime_dir: Path | None = None,
                    batch_size: int = 16, check_only: bool = False,
                    dataset_version: str = "B0", experiment_group: str | None = None) -> dict[str, Any]:
    project_root = project_root.expanduser().resolve(strict=True)
    bundle_root = bundle_root.expanduser().resolve(strict=True)
    if batch_size < 1:
        raise ValueError("batch_size debe ser >= 1.")
    selected = profile(dataset_version, experiment_group)
    experiments = selected["experiments"]
    detection_count = EXPECTED_DETECTION_COUNT if dataset_version == "B0" else selected["detections"]
    expected_classes = EXPECTED_CLASSES if dataset_version == "B0" else selected["classes"]
    verified = _verify_bundle_semantics(bundle_root, dataset_version, experiment_group, project_root)
    runtime_root = runtime_dir or (project_root / selected["runtime"])
    if not runtime_root.is_absolute():
        runtime_root = project_root / runtime_root
    runtime_root = runtime_root.absolute()
    if runtime_root.exists():
        raise FileExistsError(f"No se sobrescribirá runtime existente: {runtime_root}")

    images_root = bundle_root / "images"
    teacher = (bundle_root / "models/teacher.pt").resolve(strict=True)
    source_pseudo = bundle_root / "pseudolabels"
    output_pseudo = runtime_root / "pseudolabels"
    output_configs = runtime_root / "configs/phase5"
    output_datasets = runtime_root / "configs/datasets"
    output_root = project_root / selected["runs"]
    images_csv = output_pseudo / "images.csv"
    audit_csv = output_pseudo / "pseudo_labels_audit.csv"
    train_manifest = runtime_root / "phase5_train.csv"
    train_list = runtime_root / "phase5_train_images.txt"
    data_yaml = output_datasets / "dataset_b_phase5_moral.yaml"

    # Check all semantic and dataset paths before creating any runtime output.
    for row in verified["train_rows"]:
        image = (images_root / row["image_name"]).resolve(strict=True)
        if not image.is_relative_to(images_root.resolve()):
            raise ValueError(f"Imagen fuera del bundle: {image}")
        if _sha256(image) != row["image_sha256"].lower():
            raise ValueError(f"SHA-256 de imagen incorrecto: {row['image_name']}")
    if check_only:
        return {"status": "ready", "project_root": str(project_root), "bundle_root": str(bundle_root),
                "runtime_root": str(runtime_root), "batch_size": batch_size, "would_write": False,
        "dataset_version": dataset_version, "experiment_group": selected["group"],
        "images": EXPECTED_IMAGE_COUNT, "detections": detection_count, "teacher_sha256": verified["teacher_sha256"]}

    output_pseudo.mkdir(parents=True)
    (output_pseudo / "labels").mkdir()
    output_configs.mkdir(parents=True)
    output_datasets.mkdir(parents=True)
    # Data stays in the extracted bundle: only small CSV/config/list copies are created.
    image_rows = [dict(row) for row in verified["image_rows"]]
    for row in image_rows:
        img = (images_root / Path(row["source_image"]).name).resolve(strict=True)
        row["source_image"] = str(img)
    audit_rows = [dict(row) for row in verified["audit_rows"]]
    for row in audit_rows:
        row["source_image"] = str((images_root / Path(row["source_image"]).name).resolve(strict=True))
        row["label_path"] = PurePosixPath(row["label_path"]).as_posix()
        row["source_model"] = str(teacher)
        row["morphology_model"] = "precomputed-score-only; model not bundled"
    train_rows = [dict(row) for row in verified["train_rows"]]
    for row in train_rows:
        row["source_image"] = str((images_root / row["image_name"]).resolve(strict=True))
        # Historical paths are audit metadata only; do not point at absent files.
        for key in ("historical_unfiltered_pseudo_label", "historical_filtered_pseudo_label"):
            if row.get(key):
                row[key] = f"historical-not-bundled/{Path(row[key]).name}"

    _write_csv(images_csv, verified["image_fields"], image_rows)
    _write_csv(audit_csv, verified["audit_fields"], audit_rows)
    _write_csv(train_manifest, verified["train_fields"], train_rows)
    for relative_label in sorted({row["label_path"] for row in verified["image_rows"]}):
        source_label = (source_pseudo / relative_label).resolve(strict=True)
        destination_label = output_pseudo / relative_label
        destination_label.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_label, destination_label)
    # Preserve names and data hashes in list order from the approved manifest.
    train_list.write_text("".join(str((images_root / row["image_name"]).resolve(strict=True)) + "\n"
                                  for row in verified["train_rows"]), encoding="utf-8")
    shutil.copyfile(source_pseudo / "summary.json", output_pseudo / "summary.json")
    shutil.copyfile(source_pseudo / "validation_retry.json", output_pseudo / "validation_retry.json")

    data_yaml.write_text(yaml.safe_dump({
        "path": str(images_root.resolve()), "train": str(train_list.resolve()),
        # Validation is explicitly disabled by the shared experiment protocol.
        "val": str(train_list.resolve()), "names": {0: "stand", 1: "lying_down"},
    }, sort_keys=False, allow_unicode=True), encoding="utf-8")

    common_source = yaml.safe_load((project_root / selected["configs"] / "common.yaml").read_text(encoding="utf-8"))
    common_source["initialization"]["checkpoint"] = str(teacher)
    common_source["batch"] = int(batch_size)
    common_source["output_root"] = str(output_root.resolve())
    common_source["runtime"] = {
        "bundle_root": str(bundle_root), "batch_size": int(batch_size),
        "experiments": list(experiments), "lock_file": str((runtime_root / "experiment_lock.json").resolve()),
    }
    (output_configs / "common.yaml").write_text(yaml.safe_dump(common_source, sort_keys=False, allow_unicode=True), encoding="utf-8")
    for experiment_id in experiments:
        experiment = yaml.safe_load((project_root / selected["configs"] / f"{experiment_id}.yaml").read_text(encoding="utf-8"))
        experiment["initialization"] = str(teacher)
        experiment["data"] = str(data_yaml.resolve())
        experiment["train_manifest"] = str(train_manifest.resolve())
        experiment["enriched_pseudolabel_images_csv"] = str(images_csv.resolve())
        experiment["enriched_pseudolabel_audit_csv"] = str(audit_csv.resolve())
        experiment["common_config"] = str((output_configs / "common.yaml").resolve())
        (output_configs / f"{experiment_id}.yaml").write_text(yaml.safe_dump(experiment, sort_keys=False, allow_unicode=True), encoding="utf-8")

    lock = {
        "schema": "phase5-e1-e3-e4-batch-lock-v1" if dataset_version == "B0" else "training-dataset-group-batch-lock-v2", "batch_size": int(batch_size),
        "dataset_version": dataset_version, "experiment_group": selected["group"], "version_id": verified["version_id"],
        "experiments": list(experiments), "started_experiments": [],
        "teacher_sha256": verified["teacher_sha256"], "bundle_manifest_sha256": _sha256(bundle_root / "integrity_manifest.json"),
        "protocol_version": common_source["protocol_version"],
        "common_config_sha256": _sha256(output_configs / "common.yaml"),
        "experiment_config_sha256": {key: _sha256(output_configs / f"{key}.yaml") for key in experiments},
    }
    (runtime_root / "experiment_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    moral_check = _check_moral_dataset(runtime_root, images_csv, audit_csv, train_list, batch_size)
    preflight = {"status": "ready", "images": EXPECTED_IMAGE_COUNT, "detections": detection_count, "class_counts": expected_classes,
                 "teacher_sha256": verified["teacher_sha256"], "batch_size": batch_size,
                 "moral_dataset": moral_check, "bundle_integrity": "verified"}
    (runtime_root / "preflight.json").write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
    return {"status": "ready", "runtime_root": str(runtime_root), "teacher": str(teacher),
             "images": EXPECTED_IMAGE_COUNT, "detections": detection_count,
            "batch_size": batch_size, "moral_dataset": moral_check}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--check-only", action="store_true", help="Verify inputs without writing runtime files.")
    parser.add_argument("--dataset-version", choices=("B0", "B1-r2"), default="B0")
    parser.add_argument("--experiment-group", choices=("E1-E3-E4", "E5-E6-E7"))
    args = parser.parse_args()
    result = prepare_runtime(args.project_root, args.bundle_root, runtime_dir=args.runtime_dir,
                             batch_size=args.batch_size, check_only=args.check_only,
                             dataset_version=args.dataset_version, experiment_group=args.experiment_group)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

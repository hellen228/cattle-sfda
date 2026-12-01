"""Prepare path-remapped metadata/config for remote pseudo-label inference; no images/models copied."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import yaml

from src.audit_utils import image_files, load_config, read_csv, sha256_file
from src.generate_pseudolabels import _load_approved_training_images
from src.moral.morphology import load_morphology_model

EXPECTED_SHA256 = {
    "teacher": "8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2",
    "morphology": "6fade0de49454c5b9671819025d54e54188a3e34ec8f79c0e5a9b65401d0e179",
    "morphology_metadata": "047b66058bfc64a57cf2ea02bd32e77800bb4fb2171b568389102900b9c2e73c",
}


def _write_csv_exclusive(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def prepare_runtime(
    *,
    project_root: Path,
    dataset_root: Path,
    teacher_path: Path,
    morphology_path: Path,
    morphology_metadata_path: Path,
) -> dict:
    """Verify remote mounts by inventory hashes and write remapped allow-list/config."""
    project_root = project_root.expanduser().resolve(strict=True)
    dataset_root = dataset_root.expanduser().resolve(strict=True)
    teacher_path = teacher_path.expanduser().resolve(strict=True)
    morphology_path = morphology_path.expanduser().resolve(strict=True)
    morphology_metadata_path = morphology_metadata_path.expanduser().resolve(strict=True)
    config_path = project_root / "config.yaml"
    inventory_path = project_root / "manifests/dataset_inventory.csv"
    train_path = project_root / "manifests/phase5_train.csv"
    for path in (config_path, inventory_path, train_path, teacher_path, morphology_path, morphology_metadata_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    for name, path in (
        ("teacher", teacher_path),
        ("morphology", morphology_path),
        ("morphology_metadata", morphology_metadata_path),
    ):
        actual = sha256_file(path)
        if actual != EXPECTED_SHA256[name]:
            raise ValueError(f"SHA-256 de {name} no coincide con el artefacto auditado: {actual}")

    config = load_config(config_path)
    morphology_model, class_mapping, _ = load_morphology_model(
        morphology_path,
        morphology_metadata_path,
        {int(key): value for key, value in config["project"]["classes"].items()},
    )
    if class_mapping != {0: 1, 1: 0}:
        raise ValueError(f"Mapeo de clases morfológicas inesperado: {class_mapping}")
    del morphology_model

    local_inventory = read_csv(inventory_path)
    local_train = read_csv(train_path)
    raw_rows = [row for row in local_inventory if row.get("source_set") == "dataset_b_raw"]
    if len(raw_rows) != 461 or len(local_train) != 369:
        raise ValueError(f"Conteos auditados cambiaron: raw={len(raw_rows)}, train={len(local_train)}")

    # Map by the explicit inventory filename and hash, never by video/frame heuristics.
    found = image_files(dataset_root)
    by_name: dict[str, list[Path]] = {}
    for image in found:
        by_name.setdefault(image.name, []).append(image.resolve(strict=True))
    expected_names = {row["image_name"] for row in raw_rows}
    if set(by_name) != expected_names or any(len(paths) != 1 for paths in by_name.values()):
        missing, extra = sorted(expected_names - set(by_name)), sorted(set(by_name) - expected_names)
        raise ValueError(f"Mount Dataset B no coincide con el inventario: missing={missing[:3]}, extra={extra[:3]}")

    remapped_inventory: list[dict[str, str]] = []
    raw_path_by_name: dict[str, Path] = {}
    for row in local_inventory:
        clone = dict(row)
        if row.get("source_set") == "dataset_b_raw":
            image = by_name[row["image_name"]][0]
            digest = sha256_file(image)
            if digest != row.get("sha256", ""):
                raise ValueError(f"Dataset B raw hash mismatch at remote mount: {image}")
            clone["source_root"] = str(dataset_root)
            clone["image_path"] = str(image)
            clone["size_bytes"] = str(image.stat().st_size)
            raw_path_by_name[row["image_name"]] = image
        remapped_inventory.append(clone)

    remapped_train: list[dict[str, str]] = []
    for row in local_train:
        clone = dict(row)
        image = raw_path_by_name.get(row["image_name"])
        if image is None or sha256_file(image) != row["image_sha256"]:
            raise ValueError(f"No se pudo reconciliar la ruta/hash train: {row.get('image_name')}")
        clone["source_image"] = str(image)
        remapped_train.append(clone)

    runtime_dir = project_root / "results/phase5_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_config_path = project_root / "phase5_generation.runtime.yaml"
    runtime_inventory_path = runtime_dir / "dataset_inventory.csv"
    runtime_train_path = runtime_dir / "phase5_train.csv"
    runtime_train_images_path = runtime_dir / "phase5_train_images.txt"
    runtime_val_images_path = runtime_dir / "phase5_legacy_val_images.txt"
    runtime_data_yaml_path = runtime_dir / "dataset_b_phase5_moral.yaml"
    runtime_report_path = runtime_dir / "preflight.json"
    outputs = (
        runtime_config_path, runtime_inventory_path, runtime_train_path, runtime_train_images_path,
        runtime_val_images_path, runtime_data_yaml_path, runtime_report_path,
    )
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        raise FileExistsError(f"Se rehúsa sobrescribir runtime artifacts: {existing}")

    with inventory_path.open(newline="", encoding="utf-8-sig") as stream:
        inventory_fields = csv.DictReader(stream).fieldnames
    with train_path.open(newline="", encoding="utf-8-sig") as stream:
        train_fields = csv.DictReader(stream).fieldnames
    if not inventory_fields or not train_fields:
        raise ValueError("Manifiestos auditados sin encabezados.")
    with tempfile.TemporaryDirectory(prefix="phase5-allowlist-preflight-") as temporary_directory:
        temporary_manifest = Path(temporary_directory) / "phase5_train.csv"
        _write_csv_exclusive(temporary_manifest, list(train_fields), remapped_train)
        _load_approved_training_images(temporary_manifest, dataset_root, remapped_inventory)

    # The temporary validation manifest above is the final runtime train CSV.
    config["data"]["dataset_b"]["root"] = str(dataset_root)
    config["models"]["teacher_best"] = str(teacher_path)
    config["models"]["morphological"] = str(morphology_path)
    config["models"]["morphological_metadata"] = str(morphology_metadata_path)
    config["pseudolabel_generation"]["inventory_manifest"] = str(runtime_inventory_path)
    config["pseudolabel_generation"]["exclude_test_manifest"] = str(project_root / "splits/test.csv")
    config["pseudolabel_generation"]["output_dir"] = "results/pseudolabels_moral_v0_full"

    val_rows = [row for row in raw_rows if row.get("existing_split", "").strip().lower() == "val"]
    if len(val_rows) != 92:
        raise ValueError(f"El split legacy_val del inventario cambió: se esperaban 92, se encontraron {len(val_rows)}")
    runtime_train_images = [str(raw_path_by_name[row["image_name"]]) for row in remapped_train]
    runtime_val_images = [str(raw_path_by_name[row["image_name"]]) for row in val_rows]
    runtime_data = {
        "path": str(dataset_root),
        "train": str(runtime_train_images_path),
        "val": str(runtime_val_images_path),
        "names": {0: "stand", 1: "lying_down"},
    }

    _write_csv_exclusive(runtime_inventory_path, list(inventory_fields), remapped_inventory)
    _write_csv_exclusive(runtime_train_path, list(train_fields), remapped_train)
    with runtime_train_images_path.open("x", encoding="utf-8") as stream:
        stream.write("".join(path + "\n" for path in runtime_train_images))
    with runtime_val_images_path.open("x", encoding="utf-8") as stream:
        stream.write("".join(path + "\n" for path in runtime_val_images))
    with runtime_data_yaml_path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(runtime_data, stream, sort_keys=False, allow_unicode=True)
    with runtime_config_path.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
    report = {
        "status": "ready",
        "dataset_root": str(dataset_root),
        "dataset_b_images_verified": len(found),
        "approved_train_images": len(remapped_train),
        "legacy_val_in_allowlist": sum(row.get("split") == "legacy_val" for row in remapped_train),
        "teacher": str(teacher_path),
        "teacher_sha256": EXPECTED_SHA256["teacher"],
        "morphology_model": str(morphology_path),
        "morphology_sha256": EXPECTED_SHA256["morphology"],
        "morphology_metadata": str(morphology_metadata_path),
        "morphology_metadata_sha256": EXPECTED_SHA256["morphology_metadata"],
        "runtime_config": str(runtime_config_path),
        "runtime_train_manifest": str(runtime_train_path),
        "runtime_train_image_list": str(runtime_train_images_path),
        "runtime_val_image_list": str(runtime_val_images_path),
        "runtime_moral_data_yaml": str(runtime_data_yaml_path),
        "runtime_inventory": str(runtime_inventory_path),
        "data_copied": False,
        "models_copied": False,
        "inference_run": False,
    }
    with runtime_report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset-b-root", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--morphology-model", type=Path, required=True)
    parser.add_argument("--morphology-metadata", type=Path, required=True)
    args = parser.parse_args()
    report = prepare_runtime(
        project_root=args.project_root,
        dataset_root=args.dataset_b_root,
        teacher_path=args.teacher,
        morphology_path=args.morphology_model,
        morphology_metadata_path=args.morphology_metadata,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

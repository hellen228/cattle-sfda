"""Validate, create, and verify the minimal E1/E3/E4 training ZIP.

The ZIP is written directly from approved source files; no full staging copy is
created. Source data and pseudo-labels are never modified.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from src.training_profiles import profile, verify_version

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_NAME = "cattle-sfda-training-bundle.zip"
TEACHER_SHA256 = "8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2"
MORPHOLOGY_SHA256 = "6fade0de49454c5b9671819025d54e54188a3e34ec8f79c0e5a9b65401d0e179"
MANIFEST_NAME = "integrity_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV sin cabecera: {path}")
        return list(reader.fieldnames), list(reader)


def _csv_bytes(fields: list[str], rows: list[dict[str, str]]) -> bytes:
    import io

    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def _portable_json(value: Any, old_paths: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: _portable_json(item, old_paths) for key, item in value.items()}
    if isinstance(value, list):
        return [_portable_json(item, old_paths) for item in value]
    if isinstance(value, str):
        for old, new in old_paths.items():
            if value == old:
                return new
            if value.startswith(old.rstrip("/\\") + "/"):
                suffix = value[len(old.rstrip("/\\")) + 1 :].replace("\\", "/")
                return f"{new.rstrip('/')}/{suffix}"
            if old in value:
                value = value.replace(old, new)
    return value


def _zip_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _approved_paths(project_root: Path, teacher_override: Path | None = None,
                    dataset_version: str = "B0", experiment_group: str | None = None) -> dict[str, Any]:
    project_root = project_root.expanduser().resolve(strict=True)
    selected = profile(dataset_version, experiment_group)
    expected_detections = selected["detections"]
    pseudolabel_root = project_root / selected["pseudo"]
    train_path = project_root / selected["train"]
    inventory_path = project_root / ("manifests/dataset_inventory.csv" if dataset_version == "B0"
                                    else "results/phase7_dataset_b1_revision2/manifests/b1_inventory.csv")
    development_path = project_root / "manifests/phase5_development.csv"
    images_csv = pseudolabel_root / "images.csv"
    audit_csv = pseudolabel_root / "pseudo_labels_audit.csv"
    summary_path = pseudolabel_root / "summary.json"
    validation_path = pseudolabel_root / "validation_retry.json"

    config = yaml.safe_load((project_root / "config.yaml").read_text(encoding="utf-8"))
    configured_teacher = Path(config["models"]["teacher_best"]).expanduser()
    teacher = teacher_override.expanduser() if teacher_override else configured_teacher
    if not teacher.is_absolute():
        teacher = project_root / teacher
    teacher = teacher.resolve(strict=True)

    for path in (train_path, inventory_path, development_path, images_csv, audit_csv,
                 summary_path, validation_path, teacher):
        if not path.is_file():
            raise FileNotFoundError(path)

    train_fields, train_rows = _read_csv(train_path)
    image_fields, image_rows = _read_csv(images_csv)
    audit_fields, audit_rows = _read_csv(audit_csv)
    inventory_fields, inventory_rows = _read_csv(inventory_path)
    if dataset_version == "B1-r2":
        inventory_rows = [dict(r, image_name=Path(r["image_path"]).name, source_set="dataset_b_raw") for r in inventory_rows]
    dev_fields, dev_rows = _read_csv(development_path)
    del inventory_fields, dev_fields

    if len(train_rows) != 369 or len(image_rows) != 369 or len(audit_rows) != expected_detections:
        raise ValueError(f"Conteos no aprobados: train={len(train_rows)}, images={len(image_rows)}, detections={len(audit_rows)}")
    if len({r["image_name"] for r in train_rows}) != 369:
        raise ValueError("El manifiesto train no contiene 369 image_name únicos.")
    if len({r["image_id"] for r in image_rows}) != 369 or len({r["detection_id"] for r in audit_rows}) != expected_detections:
        raise ValueError("Hay image_id o detection_id vacíos/duplicados.")
    if any(row.get("split") != "legacy_train" for row in train_rows + image_rows + audit_rows):
        raise ValueError("Hay filas que no pertenecen exclusivamente a legacy_train.")

    train_by_name = {row["image_name"]: row for row in train_rows}
    image_by_name = {Path(row["source_image"]).name: row for row in image_rows}
    if set(train_by_name) != set(image_by_name):
        raise ValueError("phase5_train.csv e images.csv no enumeran las mismas imágenes.")
    if Counter(row["class_name"] for row in audit_rows) != Counter(selected["classes"]):
        raise ValueError("La distribución de clase no coincide con lo aprobado.")
    image_ids = {row["image_id"] for row in image_rows}
    if {row["image_id"] for row in audit_rows} - image_ids:
        raise ValueError("Hay detecciones que no pertenecen a las imágenes aprobadas.")
    if any(row.get("morphology_threshold_applied", "false").lower() != "false" for row in audit_rows):
        raise ValueError("Hay filtrado morfológico aplicado a pseudoetiquetas.")
    if any(row.get("source_model_sha256", "").lower() != TEACHER_SHA256 for row in audit_rows):
        raise ValueError("pseudo_labels_audit.csv referencia un Teacher con hash no aprobado.")
    if any(row.get("morphology_model_sha256", "").lower() != MORPHOLOGY_SHA256 for row in audit_rows):
        raise ValueError("pseudo_labels_audit.csv referencia otro modelo morfológico.")
    image_by_id = {row["image_id"]: row for row in image_rows}
    for name, train_row in train_by_name.items():
        image_row = image_by_name[name]
        if (image_row["image_sha256"].lower() != train_row["image_sha256"].lower()
                or image_row["video_id"] != train_row["video_id"]):
            raise ValueError(f"Hash/video_id de images.csv no coincide con phase5_train.csv: {name}")
    for row in audit_rows:
        image_row = image_by_id[row["image_id"]]
        expected_class = {"0": "stand", "1": "lying_down"}.get(row["class_id"])
        if (expected_class != row["class_name"] or row["video_id"] != image_row["video_id"]
                or row["image_sha256"].lower() != image_row["image_sha256"].lower()
                or row.get("geometry_status") != "valid"):
            raise ValueError(f"Identidad/clase/geometría de detección no coincide: {row['detection_id']}")

    # Cross-check the exact allow-list against the audited raw inventory.
    raw_train = {
        row["image_name"]: row for row in inventory_rows
        if row.get("source_set") == "dataset_b_raw" and row.get("existing_split", "").lower() == "train"
    }
    raw_val = {
        row["image_name"] for row in inventory_rows
        if row.get("source_set") == "dataset_b_raw" and row.get("existing_split", "").lower() == "val"
    }
    if len(raw_train) != 369 or len(raw_val) != 92 or set(train_by_name) != set(raw_train):
        raise ValueError("El allow-list no coincide con los 369 train y 92 legacy_val del inventario auditado.")

    dev_hashes = {row.get("image_sha256", "").lower() for row in dev_rows if row.get("image_sha256")}
    train_hashes = {row["image_sha256"].lower() for row in train_rows}
    version_lock = verify_version(project_root, image_rows, audit_rows, dataset_version)
    if dataset_version == "B1-r2":
        _, reserved = _read_csv(project_root / "results/phase8_b1_r2_freeze/evaluation_exclusions.csv")
        dev_hashes.update(r["image_sha256"] for r in reserved if r["image_sha256"])
        dev_hashes.update(sha256_file(Path(r["source_image"])) for r in reserved
                          if r["source_image"] and Path(r["source_image"]).is_file())
        dev_hashes.update(r["sha256"] for r in inventory_rows if r["existing_split"] == "val")
    if train_hashes & dev_hashes:
        raise ValueError("Una imagen train coincide por SHA-256 con el manifiesto de desarrollo/evaluación.")
    test_manifest = project_root / "splits/test.csv"
    if test_manifest.exists():
        _, test_rows = _read_csv(test_manifest)
        test_hashes = {row.get("image_sha256", "").lower() for row in test_rows if row.get("image_sha256")}
        if train_hashes & test_hashes:
            raise ValueError("Una imagen train coincide por SHA-256 con splits/test.csv.")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if (summary.get("images_processed") != 369 or summary.get("detections") != expected_detections
            or summary.get("source_model_sha256") != TEACHER_SHA256
            or summary.get("morphology_threshold_applied") is not False):
        raise ValueError("summary.json no corresponde a los artefactos aprobados.")
    if not (validation.get("valid") is True and validation.get("images") == 369
            and validation.get("detections") == expected_detections
            and validation.get("approved_train_manifest", {}).get("valid") is True
            and validation.get("moral_dataset_compatibility", {}).get("compatible") is True):
        raise ValueError("validation_retry.json no es el informe aprobado/compatible.")
    if sha256_file(teacher) != TEACHER_SHA256:
        raise ValueError("El Teacher no tiene el SHA-256 aprobado.")

    files: dict[str, Path] = {}
    for name, train_row in train_by_name.items():
        source = Path(train_row["source_image"]).expanduser().resolve(strict=True)
        pseudo_row = image_by_name[name]
        if sha256_file(source) != train_row["image_sha256"].lower() or pseudo_row["image_sha256"].lower() != train_row["image_sha256"].lower():
            raise ValueError(f"Hash de imagen distinto al aprobado: {name}")
        files[f"images/{name}"] = source
    if len({Path(row["label_path"]).name for row in image_rows}) != 369:
        raise ValueError("Los nombres de etiquetas no son únicos; el bundle los colisionaría.")

    # Match every pseudo-label .txt exactly to the ordered detections CSV.
    detections_by_image: dict[str, list[dict[str, str]]] = {}
    for row in audit_rows:
        detections_by_image.setdefault(row["image_id"], []).append(row)
    for name, image_row in image_by_name.items():
        source_label = (pseudolabel_root / image_row["label_path"]).resolve(strict=True)
        expected_lines = []
        image_detections = detections_by_image.get(image_row["image_id"], [])
        image_detections.sort(key=lambda r: int(r["detection_id"].rsplit("det", 1)[1]))
        for detection in image_detections:
            expected_lines.append(
                f"{int(detection['class_id'])} " + " ".join(
                    f"{float(detection[key]):.8f}" for key in ("x_center", "y_center", "width", "height")
                )
            )
        actual_lines = [line.strip() for line in source_label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if actual_lines != expected_lines:
            raise ValueError(f"Etiqueta YOLO no coincide con pseudo_labels_audit.csv: {source_label}")
        files[f"pseudolabels/labels/{source_label.name}"] = source_label

    files.update({
        "models/teacher.pt": teacher,
        "pseudolabels/summary.json": summary_path,
        "pseudolabels/validation_retry.json": validation_path,
    })
    if version_lock:
        files["dataset_version.json"] = project_root / "configs/datasets/b1_r2_version.json"
    return {
        "profile": selected, "version_lock": version_lock,
        "project_root": project_root,
        "pseudolabel_root": pseudolabel_root,
        "teacher": teacher,
        "train_path": train_path,
        "train_fields": train_fields,
        "train_rows": train_rows,
        "image_fields": image_fields,
        "image_rows": image_rows,
        "audit_fields": audit_fields,
        "audit_rows": audit_rows,
        "summary": summary,
        "validation": validation,
        "files": files,
    }


def _portable_members(approved: dict[str, Any]) -> tuple[dict[str, bytes | Path], dict[str, str]]:
    project = approved["project_root"]
    pseudo = approved["pseudolabel_root"]
    files: dict[str, bytes | Path] = dict(approved["files"])
    for csv_name, fields_key, rows_key in (
        ("pseudolabels/images.csv", "image_fields", "image_rows"),
        ("pseudolabels/pseudo_labels_audit.csv", "audit_fields", "audit_rows"),
        ("manifests/phase5_train.csv", "train_fields", "train_rows"),
    ):
        fields = approved[fields_key]
        rows = [dict(row) for row in approved[rows_key]]
        if csv_name.endswith("images.csv"):
            for row in rows:
                name = Path(row["source_image"]).name
                row["source_image"] = f"../images/{name}"
        elif csv_name.endswith("pseudo_labels_audit.csv"):
            for row in rows:
                row["source_image"] = f"../images/{Path(row['source_image']).name}"
                row["source_model"] = "../models/teacher.pt"
                row["morphology_model"] = "precomputed-score-only; model not bundled"
        else:
            for row in rows:
                name = row["image_name"]
                row["source_image"] = f"../images/{name}"
                for key, prefix in (("historical_unfiltered_pseudo_label", "historical_unfiltered"),
                                    ("historical_filtered_pseudo_label", "historical_filtered")):
                    if row.get(key):
                        row[key] = f"{prefix}/labels/{Path(row[key]).name} (not bundled)"
        files[csv_name] = _csv_bytes(fields, rows)
    # Portable provenance JSON copies: values describing paths are rewritten;
    # all measurements, model/image hashes, and experiment values remain intact.
    for key, source_path, member in (
        ("summary", pseudo / "summary.json", "pseudolabels/summary.json"),
        ("validation", pseudo / "validation_retry.json", "pseudolabels/validation_retry.json"),
    ):
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        payload = _portable_json(payload, {
            str(approved["teacher"]): "models/teacher.pt",
            str(approved["train_path"]): "manifests/phase5_train.csv",
            str(Path(approved["train_rows"][0]["source_image"]).parent): "images",
            str(project / "manifests/phase5_train.csv"): "manifests/phase5_train.csv",
            str(project / "manifests/phase5_train_images.txt"): "manifests/phase5_train_images.txt (not bundled)",
            "/home/hellen/Documentos/AAgainPFC/DatasetB": "images",
            "/home/hellen/Documentos/AAgainPFC/DatasetA_morphological_model/morphological_model.joblib": "morphology-model-not-bundled; scores are precomputed",
            str(project): ".",
        })
        files[member] = _zip_json_bytes(payload)
    return files, {"teacher_sha256": TEACHER_SHA256, "morphology_sha256": MORPHOLOGY_SHA256}


def inspect_bundle(project_root: Path, output: Path, teacher: Path | None = None,
                   dataset_version: str = "B0", experiment_group: str | None = None) -> dict[str, Any]:
    approved = _approved_paths(project_root, teacher, dataset_version, experiment_group)
    members, _ = _portable_members(approved)
    raw_bytes = sum((len(value) if isinstance(value, bytes) else value.stat().st_size) for value in members.values())
    # ZIP headers, transformed manifest, and deflate worst-case allowance.
    estimate = raw_bytes + max(1024 * 1024, len(members) * 256)
    parent = output.expanduser().absolute().parent
    if not parent.exists():
        raise FileNotFoundError(f"La carpeta de salida debe existir: {parent}")
    free = shutil.disk_usage(parent).free
    if free < estimate:
        raise OSError(f"Espacio insuficiente: libre={free}, estimado requerido={estimate} bytes.")
    return {
        "status": "ready" if free >= estimate else "insufficient_space",
        "images": 369,
        "dataset_version": dataset_version, "experiment_group": approved["profile"]["group"],
        "version_id": (approved["version_lock"] or {}).get("version_id"),
        "detections": approved["profile"]["detections"],
        "classes": approved["profile"]["classes"],
        "members": len(members) + 1,
        "payload_bytes_uncompressed": raw_bytes,
        "estimated_zip_bytes_upper_bound": estimate,
        "free_bytes": free,
        "teacher_sha256": TEACHER_SHA256,
        "output": str(output.expanduser().absolute()),
        "would_write": False,
    }


def create_bundle(project_root: Path, output: Path, teacher: Path | None = None,
                  dataset_version: str = "B0", experiment_group: str | None = None) -> dict[str, Any]:
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"No se sobrescribirá un bundle existente: {output}")
    report = inspect_bundle(project_root, output, teacher, dataset_version, experiment_group)
    approved = _approved_paths(project_root, teacher, dataset_version, experiment_group)
    members, _ = _portable_members(approved)
    entries = []
    for name, value in sorted(members.items()):
        data_hash = hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else sha256_file(value)
        size = len(value) if isinstance(value, bytes) else value.stat().st_size
        entries.append({"path": name, "size_bytes": size, "sha256": data_hash})
    integrity = {
        "format": "cattle-sfda-training-bundle-v1",
        "dataset_version": dataset_version, "experiment_group": approved["profile"]["group"],
        "version_id": (approved["version_lock"] or {}).get("version_id"),
        "counts": {"images": 369, "detections": approved["profile"]["detections"], "classes": approved["profile"]["classes"]},
        "teacher_sha256": TEACHER_SHA256,
        "files": entries,
    }
    output.parent.mkdir(parents=False, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
        for name, value in sorted(members.items()):
            if isinstance(value, bytes):
                archive.writestr(name, value)
            else:
                archive.write(value, name)
        archive.writestr(MANIFEST_NAME, _zip_json_bytes(integrity))
    report.update({"status": "created", "output_bytes": output.stat().st_size, "would_write": True})
    return report


def verify_extracted_bundle(bundle_root: Path, dataset_version: str | None = None,
                            experiment_group: str | None = None) -> dict[str, Any]:
    root = bundle_root.expanduser().resolve(strict=True)
    manifest_path = root / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "cattle-sfda-training-bundle-v1":
        raise ValueError("Formato de bundle no reconocido.")
    selected = profile(manifest.get("dataset_version", "B0"), experiment_group)
    if manifest.get("experiment_group", selected["group"]) != selected["group"]:
        raise ValueError("El grupo del bundle no coincide con la versión declarada.")
    if dataset_version is not None and selected["dataset_version"] != dataset_version:
        raise ValueError("Versión de bundle distinta de la solicitada.")
    expected = {entry["path"]: entry for entry in manifest.get("files", [])}
    if len(expected) != len(manifest.get("files", [])):
        raise ValueError("Hay miembros duplicados en integrity_manifest.json.")
    actual = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"No se admiten symlinks dentro del bundle: {path}")
        if path.is_file() and path != manifest_path:
            rel = path.relative_to(root).as_posix()
            if PurePosixPath(rel).is_absolute() or ".." in PurePosixPath(rel).parts:
                raise ValueError(f"Ruta insegura en el bundle: {rel}")
            actual.add(rel)
    if actual != set(expected):
        raise ValueError(f"Miembros ausentes/extra: missing={sorted(set(expected)-actual)[:5]}, extra={sorted(actual-set(expected))[:5]}")
    for rel, entry in expected.items():
        path = root.joinpath(*PurePosixPath(rel).parts)
        if path.stat().st_size != entry["size_bytes"] or sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Integridad incorrecta: {rel}")
    teacher = root / "models/teacher.pt"
    if sha256_file(teacher) != TEACHER_SHA256 or manifest.get("teacher_sha256") != TEACHER_SHA256:
        raise ValueError("Teacher distinto del original aprobado.")
    if selected["dataset_version"] == "B1-r2":
        version = json.loads((root / "dataset_version.json").read_text())
        if version["version_id"] != manifest.get("version_id"):
            raise ValueError("Identificador de versión no coincide con el bundle.")
    return {"status": "verified", "members": len(expected), "images": manifest["counts"]["images"],
            "dataset_version": selected["dataset_version"], "experiment_group": selected["group"],
            "version_id": manifest.get("version_id"),
            "detections": manifest["counts"]["detections"], "teacher_sha256": TEACHER_SHA256}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Auditar y estimar; no escribe archivos.")
    modes.add_argument("--create", action="store_true", help="Crear el ZIP explícitamente.")
    modes.add_argument("--verify-extracted", action="store_true", help="Verificar bundle extraído.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--teacher", type=Path, help="Override opcional de la ruta local al Teacher.")
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--dataset-version", choices=("B0", "B1-r2"), default="B0")
    parser.add_argument("--experiment-group", choices=("E1-E3-E4", "E5-E6-E7"))
    args = parser.parse_args()
    if args.output is None:
        args.output = args.project_root / ("cattle-sfda-training-bundle-b1-r2.zip" if args.dataset_version == "B1-r2" else OUTPUT_NAME)
    if args.verify_extracted:
        if args.bundle_root is None:
            parser.error("--verify-extracted requiere --bundle-root")
        result = verify_extracted_bundle(args.bundle_root, args.dataset_version, args.experiment_group)
    elif args.create:
        result = create_bundle(args.project_root, args.output, args.teacher, args.dataset_version, args.experiment_group)
    else:
        result = inspect_bundle(args.project_root, args.output, args.teacher, args.dataset_version, args.experiment_group)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

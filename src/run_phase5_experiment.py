"""Fail-closed launcher for the manually invoked E1/E3/E4 MORAL experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import torch
import yaml
import ultralytics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
PSEUDOLABELS = RESULTS_ROOT / "pseudolabels_moral_v0_full"
EXPECTED_TEACHER_SHA256 = "8b23f0f677f9eea3421e4f1c25ccf9732e49b1cf91424c1bec8cefae5efb74b2"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _config_paths(runtime_dir: Path | None) -> tuple[Path, Path]:
    config_root = (runtime_dir / "configs/phase5").resolve() if runtime_dir else PROJECT_ROOT / "configs/phase5"
    return config_root, config_root


def _load_experiment(experiment_id: str, runtime_dir: Path | None) -> tuple[dict, dict, Path]:
    config_root, _ = _config_paths(runtime_dir)
    exp_path = config_root / f"{experiment_id}.yaml"
    if not exp_path.is_file():
        raise FileNotFoundError(f"No existe config para {experiment_id}: {exp_path}")
    experiment = yaml.safe_load(exp_path.read_text(encoding="utf-8"))
    common_path = Path(experiment["common_config"])
    if not common_path.is_absolute():
        common_path = ((runtime_dir / common_path) if runtime_dir else (PROJECT_ROOT / common_path)).resolve()
    common = yaml.safe_load(common_path.read_text(encoding="utf-8"))
    return experiment, common, common_path


def _resolve_config_path(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve(strict=True)


def _path_base(runtime_dir: Path | None) -> Path:
    return runtime_dir if runtime_dir else PROJECT_ROOT


def _runtime_lock(runtime_dir: Path | None) -> tuple[Path | None, dict | None]:
    if runtime_dir is None:
        return None, None
    lock_path = runtime_dir / "experiment_lock.json"
    if not lock_path.is_file():
        raise FileNotFoundError(f"No existe el lock compartido E1/E3/E4: {lock_path}")
    return lock_path, json.loads(lock_path.read_text(encoding="utf-8"))


def _assert_locked_configs(config_root: Path, common_path: Path, lock: dict) -> None:
    if lock.get("common_config_sha256") != _sha256(common_path):
        raise ValueError("common.yaml cambió después de fijar el batch experimental.")
    expected = lock.get("experiment_config_sha256", {})
    for experiment_id in ("E1", "E3", "E4"):
        path = config_root / f"{experiment_id}.yaml"
        if expected.get(experiment_id) != _sha256(path):
            raise ValueError(f"Config {experiment_id}.yaml cambió después de fijar el batch.")


def _assert_experiment_configs_shared(config_root: Path) -> None:
    configs = {key: yaml.safe_load((config_root / f"{key}.yaml").read_text(encoding="utf-8"))
               for key in ("E1", "E3", "E4")}
    excluded = {"experiment_id", "status", "name", "run_name", "weight_mode"}
    invariant = {key: {k: v for k, v in value.items() if k not in excluded} for key, value in configs.items()}
    if invariant["E1"] != invariant["E3"] or invariant["E1"] != invariant["E4"]:
        raise ValueError("Configs runtime E1/E3/E4 no comparten inputs/hiperparámetros; se aborta.")
    if [configs[key].get("weight_mode") for key in ("E1", "E3", "E4")] != ["uniform", "confidence", "combined"]:
        raise ValueError("weight_mode de E1/E3/E4 no coincide con el protocolo.")


def _mark_runtime_experiment_started(lock_path: Path | None, lock: dict | None, experiment_id: str, batch: int) -> None:
    if lock_path is None or lock is None:
        return
    if int(lock.get("batch_size", -1)) != batch:
        raise ValueError("Batch solicitado distinto del batch fijado en experiment_lock.json.")
    started = list(lock.get("started_experiments", []))
    if experiment_id not in started:
        started.append(experiment_id)
        lock["started_experiments"] = started
        fd, temporary = tempfile.mkstemp(prefix="experiment_lock_", suffix=".tmp", dir=lock_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(lock, stream, indent=2)
                stream.write("\n")
            os.replace(temporary, lock_path)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise


def _verify_batch_effective(args: dict, record: dict, expected_batch: int) -> None:
    if int(args.get("batch", -1)) != expected_batch or int(record.get("batch_size", -1)) != expected_batch:
        raise ValueError(f"Batch efectivo ({args.get('batch')}) no coincide con batch fijado ({expected_batch}).")


def validate_experiment(experiment_id: str, device: str, runtime_dir: Path | None = None,
                        requested_batch: int | None = None) -> dict:
    if experiment_id not in {"E1", "E3", "E4"}:
        raise ValueError("Solo están preparados E1, E3 y E4.")
    runtime_dir = runtime_dir.expanduser().resolve(strict=True) if runtime_dir else None
    experiment, common, common_path = _load_experiment(experiment_id, runtime_dir)
    config_root, _ = _config_paths(runtime_dir)
    if runtime_dir:
        _assert_experiment_configs_shared(config_root)
    configured_batch = int(common["batch"])
    if requested_batch is not None and int(requested_batch) != configured_batch:
        raise ValueError(f"Batch solicitado ({requested_batch}) distinto al batch de config ({configured_batch}).")
    lock_path, lock = _runtime_lock(runtime_dir)
    if lock is not None:
        if int(lock.get("batch_size", -1)) != configured_batch:
            raise ValueError("Batch runtime no coincide con el lock compartido E1/E3/E4.")
        if lock.get("experiments") != ["E1", "E3", "E4"]:
            raise ValueError("El lock no cubre exactamente E1/E3/E4.")
        _assert_locked_configs(config_root, common_path, lock)
    if experiment["weight_mode"] not in {"uniform", "confidence", "combined"}:
        raise ValueError(f"weight_mode inesperado para {experiment_id}: {experiment['weight_mode']}")
    if common.get("val") is not False or common.get("validation_during_fit") is not False:
        raise ValueError("Los experimentos completos deben mantener la validación pseudo-label desactivada.")
    if common.get("patience") != 0:
        raise ValueError("El presupuesto fijo requiere patience=0 (early stopping desactivado).")
    if common.get("moral", {}).get("class_balance_enabled") is not False:
        raise ValueError("No se permite introducir balance de clases en este protocolo.")
    config_base = _path_base(runtime_dir)
    data_config = _resolve_config_path(experiment["data"], config_base)
    if ultralytics.__version__ != "8.4.163":
        raise RuntimeError(f"Se esperaba Ultralytics 8.4.163; está instalado {ultralytics.__version__}.")

    teacher = _resolve_config_path(experiment["initialization"], config_base)
    if _sha256(teacher) != EXPECTED_TEACHER_SHA256 or common["initialization"]["sha256"] != EXPECTED_TEACHER_SHA256:
        raise ValueError("El checkpoint inicial no coincide con el Teacher aprobado.")
    images_path = _resolve_config_path(experiment["enriched_pseudolabel_images_csv"], config_base)
    metadata_path = _resolve_config_path(experiment["enriched_pseudolabel_audit_csv"], config_base)
    images = _read_csv(images_path)
    detections = _read_csv(metadata_path)
    if len(images) != 369 or len({row["image_id"] for row in images}) != 369:
        raise ValueError(f"images.csv debe contener 369 image_id únicos; tiene {len(images)}.")
    if any(row["split"] != "legacy_train" for row in images):
        raise ValueError("images.csv contiene filas fuera de legacy_train.")
    approved_rows = _read_csv(_resolve_config_path(experiment["train_manifest"], config_base))
    expected_images = {
        str(Path(row["source_image"]).expanduser().resolve(strict=True)): row["image_sha256"].lower()
        for row in approved_rows
    }
    actual_images = {
        str(Path(row["source_image"]).expanduser().resolve(strict=True)): row["image_sha256"].lower()
        for row in images
    }
    if len(expected_images) != 369 or actual_images != expected_images:
        raise ValueError("images.csv no coincide exactamente por ruta/hash con las 369 filas phase5_train.")
    if len(detections) != 6878 or len({row["detection_id"] for row in detections}) != 6878:
        raise ValueError(f"pseudo_labels_audit.csv debe tener 6878 detection_id únicos; tiene {len(detections)}.")
    if {row["image_id"] for row in detections} - {row["image_id"] for row in images}:
        raise ValueError("Hay detecciones que no pertenecen a images.csv.")
    if any(row["split"] != "legacy_train" for row in detections):
        raise ValueError("Hay detecciones que no son legacy_train.")
    class_counts = Counter(row["class_name"] for row in detections)
    if class_counts != Counter({"stand": 6842, "lying_down": 36}):
        raise ValueError(f"Distribución de pseudoetiquetas cambió respecto a lo validado: {dict(class_counts)}")
    pseudolabel_dir = metadata_path.parent
    generation_summary = json.loads((pseudolabel_dir / "summary.json").read_text(encoding="utf-8"))
    if generation_summary.get("images_processed") != 369 or generation_summary.get("morphology_threshold_applied") is not False:
        raise ValueError("summary.json no acredita las 369 imágenes sin filtrado morfológico.")
    if generation_summary.get("source_model_sha256") != EXPECTED_TEACHER_SHA256:
        raise ValueError("summary.json referencia un Teacher distinto del aprobado.")

    validation_reports = sorted(pseudolabel_dir.glob("validation*.json"))
    valid_reports = []
    for report_path in validation_reports:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            report.get("valid") is True
            and report.get("images") == 369
            and report.get("detections") == 6878
            and report.get("approved_train_manifest", {}).get("valid") is True
            and report.get("moral_dataset_compatibility", {}).get("compatible") is True
        ):
            valid_reports.append(report_path)
    if not valid_reports:
        raise ValueError("Falta un validation*.json válido para las 369 imágenes y 6878 detecciones.")

    output_root = Path(common["output_root"]).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    output_root = output_root.resolve()
    output_dir = output_root / experiment["run_name"]
    output_dir.relative_to(RESULTS_ROOT.resolve())
    if output_dir.exists():
        raise FileExistsError(f"No se sobrescribirá el experimento existente: {output_dir}")

    requested_device = str(device)
    if requested_device != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA no está disponible; no iniciar el entrenamiento en GPU.")
        if requested_device.isdigit() and int(requested_device) >= torch.cuda.device_count():
            raise RuntimeError(f"GPU CUDA {requested_device} no existe.")
    return {
        "experiment": experiment_id,
        "weight_mode": experiment["weight_mode"],
        "teacher": str(teacher),
        "teacher_sha256": EXPECTED_TEACHER_SHA256,
        "images": len(images),
        "pseudo_detections": len(detections),
        "classes": dict(class_counts),
        "validation_report": str(valid_reports[-1]),
        "data_config": str(data_config),
        "device": requested_device,
        "cuda_available": torch.cuda.is_available(),
        "ultralytics_version": ultralytics.__version__,
        "output_dir": str(output_dir),
        "batch_size": configured_batch,
        "runtime_dir": str(runtime_dir) if runtime_dir else None,
        "experiment_lock": str(lock_path) if lock_path else None,
    }


def run_experiment(experiment_id: str, device: str, runtime_dir: Path | None = None,
                   requested_batch: int | None = None) -> None:
    check = validate_experiment(experiment_id, device, runtime_dir, requested_batch)
    experiment, common, common_path = _load_experiment(experiment_id, runtime_dir)
    config_base = _path_base(runtime_dir)
    images_csv = _resolve_config_path(experiment["enriched_pseudolabel_images_csv"], config_base)
    metadata_csv = _resolve_config_path(experiment["enriched_pseudolabel_audit_csv"], config_base)
    lock_path = Path(check["experiment_lock"]) if check["experiment_lock"] else None
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path else None
    _mark_runtime_experiment_started(lock_path, lock, experiment_id, int(common["batch"]))
    model = None
    from ultralytics import YOLO

    from src.moral.trainer import MoralDetectionTrainer

    model = YOLO(check["teacher"], task="detect")
    augmentations = dict(common["augmentations"])
    # patience=0 disables Ultralytics EarlyStopping; validate=False is also
    # enforced in MoralDetectionTrainer.validate/final_eval.
    model.train(
        trainer=MoralDetectionTrainer,
        data=str(_resolve_config_path(experiment["data"], config_base)),
        moral_metadata_csv=str(metadata_csv),
        moral_images_csv=str(images_csv),
        moral_weight_mode=experiment["weight_mode"],
        moral_alpha=float(experiment["alpha"]),
        moral_beta=float(experiment["beta"]),
        moral_w_min=float(common["moral"]["w_min"]),
        imgsz=int(common["image_size"]),
        epochs=int(common["epochs"]),
        patience=int(common["patience"]),
        batch=int(common["batch"]),
        workers=int(common["workers"]),
        seed=int(common["seed"]),
        deterministic=bool(common["deterministic"]),
        pretrained=bool(common["pretrained"]),
        optimizer=common["optimizer"],
        cls_pw=0.0,
        val=bool(common["val"]),
        save=True,
        save_period=-1,
        exist_ok=False,
        resume=False,
        project=str(Path(common["output_root"]).expanduser().resolve()),
        name=experiment["run_name"],
        device=device,
        **augmentations,
    )
    run_dir = Path(model.trainer.save_dir).resolve()
    run_dir.relative_to(RESULTS_ROOT.resolve())
    run_record = {
        **check,
        "status": "completed",
        "epochs_requested": int(common["epochs"]),
        "epochs_recorded": int(common["epochs"]),
        "early_stopping": False,
        "validation": False,
        "teacher_initialization_reused": True,
        "weight_recomputed_from_csv_per_detection": True,
        "checkpoint_best": str(run_dir / "weights/best.pt"),
        "checkpoint_last": str(run_dir / "weights/last.pt"),
        "batch_size": int(common["batch"]),
        "runtime_lock": str(lock_path) if lock_path else None,
    }
    with (run_dir / "phase5_run.json").open("x", encoding="utf-8") as stream:
        json.dump(run_record, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def verify_completed_experiment(experiment_id: str, runtime_dir: Path | None = None,
                                requested_batch: int | None = None) -> dict:
    if experiment_id not in {"E1", "E3", "E4"}:
        raise ValueError("Solo están preparados E1, E3 y E4.")
    runtime_dir = runtime_dir.expanduser().resolve(strict=True) if runtime_dir else None
    experiment, common, common_path = _load_experiment(experiment_id, runtime_dir)
    config_root, _ = _config_paths(runtime_dir)
    if runtime_dir:
        _assert_experiment_configs_shared(config_root)
    batch = int(common["batch"])
    if requested_batch is not None and int(requested_batch) != batch:
        raise ValueError("Batch solicitado distinto del batch fijo del protocolo.")
    lock_path, lock = _runtime_lock(runtime_dir)
    if lock is not None and int(lock.get("batch_size", -1)) != batch:
        raise ValueError("Batch config no coincide con el lock E1/E3/E4.")
    if lock is not None:
        _assert_locked_configs(config_root, common_path, lock)
    output_root = Path(common["output_root"]).expanduser()
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    run_dir = (output_root / experiment["run_name"]).resolve()
    run_dir.relative_to(RESULTS_ROOT.resolve())
    record_path = run_dir / "phase5_run.json"
    if not record_path.is_file():
        raise FileNotFoundError(f"No hay marcador de finalización: {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") != "completed" or record.get("experiment") != experiment_id:
        raise ValueError("El marcador no acredita la finalización del experimento solicitado.")
    if record.get("weight_mode") != experiment["weight_mode"]:
        raise ValueError("El weight_mode registrado no coincide con la config.")
    if record.get("images") != 369 or record.get("pseudo_detections") != 6878:
        raise ValueError("El marcador no registra los conteos aprobados.")
    if record.get("early_stopping") is not False or record.get("validation") is not False:
        raise ValueError("El marcador registra validación o early stopping activados.")
    if record.get("epochs_recorded") != common["epochs"]:
        raise ValueError(f"El entrenamiento no alcanzó {common['epochs']} épocas.")
    for checkpoint in (run_dir / "weights/best.pt", run_dir / "weights/last.pt"):
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"Checkpoint ausente/vacío: {checkpoint}")
    args = yaml.safe_load((run_dir / "args.yaml").read_text())
    if args.get("val") is not False or args.get("patience") != 0:
        raise ValueError("args.yaml no confirma val=false y patience=0.")
    if Path(args.get("project", "")).resolve() != Path(common["output_root"]).resolve():
        raise ValueError("args.yaml registra un project fuera de la ruta absoluta aprobada.")
    if args.get("name") != experiment["run_name"]:
        raise ValueError("args.yaml registra un nombre de corrida inesperado.")
    _verify_batch_effective(args, record, batch)
    if lock is not None and experiment_id not in lock.get("started_experiments", []):
        raise ValueError("El lock no registra este experimento como iniciado.")
    results_rows = _read_csv(run_dir / "results.csv")
    if not results_rows or int(float(results_rows[-1]["epoch"])) != int(common["epochs"]):
        raise ValueError(f"results.csv no confirma las {common['epochs']} épocas completas.")
    return {"experiment": experiment_id, "status": "completed", "run_dir": str(run_dir),
            "best": str(run_dir / "weights/best.pt"), "last": str(run_dir / "weights/last.pt")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("E1", "E3", "E4"), required=True)
    parser.add_argument("--device", default="0", help="CUDA index or cpu; does not install dependencies.")
    parser.add_argument("--runtime-dir", type=Path, help="Usar configs remapeadas desde esta carpeta runtime.")
    parser.add_argument("--batch-size", type=int, help="Assertion: debe coincidir con el batch runtime fijado.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Preflight only; never starts training.")
    mode.add_argument("--run", action="store_true", help="Start the selected full experiment.")
    mode.add_argument("--verify-complete", action="store_true", help="Verify a completed run without training.")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(validate_experiment(args.experiment, args.device, args.runtime_dir, args.batch_size), indent=2, ensure_ascii=False))
    elif args.run:
        run_experiment(args.experiment, args.device, args.runtime_dir, args.batch_size)
    else:
        print(json.dumps(verify_completed_experiment(args.experiment, args.runtime_dir, args.batch_size), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Cross-platform one-epoch E7 diagnostic. --check never trains; --run is explicit."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def smoke_output(name: str) -> Path:
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", name)
            or name.endswith(".") or name.split(".")[0].upper() in reserved):
        raise ValueError("El nombre del smoke debe ser simple y válido en Windows/Linux.")
    root = (ROOT / "results/phase8_smoke").resolve()
    if not root.is_relative_to((ROOT / "results").resolve()):
        raise ValueError("Salida smoke fuera de results/.")
    output = root / name
    if output.exists():
        raise FileExistsError(f"No se sobrescribe: {output}")
    return output


def validate_batch_audit(audit: dict, batch: int, version_id: str):
    if (audit.get("status") != "prospective_loader_only" or audit.get("cuda_available") is not True
            or audit.get("batch_size") != batch or audit.get("dataset_version_id") != version_id):
        raise ValueError("Falta una auditoría prospectiva CUDA del batch/version correctos.")


def smoke_inputs(runtime_dir: Path, batch: int, device: str, name: str):
    from src.run_phase5_experiment import validate_experiment, _load_experiment

    if batch < 1 or not re.fullmatch(r"0|[1-9][0-9]*", device):
        raise ValueError("El smoke requiere batch positivo y una sola GPU CUDA, por ejemplo --device 0.")
    output = smoke_output(name)
    runtime = runtime_dir.resolve(strict=True)
    check = validate_experiment("E7", device, runtime, batch, "B1-r2", "E5-E6-E7")
    experiment, common, _ = _load_experiment("E7", runtime, "B1-r2")
    audit = json.loads((runtime / "batch_preflight.json").read_text())
    validate_batch_audit(audit, batch, check["version_id"])
    return output, check, experiment, common


def inspect_smoke(runtime_dir: Path, batch: int, device: str, name: str):
    output, check, _, _ = smoke_inputs(runtime_dir, batch, device, name)
    return {"status": "ready_for_authorized_smoke", "epochs": 1, "recipe": "E7 combined",
            "output": str(output), "batch": batch, "device": device, "dataset_version_id": check["version_id"],
            "would_train": False, "gpu_forward_verified": False,
            "note": "Integrity/loader preflight only. --run requires separate training authorization."}


def run_smoke(runtime_dir: Path, batch: int, device: str, name: str):
    output, check, experiment, common = smoke_inputs(runtime_dir, batch, device, name)
    import torch
    from ultralytics import YOLO
    from src.training_lifecycle import MoralTrainingOnlyTrainer
    from src.moral.loss import MoralV8DetectionLoss
    from src.batch_safety import attach_batch_guard

    state = {"initial": None, "finite_batches": 0, "criterion": None}
    started = time.monotonic()

    def before(trainer):
        if Path(trainer.save_dir).resolve() != output:
            raise ValueError("Ultralytics cambió la salida del smoke; detenerse sin sobrescribir.")
        if trainer.device.type != "cuda" or trainer.args.epochs != 1 or trainer.args.val or trainer.args.patience != 0:
            raise ValueError("El smoke requiere CUDA, una época, val=False y patience=0.")
        state["initial"] = {n: p.detach().cpu().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}
        torch.cuda.reset_peak_memory_stats(trainer.device)

    def after_batch(trainer):
        if not isinstance(trainer.model.criterion, MoralV8DetectionLoss):
            raise ValueError("Se perdió la pérdida MORAL personalizada.")
        parts = trainer.loss_items.values() if isinstance(trainer.loss_items, dict) else trainer.loss_items
        if not torch.isfinite(trainer.loss).all() or not all(torch.isfinite(value).all() for value in parts):
            raise ValueError("Pérdidas no finitas; conservar el smoke parcial.")
        state["criterion"] = type(trainer.model.criterion).__name__
        state["finite_batches"] += 1

    def finish(trainer):
        changed = sum(not torch.equal(p.detach().cpu(), state["initial"][n])
                      for n, p in trainer.model.named_parameters() if n in state["initial"])
        if changed == 0 or state["finite_batches"] == 0:
            raise ValueError("No se confirmó actualización de parámetros con pérdidas finitas.")
        report = {"kind": "diagnostic_smoke_NOT_official", "epochs": 1, "experiment_recipe": "E7 combined",
                  "dataset_version_id": check["version_id"], "batch": batch, "criterion": state["criterion"],
                  "finite_batches": state["finite_batches"], "changed_parameter_tensors": changed,
                  "elapsed_seconds": time.monotonic()-started, "gpu": torch.cuda.get_device_name(trainer.device),
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(trainer.device),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(trainer.device),
                  "validation": False, "early_stopping": False}
        with (output / "smoke_report.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)

    model = YOLO(check["teacher"], task="detect")
    attach_batch_guard(model, batch, check["version_id"])
    model.add_callback("on_train_start", before)
    model.add_callback("on_train_batch_end", after_batch)
    model.add_callback("on_train_end", finish)
    # No official experiment lock/config is edited or marked as started.
    model.train(trainer=MoralTrainingOnlyTrainer, data=experiment["data"],
        moral_images_csv=experiment["enriched_pseudolabel_images_csv"],
        moral_metadata_csv=experiment["enriched_pseudolabel_audit_csv"],
        moral_weight_mode="combined", moral_alpha=experiment["alpha"], moral_beta=experiment["beta"],
        moral_w_min=common["moral"]["w_min"], epochs=1, imgsz=common["image_size"],
        batch=batch, workers=common["workers"], seed=common["seed"], deterministic=common["deterministic"],
        pretrained=common["pretrained"], optimizer=common["optimizer"], cls_pw=0., val=False, patience=0,
        save=True, save_period=-1, resume=False, exist_ok=False, device=device, project=str(output.parent), name=name,
        **common["optimizer_hyperparameters"], **{k: v for k, v in common["loss"].items() if k != "cls_pw"},
        **common["augmentations"])
    for relative in ("weights/last.pt", "results.csv", "batch_evidence.json", "smoke_report.json"):
        if not (output / relative).is_file():
            raise FileNotFoundError(f"Salida smoke incompleta: {relative}")
    return {"status": "completed_diagnostic_smoke", "output": str(output), "epochs": 1,
            "note": "Review results before authorizing E5; this is not an official experiment."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Preflight only; never trains or runs a model forward.")
    mode.add_argument("--run", action="store_true", help="Explicitly run the separately authorized one-epoch GPU smoke.")
    args = parser.parse_args(argv)
    function = inspect_smoke if args.check else run_smoke
    print(json.dumps(function(args.runtime_dir, args.batch_size, args.device, args.name), indent=2))


if __name__ == "__main__":
    # Windows DataLoader uses spawn: do not start a training loop on module import.
    multiprocessing.freeze_support()
    main()

"""GPU batch evidence via external callbacks/hooks; does not modify MORAL or losses."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def assert_batch_state(trainer, expected):
    values = (int(trainer.args.batch), int(trainer.batch_size), int(trainer.train_loader.batch_size))
    if values != (expected, expected, expected):
        raise ValueError(f"Batch efectivo distinto del lock: args/trainer/loader={values}, esperado={expected}. No reanudar automáticamente.")
    if str(trainer.device).split(":")[0] != "cuda" or int(getattr(trainer, "world_size", 1)) > 1:
        raise ValueError("E5/E6/E7 requieren una sola GPU CUDA auditada.")


def attach_batch_guard(model, expected, version_id):
    """Abort on automatic OOM batch reduction; observe actual forward inputs."""
    state = {"schema":"observed-gpu-batch-v1", "expected_batch":expected, "dataset_version_id":version_id,
             "epochs":{}, "observed_forward_batches":0, "status":"pending", "devices":[],
             "nominal_nbs":None, "accumulate_observed":[]}
    path = None
    hook_handle = None

    def save():
        if path:
            path.write_text(json.dumps(state, indent=2) + "\n")

    def setup(trainer):
        nonlocal path, hook_handle
        path = Path(trainer.save_dir) / "batch_evidence.json"
        state["nominal_nbs"] = trainer.args.nbs
        state["configured_args_batch"] = int(trainer.args.batch)
        state["trainer_batch_size"] = int(trainer.batch_size)
        state["loader_batch_size"] = int(trainer.train_loader.batch_size)
        state["trainer_device"] = str(trainer.device)
        state["status"] = "setup_verified_not_yet_forward"
        save()
        assert_batch_state(trainer, expected)
        count = len(trainer.train_loader.dataset)

        def observe(module, inputs):
            assert_batch_state(trainer, expected)
            batch = inputs[0]
            if not isinstance(batch, dict) or "img" not in batch:
                raise ValueError("No se puede auditar el batch real: forward no recibe el diccionario esperado.")
            image = batch["img"]
            device = str(image.device)
            if not device.startswith("cuda"):
                raise ValueError("Forward de entrenamiento fuera de CUDA.")
            epoch = str(trainer.epoch)
            record = state["epochs"].setdefault(epoch, {"images":0, "batch_sizes":{}})
            size = int(image.shape[0])
            if size != min(expected, count-record["images"]):
                raise ValueError(f"Tamaño real de tensor inesperado: {size}; no corresponde al lock ni al último batch parcial.")
            record["images"] += size
            record["batch_sizes"][str(size)] = record["batch_sizes"].get(str(size), 0)+1
            state["observed_forward_batches"] += 1
            state["status"] = "observed_gpu_forward"
            state["devices"] = sorted(set(state["devices"]) | {device})
            state["accumulate_observed"] = sorted(set(state["accumulate_observed"]) | {int(trainer.accumulate)})
            if state["observed_forward_batches"] == 1:
                save()

        hook_handle = trainer.model.register_forward_pre_hook(observe)

    def batch_start(trainer):
        try:
            assert_batch_state(trainer, expected)
        except ValueError:
            state["status"] = "aborted_batch_changed"
            save()
            raise

    def epoch_end(trainer):
        assert_batch_state(trainer, expected)
        record = state["epochs"].get(str(trainer.epoch), {})
        if record.get("images") != len(trainer.train_loader.dataset):
            raise ValueError("No se observaron todas las imágenes de la época.")
        save()

    def end(trainer):
        state["status"] = "completed"
        save()
        if hook_handle:
            hook_handle.remove()

    model.add_callback("on_pretrain_routine_end", setup)
    model.add_callback("on_train_batch_start", batch_start)
    model.add_callback("on_train_epoch_end", epoch_end)
    model.add_callback("on_train_end", end)


def audit_loader(check, experiment, runtime_dir):
    """No model/optimizer/inference: inspect prospective loader on the GPU host."""
    import torch
    from torch.utils.data import DataLoader
    from ultralytics.utils import DEFAULT_CFG
    from src.moral.dataset import MoralYOLODataset

    root = Path(runtime_dir)
    path = root / "batch_preflight.json"
    if path.exists():
        raise FileExistsError(f"No se sobrescribe {path}")
    if check["device"] == "cpu" or not torch.cuda.is_available():
        raise RuntimeError("Auditoría de batch requiere el host CUDA; no sustituir por CPU.")
    dataset = MoralYOLODataset(img_path=str(root/"phase5_train_images.txt"), imgsz=640,
        cache=False, augment=False, hyp=DEFAULT_CFG, prefix="batch-audit: ", rect=False,
        batch_size=check["batch_size"], stride=32, pad=0., single_cls=False, classes=None,
        fraction=1., data={"nc":2,"names":{0:"stand",1:"lying_down"},"channels":3},
        metadata_csv=root/"pseudolabels/pseudo_labels_audit.csv", images_csv=root/"pseudolabels/images.csv",
        weight_mode=experiment["weight_mode"], alpha=1., beta=1., w_min=.05)
    loader = DataLoader(dataset, batch_size=check["batch_size"], shuffle=False, num_workers=0,
                        collate_fn=dataset.collate_fn)
    sizes = Counter(int(batch["img"].shape[0]) for batch in loader)
    result = {"status":"prospective_loader_only", "dataset_version_id":check["version_id"],
              "batch_size":check["batch_size"], "images":len(dataset), "batch_size_histogram":dict(sizes),
              "cuda_available":True,"gpu":torch.cuda.get_device_name(int(check["device"])),
              "vram_bytes":torch.cuda.get_device_properties(int(check["device"])).total_memory,
              "gpu_forward_verified":False, "training_executed":False,
              "note":"Does not prove VRAM fit; actual tensors and accumulation are guarded/recorded during authorized training."}
    path.write_text(json.dumps(result, indent=2)+"\n")
    return result

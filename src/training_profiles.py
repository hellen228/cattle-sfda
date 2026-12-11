"""Explicit dataset/experiment selection; B0 defaults remain backward compatible."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROFILES = {
    "B0": {"group": "E1-E3-E4", "experiments": ("E1", "E3", "E4"),
           "images": 369, "detections": 6878, "classes": {"stand": 6842, "lying_down": 36},
           "pseudo": "results/pseudolabels_moral_v0_full", "train": "manifests/phase5_train.csv",
           "configs": "configs/phase5", "runtime": "results/phase5_runtime", "runs": "results/phase5_runs"},
    "B1-r2": {"group": "E5-E6-E7", "experiments": ("E5", "E6", "E7"),
              "images": 369, "detections": 7055, "classes": {"stand": 6753, "lying_down": 302},
              "pseudo": "results/phase8_b1_r2_freeze/pseudolabels",
              "train": "results/phase8_b1_r2_freeze/train_manifest.csv",
              "configs": "configs/phase8", "runtime": "results/phase8_runtime_b1_r2", "runs": "results/phase8_runs"},
}


def profile(dataset_version="B0", experiment_group=None):
    if dataset_version not in PROFILES:
        raise ValueError(f"Dataset no entrenable/desconocido: {dataset_version}. B1-r1 es solo diagnóstico.")
    result = dict(PROFILES[dataset_version], dataset_version=dataset_version)
    if experiment_group is not None and experiment_group != result["group"]:
        raise ValueError("El grupo experimental no corresponde a la versión del dataset.")
    return result


def content_hash(images, detections):
    """Portable semantic digest: independent of local paths and CSV line endings."""
    image_fields = ("image_id", "image_sha256", "video_id", "split")
    det_fields = ("image_id", "detection_id", "image_sha256", "video_id", "split", "class_id", "class_name",
                  "x_center", "y_center", "width", "height", "teacher_confidence", "morphological_score",
                  "source_model_sha256", "morphology_model_sha256", "morphology_threshold_applied")
    payload = {"images": sorted([[r.get(k, "") for k in image_fields] for r in images]),
               "detections": sorted([[r.get(k, "") for k in det_fields] for r in detections])}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_version(root: Path, images, detections, dataset_version):
    if dataset_version == "B0":
        return None
    lock = json.loads((root / "configs/datasets/b1_r2_version.json").read_text())
    digest = content_hash(images, detections)
    if lock["dataset_version"] != dataset_version or lock["content_sha256"] != digest:
        raise ValueError("El contenido no coincide con B1-r2 congelado.")
    return lock

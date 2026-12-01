"""CSV-backed YOLO dataset that keeps each pseudo-label and its weight together.

Rows are loaded from one enriched detection CSV; the stock YOLO text-label
parser (including its duplicate removal/reordering) is not used for targets.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from ultralytics.data.augment import Compose, Format, LetterBox, RandomHSV
from ultralytics.data.dataset import YOLODataset

from src.moral.morphology import validate_normalized_box
from src.moral.reliability import WeightMode, compute_pseudo_weight

TRAIN_SPLITS = frozenset({"train", "legacy_train"})


def _canonical(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve(strict=True))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _box_row(class_id: int, box: tuple[float, float, float, float]) -> str:
    return f"{class_id} " + " ".join(f"{value:.8f}" for value in box)


def _det_order(detection_id: str, image_id: str) -> int:
    prefix = f"{image_id}:det"
    if not detection_id.startswith(prefix):
        raise ValueError(f"detection_id {detection_id!r} no corresponde a {image_id!r}.")
    try:
        return int(detection_id[len(prefix) :])
    except ValueError as exc:
        raise ValueError(f"detection_id inválido: {detection_id!r}.") from exc


class MoralFormat(Format):
    """Format stock tensors plus an aligned per-instance pseudo_weight tensor."""

    def get_params(self, labels: dict[str, Any]) -> dict[str, Any]:
        weights = labels.pop("pseudo_weight", None)
        params = super().get_params(labels)
        if weights is None:
            raise ValueError("MoralFormat requiere pseudo_weight por instancia.")
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if not np.isfinite(weights).all() or (weights <= 0).any() or (weights > 1).any():
            raise ValueError("pseudo_weight debe permanecer finito y en (0, 1] tras convertir a float32.")
        if len(weights) != params["nl"]:
            raise ValueError("pseudo_weight no está alineado con cls/Instances antes de Format.")
        params["pseudo_weight"] = weights
        return params

    def apply_instances(self, labels: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        labels = super().apply_instances(labels, params)
        weights = np.asarray(params["pseudo_weight"], dtype=np.float32)
        labels["pseudo_weight"] = torch.from_numpy(weights.copy())
        return labels


class MoralYOLODataset(YOLODataset):
    """YOLO-compatible dataset sourced by enriched CSV, train split only.

    Spatial/mix augmentations are intentionally omitted. The only training
    transforms are letterbox (which preserves row order/cardinality) and HSV
    photometric changes (which do not touch instances).
    """

    format_class = MoralFormat

    def __init__(
        self,
        *args,
        metadata_csv: str | Path,
        images_csv: str | Path,
        weight_mode: str | WeightMode = WeightMode.COMBINED,
        alpha: float = 1.0,
        beta: float = 1.0,
        w_min: float = 0.05,
        verify_image_hashes: bool = True,
        **kwargs,
    ):
        self.metadata_csv = Path(metadata_csv).expanduser().resolve(strict=True)
        self.images_csv = Path(images_csv).expanduser().resolve(strict=True)
        self.data = kwargs.get("data")
        if not isinstance(self.data, dict) or "nc" not in self.data:
            raise ValueError("MoralYOLODataset requiere data con nc y names.")
        self.weight_mode = WeightMode(weight_mode)
        self.weight_alpha = float(alpha)
        self.weight_beta = float(beta)
        self.weight_min = float(w_min)
        fraction = kwargs.get("fraction", 1.0)
        if isinstance(fraction, int) or float(fraction) != 1.0:
            raise ValueError("MORAL v0 requiere fraction=1.0 para no truncar el manifiesto train de forma implícita.")
        self.verify_image_hashes = bool(verify_image_hashes)
        if not math.isfinite(self.weight_alpha) or self.weight_alpha < 0:
            raise ValueError("alpha debe ser finito y no negativo.")
        if not math.isfinite(self.weight_beta) or self.weight_beta < 0:
            raise ValueError("beta debe ser finito y no negativo.")
        if not math.isfinite(self.weight_min) or not 0 < self.weight_min <= 1:
            raise ValueError("w_min debe cumplir 0 < w_min <= 1.")

        self._image_rows = self._read_image_manifest()
        self._records_by_image = self._read_detection_metadata()
        super().__init__(*args, task="detect", **kwargs)
        if not self.im_files:
            raise ValueError("No hay imágenes explícitas de train enlazadas con el CSV MORAL.")
        if self.single_cls:
            raise ValueError("MoralYOLODataset no permite single_cls: alteraría las clases asociadas.")

    def _read_image_manifest(self) -> dict[str, dict[str, str]]:
        rows: dict[str, dict[str, str]] = {}
        seen_ids: set[str] = set()
        with self.images_csv.open(newline="", encoding="utf-8") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                image_id = (row.get("image_id") or "").strip()
                source = (row.get("source_image") or "").strip()
                split = (row.get("split") or "").strip().lower()
                if not image_id or image_id in seen_ids:
                    raise ValueError(f"{self.images_csv}:{line}: image_id vacío o duplicado.")
                seen_ids.add(image_id)
                if split not in TRAIN_SPLITS:
                    continue
                if not source:
                    raise ValueError(f"{self.images_csv}:{line}: falta source_image en una fila train.")
                path = Path(source).expanduser()
                if not path.is_absolute():
                    path = self.images_csv.parent / path
                canonical = _canonical(path)
                expected_hash = (row.get("image_sha256") or "").strip().lower()
                if not expected_hash:
                    raise ValueError(f"{self.images_csv}:{line}: falta image_sha256 para {canonical}.")
                if self.verify_image_hashes and _sha256(Path(canonical)) != expected_hash:
                    raise ValueError(f"La imagen fuente cambió respecto a images.csv: {canonical}")
                if canonical in rows:
                    raise ValueError(f"source_image repetido en el manifiesto MORAL: {canonical}.")
                rows[canonical] = {**row, "image_id": image_id, "source_image": canonical, "split": split}
        return rows

    def _read_detection_metadata(self) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        seen_detection_ids: set[str] = set()
        seen_image_ids: dict[str, str] = {}
        manifest_by_id = {row["image_id"]: row for row in self._image_rows.values()}
        with self.metadata_csv.open(newline="", encoding="utf-8") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                image_id = (row.get("image_id") or "").strip()
                detection_id = (row.get("detection_id") or "").strip()
                if not image_id or not detection_id or detection_id in seen_detection_ids:
                    raise ValueError(f"{self.metadata_csv}:{line}: image_id/detection_id vacío o duplicado.")
                seen_detection_ids.add(detection_id)
                manifest_row = manifest_by_id.get(image_id)
                if manifest_row is None:
                    # Rows from val/test are explicitly ignored, never made train targets.
                    split = (row.get("split") or "").strip().lower()
                    if split in TRAIN_SPLITS:
                        raise ValueError(f"{self.metadata_csv}:{line}: train detection has no train image manifest row.")
                    continue
                source = row.get("source_image", "").strip()
                if not source or _canonical(source) != manifest_row["source_image"]:
                    raise ValueError(f"{self.metadata_csv}:{line}: source_image no coincide con image_id {image_id}.")
                if (row.get("label_path") or "").strip() != (manifest_row.get("label_path") or "").strip():
                    raise ValueError(f"{self.metadata_csv}:{line}: label_path no coincide para image_id {image_id}.")
                if (row.get("split") or "").strip().lower() not in TRAIN_SPLITS:
                    raise ValueError(f"{self.metadata_csv}:{line}: split de detección incompatible con train.")
                if seen_image_ids.setdefault(image_id, manifest_row["source_image"]) != manifest_row["source_image"]:
                    raise ValueError(f"image_id {image_id} apunta a más de una imagen.")
                try:
                    class_id = int(row["class_id"])
                    box = validate_normalized_box(*(float(row[key]) for key in ("x_center", "y_center", "width", "height")))
                    weight = compute_pseudo_weight(
                        row.get("teacher_confidence"),
                        row.get("morphological_score"),
                        mode=self.weight_mode,
                        alpha=self.weight_alpha,
                        beta=self.weight_beta,
                        w_min=self.weight_min,
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{self.metadata_csv}:{line}: fila MORAL no válida: {exc}") from exc
                if row.get("geometry_status", "valid") != "valid":
                    raise ValueError(f"{self.metadata_csv}:{line}: geometría marcada como no válida.")
                if row.get("morphology_threshold_applied", "false").lower() != "false":
                    raise ValueError(f"{self.metadata_csv}:{line}: no se admite filtrado morfológico previo en este loader.")
                if not 0 <= class_id < int(self.data["nc"]):
                    raise ValueError(f"{self.metadata_csv}:{line}: class_id={class_id} fuera de rango.")
                grouped[image_id].append({
                    "detection_id": detection_id,
                    "class_id": class_id,
                    "box": box,
                    "weight": weight,
                    "label_path": (row.get("label_path") or "").strip(),
                })

        for image_id, records in grouped.items():
            records.sort(key=lambda record: _det_order(record["detection_id"], image_id))
            order_ids = [_det_order(record["detection_id"], image_id) for record in records]
            if len(order_ids) != len(set(order_ids)):
                raise ValueError(f"detection_id duplicado dentro de {image_id}.")
        self._validate_yolo_text_files(grouped)
        return grouped

    def _validate_yolo_text_files(self, grouped: dict[str, list[dict[str, Any]]]) -> None:
        """Check CSV targets against the generator's YOLO files without using their order as identity."""
        root = self.metadata_csv.parent.resolve()
        for image_id, image_row in ((row["image_id"], row) for row in self._image_rows.values()):
            relative_label = (image_row.get("label_path") or "").strip()
            if not relative_label:
                raise ValueError(f"images.csv: falta label_path para {image_id}.")
            label_file = (root / relative_label).resolve()
            if not label_file.is_relative_to(root) or not label_file.is_file():
                raise ValueError(f"Archivo YOLO ausente o fuera de results: {relative_label}.")
            records = grouped.get(image_id, [])
            expected = [_box_row(record["class_id"], record["box"]) for record in records]
            actual = [line.strip() for line in label_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if actual != expected:
                raise ValueError(f"CSV y etiquetas YOLO no coinciden para image_id={image_id}.")
            try:
                if int(image_row["detection_count"]) != len(records) or int(image_row["valid_detection_count"]) != len(records):
                    raise ValueError(f"Conteo del manifiesto no coincide para image_id={image_id}.")
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Conteo de detecciones inválido para image_id={image_id}.") from exc

    def get_img_files(self, img_path: str | list[str]) -> list[str]:
        discovered = super().get_img_files(img_path)
        by_path = {_canonical(path): path for path in discovered}
        missing = set(self._image_rows) - set(by_path)
        if missing:
            raise ValueError(f"{len(missing)} imágenes train del manifiesto no están bajo img_path, e.g. {sorted(missing)[0]}.")
        return [by_path[path] for path in sorted(self._image_rows) if path in by_path]

    def get_labels(self) -> list[dict[str, Any]]:
        """Construct boxes, classes, and weights from the same ordered CSV rows."""
        labels = []
        for image_path in self.im_files:
            canonical = _canonical(image_path)
            image_row = self._image_rows[canonical]
            image_id = image_row["image_id"]
            records = self._records_by_image.get(image_id, [])
            try:
                with Image.open(canonical) as image:
                    width, height = image.size
            except (OSError, ValueError) as exc:
                raise ValueError(f"No se pudo leer dimensiones de {canonical}.") from exc
            if width <= 0 or height <= 0:
                raise ValueError(f"Dimensiones inválidas en {canonical}.")
            instance_weights = np.asarray([record["weight"] for record in records], dtype=np.float32)
            if not np.isfinite(instance_weights).all() or (instance_weights <= 0).any() or (instance_weights > 1).any():
                raise ValueError(f"Peso MORAL fuera de (0,1] en {image_id} tras convertir a float32.")
            labels.append({
                "im_file": canonical,
                "shape": (height, width),
                "cls": np.asarray([[record["class_id"]] for record in records], dtype=np.float32).reshape(-1, 1),
                "bboxes": np.asarray([record["box"] for record in records], dtype=np.float32).reshape(-1, 4),
                "segments": [],
                "keypoints": None,
                "normalized": True,
                "bbox_format": "xywh",
                "pseudo_weight": instance_weights,
            })
        return labels

    def update_labels(self, include_class: list[int] | None) -> None:
        if include_class is not None or self.single_cls:
            raise ValueError("Filtrar/remapear clases rompería la asociación MORAL; use el esquema completo de clases.")

    def build_transforms(self, hyp=None) -> Compose:
        if not self.augment:
            transforms = [LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)]
            return Compose([*transforms, self._format_transform(hyp)])
        # No instance-mixing or spatial transforms in Alternativa B.
        transforms = [LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)]
        if any(float(getattr(hyp, key, 0.0)) > 0 for key in ("hsv_h", "hsv_s", "hsv_v")):
            transforms.append(RandomHSV(
                hgain=float(hyp.hsv_h), sgain=float(hyp.hsv_s), vgain=float(hyp.hsv_v)
            ))
        transforms.append(self._format_transform(hyp))
        return Compose(transforms)

    @staticmethod
    def _format_transform(hyp) -> MoralFormat:
        return MoralFormat(
            bbox_format="xywh",
            normalize=True,
            return_mask=False,
            return_keypoint=False,
            return_obb=False,
            mask_ratio=int(getattr(hyp, "mask_ratio", 4)),
            mask_overlap=bool(getattr(hyp, "overlap_mask", True)),
            batch_idx=True,
            bgr=0.0,
        )

    def close_mosaic(self, hyp) -> None:
        """Ultralytics may call this near the last epochs; B is already mix-free."""
        hyp.mosaic = hyp.mixup = hyp.cutmix = hyp.copy_paste = 0.0
        self.transforms = self.build_transforms(hyp)

    @staticmethod
    def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Stock collation plus aligned concatenation of per-instance weights."""
        new_batch: dict[str, Any] = {}
        batch = [dict(sorted(sample.items())) for sample in batch]
        keys = batch[0].keys()
        values = list(zip(*[list(sample.values()) for sample in batch]))
        for index, key in enumerate(keys):
            value = values[index]
            if key in {"img", "text_feats", "semantic_mask", "sem_masks", "depth"}:
                value = torch.stack(value, 0)
            elif key == "visuals":
                value = torch.nn.utils.rnn.pad_sequence(value, batch_first=True)
            if key in {"masks", "keypoints", "bboxes", "cls", "segments", "obb", "pseudo_weight"}:
                value = torch.cat(value, 0)
            new_batch[key] = value
        if "batch_idx" in new_batch:
            indices = list(new_batch["batch_idx"])
            for image_idx, image_indices in enumerate(indices):
                indices[image_idx] = image_indices + image_idx
            new_batch["batch_idx"] = torch.cat(indices, 0)
        return new_batch

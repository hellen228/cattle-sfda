"""Local Ultralytics trainer/model extension for MORAL v0 (no package patching)."""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from typing import Any

from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import HELP_URL, img2label_paths
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG, LOCAL_RANK, LOGGER, RANK, TQDM
from ultralytics.utils.torch_utils import unwrap_model

from src.moral.dataset import MoralYOLODataset
from src.moral.loss import MoralV8DetectionLoss, validate_supported_model

MORAL_OVERRIDE_KEYS = {
    "moral_metadata_csv",
    "moral_images_csv",
    "moral_weight_mode",
    "moral_alpha",
    "moral_beta",
    "moral_w_min",
    "moral_verify_image_hashes",
    "moral_real_validation",
    "moral_validation_manifest",
}


class MoralDetectionModel(DetectionModel):
    """DetectionModel whose criterion is the local v8 MORAL implementation."""

    def init_criterion(self):
        validate_supported_model(self)
        return MoralV8DetectionLoss(self)


class ProjectCacheYOLODataset(YOLODataset):
    """Stock YOLO validation parser with its label cache confined to cattle-sfda/results."""

    def __init__(self, *args, cache_root: Path, **kwargs):
        self.project_cache_root = cache_root.resolve()
        super().__init__(*args, **kwargs)

    def get_labels(self):
        label_files = self.get_label_files()
        signature = hashlib.sha256("\n".join(map(str, label_files)).encode()).hexdigest()[:20]
        cache_path = self.project_cache_root / f"validation_labels_{signature}.cache"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache, exists = self._load_or_scan_cache(cache_path, self.get_cache_hash())
        nf, nm, ne, nc, count = cache.pop("results")
        if exists and LOCAL_RANK in {-1, 0}:
            TQDM(None, desc=f"{self.prefix}Scanning {cache_path}... {self.scan_summary(nf, nm, ne, nc)}",
                 total=count, initial=count)
            if cache["msgs"]:
                LOGGER.info("\n".join(cache["msgs"]))
        labels = cache["labels"]
        if not labels:
            issues = "\n  ".join(sorted(set(cache["msgs"]))) or "no error details"
            raise RuntimeError(f"No valid images found in {cache_path}.\n  {issues}\n{HELP_URL}")
        for key in ("hash", "version", "msgs"):
            cache.pop(key, None)
        self.im_files = [label["im_file"] for label in labels]
        self.verify_labels(labels, cache_path)
        return labels


class MoralDetectionTrainer(DetectionTrainer):
    """MORAL trainer; validation is fail-closed unless real labels are verified."""

    def __init__(self, cfg=DEFAULT_CFG, overrides: dict[str, Any] | None = None, _callbacks: dict | None = None):
        clean_overrides = dict(overrides or {})
        moral = {key: clean_overrides.pop(key, None) for key in MORAL_OVERRIDE_KEYS}
        if not moral["moral_metadata_csv"] or not moral["moral_images_csv"]:
            raise ValueError("Pase moral_metadata_csv y moral_images_csv al trainer MORAL.")
        self.moral_metadata_csv = Path(moral["moral_metadata_csv"]).expanduser().resolve(strict=True)
        self.moral_images_csv = Path(moral["moral_images_csv"]).expanduser().resolve(strict=True)
        self.moral_weight_mode = moral["moral_weight_mode"] or "combined"
        self.moral_alpha = 1.0 if moral["moral_alpha"] is None else float(moral["moral_alpha"])
        self.moral_beta = 1.0 if moral["moral_beta"] is None else float(moral["moral_beta"])
        self.moral_w_min = 0.05 if moral["moral_w_min"] is None else float(moral["moral_w_min"])
        self.moral_verify_image_hashes = (
            True if moral["moral_verify_image_hashes"] is None else bool(moral["moral_verify_image_hashes"])
        )
        self.moral_real_validation = bool(moral["moral_real_validation"] or False)
        self.moral_validation_manifest = (
            Path(moral["moral_validation_manifest"]).expanduser().resolve(strict=True)
            if moral["moral_validation_manifest"] else None
        )
        super().__init__(cfg, overrides=clean_overrides, _callbacks=_callbacks)
        # Keep logged/configured hyperparameters consistent with the B pipeline.
        for key in (
            "mosaic", "mixup", "cutmix", "copy_paste", "degrees", "translate", "scale", "shear",
            "perspective", "flipud", "fliplr",
        ):
            setattr(self.args, key, 0.0)

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        if mode != "train":
            if not self.args.val:
                raise RuntimeError("Validación desactivada; no se debe construir un dataset de validación.")
            if not self.moral_real_validation or self.moral_validation_manifest is None:
                raise RuntimeError(
                    "Se rechazó validación: requiere moral_real_validation=True y un manifiesto de anotaciones reales verificado."
                )
            self._verify_real_validation_manifest(img_path)
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            return ProjectCacheYOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=False,
                hyp=self.args,
                rect=True,
                cache=False,
                single_cls=self.args.single_cls or False,
                stride=stride,
                pad=0.5,
                prefix="val: ",
                task=self.args.task,
                classes=self.args.classes,
                data=self.data,
                fraction=1.0,
                cache_root=Path(__file__).resolve().parents[2] / "results/ultralytics_cache",
            )
        if self.args.classes is not None or self.args.single_cls:
            raise ValueError("MORAL v0 requiere conservar todas las clases originales (classes=None, single_cls=False).")
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return MoralYOLODataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            cache=False,  # no escribe copias/arrays de imágenes como cache de disco
            augment=True,
            hyp=self.args,
            prefix="train: ",
            rect=False,
            batch_size=batch or self.args.batch,
            stride=stride,
            pad=0.0,
            single_cls=False,
            classes=None,
            fraction=self.args.fraction,
            data=self.data,
            metadata_csv=self.moral_metadata_csv,
            images_csv=self.moral_images_csv,
            weight_mode=self.moral_weight_mode,
            alpha=self.moral_alpha,
            beta=self.moral_beta,
            w_min=self.moral_w_min,
            verify_image_hashes=self.moral_verify_image_hashes,
        )

    def _verify_real_validation_manifest(self, image_list: str | list[str]) -> None:
        """Require exact image allow-list with hashed, non-empty verified YOLO labels."""
        if isinstance(image_list, list):
            image_paths = [Path(path).expanduser().resolve(strict=True) for path in image_list]
        else:
            list_path = Path(image_list).expanduser().resolve(strict=True)
            if not list_path.is_file():
                raise ValueError("Real validation must use an explicit image-list .txt, not a directory scan.")
            image_paths = [
                Path(line.strip()).expanduser().resolve(strict=True)
                for line in list_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if not image_paths:
            raise ValueError("La lista de validación real está vacía.")
        expected_labels = {
            str(Path(label).expanduser().resolve(strict=True)): str(image)
            for image, label in zip(image_paths, img2label_paths([str(path) for path in image_paths]))
        }
        assert self.moral_validation_manifest is not None
        rows_by_image: dict[str, dict[str, str]] = {}
        with self.moral_validation_manifest.open(newline="", encoding="utf-8-sig") as stream:
            for line, row in enumerate(csv.DictReader(stream), start=2):
                image = str(Path(row.get("source_image", "")).expanduser().resolve(strict=True))
                if image in rows_by_image:
                    raise ValueError(f"Manifiesto real:{line}: imagen duplicada {image}.")
                rows_by_image[image] = row
        if set(rows_by_image) != {str(path) for path in image_paths}:
            raise ValueError("La lista de validación no coincide exactamente con moral_validation_manifest.")

        for image, row in rows_by_image.items():
            if row.get("annotation_kind", "").strip().lower() not in {"real_verified", "human_verified"}:
                raise ValueError(f"Validación rechazada: anotación no marcada como real verificada para {image}.")
            label_path = Path(row.get("annotation_path", "")).expanduser().resolve(strict=True)
            if str(label_path) not in expected_labels or expected_labels[str(label_path)] != image:
                raise ValueError(f"annotation_path no corresponde a la ruta YOLO de {image}.")
            for path, hash_key in ((Path(image), "image_sha256"), (label_path, "annotation_sha256")):
                expected_hash = row.get(hash_key, "").strip().lower()
                if not expected_hash:
                    raise ValueError(f"Falta {hash_key} para {path}.")
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                if actual_hash != expected_hash:
                    raise ValueError(f"SHA-256 distinto para {path}.")
            label_rows = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not label_rows:
                raise ValueError(f"Anotación real vacía para {image}.")
            for label in label_rows:
                if len(label) != 5:
                    raise ValueError(f"Formato YOLO inválido en {label_path}.")
                try:
                    class_id, *coords = map(float, label)
                except ValueError as exc:
                    raise ValueError(f"Valores YOLO no numéricos en {label_path}.") from exc
                if class_id != int(class_id) or not all(math.isfinite(value) and 0 <= value <= 1 for value in coords):
                    raise ValueError(f"Clase/coordenadas inválidas en {label_path}.")

    def validate(self):
        """Return no fitness for val=False, including Ultralytics' forced final epoch."""
        if not self.args.val:
            self.metrics = {}
            return {}, None
        if not self.moral_real_validation or self.moral_validation_manifest is None:
            raise RuntimeError("Validación activada sin manifiesto explícito de anotaciones reales verificadas.")
        return super().validate()

    def final_eval(self):
        """Ultralytics calls this unconditionally; skip unless verified real validation is opted in."""
        if not self.args.val:
            LOGGER.info("MORAL: final_eval omitida (val=False; no se evalúan pseudoetiquetas).")
            return
        if not self.moral_real_validation or self.moral_validation_manifest is None:
            raise RuntimeError("final_eval rechazada: no hay anotaciones reales verificadas declaradas.")
        super().final_eval()

    def set_class_weights(self):
        """MORAL v0 deliberately has no class-balance component."""
        if float(self.args.cls_pw) != 0.0:
            raise ValueError("MORAL v0 no implementa balance dinámico; configure cls_pw=0.")

    def get_model(self, cfg: str | None = None, weights=None, verbose: bool = True):
        """Build only a supported Detect+DFL model, then load provided weights."""
        model = self.set_model_names_for_load(
            MoralDetectionModel(
                cfg,
                nc=self.data["nc"],
                ch=self.data.get("channels", 3),
                verbose=verbose and RANK == -1,
            )
        )
        validate_supported_model(model)
        if weights:
            model.load(weights)
        return model

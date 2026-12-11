"""Ultralytics 8.4.163 initialization adapter; MORAL model/loss remain inherited.

BaseTrainer builds test_loader even with val=False and later reads its dataset
length. Provide inert metadata, not train images reused as fake validation.
"""
from __future__ import annotations

from copy import copy

import ultralytics
from ultralytics.models.yolo.detect.val import DetectionValidator

from src.moral.trainer import MoralDetectionTrainer


def _require_supported_version():
    if ultralytics.__version__ != "8.4.163":
        raise RuntimeError("El adaptador sin validación requiere Ultralytics 8.4.163; revisar antes de cambiar versión.")


class DisabledValidationDataset:
    """Only empty metadata for max_det/logging; never opens images or labels."""

    labels = ()
    im_files = ()

    def __len__(self):
        return 0

    def __getitem__(self, index):
        raise RuntimeError("Validación desactivada: no se pueden leer muestras de validación.")


class DisabledValidationLoader:
    """Satisfy initialization/cleanup metadata without constructing a DataLoader."""

    def __init__(self, batch_size):
        self.dataset = DisabledValidationDataset()
        self.batch_size = batch_size
        self.num_workers = 0

    def __len__(self):
        return 0

    def __iter__(self):
        raise RuntimeError("Validación desactivada: no se debe iterar el loader de validación.")

    def close(self):
        # No workers, files or allocated image tensors exist to release.
        return None


class DisabledDetectionValidator(DetectionValidator):
    """Keep standard metric/plot metadata for callbacks, but forbid evaluation."""

    def __call__(self, *args, **kwargs):
        raise RuntimeError("Validación desactivada: no se permite ejecutar el validator.")


class MoralTrainingOnlyTrainer(MoralDetectionTrainer):
    """Lifecycle compatibility only; inherit get_model, criterion and train data.

    Do not override _build_train_pipeline: optimizer, scheduler, accumulation,
    weight-decay scaling and max_det follow the exact upstream implementation.
    """

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        if mode == "val" and not self.args.val:
            _require_supported_version()
            return DisabledValidationLoader(batch_size)
        return super().get_dataloader(dataset_path, batch_size=batch_size, rank=rank, mode=mode)

    def get_validator(self):
        if not self.args.val:
            _require_supported_version()
            if not isinstance(self.test_loader, DisabledValidationLoader):
                raise RuntimeError("val=False requiere el loader inactivo, no un dataset real.")
            return DisabledDetectionValidator(self.test_loader, save_dir=self.save_dir,
                                             args=copy(self.args), _callbacks=self.callbacks)
        return super().get_validator()

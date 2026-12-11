import unittest
import tempfile
import hashlib
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

import yaml
from PIL import Image
from ultralytics.utils import DEFAULT_CFG

from ultralytics.models.yolo.detect.train import DetectionTrainer

from src.moral.trainer import MoralDetectionModel, MoralDetectionTrainer, ProjectCacheYOLODataset
from src.run_phase5_experiment import _assert_experiment_configs_shared, _assert_locked_configs, _verify_batch_effective


class MoralTrainerSafetyTests(unittest.TestCase):
    def _bare_trainer(self):
        trainer = object.__new__(MoralDetectionTrainer)
        trainer.args = SimpleNamespace(val=False)
        trainer.metrics = None
        trainer.moral_real_validation = False
        trainer.moral_validation_manifest = None
        return trainer

    def test_val_false_skips_forced_final_validation(self):
        trainer = self._bare_trainer()
        with patch.object(DetectionTrainer, "final_eval", side_effect=AssertionError("base final_eval called")):
            self.assertIsNone(trainer.final_eval())

    def test_val_false_returns_no_fitness_for_last_epoch(self):
        trainer = self._bare_trainer()
        self.assertEqual(trainer.validate(), ({}, None))

    def test_val_false_does_not_replace_the_custom_loss_factory(self):
        trainer = self._bare_trainer()
        sentinel = object()
        with patch('src.moral.trainer.validate_supported_model'), \
             patch('src.moral.trainer.MoralV8DetectionLoss', return_value=sentinel) as factory:
            trainer.validate()
            trainer.final_eval()
            model = object.__new__(MoralDetectionModel)
            self.assertIs(model.init_criterion(), sentinel)
            factory.assert_called_once_with(model)
        self.assertEqual(trainer.metrics, {})

    def test_real_validation_is_rejected_without_manifest(self):
        trainer = self._bare_trainer()
        trainer.args.val = True
        trainer.moral_real_validation = True
        with self.assertRaisesRegex(RuntimeError, "manifiesto explícito"):
            trainer.validate()

    def test_pseudo_validation_dataset_is_rejected_before_ultralytics_build(self):
        trainer = self._bare_trainer()
        with self.assertRaisesRegex(RuntimeError, "no se debe construir"):
            trainer.build_dataset("/unused/val.txt", mode="val")

    def test_e1_e3_e4_share_inputs_and_training_parameters(self):
        root = Path(__file__).resolve().parents[1]
        configs = {
            key: yaml.safe_load((root / f"configs/phase5/{key}.yaml").read_text())
            for key in ("E1", "E3", "E4")
        }
        excluded = {"experiment_id", "status", "name", "run_name", "weight_mode"}
        invariant_fields = {
            key: {field: value for field, value in cfg.items() if field not in excluded}
            for key, cfg in configs.items()
        }
        self.assertEqual(invariant_fields["E1"], invariant_fields["E3"])
        self.assertEqual(invariant_fields["E1"], invariant_fields["E4"])
        self.assertEqual([configs[key]["weight_mode"] for key in ("E1", "E3", "E4")],
                         ["uniform", "confidence", "combined"])
        run_names = [configs[key]["run_name"] for key in ("E1", "E3", "E4")]
        self.assertEqual(len(set(run_names)), 3)
        common = yaml.safe_load((root / "configs/phase5/common.yaml").read_text())
        self.assertFalse(common["val"])
        self.assertEqual(common["patience"], 0)
        self.assertFalse(common["moral"]["class_balance_enabled"])

    def test_validation_label_cache_is_redirected_to_project_cache_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = root / "dataset/images"
            labels = root / "dataset/labels"
            cache_root = root / "project/results/ultralytics_cache"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            Image.new("RGB", (24, 16)).save(images / "one.jpg")
            (labels / "one.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")
            dataset = ProjectCacheYOLODataset(
                img_path=str(images), imgsz=32, batch_size=1, augment=False, hyp=DEFAULT_CFG,
                rect=True, cache=False, single_cls=False, stride=32, pad=0.5, prefix="test val: ",
                task="detect", classes=None,
                data={"nc": 2, "names": {0: "stand", 1: "lying_down"}, "channels": 3},
                fraction=1.0, cache_root=cache_root,
            )
            self.assertEqual(len(dataset), 1)
            self.assertEqual(len(list(cache_root.glob("*.cache"))), 1)
            self.assertFalse((labels.with_suffix(".cache")).exists())

    def test_effective_batch_must_match_shared_lock(self):
        _verify_batch_effective({"batch": 8}, {"batch_size": 8}, 8)
        with self.assertRaisesRegex(ValueError, "Batch efectivo"):
            _verify_batch_effective({"batch": 16}, {"batch_size": 16}, 8)

    def test_inconsistent_runtime_experiment_configs_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for exp in ("E1", "E3", "E4"):
                cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / f"configs/phase5/{exp}.yaml").read_text())
                if exp == "E4":
                    cfg["data"] = "different-data.yaml"
                (root / f"{exp}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no comparten"):
                _assert_experiment_configs_shared(root)

    def test_locked_runtime_configs_reject_post_lock_batch_edit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root = Path(__file__).resolve().parents[1] / "configs/phase5"
            for exp in ("E1", "E3", "E4"):
                (root / f"{exp}.yaml").write_bytes((source_root / f"{exp}.yaml").read_bytes())
            common = root / "common.yaml"
            common.write_bytes((source_root / "common.yaml").read_bytes())
            digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            lock = {"common_config_sha256": digest(common),
                    "experiment_config_sha256": {exp: digest(root / f"{exp}.yaml") for exp in ("E1", "E3", "E4")}}
            _assert_locked_configs(root, common, lock)
            content = yaml.safe_load(common.read_text())
            content["batch"] = 8
            common.write_text(yaml.safe_dump(content), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "common.yaml cambió"):
                _assert_locked_configs(root, common, lock)


if __name__ == "__main__":
    unittest.main()

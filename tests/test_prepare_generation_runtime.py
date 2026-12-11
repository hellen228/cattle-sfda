import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from src.prepare_generation_runtime import prepare_runtime


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PrepareGenerationRuntimeTests(unittest.TestCase):
    def test_remote_runtime_remaps_paths_and_keeps_train_allowlist_exact(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "project"
            # A non-canonical mount also exercises Windows short-name/junction
            # normalization without requiring symlink privileges on either OS.
            alias_parent = Path(temp) / "path_alias"
            alias_parent.mkdir()
            data = alias_parent / ".." / "mounted_dataset_b"
            models = Path(temp) / "models"
            (root / "manifests").mkdir(parents=True)
            data.mkdir()
            models.mkdir()

            inventory_rows = []
            train_rows = []
            for index in range(461):
                split = "train" if index < 369 else "val"
                video_id = f"video{index:03d}"
                name = f"{video_id}_00001.jpg"
                image = data / name
                image.write_bytes(f"synthetic image {index}".encode())
                inventory_rows.append({
                    "source_set": "dataset_b_raw", "source_role": "target_unlabeled_images",
                    "source_root": "/old/DatasetB", "image_path": f"/old/DatasetB/{name}",
                    "image_name": name, "extension": ".jpg", "size_bytes": str(image.stat().st_size),
                    "sha256": digest(image), "duplicate_group": "", "video_id": video_id,
                    "video_id_source": "explicit", "frame_index": "1", "label_path": "",
                    "label_status": "not_expected", "existing_split": split,
                    "split_source": "student_manifest", "historical_pilot_related": "false",
                })
                if split == "train":
                    train_rows.append({
                        "source_set": "dataset_b_raw", "source_image": f"/old/DatasetB/{name}",
                        "image_name": name, "image_sha256": digest(image), "video_id": video_id,
                        "video_id_source": "explicit", "split": "legacy_train",
                        "split_source": "student_manifest", "historical_student_exposure": "yes",
                        "historical_unfiltered_pseudo_label": "", "historical_filtered_pseudo_label": "",
                        "annotation_kind": "pseudo", "annotation_provenance": "teacher",
                    })

            inventory_path = root / "manifests/dataset_inventory.csv"
            train_path = root / "manifests/phase5_train.csv"
            for path, rows in ((inventory_path, inventory_rows), (train_path, train_rows)):
                with path.open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)

            config = {
                "project": {"classes": {0: "stand", 1: "lying_down"}},
                "data": {"dataset_b": {"root": "/old/DatasetB"}},
                "models": {"teacher_best": "/old/teacher.pt", "morphological": "/old/morph.joblib",
                           "morphological_metadata": "/old/morph.json"},
                "pseudolabel_generation": {"inventory_manifest": "manifests/dataset_inventory.csv",
                                           "exclude_test_manifest": "splits/test.csv",
                                           "output_dir": "results/pseudolabels"},
            }
            (root / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
            teacher, morph, metadata = models / "teacher.pt", models / "morph.joblib", models / "morph.json"
            teacher.write_bytes(b"teacher artifact")
            morph.write_bytes(b"morph artifact")
            metadata.write_bytes(b"morph metadata")
            patched_hashes = {"teacher": digest(teacher), "morphology": digest(morph),
                              "morphology_metadata": digest(metadata)}
            with patch("src.prepare_generation_runtime.EXPECTED_SHA256", patched_hashes), patch(
                "src.prepare_generation_runtime.load_morphology_model",
                return_value=(object(), {0: 1, 1: 0}, {}),
            ):
                report = prepare_runtime(project_root=root, dataset_root=data, teacher_path=teacher,
                                         morphology_path=morph, morphology_metadata_path=metadata)

            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["dataset_b_images_verified"], 461)
            self.assertEqual(report["approved_train_images"], 369)
            self.assertFalse(report["data_copied"])
            runtime_train = Path(report["runtime_train_manifest"])
            with runtime_train.open(newline="", encoding="utf-8") as stream:
                remapped_rows = list(csv.DictReader(stream))
            self.assertEqual(len(remapped_rows), 369)
            expected_parent = data.resolve(strict=True)
            self.assertNotEqual(data, expected_parent)  # regression fixture must exercise normalization
            self.assertEqual({row["image_name"] for row in remapped_rows},
                             {row["image_name"] for row in train_rows})
            for row in remapped_rows:
                with self.subTest(image=row["image_name"]):
                    image = Path(row["source_image"])
                    self.assertTrue(image.is_absolute())
                    self.assertTrue(image.is_file())
                    self.assertEqual(image.resolve(strict=True).parent, expected_parent)
                    self.assertEqual(image.name, row["image_name"])
                    self.assertEqual(digest(image), row["image_sha256"])
            runtime_config = yaml.safe_load(Path(report["runtime_config"]).read_text())
            self.assertEqual(runtime_config["data"]["dataset_b"]["root"], str(data.resolve()))
            self.assertEqual(runtime_config["models"]["teacher_best"], str(teacher.resolve()))
            self.assertEqual(len(Path(report["runtime_train_image_list"]).read_text().splitlines()), 369)
            self.assertEqual(len(Path(report["runtime_val_image_list"]).read_text().splitlines()), 92)
            data_yaml = yaml.safe_load(Path(report["runtime_moral_data_yaml"]).read_text())
            self.assertEqual(data_yaml["path"], str(data.resolve()))
            self.assertEqual(json.loads(Path(root / "results/phase5_runtime/preflight.json").read_text())["inference_run"], False)


if __name__ == "__main__":
    unittest.main()

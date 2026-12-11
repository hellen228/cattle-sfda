import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from src.generate_pseudolabels import (
    _load_approved_training_images,
    generate,
    format_yolo_label,
    stable_detection_id,
    stable_image_id,
    write_label_file,
)
from src.validate_pseudolabels import validate_results
from src.validate_pseudolabels import _distribution


class FakeBoxes:
    def __init__(self, xyxy=None, classes=None, confidences=None):
        self.xyxy = xyxy or []
        self.cls = classes or []
        self.conf = confidences or []

    def __len__(self):
        return len(self.cls)


class FakeResult:
    orig_shape = (100, 200)

    def __init__(self, boxes):
        self.boxes = boxes


class FakeTeacher:
    names = {0: "stand", 1: "lying_down"}

    def predict(self, source, **kwargs):
        self.last_kwargs = kwargs
        if Path(source).name == "with_detection.jpg":
            boxes = FakeBoxes([[20, 10, 100, 70]], [0], [0.875])
        else:
            boxes = FakeBoxes()
        return [FakeResult(boxes)]


class FakeMorphology:
    classes_ = [0, 1]

    def predict_proba(self, _features):
        return [[0.25, 0.75]]


class PseudoLabelTests(unittest.TestCase):
    @staticmethod
    def _digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def test_reproducible_image_and_detection_ids(self):
        image_id = stable_image_id("video_a/frame_001.jpg")
        self.assertEqual(image_id, stable_image_id(Path("video_a/frame_001.jpg")))
        self.assertEqual(stable_detection_id(image_id, 2), stable_detection_id(image_id, 2))
        self.assertNotEqual(stable_detection_id(image_id, 2), stable_detection_id(image_id, 3))

    def test_yolo_text_format_is_normalized(self):
        self.assertEqual(format_yolo_label(1, (0.5, 0.375, 0.5, 0.5)),
                         "1 0.50000000 0.37500000 0.50000000 0.50000000")

    def test_score_distribution_is_deterministic(self):
        self.assertEqual(_distribution([])["count"], 0)
        distribution = _distribution([0.1, 0.3, 0.5, 0.9])
        self.assertEqual(distribution["count"], 4)
        self.assertAlmostEqual(distribution["min"], 0.1)
        self.assertAlmostEqual(distribution["median"], 0.4)
        self.assertAlmostEqual(distribution["mean"], 0.45)
        self.assertAlmostEqual(distribution["max"], 0.9)

    def test_no_detections_creates_explicit_empty_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.txt"
            count = write_label_file(path, [])
            self.assertEqual(count, 0)
            self.assertTrue(path.is_file())
            self.assertEqual(path.read_text(), "")

    def test_synthetic_generation_writes_metadata_and_image_status(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "with_detection.jpg").write_bytes(b"synthetic image one")
            (source / "empty.jpg").write_bytes(b"synthetic image two")
            teacher_weights = root / "teacher.pt"
            teacher_weights.write_bytes(b"synthetic weights")
            config = {
                "project": {"classes": {0: "stand", 1: "lying_down"}},
                "data": {"dataset_b": {"root": str(source)}},
                "models": {"teacher_best": str(teacher_weights)},
                "pseudolabel_generation": {
                    "teacher_confidence_threshold": 0.25,
                    "nms_iou": 0.7,
                    "image_size": 640,
                    "inventory_manifest": "missing-inventory.csv",
                    "exclude_test_manifest": "missing-test.csv",
                    "exclude_historical_pilot_related": True,
                    "audit_file": "pseudo_labels_audit.csv",
                    "image_manifest": "images.csv",
                },
            }
            output = root / "out"
            summary = generate(
                config=config,
                project_root=root,
                teacher=FakeTeacher(),
                morphology_model=FakeMorphology(),
                class_mapping={0: 1, 1: 0},
                metadata=None,
                output_dir=output,
                max_images=5,
            )
            with (output / "pseudo_labels_audit.csv").open(newline="", encoding="utf-8") as stream:
                metadata_rows = list(csv.DictReader(stream))
            with (output / "images.csv").open(newline="", encoding="utf-8") as stream:
                image_rows = list(csv.DictReader(stream))
            self.assertEqual(len(metadata_rows), 1)
            row = metadata_rows[0]
            self.assertTrue(row["image_id"].startswith("img_"))
            self.assertTrue(row["detection_id"].endswith(":det00000"))
            self.assertEqual(row["class_id"], "0")
            self.assertAlmostEqual(float(row["x_center"]), 0.3)
            self.assertAlmostEqual(float(row["y_center"]), 0.4)
            self.assertAlmostEqual(float(row["width"]), 0.4)
            self.assertAlmostEqual(float(row["height"]), 0.6)
            self.assertAlmostEqual(float(row["morphological_score"]), 0.75)
            self.assertEqual(row["video_id"], "")
            self.assertEqual(row["split"], "unassigned")
            self.assertEqual(row["nms_iou"], "0.7")
            self.assertEqual(row["morphology_threshold_applied"], "false")
            self.assertEqual(len(image_rows), 2)
            empty_row = next(item for item in image_rows if item["status"] == "no_detections")
            self.assertTrue((output / empty_row["label_path"]).is_file())
            self.assertEqual((output / empty_row["label_path"]).read_text(), "")
            self.assertEqual(summary["images_without_detections"], 1)
            self.assertFalse(summary["source_images_copied"])
            report = validate_results(output)
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(report["images"], 2)
            self.assertEqual(report["detections"], 1)
            self.assertEqual(report["class_counts"], {"0": 1})

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out"
            output.mkdir()
            (output / "keep.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                generate(config={}, project_root=Path(directory), teacher=None,
                         morphology_model=None, class_mapping=None, metadata=None,
                         output_dir=output)
            self.assertEqual((output / "keep.txt").read_text(), "keep")

    def test_final_test_image_is_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            test_image = source / "with_detection.jpg"
            test_image.write_bytes(b"reserved final-test image")
            (source / "empty.jpg").write_bytes(b"training candidate image")
            weights = root / "teacher.pt"
            weights.write_bytes(b"synthetic weights")
            test_manifest = root / "test.csv"
            with test_manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["split", "image_path"])
                writer.writeheader()
                writer.writerow({"split": "test", "image_path": str(test_image)})
            config = {
                "project": {"classes": {0: "stand", 1: "lying_down"}},
                "data": {"dataset_b": {"root": str(source)}},
                "models": {"teacher_best": str(weights)},
                "pseudolabel_generation": {
                    "teacher_confidence_threshold": 0.25,
                    "nms_iou": 0.7,
                    "image_size": 640,
                    "inventory_manifest": "missing-inventory.csv",
                    "exclude_test_manifest": "missing-test.csv",
                    "exclude_historical_pilot_related": True,
                    "audit_file": "metadata.csv",
                    "image_manifest": "images.csv",
                },
            }
            output = root / "out"
            summary = generate(
                config=config, project_root=root, teacher=FakeTeacher(),
                morphology_model=None, class_mapping=None, metadata=None,
                output_dir=output, extra_exclusion_manifests=[test_manifest],
            )
            with (output / "images.csv").open(newline="", encoding="utf-8") as stream:
                generated_paths = {row["source_image"] for row in csv.DictReader(stream)}
            self.assertNotIn(str(test_image.resolve()), generated_paths)
            self.assertEqual(summary["images_excluded"]["excluded_test_path"], 1)
            self.assertEqual(summary["images_processed"], 1)

    def test_full_generation_allowlist_requires_exact_audited_train_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "DatasetB"
            source.mkdir()
            train = source / "train.jpg"
            val = source / "val.jpg"
            train.write_bytes(b"approved train")
            val.write_bytes(b"legacy val")
            inventory = [
                {"source_set": "dataset_b_raw", "image_path": str(train), "sha256": self._digest(train),
                 "video_id": "v1", "existing_split": "train", "historical_pilot_related": "false"},
                {"source_set": "dataset_b_raw", "image_path": str(val), "sha256": self._digest(val),
                 "video_id": "v2", "existing_split": "val", "historical_pilot_related": "false"},
            ]
            manifest = root / "train.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["source_image", "image_sha256", "video_id", "split"])
                writer.writeheader()
                writer.writerow({"source_image": str(train), "image_sha256": self._digest(train), "video_id": "v1", "split": "legacy_train"})
            approved = _load_approved_training_images(manifest, source, inventory)
            self.assertEqual(set(approved), {str(train.resolve())})

            crossed_video_inventory = [dict(row) for row in inventory]
            crossed_video_inventory[1]["video_id"] = "v1"
            with self.assertRaisesRegex(ValueError, "videos cruzados entre splits"):
                _load_approved_training_images(manifest, source, crossed_video_inventory)

            # A manifest that includes legacy_val must fail closed.
            with manifest.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["source_image", "image_sha256", "video_id", "split"])
                writer.writerow({"source_image": str(val), "image_sha256": self._digest(val), "video_id": "v2", "split": "legacy_val"})
            with self.assertRaisesRegex(ValueError, "solo admite train"):
                _load_approved_training_images(manifest, source, inventory)

    def test_allowlist_rejects_pilot_hash_conflict_and_incomplete_train(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "DatasetB"
            source.mkdir()
            image = source / "candidate.jpg"
            image.write_bytes(b"pilot-associated")
            digest = self._digest(image)
            inventory = [{"source_set": "dataset_b_raw", "image_path": str(image), "sha256": digest,
                          "video_id": "v1", "existing_split": "train", "historical_pilot_related": "true"}]
            manifest = root / "train.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["source_image", "image_sha256", "video_id", "split"])
                writer.writeheader()
                writer.writerow({"source_image": str(image), "image_sha256": digest, "video_id": "v1", "split": "legacy_train"})
            with self.assertRaisesRegex(ValueError, "piloto histórico"):
                _load_approved_training_images(manifest, source, inventory)

            inventory[0]["historical_pilot_related"] = "false"
            # An empty/incomplete manifest does not silently generate on a subset.
            manifest.write_text("source_image,image_sha256,video_id,split\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "está vacío"):
                _load_approved_training_images(manifest, source, inventory)


if __name__ == "__main__":
    unittest.main()

import csv
import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image

from src.prepare_training_runtime import prepare_runtime


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PrepareTrainingRuntimeTests(unittest.TestCase):
    def _make_project(self, root):
        config_root = root / "configs/phase5"
        config_root.mkdir(parents=True)
        source = Path(__file__).resolve().parents[1] / "configs/phase5"
        for name in ("common.yaml", "E1.yaml", "E3.yaml", "E4.yaml"):
            shutil.copyfile(source / name, config_root / name)

    def _make_bundle(self, root):
        pseudo = root / "pseudolabels"
        (root / "images").mkdir(parents=True)
        (root / "models").mkdir()
        (pseudo / "labels").mkdir(parents=True)
        teacher = root / "models/teacher.pt"
        teacher.write_bytes(b"synthetic teacher")
        teacher_sha = digest(teacher)
        train_rows, image_rows, detection_rows = [], [], []
        image_fields = ["image_id", "video_id", "source_image", "source_relative_path", "image_sha256",
                        "label_path", "detection_count", "valid_detection_count", "invalid_detection_count",
                        "status", "split", "split_source"]
        audit_fields = ["image_id", "detection_id", "video_id", "class_id", "class_name", "x_center", "y_center",
                        "width", "height", "teacher_confidence", "morphological_score", "morphological_status",
                        "morphological_height", "morphological_area", "morphological_aspect_ratio", "source_model",
                        "source_model_sha256", "morphology_model", "morphology_model_sha256", "image_sha256",
                        "source_image", "source_relative_path", "label_path", "split", "split_source",
                        "confidence_threshold", "nms_iou", "max_detections", "morphology_tau_reference",
                        "morphology_threshold_applied", "geometry_status", "error_detail"]
        for index, (class_id, class_name, x) in enumerate(((0, "stand", "0.4"), (0, "stand", "0.5"),
                                                           (1, "lying_down", "0.6"))):
            name = f"{index}.jpg"
            image = root / "images" / name
            Image.new("RGB", (32, 24), color=(index, 20, 30)).save(image)
            image_sha = digest(image)
            image_id = f"img{index}"
            label_rel = f"labels/{index}.txt"
            detection_rows.append({"image_id": image_id, "detection_id": f"{image_id}:det00000", "video_id": f"v{index}",
                "class_id": str(class_id), "class_name": class_name, "x_center": x, "y_center": "0.5",
                "width": "0.2", "height": "0.3", "teacher_confidence": "0.75", "morphological_score": "0.65",
                "morphological_status": "scored_not_thresholded", "morphological_height": "0.3",
                "morphological_area": "0.06", "morphological_aspect_ratio": "0.666",
                "source_model": "/historical/teacher.pt", "source_model_sha256": teacher_sha,
                "morphology_model": "/historical/morph.joblib", "morphology_model_sha256": "morph-hash",
                "image_sha256": image_sha, "source_image": f"../images/{name}", "source_relative_path": name,
                "label_path": label_rel, "split": "legacy_train", "split_source": "fixture",
                "confidence_threshold": "0.25", "nms_iou": "0.7", "max_detections": "300",
                "morphology_tau_reference": "0.278317", "morphology_threshold_applied": "false",
                "geometry_status": "valid", "error_detail": ""})
            (pseudo / label_rel).write_text(
                f"{class_id} {float(x):.8f} 0.50000000 0.20000000 0.30000000\n", encoding="utf-8")
            image_rows.append({"image_id": image_id, "video_id": f"v{index}", "source_image": f"../images/{name}",
                "source_relative_path": name, "image_sha256": image_sha, "label_path": label_rel,
                "detection_count": "1", "valid_detection_count": "1", "invalid_detection_count": "0",
                "status": "labels_written", "split": "legacy_train", "split_source": "fixture"})
            train_rows.append({"source_set": "dataset_b_raw", "source_image": f"../images/{name}", "image_name": name,
                "image_sha256": image_sha, "video_id": f"v{index}", "video_id_source": "fixture",
                "split": "legacy_train", "split_source": "fixture", "historical_student_exposure": "no",
                "historical_unfiltered_pseudo_label": "", "historical_filtered_pseudo_label": "",
                "annotation_kind": "pseudo", "annotation_provenance": "teacher"})
        for name, fields, rows in (("images.csv", image_fields, image_rows),
                                   ("pseudo_labels_audit.csv", audit_fields, detection_rows),
                                   ("../manifests/phase5_train.csv", list(train_rows[0]), train_rows)):
            target = pseudo / name
            if name.startswith("../"):
                target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        summary = {"images_processed": 3, "detections": 3, "morphology_threshold_applied": False,
                   "source_model_sha256": teacher_sha}
        report = {"valid": True, "images": 3, "detections": 3,
                  "moral_dataset_compatibility": {"compatible": True}}
        (pseudo / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        (pseudo / "validation_retry.json").write_text(json.dumps(report), encoding="utf-8")
        entries = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            entries.append({"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size,
                            "sha256": digest(path)})
        (root / "integrity_manifest.json").write_text(json.dumps({
            "format": "cattle-sfda-training-bundle-v1", "teacher_sha256": teacher_sha,
            "counts": {"images": 3, "detections": 3}, "files": entries,
        }), encoding="utf-8")
        return teacher_sha

    def test_runtime_remaps_paths_preserves_fields_and_loads_moral_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            project, bundle = temp / "project", temp / "portable-bundle"
            project.mkdir()
            self._make_project(project)
            teacher_sha = self._make_bundle(bundle)
            with patch("src.prepare_training_bundle.TEACHER_SHA256", teacher_sha), \
                 patch("src.prepare_training_runtime.EXPECTED_IMAGE_COUNT", 3), \
                 patch("src.prepare_training_runtime.EXPECTED_DETECTION_COUNT", 3), \
                 patch("src.prepare_training_runtime.EXPECTED_CLASSES", {"stand": 2, "lying_down": 1}):
                result = prepare_runtime(project, bundle, batch_size=2)
            self.assertEqual(result["status"], "ready")
            self.assertEqual(result["moral_dataset"]["images_loaded"], 3)
            runtime = Path(result["runtime_root"])
            with (runtime / "pseudolabels/images.csv").open(encoding="utf-8") as stream:
                image_csv = list(csv.DictReader(stream))
            with (runtime / "pseudolabels/pseudo_labels_audit.csv").open(encoding="utf-8") as stream:
                audit_csv = list(csv.DictReader(stream))
            self.assertTrue(all(Path(row["source_image"]).is_file() for row in image_csv))
            self.assertTrue(all((runtime / "pseudolabels" / row["label_path"]).is_file() for row in audit_csv))
            self.assertEqual([row["detection_id"] for row in audit_csv], ["img0:det00000", "img1:det00000", "img2:det00000"])
            self.assertEqual([row["morphological_score"] for row in audit_csv], ["0.65"] * 3)
            self.assertEqual([row["class_name"] for row in audit_csv], ["stand", "stand", "lying_down"])
            self.assertEqual([row["x_center"] for row in audit_csv], ["0.4", "0.5", "0.6"])
            self.assertEqual([row["teacher_confidence"] for row in audit_csv], ["0.75"] * 3)
            self.assertEqual([row["video_id"] for row in audit_csv], ["v0", "v1", "v2"])
            self.assertNotIn("AAgainPFC", (runtime / "configs/phase5/E1.yaml").read_text(encoding="utf-8"))
            self.assertEqual(json.loads((runtime / "experiment_lock.json").read_text())["batch_size"], 2)

    def test_runtime_check_only_writes_nothing_and_missing_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            project, bundle = temp / "project", temp / "bundle"
            project.mkdir()
            self._make_project(project)
            teacher_sha = self._make_bundle(bundle)
            with patch("src.prepare_training_bundle.TEACHER_SHA256", teacher_sha), \
                 patch("src.prepare_training_runtime.EXPECTED_IMAGE_COUNT", 3), \
                 patch("src.prepare_training_runtime.EXPECTED_DETECTION_COUNT", 3), \
                 patch("src.prepare_training_runtime.EXPECTED_CLASSES", {"stand": 2, "lying_down": 1}):
                result = prepare_runtime(project, bundle, batch_size=4, check_only=True)
                self.assertFalse(result["would_write"])
                self.assertFalse((project / "results/phase5_runtime").exists())
                (bundle / "images/0.jpg").write_bytes(b"bad hash")
                with self.assertRaisesRegex(ValueError, "Integridad incorrecta"):
                    prepare_runtime(project, bundle, batch_size=4, check_only=True)


if __name__ == "__main__":
    unittest.main()

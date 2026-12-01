import csv
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
from ultralytics.utils import DEFAULT_CFG

from src.moral.dataset import MoralYOLODataset


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MoralDatasetTests(unittest.TestCase):
    def _make_dataset(self, directory, *, reverse_csv=True, duplicate=False, include_unmanifested_val=False,
                      weight_mode="combined"):
        root = Path(directory)
        image_root = root / "source_images"
        output = root / "pseudolabels"
        labels_root = output / "labels"
        image_root.mkdir(parents=True)
        labels_root.mkdir(parents=True)
        image_records = []
        metadata_records = []
        specs = [
            ("img_a", "a.jpg", [
                (0, (0.30, 0.45, 0.20, 0.30), 0.90, 0.80),
                (1, (0.70, 0.55, 0.25, 0.35), 0.70, 0.60),
            ]),
            ("img_b", "b.jpg", [(1, (0.50, 0.50, 0.40, 0.20), 0.80, 0.50)]),
        ]
        if duplicate:
            class_id, box, _, _ = specs[0][2][0]
            specs[0][2].append((class_id, box, 0.40, 0.90))
        for image_id, filename, detections in specs:
            image_path = image_root / filename
            Image.new("RGB", (80, 48), color=(32, 64, 96)).save(image_path)
            label_rel = f"labels/{Path(filename).stem}.txt"
            image_records.append({
                "image_id": image_id,
                "video_id": "",
                "source_image": str(image_path.resolve()),
                "source_relative_path": filename,
                "image_sha256": sha256(image_path),
                "label_path": label_rel,
                "detection_count": str(len(detections)),
                "valid_detection_count": str(len(detections)),
                "invalid_detection_count": "0",
                "status": "labels_written",
                "split": "legacy_train",
                "split_source": "synthetic",
            })
            for index, (class_id, box, confidence, morphology) in enumerate(detections):
                metadata_records.append({
                    "image_id": image_id,
                    "detection_id": f"{image_id}:det{index:05d}",
                    "video_id": "",
                    "class_id": str(class_id),
                    "class_name": "stand" if class_id == 0 else "lying_down",
                    "x_center": str(box[0]),
                    "y_center": str(box[1]),
                    "width": str(box[2]),
                    "height": str(box[3]),
                    "teacher_confidence": str(confidence),
                    "morphological_score": str(morphology),
                    "morphological_status": "scored_not_thresholded",
                    "source_model": "synthetic",
                    "source_model_sha256": "synthetic",
                    "morphology_model": "synthetic",
                    "morphology_model_sha256": "synthetic",
                    "image_sha256": sha256(image_path),
                    "source_image": str(image_path.resolve()),
                    "source_relative_path": filename,
                    "label_path": label_rel,
                    "split": "legacy_train",
                    "split_source": "synthetic",
                    "confidence_threshold": "0.25",
                    "nms_iou": "0.7",
                    "max_detections": "300",
                    "morphology_tau_reference": "0.278317",
                    "morphology_threshold_applied": "false",
                    "geometry_status": "valid",
                    "error_detail": "",
                })
            ordered = [r for r in metadata_records if r["image_id"] == image_id]
            label_lines = []
            for row in ordered:
                label_lines.append(
                    f"{row['class_id']} {float(row['x_center']):.8f} {float(row['y_center']):.8f} "
                    f"{float(row['width']):.8f} {float(row['height']):.8f}"
                )
            (output / label_rel).write_text("\n".join(label_lines) + "\n", encoding="utf-8")
        if include_unmanifested_val:
            validation_image = image_root / "val.jpg"
            Image.new("RGB", (80, 48)).save(validation_image)
            (labels_root / "val.txt").write_text("", encoding="utf-8")
            image_records.append({
                "image_id": "img_val",
                "video_id": "",
                "source_image": str(validation_image.resolve()),
                "source_relative_path": "val.jpg",
                "image_sha256": sha256(validation_image),
                "label_path": "labels/val.txt",
                "detection_count": "0",
                "valid_detection_count": "0",
                "invalid_detection_count": "0",
                "status": "no_detections",
                "split": "legacy_val",
                "split_source": "synthetic",
            })
        if reverse_csv:
            metadata_records.reverse()
        image_csv = output / "images.csv"
        metadata_csv = output / "pseudo_labels_audit.csv"
        with image_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=image_records[0].keys())
            writer.writeheader()
            writer.writerows(image_records)
        with metadata_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=metadata_records[0].keys())
            writer.writeheader()
            writer.writerows(metadata_records)
        hyp = SimpleNamespace(**vars(DEFAULT_CFG))
        dataset = MoralYOLODataset(
            img_path=str(image_root),
            imgsz=64,
            cache=False,
            augment=True,
            hyp=hyp,
            prefix="test: ",
            rect=False,
            batch_size=2,
            stride=32,
            pad=0.0,
            single_cls=False,
            classes=None,
            data={"nc": 2, "names": {0: "stand", 1: "lying_down"}, "channels": 3},
            metadata_csv=metadata_csv,
            images_csv=image_csv,
            weight_mode=weight_mode,
            alpha=1,
            beta=1,
            w_min=0.05,
        )
        return dataset, metadata_records

    def test_csv_rows_are_authoritative_and_batch_weights_stay_aligned(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, _ = self._make_dataset(directory, reverse_csv=True)
            self.assertEqual(len(dataset), 2)
            sample0 = dataset[0]
            sample1 = dataset[1]
            self.assertEqual(sample0["cls"].view(-1).tolist(), [0.0, 1.0])
            self.assertEqual(sample1["cls"].view(-1).tolist(), [1.0])
            self.assertEqual(sample0["pseudo_weight"].shape[0], 2)
            self.assertEqual(sample1["pseudo_weight"].shape[0], 1)
            batch = dataset.collate_fn([sample0, sample1])
            self.assertEqual(batch["batch_idx"].tolist(), [0.0, 0.0, 1.0])
            self.assertEqual(batch["cls"].view(-1).tolist(), [0.0, 1.0, 1.0])
            self.assertEqual(batch["pseudo_weight"].numel(), batch["cls"].shape[0])
            expected = [0.9 * 0.8, 0.7 * 0.6, 0.8 * 0.5]
            for actual, wanted in zip(batch["pseudo_weight"].tolist(), expected):
                self.assertAlmostEqual(actual, wanted, places=6)

    def test_exact_duplicate_rows_preserve_distinct_ids_and_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, _ = self._make_dataset(directory, duplicate=True)
            sample = dataset[0]
            self.assertEqual(len(sample["bboxes"]), 3)
            self.assertEqual(len(set(sample["pseudo_weight"].tolist())), 3)

    def test_only_identity_preserving_transforms_are_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, _ = self._make_dataset(directory)
            transform_names = [type(transform).__name__ for transform in dataset.transforms.transforms]
            self.assertEqual(transform_names, ["LetterBox", "RandomHSV", "MoralFormat"])
            self.assertFalse({"Mosaic", "MixUp", "CutMix", "CopyPaste", "RandomPerspective"} & set(transform_names))

    def test_validation_split_is_not_loaded_as_train(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset, _ = self._make_dataset(directory, include_unmanifested_val=True)
            validation_image = Path(directory) / "source_images" / "val.jpg"
            self.assertNotIn(str(validation_image.resolve()), dataset.im_files)

    def test_each_weight_mode_recomputes_weights_from_the_same_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            uniform, _ = self._make_dataset(root / "uniform", weight_mode="uniform")
            confidence, _ = self._make_dataset(root / "confidence", weight_mode="confidence")
            combined, _ = self._make_dataset(root / "combined", weight_mode="combined")
            weights = {
                "uniform": uniform[0]["pseudo_weight"].tolist(),
                "confidence": confidence[0]["pseudo_weight"].tolist(),
                "combined": combined[0]["pseudo_weight"].tolist(),
            }
            self.assertEqual(weights["uniform"], [1.0, 1.0])
            self.assertNotEqual(weights["uniform"], weights["confidence"])
            self.assertNotEqual(weights["confidence"], weights["combined"])


if __name__ == "__main__":
    unittest.main()

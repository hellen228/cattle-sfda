import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.prepare_training_bundle import MANIFEST_NAME, verify_extracted_bundle


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PrepareTrainingBundleTests(unittest.TestCase):
    def _bundle(self, root):
        (root / "models").mkdir(parents=True)
        teacher = root / "models/teacher.pt"
        teacher.write_bytes(b"synthetic teacher")
        (root / "images").mkdir()
        image = root / "images/a.jpg"
        image.write_bytes(b"synthetic image")
        files = []
        for path in (teacher, image):
            files.append({"path": path.relative_to(root).as_posix(), "size_bytes": path.stat().st_size,
                          "sha256": digest(path)})
        (root / MANIFEST_NAME).write_text(json.dumps({
            "format": "cattle-sfda-training-bundle-v1", "teacher_sha256": digest(teacher),
            "counts": {"images": 1, "detections": 1}, "files": files,
        }), encoding="utf-8")
        return teacher, image

    def test_verify_bundle_accepts_exact_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher, _ = self._bundle(root)
            with patch("src.prepare_training_bundle.TEACHER_SHA256", digest(teacher)):
                result = verify_extracted_bundle(root)
            self.assertEqual(result["status"], "verified")
            self.assertEqual(result["members"], 2)

    def test_verify_bundle_rejects_missing_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher, image = self._bundle(root)
            with patch("src.prepare_training_bundle.TEACHER_SHA256", digest(teacher)):
                image.unlink()
                with self.assertRaisesRegex(ValueError, "Miembros ausentes"):
                    verify_extracted_bundle(root)
                image.write_bytes(b"synthetic image")
                (root / "unauthorized.jpg").write_bytes(b"evaluation image")
                with self.assertRaisesRegex(ValueError, "extra"):
                    verify_extracted_bundle(root)

    def test_verify_bundle_rejects_wrong_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            teacher, image = self._bundle(root)
            image.write_bytes(b"corrupted image")
            with patch("src.prepare_training_bundle.TEACHER_SHA256", digest(teacher)):
                with self.assertRaisesRegex(ValueError, "Integridad incorrecta"):
                    verify_extracted_bundle(root)


if __name__ == "__main__":
    unittest.main()

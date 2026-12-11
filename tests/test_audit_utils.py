import unittest

from src.audit_utils import (
    duplicate_groups,
    label_status,
    propose_video_roles,
    resolve_video,
    shared_splits_by_video,
)


class AuditUtilityTests(unittest.TestCase):
    def test_detects_exact_duplicate_hashes(self):
        rows = [
            {"sha256": "abc", "image_path": "a.jpg"},
            {"sha256": "abc", "image_path": "copy.jpg"},
            {"sha256": "def", "image_path": "other.jpg"},
        ]
        groups = duplicate_groups(rows, "sha256")
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 2)

    def test_detects_shared_video_between_splits(self):
        rows = [
            {"video_id": "vid-1", "split": "train"},
            {"video_id": "vid-1", "split": "val"},
            {"video_id": "vid-2", "split": "train"},
        ]
        self.assertEqual(shared_splits_by_video(rows), {"vid-1": {"train", "val"}})

    def test_missing_expected_label_is_reported(self):
        from pathlib import Path
        self.assertEqual(label_status(True, Path("/not/present/label.txt")), "missing")
        self.assertEqual(label_status(False, None), "not_expected")

    def test_unknown_video_is_left_unassigned_not_inferred(self):
        video_id, status = resolve_video(
            __import__("pathlib").Path("800_00001.jpg"), {}, {}
        )
        self.assertEqual(video_id, "")
        self.assertEqual(status, "not_determined")

    def test_video_proposal_is_reproducible_for_seed(self):
        ids = [f"video-{i}" for i in range(20)]
        self.assertEqual(propose_video_roles(ids, 42), propose_video_roles(reversed(ids), 42))
        self.assertNotEqual(propose_video_roles(ids, 42), propose_video_roles(ids, 7))


if __name__ == "__main__":
    unittest.main()

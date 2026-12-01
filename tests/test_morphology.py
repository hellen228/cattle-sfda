import unittest

from src.moral.morphology import (
    FEATURE_NAMES,
    morphological_features,
    normalize_xyxy,
    score_morphology,
    validate_model_compatibility,
    validate_normalized_box,
)


class FakeMorphologyModel:
    classes_ = [0, 1]

    def predict_proba(self, _features):
        # sklearn class order is explicitly [0, 1].
        return [[0.2, 0.8]]


class MorphologyTests(unittest.TestCase):
    def test_xyxy_normalizes_to_yolo_xywh(self):
        self.assertEqual(normalize_xyxy(100, 50, 300, 250, 400, 400), (0.5, 0.375, 0.5, 0.5))

    def test_legacy_morphology_features(self):
        features = morphological_features(width=0.4, height=0.5)
        self.assertEqual(features["height"], 0.5)
        self.assertAlmostEqual(features["area"], 0.2)
        self.assertAlmostEqual(features["aspect_ratio"], 0.4 / (0.5 + 1e-6))
        self.assertEqual(tuple(features), FEATURE_NAMES)

    def test_explicit_yolo_to_morphology_class_mapping(self):
        model = FakeMorphologyModel()
        metadata = {
            "positive_class": "stand",
            "negative_class": "lying_down",
            "features": ["height", "area", "aspect_ratio"],
        }
        mapping = validate_model_compatibility(
            model, metadata, {0: "stand", 1: "lying_down"}
        )
        self.assertEqual(mapping, {0: 1, 1: 0})
        _, stand_score = score_morphology(model, mapping, 0, width=0.4, height=0.5)
        _, lying_score = score_morphology(model, mapping, 1, width=0.4, height=0.5)
        self.assertEqual(stand_score, 0.8)
        self.assertEqual(lying_score, 0.2)

    def test_invalid_geometry_is_rejected(self):
        for box in [(0.5, 0.5, 0.0, 0.2), (float("nan"), 0.5, 0.2, 0.2), (0.05, 0.5, 0.2, 0.2)]:
            with self.subTest(box=box), self.assertRaises(ValueError):
                validate_normalized_box(*box)
        with self.assertRaises(ValueError):
            normalize_xyxy(-1, 0, 10, 10, 100, 100)

    def test_wrong_model_encoding_is_rejected(self):
        class WrongEncoding:
            classes_ = [1, 2]
        with self.assertRaises(ValueError):
            validate_model_compatibility(WrongEncoding())


if __name__ == "__main__":
    unittest.main()

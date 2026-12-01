import unittest

from src.moral.reliability import compute_pseudo_weight


class ReliabilityTests(unittest.TestCase):
    def test_all_modes_and_clipping(self):
        self.assertEqual(compute_pseudo_weight(None, None, mode="uniform"), 1.0)
        self.assertAlmostEqual(compute_pseudo_weight(0.64, None, mode="confidence", alpha=0.5), 0.8)
        self.assertAlmostEqual(compute_pseudo_weight(None, 0.25, mode="morphology", beta=0.5), 0.5)
        self.assertAlmostEqual(compute_pseudo_weight(0.8, 0.5, mode="combined", alpha=2, beta=1), 0.32)
        self.assertEqual(compute_pseudo_weight(0.0, 0.0, mode="combined", w_min=0.07), 0.07)

    def test_rejects_invalid_configuration_and_scores(self):
        for kwargs in (
            (0.5, 0.5, {"mode": "invalid"}),
            (0.5, 0.5, {"mode": "confidence", "w_min": 0}),
            (0.5, 0.5, {"mode": "morphology", "w_min": 1.1}),
            (0.5, 0.5, {"mode": "combined", "alpha": -1}),
            (None, 0.5, {"mode": "confidence"}),
            (0.5, None, {"mode": "morphology"}),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                compute_pseudo_weight(kwargs[0], kwargs[1], **kwargs[2])
        with self.assertRaises(ValueError):
            compute_pseudo_weight(float("nan"), 0.5, mode="combined")


if __name__ == "__main__":
    unittest.main()

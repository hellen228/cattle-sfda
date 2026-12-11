import unittest

import numpy as np

from src.evaluate_preliminary import calculate_metrics, operating_counts, spatial_pairs, standard_matches


def gt(*rows):
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def predictions(*rows):
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


class PreliminaryEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.target = gt([0, .1, .1, .4, .4])
        self.perfect = [.1, .1, .4, .4, .9, 0]

    def test_perfect_prediction(self):
        rows = operating_counts(self.target, predictions(self.perfect))
        self.assertEqual((rows[0]['TP'], rows[0]['FP'], rows[0]['FN']), (1,0,0))
        self.assertTrue(standard_matches(self.target, predictions(self.perfect)).all())

    def test_duplicate_prediction(self):
        rows = operating_counts(self.target, predictions(self.perfect, self.perfect))
        self.assertEqual((rows[0]['TP'], rows[0]['FP'], rows[0]['FN']), (1,1,0))

    def test_wrong_class(self):
        rows = operating_counts(self.target, predictions([.1,.1,.4,.4,.9,1]))
        self.assertEqual(rows[0]['FN'], 1)
        self.assertEqual(rows[1]['FP'], 1)
        self.assertEqual(sum(r['TP'] for r in rows), 0)

    def test_missing_object(self):
        targets = gt([0,.1,.1,.4,.4], [1,.6,.6,.9,.9])
        rows = operating_counts(targets, predictions(self.perfect))
        self.assertEqual(rows[1]['FN'], 1)

    def test_false_positive(self):
        rows = operating_counts(self.target, predictions(self.perfect, [.6,.6,.9,.9,.8,0]))
        self.assertEqual((rows[0]['TP'],rows[0]['FP']), (1,1))

    def test_image_without_predictions(self):
        rows = operating_counts(self.target, predictions())
        self.assertEqual((rows[0]['TP'],rows[0]['FP'],rows[0]['FN']), (0,0,1))

    def test_empty_ground_truth(self):
        rows = operating_counts(gt(), predictions(self.perfect))
        self.assertEqual(rows[0]['FP'], 1)

    def test_one_prediction_cannot_match_two_objects(self):
        targets = gt([0,.1,.1,.4,.4], [0,.1,.1,.4,.4])
        rows = operating_counts(targets, predictions(self.perfect))
        self.assertEqual((rows[0]['TP'], rows[0]['FN']), (1,1))
        self.assertEqual(len(spatial_pairs(targets, predictions(self.perfect))), 1)

    def test_microaggregation_not_macroaverage(self):
        targets = {'a': gt([0,.1,.1,.4,.4], [0,.6,.6,.9,.9], [1,.1,.6,.4,.9])}
        preds = {'a': predictions(self.perfect, [.6,.6,.9,.9,.9,0])}
        overall, classes, *_ = calculate_metrics(targets, preds)
        self.assertAlmostEqual(overall['Precision'], 1)
        self.assertAlmostEqual(overall['Recall'], 2/3)
        self.assertAlmostEqual(overall['F1'], .8)
        self.assertNotEqual(overall['Recall'], np.mean([r['Recall'] for r in classes]))

    def test_low_confidence_predictions_count_for_ap_not_operating_point(self):
        preds = predictions([.1,.1,.4,.4,.05,0])
        overall, classes, *_ = calculate_metrics({'a': self.target}, {'a': preds})
        self.assertEqual(overall['TP'], 0)
        self.assertEqual(overall['FN'], 1)
        self.assertGreater(classes[0]['AP50'], .99)
        self.assertGreater(classes[0]['AP50_95'], .99)

    def test_operating_point_rematches_after_confidence_filter(self):
        # Low-conf exact overlap must not steal the match from a slightly worse high-conf box.
        preds = predictions([.1,.1,.4,.4,.05,0], [.1,.1,.39,.39,.9,0])
        self.assertEqual(operating_counts(self.target, preds)[0]['TP'], 1)

    def test_classification_diagnostic_is_separate(self):
        preds = predictions([.1,.1,.4,.4,.9,1])
        self.assertEqual(len(spatial_pairs(self.target, preds, class_aware=False)), 1)
        self.assertEqual(len(spatial_pairs(self.target, preds, class_aware=True)), 0)


if __name__ == '__main__':
    unittest.main()

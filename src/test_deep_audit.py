import unittest

import numpy as np

from .deep_audit import (
    category_breakdown, choose_fpr_threshold, find_port_columns, operating_point,
)


class DeepAuditTests(unittest.TestCase):
    def test_fpr_threshold_is_smallest_allowed_candidate_including_ties(self):
        generator = np.random.default_rng(0)
        targets = generator.integers(0, 2, 400)
        probabilities = np.round(generator.random(400), 2)
        negatives = probabilities[targets == 0]
        for max_fpr in [0.5, 0.1, 0.05, 0.01, 0.0]:
            choice = choose_fpr_threshold(targets, probabilities, max_fpr)
            allowed = [value for value in np.unique(probabilities)
                       if (negatives >= value).mean() <= max_fpr]
            if allowed:
                self.assertEqual(choice['threshold'], min(allowed))
            else:
                self.assertGreater(choice['threshold'], probabilities.max())
            self.assertEqual(choice['threshold_is_observed_validation_probability'], bool(allowed))
            self.assertLessEqual((negatives >= choice['threshold']).mean(), max_fpr)
            self.assertEqual(choice['selection_partition'], 'validation_only')

    def test_fpr_threshold_falls_back_above_maximum_when_no_candidate_is_allowed(self):
        targets = np.array([0, 0, 1])
        probabilities = np.array([0.9, 0.9, 0.9])
        choice = choose_fpr_threshold(targets, probabilities, 0.0)
        self.assertGreater(choice['threshold'], 0.9)
        self.assertFalse(choice['threshold_is_observed_validation_probability'])
        self.assertEqual(operating_point(targets, probabilities, choice['threshold'])['false_positives'], 0)

    def test_operating_point_counts_and_rates(self):
        targets = np.array([0, 0, 0, 0, 1, 1])
        probabilities = np.array([0.1, 0.2, 0.6, 0.5, 0.5, 0.4])
        point = operating_point(targets, probabilities, 0.5)
        self.assertEqual([point['true_negatives'], point['false_positives'],
                          point['false_negatives'], point['true_positives']], [2, 2, 1, 1])
        self.assertEqual(point['false_positive_rate'], 0.5)
        self.assertEqual(point['attack_recall'], 0.5)
        self.assertAlmostEqual(point['attack_precision'], 1 / 3)
        self.assertEqual(point['attack_f1'], 0.4)
        self.assertEqual(point['accuracy'], 0.5)

    def test_category_breakdown_separates_attack_recall_and_normal_fpr(self):
        categories = np.array(['Probing', 'Probing', 'Bruteforce', 'Bruteforce-XML',
                               'XMRIGCC CryptoMiner', 'Benign', 'Benign', 'Background'], dtype=object)
        targets = np.array([1, 1, 1, 1, 1, 0, 0, 0])
        probabilities = np.array([0.9, 0.1, 0.9, 0.1, 0.5, 0.9, 0.1, 0.1])
        rows = {row['traffic_category']: row
                for row in category_breakdown(categories, targets, probabilities, 0.5)}
        self.assertEqual(rows['Probing']['recall'], 0.5)
        self.assertEqual(rows['Bruteforce-XML']['recall'], 0.0)
        self.assertEqual(rows['XMRIGCC CryptoMiner']['recall'], 1.0)
        self.assertEqual(rows['Benign']['false_positive_rate'], 0.5)
        self.assertEqual(rows['Background']['false_positive_rate'], 0.0)
        with self.assertRaises(ValueError):
            category_breakdown(categories, 1 - targets, probabilities, 0.5)
        with self.assertRaises(ValueError):
            category_breakdown(categories[:-1], targets[:-1], probabilities[:-1], 0.5)

    def test_port_columns_are_detected_by_name(self):
        names = ['originp', 'responp', 'flow_duration', 'fwd_pkts_per_sec', 'dst_port']
        self.assertEqual(find_port_columns(names), ['originp', 'responp', 'dst_port'])


if __name__ == '__main__':
    unittest.main()

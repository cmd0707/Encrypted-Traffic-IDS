import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .diagnose_bottleneck import (
    choose_validation_threshold, distribution, metrics_at_threshold,
    select_traffic_features, verify_row_mapping,
)


class DiagnosisTests(unittest.TestCase):
    def test_feature_policy_excludes_labels_identifiers_and_row_numbers(self):
        frame = pd.DataFrame({
            'Label': [0, 1], 'traffic_category': ['Benign', 'Attack'],
            'Unnamed: 0': [9, 10], 'Unnamed: 0.1': [0, 1], 'row_index': [0, 1],
            'uid': [7, 8], 'originh': [1, 2], 'responh': [3, 4], 'src_ip': [5, 6],
            'flow_id': [100, 101], 'originp': [80, 443], 'responp': [443, 80],
            'flow_duration': [0.1, 0.2], 'text': ['a', 'b'],
        })
        names, excluded = select_traffic_features(frame)
        self.assertEqual(names, ['originp', 'responp', 'flow_duration'])
        self.assertEqual(len(excluded), 11)
        self.assertEqual(excluded['src_ip'], 'network_or_unique_identifier')

    def test_exact_threshold_search_matches_brute_force_including_ties(self):
        y = np.array([0, 1, 1, 0, 1, 0])
        probabilities = np.array([0.8, 0.8, 0.4, 0.4, 0.2, 0.1])
        choice = choose_validation_threshold(y, probabilities)
        candidates = np.unique(probabilities)
        scores = [f1_score(y, probabilities >= threshold) for threshold in candidates]
        best = np.flatnonzero(np.asarray(scores) == max(scores))[-1]
        self.assertEqual(choice['threshold'], candidates[best])
        self.assertAlmostEqual(choice['attack_f1'], scores[best])
        self.assertEqual(choice['selection_partition'], 'validation_only')

    def test_mapping_uses_original_indices_not_cleaned_positions(self):
        retained = np.arange(20, 220, 2)
        labels = np.tile([0, 0, 0, 0, 1], 20)
        raw_labels = np.zeros(250, dtype=int)
        raw_labels[retained] = labels
        positions = np.arange(len(labels))
        train, test = train_test_split(positions, test_size=0.2, stratify=labels, random_state=42)
        fit, validation = train_test_split(train, test_size=0.2, stratify=labels[train], random_state=42)
        splits = {'fit': retained[fit], 'validation': retained[validation], 'test': retained[test]}
        result = verify_row_mapping(retained, labels, splits, splits['test'], labels[test], raw_labels, 42)
        self.assertEqual(result['mismatched_target_count'], 0)
        self.assertTrue(result['not_cleaned_contiguous_position'])
        with self.assertRaises(AssertionError):
            verify_row_mapping(retained, labels, splits, test, labels[test], raw_labels, 42)
        wrong_targets = labels[test].copy()
        wrong_targets[0] = 1 - wrong_targets[0]
        with self.assertRaises(AssertionError):
            verify_row_mapping(retained, labels, splits, splits['test'], wrong_targets, raw_labels, 42)

    def test_metrics_and_distributions_preserve_raw_labels(self):
        result = distribution(np.array(['Benign', 'Background', 'Probing']), np.array([0, 0, 1]))
        self.assertEqual(result['raw_Label'], {'0': 2, '1': 1})
        self.assertEqual(result['traffic_category']['Background'], 1)
        metrics = metrics_at_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
        self.assertEqual(metrics['confusion_matrix'], [[2, 0], [0, 2]])
        self.assertEqual(metrics['pr_auc'], 1.0)
        self.assertEqual(metrics['attack_precision'], 1.0)
        self.assertEqual(metrics['attack_recall'], 1.0)
        self.assertEqual(metrics['attack_f1'], 1.0)


if __name__ == '__main__':
    unittest.main()

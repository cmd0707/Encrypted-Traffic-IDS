from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .data import prepare_data, split_and_preprocess
from .losses import BinaryFocalLoss, make_loss
from .metrics import binary_metrics
from .model import AttentionBiLSTM


class DataTests(unittest.TestCase):
    def test_preprocessing_never_fits_validation_or_test(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(500, 35))
        y = np.tile([0, 0, 0, 0, 1], 100)
        names = [f'feature_{i}' for i in range(35)]
        initial = split_and_preprocess(X, y, names)
        changed = X.copy()
        held_out = np.concatenate([initial.val_indices, initial.test_indices])
        changed[held_out] = 1e6
        second = split_and_preprocess(changed, y, names)
        np.testing.assert_array_equal(initial.fit_indices, second.fit_indices)
        np.testing.assert_allclose(initial.X_fit, second.X_fit)
        np.testing.assert_allclose(initial.preprocessing['scaler'].data_max_,
                                   second.preprocessing['scaler'].data_max_)
        np.testing.assert_array_equal(initial.preprocessing['selector'].get_support(),
                                      second.preprocessing['selector'].get_support())
        self.assertGreater(second.X_test.max(), 1)
        self.assertEqual(second.metadata['preprocessing_fit_samples'], len(second.y_fit))
        self.assertEqual(second.X_fit.shape[1], 30)
        self.assertEqual(set(initial.fit_indices) & set(held_out), set())
        self.assertEqual(set(initial.val_indices) & set(initial.test_indices), set())
        self.assertEqual(len(set(initial.fit_indices) | set(held_out)), len(y))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'preprocessing.joblib'
            joblib.dump(second.preprocessing, path)
            restored = joblib.load(path)
            np.testing.assert_allclose(
                restored['selector'].transform(restored['scaler'].transform(changed[second.test_indices])),
                second.X_test, rtol=1e-6,
            )

    def test_cleaning_removes_identifiers_and_duplicate_features(self):
        rng = np.random.default_rng(7)
        frame = pd.DataFrame(rng.normal(size=(200, 35)), columns=[f'f{i}' for i in range(35)])
        frame['Label'] = np.tile([0, 1], 100)
        frame['traffic_category'] = np.where(frame['Label'] == 0, 'Benign', 'Attack')
        frame = pd.concat([frame, frame.iloc[:5]], ignore_index=True)
        frame['uid'] = [f'id{i}' for i in range(len(frame))]
        frame['originh'] = 'host_a'
        frame['responh'] = 'host_b'
        frame['Unnamed: 0'] = np.arange(len(frame))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'flows.csv'
            frame.to_csv(path, index=False)
            prepared = prepare_data(path)
        self.assertEqual(prepared.metadata['duplicates_removed'], 5)
        self.assertEqual(prepared.metadata['raw_feature_count'], 35)
        self.assertEqual(sum(prepared.metadata['all_counts'].values()), 200)
        self.assertEqual(len(prepared.preprocessing['selected_features']), 30)


class EvaluationTests(unittest.TestCase):
    def test_training_refuses_to_overwrite_shared_experiment_artifacts(self):
        from . import train

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / 'data' / 'attention_bilstm_no_leakage'
            artifacts.mkdir(parents=True)
            record = artifacts / 'preprocessing_results.json'
            record.write_text('preserve this experiment')
            with patch.object(train, 'ROOT', root), patch('sys.argv', ['train', '--losses', 'focal']):
                with self.assertRaises(FileExistsError):
                    train.main()
            self.assertEqual(record.read_text(), 'preserve this experiment')

    def test_standalone_evaluation_restores_preprocessing_and_checkpoint(self):
        from . import evaluate
        from .train import file_hash, predict

        rng = np.random.default_rng(11)
        frame = pd.DataFrame(rng.normal(size=(200, 35)), columns=[f'f{i}' for i in range(35)])
        frame['Label'] = np.tile([0, 1], 100)
        frame['traffic_category'] = np.where(frame['Label'] == 0, 'Benign', 'Attack')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data_dir = root / 'data'
            data_dir.mkdir()
            result_dir = data_dir / 'attention_bilstm_no_leakage'
            result_dir.mkdir()
            model_dir = root / 'models' / 'attention_bilstm_no_leakage'
            model_dir.mkdir(parents=True)
            data_path = data_dir / 'flows.csv'
            frame.to_csv(data_path, index=False)
            prepared = prepare_data(data_path)
            joblib.dump(prepared.preprocessing, model_dir / 'preprocessing.joblib')
            np.savez(result_dir / 'split_indices.npz', test=prepared.test_indices)
            common = {
                'data': {'data_path': str(data_path)}, 'data_sha256': file_hash(data_path),
                'training_config': {'seed': 42, 'batch_size': 32}, 'preserved_mlp_sha256': {},
            }
            (result_dir / 'preprocessing_results.json').write_text(json.dumps(common))
            model = AttentionBiLSTM()
            probabilities = predict(model, torch.as_tensor(prepared.X_test), 32)
            metrics = binary_metrics(prepared.y_test, probabilities)
            checkpoint_path = model_dir / 'bce.pt'
            torch.save({'model_state_dict': model.state_dict(), 'input_dim': 30,
                        'selected_features': prepared.preprocessing['selected_features'],
                        'threshold': 0.5}, checkpoint_path)
            result = {'checkpoint_sha256': file_hash(checkpoint_path), 'test_metrics': metrics}
            (result_dir / 'bce_results.json').write_text(json.dumps(result))
            np.savez(result_dir / 'bce_test_predictions.npz', row_indices=prepared.test_indices,
                     targets=prepared.y_test, probabilities=probabilities)
            output = StringIO()
            with patch.object(evaluate, 'ROOT', root), \
                    patch('sys.argv', ['evaluate', '--losses', 'bce']), \
                    patch('torch.cuda.is_available', return_value=False), redirect_stdout(output):
                evaluate.main()
            self.assertIn('bce VERIFIED', output.getvalue())


class ModelLossTests(unittest.TestCase):
    def test_attention_bilstm_and_both_losses_backpropagate(self):
        torch.set_num_threads(2)
        for name in ['bce', 'focal']:
            model = AttentionBiLSTM()
            logits = model(torch.randn(4, 30))
            self.assertEqual(logits.shape, (4,))
            loss = make_loss(name, positive_weight=3)(logits, torch.tensor([0., 1., 0., 1.]))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))

    def test_focal_gamma_zero_matches_alpha_weighted_bce(self):
        logits = torch.tensor([-100., -2., 0., 2., 100.], requires_grad=True)
        targets = torch.tensor([1., 0., 1., 1., 0.])
        alpha = 0.8
        expected = (F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
                    * (alpha * targets + (1 - alpha) * (1 - targets))).mean()
        torch.testing.assert_close(BinaryFocalLoss(alpha=alpha, gamma=0)(logits, targets), expected)
        focal = BinaryFocalLoss(alpha=alpha)(logits, targets)
        focal.backward()
        self.assertTrue(torch.isfinite(focal))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_metrics_report_macro_and_attack_separately(self):
        metrics = binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.7, 0.5, 0.9]))
        self.assertEqual(metrics['confusion_matrix'], [[1, 1], [1, 1]])
        self.assertEqual(metrics['accuracy'], 0.5)
        self.assertEqual(metrics['recall_macro'], 0.5)
        self.assertEqual(metrics['attack_recall'], 0.5)
        self.assertEqual(metrics['attack_f1'], 0.5)


if __name__ == '__main__':
    unittest.main()

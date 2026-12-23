import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from .metrics import binary_metrics
from .model import AttentionBiLSTM
from .train import file_hash, predict, seed_everything

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--losses', nargs='+', choices=['bce', 'focal'], default=['bce', 'focal'])
    args = parser.parse_args()
    result_dir = ROOT / 'data/attention_bilstm_no_leakage'
    model_dir = ROOT / 'models/attention_bilstm_no_leakage'
    common = json.loads((result_dir / 'preprocessing_results.json').read_text(encoding='utf-8'))
    data_path = Path(common['data']['data_path'])
    if file_hash(data_path) != common['data_sha256']:
        raise ValueError('CSV differs from the dataset used to train these checkpoints.')
    preprocessing = joblib.load(model_dir / 'preprocessing.joblib')
    with np.load(result_dir / 'split_indices.npz') as saved_splits:
        test_indices = saved_splits['test']
    feature_names = preprocessing['feature_names']
    df = pd.read_csv(data_path, usecols=feature_names + ['Label'])
    X_test = df.iloc[test_indices][feature_names].to_numpy(dtype=np.float64)
    y_test = df.iloc[test_indices]['Label'].map({0: 0, 1: 1, 2: 0}).to_numpy(dtype=np.int64)
    if preprocessing['medians'] is not None:
        X_test = np.where(np.isfinite(X_test), X_test, preprocessing['medians'])
    X_test = preprocessing['selector'].transform(
        preprocessing['scaler'].transform(X_test)
    ).astype(np.float32)
    del df
    seed_everything(common['training_config']['seed'])
    torch.set_num_threads(6)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    features = torch.as_tensor(X_test, device=device)
    for name in args.losses:
        result = json.loads((result_dir / f'{name}_results.json').read_text(encoding='utf-8'))
        checkpoint_path = model_dir / f'{name}.pt'
        if file_hash(checkpoint_path) != result['checkpoint_sha256']:
            raise ValueError(f'{name} checkpoint differs from the evaluated checkpoint.')
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if checkpoint['selected_features'] != preprocessing['selected_features']:
            raise ValueError('Checkpoint features do not match saved preprocessing.')
        model = AttentionBiLSTM(input_dim=checkpoint['input_dim']).to(device)
        model.load_state_dict(checkpoint['model_state_dict'])
        probabilities = predict(model, features, common['training_config']['batch_size'])
        metrics = binary_metrics(y_test, probabilities, threshold=checkpoint['threshold'])
        with np.load(result_dir / f'{name}_test_predictions.npz') as saved_predictions:
            np.testing.assert_array_equal(test_indices, saved_predictions['row_indices'])
            np.testing.assert_array_equal(y_test, saved_predictions['targets'])
            np.testing.assert_allclose(probabilities, saved_predictions['probabilities'], rtol=1e-5, atol=1e-6)
        if metrics != result['test_metrics']:
            raise AssertionError(f'{name} reloaded metrics differ from recorded test metrics.')
        print(f'{name} VERIFIED {json.dumps(metrics)}', flush=True)
    for path, expected_hash in common['preserved_mlp_sha256'].items():
        if file_hash(ROOT / path) != expected_hash:
            raise AssertionError(f'Preserved MLP record changed: {path}')
    print('Saved preprocessing, checkpoints, predictions and MLP records verified.', flush=True)


if __name__ == '__main__':
    main()

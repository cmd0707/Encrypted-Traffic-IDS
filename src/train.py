import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import joblib
import numpy as np
import sklearn
import torch

from .data import prepare_data
from .losses import make_loss
from .metrics import binary_metrics
from .model import AttentionBiLSTM

ROOT = Path(__file__).resolve().parent.parent


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def predict(model, features, batch_size):
    model.eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batches.append(model(features[start:start + batch_size]).sigmoid().cpu().numpy())
    return np.concatenate(batches)


def train_experiment(name, prepared, args, device, model_dir, result_dir):
    seed_everything(args.seed)
    model = AttentionBiLSTM(input_dim=30).to(device)
    positive_weight = float((prepared.y_fit == 0).sum() / (prepared.y_fit == 1).sum())
    criterion = make_loss(name, positive_weight, gamma=args.focal_gamma).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    X_fit = torch.as_tensor(prepared.X_fit, device=device)
    y_fit = torch.as_tensor(prepared.y_fit, dtype=torch.float32, device=device)
    X_val = torch.as_tensor(prepared.X_val, device=device)
    checkpoint_path = model_dir / f'{name}.pt'
    best_score = -1.0
    best_epoch = 0
    stale_epochs = 0
    history = []
    experiment_start = time.perf_counter()
    print(f'\nEXPERIMENT {name}: parameters={sum(p.numel() for p in model.parameters()):,}, '
          f'positive_weight={positive_weight:.6f}', flush=True)

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        order = torch.randperm(len(X_fit), device=device)
        loss_sum = torch.zeros((), device=device)
        for start in range(0, len(order), args.batch_size):
            batch = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(X_fit[batch])
            loss = criterion(logits, y_fit[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += loss.detach() * len(batch)
        train_loss = float((loss_sum / len(X_fit)).item())
        val_metrics = binary_metrics(prepared.y_val, predict(model, X_val, args.batch_size))
        history.append({'epoch': epoch, 'train_loss': train_loss,
                        'validation': val_metrics,
                        'seconds': time.perf_counter() - epoch_start})
        print(f'{name} epoch={epoch:02d} loss={train_loss:.6f} '
              f'val_macro_f1={val_metrics["f1_macro"]:.6f} '
              f'seconds={history[-1]["seconds"]:.1f}', flush=True)
        if val_metrics['f1_macro'] > best_score:
            best_score = val_metrics['f1_macro']
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                'model_state_dict': model.state_dict(), 'input_dim': 30,
                'architecture': 'AttentionBiLSTM', 'loss': name,
                'positive_weight': positive_weight,
                'focal_alpha': positive_weight / (1 + positive_weight) if name == 'focal' else None,
                'focal_gamma': args.focal_gamma if name == 'focal' else None,
                'best_epoch': best_epoch, 'validation_macro_f1': best_score,
                'selected_features': prepared.preprocessing['selected_features'],
                'seed': args.seed, 'threshold': 0.5,
            }, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f'{name}: early stopping at epoch {epoch}', flush=True)
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    X_test = torch.as_tensor(prepared.X_test, device=device)
    probabilities = predict(model, X_test, args.batch_size)
    metrics = binary_metrics(prepared.y_test, probabilities)
    np.savez_compressed(result_dir / f'{name}_test_predictions.npz',
                        row_indices=prepared.test_indices,
                        targets=prepared.y_test, probabilities=probabilities)
    result = {
        'loss': name, 'model_path': str(checkpoint_path.relative_to(ROOT)),
        'checkpoint_sha256': file_hash(checkpoint_path),
        'positive_weight': positive_weight, 'focal_alpha': checkpoint['focal_alpha'],
        'focal_gamma': checkpoint['focal_gamma'], 'threshold': 0.5,
        'best_epoch': best_epoch, 'epochs_completed': len(history),
        'checkpoint_selection': 'maximum_validation_macro_f1',
        'best_validation_macro_f1': best_score,
        'seconds': time.perf_counter() - experiment_start,
        'test_metrics': metrics, 'history': history,
    }
    (result_dir / f'{name}_results.json').write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding='utf-8'
    )
    print(f'{name} TEST {json.dumps(metrics)}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=ROOT / 'data/ALLFLOWMETER_HIKARI2021.csv')
    parser.add_argument('--losses', nargs='+', choices=['bce', 'focal'], default=['bce', 'focal'])
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--focal-gamma', type=float, default=2.0)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.learning_rate <= 0:
        parser.error('epochs, batch-size, patience, and learning-rate must be positive.')
    if args.focal_gamma < 0:
        parser.error('focal-gamma must be nonnegative.')
    result_dir = ROOT / 'data/attention_bilstm_no_leakage'
    model_dir = ROOT / 'models/attention_bilstm_no_leakage'
    if any(directory.exists() and any(directory.iterdir()) for directory in [result_dir, model_dir]):
        raise FileExistsError('Experiment directories are nonempty; preserve them before a new run.')
    baseline_paths = [ROOT / 'data/binary_baseline_results.json', ROOT / 'models/baseline_binary_mlp.pt']
    baseline_hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in baseline_paths}
    result_dir.mkdir(exist_ok=True)
    model_dir.mkdir(exist_ok=True)
    torch.set_num_threads(6)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Python {platform.python_version()}, PyTorch {torch.__version__}, device={device}', flush=True)
    prepared = prepare_data(args.data, seed=args.seed, k=30)
    print(json.dumps(prepared.metadata, indent=2), flush=True)
    joblib.dump(prepared.preprocessing, model_dir / 'preprocessing.joblib')
    (model_dir / 'selected_features.json').write_text(
        json.dumps(prepared.preprocessing['selected_features'], indent=2), encoding='utf-8'
    )
    np.savez_compressed(result_dir / 'split_indices.npz',
                        fit=prepared.fit_indices, validation=prepared.val_indices, test=prepared.test_indices)
    common = {
        'python': platform.python_version(), 'torch': torch.__version__,
        'sklearn': sklearn.__version__, 'device': str(device),
        'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None,
        'data_sha256': file_hash(args.data), 'data': prepared.metadata,
        'training_config': {
            'max_epochs': args.epochs, 'batch_size': args.batch_size,
            'patience': args.patience, 'learning_rate': args.learning_rate,
            'seed': args.seed, 'focal_gamma': args.focal_gamma,
            'resampling': 'none', 'threshold': 0.5,
        },
        'preserved_mlp_sha256': baseline_hashes,
    }
    (result_dir / 'preprocessing_results.json').write_text(
        json.dumps(common, indent=2, allow_nan=False), encoding='utf-8'
    )
    results = [train_experiment(name, prepared, args, device, model_dir, result_dir) for name in args.losses]
    assert baseline_hashes == {str(p.relative_to(ROOT)): file_hash(p) for p in baseline_paths}
    summary = {**common, 'experiments': results, 'mlp_records_unchanged': True}
    (result_dir / 'comparison.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8'
    )
    print(f'COMPLETED: {result_dir / "comparison.json"}', flush=True)


if __name__ == '__main__':
    main()

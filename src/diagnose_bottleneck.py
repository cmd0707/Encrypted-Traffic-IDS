import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import time

os.environ.setdefault('OMP_NUM_THREADS', '6')

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def protected_hashes():
    paths = [ROOT / name for name in [
        'notebook.ipynb', 'eda_overview.png', 'feature_importance.png',
        'data/.run_binary_baseline.py', 'data/binary_baseline_results.json',
        'data/ALLFLOWMETER_HIKARI2021.csv',
    ]]
    paths += [path for directory in ['assets', 'models', 'data/attention_bilstm_no_leakage', 'src']
              for path in (ROOT / directory).rglob('*')
              if path.is_file() and '__pycache__' not in path.parts]
    return {path.relative_to(ROOT).as_posix(): file_hash(path)
            for path in sorted(set(paths)) if path.is_file()}


def excluded_reason(name, numeric):
    normalized = name.lower().strip()
    if normalized in {'label', 'traffic_category', 'attack_category'}:
        return 'target_or_category'
    if (normalized.startswith('unnamed') or normalized in {'', 'index', 'level_0'}
            or re.search(r'(^|_)(row_?id|row_?index|index|csv_?index)($|_)', normalized)):
        return 'csv_artifact_or_row_identifier'
    if normalized in {'uid', 'originh', 'responh', 'flow_id', 'flowid', 'id'} or re.search(
        r'(^|_)(uid|ip|ipaddr|ipaddress|ipv4|ipv6|srcip|dstip|sourceip|destinationip|src_ip|dst_ip)($|_)',
        normalized,
    ):
        return 'network_or_unique_identifier'
    if not numeric:
        return 'non_numeric'
    return None


def select_traffic_features(frame):
    names = []
    excluded = {}
    for name in frame.columns:
        reason = excluded_reason(name, pd.api.types.is_numeric_dtype(frame[name]))
        if reason is None:
            names.append(name)
        else:
            excluded[name] = reason
    return names, excluded


def binary_labels(raw_labels):
    values = pd.Series(raw_labels).map({0: 0, 1: 1, 2: 0})
    if values.isna().any():
        raise ValueError('CSV Label contains values outside {0, 1, 2}.')
    return values.to_numpy(dtype=np.int64)


def verify_row_mapping(retained_rows, cleaned_labels, splits, prediction_rows,
                       prediction_targets, raw_labels, seed):
    if set(splits) != {'fit', 'validation', 'test'}:
        raise ValueError('Saved split keys must be fit, validation, and test.')
    combined = np.concatenate([splits[key] for key in ['fit', 'validation', 'test']])
    np.testing.assert_array_equal(np.sort(combined), np.sort(retained_rows))
    if len(np.unique(combined)) != len(combined):
        raise ValueError('Saved partitions contain duplicate or overlapping rows.')
    positions = np.arange(len(retained_rows))
    train, test = train_test_split(
        positions, test_size=0.2, stratify=cleaned_labels, random_state=seed
    )
    fit, validation = train_test_split(
        train, test_size=0.2, stratify=cleaned_labels[train], random_state=seed
    )
    for key, expected_positions in [('fit', fit), ('validation', validation), ('test', test)]:
        np.testing.assert_array_equal(splits[key], retained_rows[expected_positions])
    np.testing.assert_array_equal(prediction_rows, splits['test'])
    expected_targets = binary_labels(raw_labels[prediction_rows])
    np.testing.assert_array_equal(prediction_targets, expected_targets)
    cleaned_positions = pd.Index(retained_rows).get_indexer(prediction_rows)
    np.testing.assert_array_equal(cleaned_labels[cleaned_positions], prediction_targets)
    return {
        'row_indices_semantics': 'zero_based_original_CSV_data_record_index_before_cleaning_header_excluded',
        'not_cleaned_contiguous_position': True,
        'source_evidence': ['src/data.py:99-100', 'src/data.py:115-117'],
        'cleaned_retained_row_count': len(retained_rows),
        'all_saved_splits_exactly_match_original_seeded_stratified_split': True,
        'prediction_row_order_matches_saved_test_order': True,
        'mismatched_target_count': int((prediction_targets != expected_targets).sum()),
        'partition_sizes': {key: len(values) for key, values in splits.items()},
        'examples': [
            {'original_csv_record_index': int(row), 'cleaned_position': int(position)}
            for row, position in zip(prediction_rows[:10], cleaned_positions[:10])
        ],
    }


def distribution(categories, labels):
    frame = pd.DataFrame({'traffic_category': categories, 'raw_Label': labels})
    category_counts = {str(key): int(value) for key, value in frame['traffic_category'].value_counts().items()}
    label_counts = {str(int(key)): int(value) for key, value in frame['raw_Label'].value_counts().sort_index().items()}
    joint = [
        {'traffic_category': str(category), 'raw_Label': int(label), 'count': int(count)}
        for (category, label), count in frame.groupby(['traffic_category', 'raw_Label']).size().items()
    ]
    return {'count': len(frame), 'traffic_category': category_counts, 'raw_Label': label_counts,
            'traffic_category_and_raw_Label': joint}


def choose_validation_threshold(targets, probabilities):
    precision, recall, thresholds = precision_recall_curve(targets, probabilities)
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                       out=np.zeros_like(denominator), where=denominator > 0)
    best = np.flatnonzero(scores == scores.max())[-1]
    threshold = float(thresholds[best])
    return {
        'threshold': threshold, 'attack_f1': float(scores[best]),
        'candidate_count': len(thresholds), 'selection_partition': 'validation_only',
        'search': 'all_unique_validation_probabilities',
        'tie_break': 'largest_threshold', 'prediction_rule': 'probability >= threshold',
    }


def metrics_at_threshold(targets, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)
    precision, recall, _ = precision_recall_curve(targets, probabilities)
    return {
        'threshold': float(threshold), 'accuracy': float(accuracy_score(targets, predictions)),
        'f1_macro': float(f1_score(targets, predictions, average='macro', zero_division=0)),
        'attack_precision': float(precision_score(targets, predictions, zero_division=0)),
        'attack_recall': float(recall_score(targets, predictions, zero_division=0)),
        'attack_f1': float(f1_score(targets, predictions, zero_division=0)),
        'pr_auc': float(average_precision_score(targets, probabilities)),
        'pr_auc_trapezoidal': float(auc(recall, precision)),
        'confusion_matrix': confusion_matrix(targets, predictions, labels=[0, 1]).tolist(),
    }


def saved_transform(preprocessing, values):
    if preprocessing['medians'] is not None:
        values = np.where(np.isfinite(values), values, preprocessing['medians'])
    return preprocessing['selector'].transform(
        preprocessing['scaler'].transform(values)
    ).astype(np.float32)


def run_hgb(name, arrays, labels, feature_names, excluded_columns, args):
    model = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=args.max_iter, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=True, scoring='loss', n_iter_no_change=20,
        validation_fraction=None, random_state=args.seed, class_weight='balanced',
    )
    start = time.perf_counter()
    print(f'HGB {name}: feature_count={len(feature_names)}, excluded_columns={excluded_columns}', flush=True)
    with threadpool_limits(limits=args.threads):
        model.fit(arrays['fit'], labels['fit'], X_val=arrays['validation'], y_val=labels['validation'])
        val_probabilities = model.predict_proba(arrays['validation'])[:, 1]
        choice = choose_validation_threshold(labels['validation'], val_probabilities)
        test_probabilities = model.predict_proba(arrays['test'])[:, 1]
    result = {
        'name': name, 'feature_count': len(feature_names), 'feature_names': feature_names,
        'excluded_columns': excluded_columns,
        'preprocessing': 'reuse_saved_scaler_and_ANOVA_transform_only' if name == 'anova_30'
        else 'raw_cleaned_numeric_features_no_scaling_no_feature_selection',
        'model': 'HistGradientBoostingClassifier', 'model_parameters': model.get_params(),
        'fit_partition': 'saved_fit_only', 'early_stopping_partition': 'saved_validation_only',
        'iterations_completed': int(model.n_iter_), 'seconds': time.perf_counter() - start,
        'validation_threshold_selection': choice,
        'validation_default_0_5': metrics_at_threshold(labels['validation'], val_probabilities, 0.5),
        'validation_selected_threshold': metrics_at_threshold(labels['validation'], val_probabilities, choice['threshold']),
        'test_default_0_5': metrics_at_threshold(labels['test'], test_probabilities, 0.5),
        'test_validation_selected_threshold': metrics_at_threshold(labels['test'], test_probabilities, choice['threshold']),
    }
    print(json.dumps({'name': name, 'validation_threshold': choice,
                      'test_default_0_5': result['test_default_0_5'],
                      'test_validation_selected_threshold': result['test_validation_selected_threshold']}, indent=2), flush=True)
    return result


def diagnose(args):
    result_dir = ROOT / 'data/attention_bilstm_no_leakage'
    model_dir = ROOT / 'models/attention_bilstm_no_leakage'
    common = json.loads((result_dir / 'preprocessing_results.json').read_text(encoding='utf-8'))
    csv_path = Path(common['data']['data_path'])
    if file_hash(csv_path) != common['data_sha256']:
        raise ValueError('CSV fingerprint differs from the original experiment.')
    if args.seed != common['data']['seed']:
        raise ValueError('Diagnosis seed must match the saved stratified split.')
    preprocessing = joblib.load(model_dir / 'preprocessing.joblib')
    with np.load(result_dir / 'split_indices.npz', allow_pickle=False) as archive:
        splits = {key: archive[key] for key in archive.files}
    with np.load(result_dir / 'bce_test_predictions.npz', allow_pickle=False) as archive:
        prediction_rows = archive['row_indices']
        prediction_targets = archive['targets']
        bce_probabilities = archive['probabilities']
    raw = pd.read_csv(csv_path)
    raw_shape = list(raw.shape)
    if raw_shape != common['data']['raw_shape']:
        raise ValueError('CSV dimensions differ from the recorded experiment.')
    full_feature_names, excluded_columns = select_traffic_features(raw)
    if full_feature_names != preprocessing['feature_names']:
        raise ValueError('Pure traffic features differ from saved preprocessing feature order.')
    raw_labels = raw['Label'].to_numpy(copy=True)
    raw_categories = raw['traffic_category'].to_numpy(copy=True)
    cleaning_exclusions = common['data']['dropped_columns']
    raw.drop(columns=cleaning_exclusions, inplace=True)
    raw.drop_duplicates(inplace=True)
    retained_rows = raw.index.to_numpy()
    cleaned_labels = binary_labels(raw['Label'].to_numpy())
    mapping = verify_row_mapping(retained_rows, cleaned_labels, splits, prediction_rows,
                                 prediction_targets, raw_labels, args.seed)
    if list(raw.shape) != common['data']['cleaned_shape']:
        raise ValueError('Cleaned dimensions differ from the saved experiment.')
    if preprocessing['scaler'].n_samples_seen_ != len(splits['fit']):
        raise ValueError('Saved scaler sample count differs from the fit partition.')
    saved_selected = json.loads((model_dir / 'selected_features.json').read_text(encoding='utf-8'))
    actual_selected = np.asarray(full_feature_names)[preprocessing['selector'].get_support()].tolist()
    if actual_selected != saved_selected or actual_selected != preprocessing['selected_features'] or len(actual_selected) != 30:
        raise ValueError('Saved ANOVA masks and feature names disagree.')
    bce = json.loads((result_dir / 'bce_results.json').read_text(encoding='utf-8'))
    false_positive_mask = (prediction_targets == 0) & (bce_probabilities > bce['threshold'])
    fp_rows = prediction_rows[false_positive_mask]
    if len(fp_rows) != bce['test_metrics']['confusion_matrix'][0][1] or len(fp_rows) != 15504:
        raise ValueError('BCE false-positive count differs from the expected 15,504.')
    test_distribution = distribution(raw_categories[prediction_rows], raw_labels[prediction_rows])
    fp_distribution = distribution(raw_categories[fp_rows], raw_labels[fp_rows])
    rates = []
    for category, count in test_distribution['traffic_category'].items():
        false_positives = fp_distribution['traffic_category'].get(category, 0)
        rates.append({'traffic_category': category, 'test_count': count,
                      'false_positive_count': false_positives,
                      'false_positives_fraction_of_category_test_count': false_positives / count})
    mapping['verified_false_positive_count'] = len(fp_rows)
    print('ROW_MAPPING_AND_FALSE_POSITIVE_ATTRIBUTION', json.dumps({
        'mapping': mapping, 'false_positives': fp_distribution,
        'whole_test_set': test_distribution, 'category_comparison': rates,
    }, indent=2), flush=True)
    labels = {key: binary_labels(raw_labels[rows]) for key, rows in splits.items()}
    full_arrays = {key: raw.loc[rows, full_feature_names].to_numpy(dtype=np.float64)
                   for key, rows in splits.items()}
    del raw, raw_labels, raw_categories, cleaned_labels
    gc.collect()
    selected_arrays = {key: saved_transform(preprocessing, values) for key, values in full_arrays.items()}
    dropped_for_30 = {**excluded_columns,
                      **{name: 'not_selected_by_saved_training_only_ANOVA'
                         for name in full_feature_names if name not in actual_selected}}
    comparison = [run_hgb('anova_30', selected_arrays, labels, actual_selected, dropped_for_30, args)]
    del selected_arrays
    gc.collect()
    comparison.append(run_hgb('all_traffic_numeric', full_arrays, labels, full_feature_names, excluded_columns, args))
    return {
        'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__},
        'source': {'csv_path': str(csv_path), 'csv_sha256': common['data_sha256'],
                   'split_path': 'data/attention_bilstm_no_leakage/split_indices.npz',
                   'seed': args.seed, 'raw_shape': raw_shape},
        'row_mapping_verification': mapping,
        'false_positive_attribution': {'threshold': bce['threshold'], 'prediction_rule': 'probability > threshold',
                                       'false_positives': fp_distribution, 'whole_test_set': test_distribution,
                                       'category_comparison': rates},
        'feature_policy': {'full_feature_count': len(full_feature_names), 'full_feature_names': full_feature_names,
                           'excluded_columns': excluded_columns,
                           'port_columns_are_flow_features_not_IP_or_row_identifiers': ['originp', 'responp']},
        'metric_definitions': {'pr_auc': 'average_precision_score (AP, positive class Attack)',
                               'pr_auc_trapezoidal': 'auc(recall, precision) from precision_recall_curve',
                               'confusion_matrix_order': 'rows=true, columns=predicted, class order [Benign, Attack]',
                               'hgb_threshold_rule': 'Attack if probability >= threshold',
                               'threshold_selection': 'validation_only_maximum_Attack_F1'},
        'experiments': comparison,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-iter', type=int, default=200)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.max_iter < 1 or args.threads < 1:
        parser.error('max-iter and threads must be positive.')
    output = ROOT / 'data/bottleneck_diagnosis/summary.json'
    if output.exists():
        raise FileExistsError('Diagnosis summary already exists; preserve it before another run.')
    start = time.perf_counter()
    before = protected_hashes()
    try:
        summary = diagnose(args)
    finally:
        after = protected_hashes()
        if before != after:
            changed = [path for path in before if before[path] != after.get(path)]
            raise AssertionError(f'Protected baseline files changed: {changed}')
    summary['integrity'] = {'all_existing_baselines_unchanged': True,
                            'protected_file_count': len(before), 'sha256_before': before, 'sha256_after': after}
    summary['total_seconds'] = time.perf_counter() - start
    output.parent.mkdir(exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(f'DIAGNOSIS_COMPLETED {output}', flush=True)


if __name__ == '__main__':
    main()

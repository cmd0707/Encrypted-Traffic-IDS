import argparse
import gc
import json
from pathlib import Path
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import auc, average_precision_score, precision_recall_curve
from threadpoolctl import threadpool_limits

from .diagnose_bottleneck import (
    ROOT, binary_labels, choose_validation_threshold, file_hash,
    protected_hashes, select_traffic_features, verify_row_mapping,
)

FPR_TARGETS = (0.05, 0.02, 0.01, 0.005, 0.001)
BREAKDOWN_FPR_TARGETS = (0.01, 0.005)
ATTACK_CATEGORIES = ('Probing', 'Bruteforce', 'Bruteforce-XML', 'XMRIGCC CryptoMiner')
NORMAL_CATEGORIES = ('Benign', 'Background')
EXPECTED_PORT_COLUMNS = ['originp', 'responp']
DIAGNOSIS_SUMMARY = ROOT / 'data/bottleneck_diagnosis/summary.json'


def audit_hashes():
    hashes = protected_hashes()
    for path in sorted((ROOT / 'data/bottleneck_diagnosis').rglob('*')):
        if path.is_file():
            hashes[path.relative_to(ROOT).as_posix()] = file_hash(path)
    return hashes


def verify_recorded_hashes(current):
    recorded = json.loads(DIAGNOSIS_SUMMARY.read_text(encoding='utf-8'))['integrity']['sha256_after']
    changed = [path for path, digest in recorded.items() if current.get(path) != digest]
    if changed:
        raise AssertionError(f'Files differ from the fingerprints recorded by the diagnosis: {changed}')
    return len(recorded)


def find_port_columns(feature_names):
    return [name for name in feature_names
            if name.lower() in {'originp', 'responp'} or 'port' in name.lower()]


def choose_fpr_threshold(targets, probabilities, max_fpr):
    negatives = np.sort(probabilities[targets == 0])
    candidates = np.unique(probabilities)
    false_positives = len(negatives) - np.searchsorted(negatives, candidates, side='left')
    allowed = np.flatnonzero(false_positives / len(negatives) <= max_fpr)
    if len(allowed):
        threshold = float(candidates[allowed[0]])
    else:
        threshold = float(np.nextafter(candidates[-1], np.inf))
    return {
        'max_fpr': max_fpr, 'threshold': threshold,
        'threshold_is_observed_validation_probability': bool(len(allowed)),
        'candidate_count': len(candidates), 'selection_partition': 'validation_only',
        'search': 'smallest_unique_validation_probability_with_benign_fpr_at_most_target',
        'prediction_rule': 'probability >= threshold',
    }


def operating_point(targets, probabilities, threshold):
    predictions = probabilities >= threshold
    positives = targets == 1
    tp = int((predictions & positives).sum())
    fp = int((predictions & ~positives).sum())
    fn = int((~predictions & positives).sum())
    tn = int((~predictions & ~positives).sum())
    return {
        'threshold': float(threshold), 'accuracy': (tp + tn) / len(targets),
        'attack_precision': tp / (tp + fp) if tp + fp else 0.0,
        'attack_recall': tp / (tp + fn) if tp + fn else 0.0,
        'attack_f1': 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        'false_positive_rate': fp / (fp + tn) if fp + tn else 0.0,
        'false_positives': fp, 'false_negatives': fn,
        'true_positives': tp, 'true_negatives': tn,
    }


def category_breakdown(categories, targets, probabilities, threshold):
    observed = set(categories.tolist())
    if observed != set(ATTACK_CATEGORIES) | set(NORMAL_CATEGORIES):
        raise ValueError(f'Unexpected traffic categories: {sorted(observed)}')
    predictions = probabilities >= threshold
    rows = []
    for category in ATTACK_CATEGORIES + NORMAL_CATEGORIES:
        mask = categories == category
        attack = category in ATTACK_CATEGORIES
        if not (targets[mask] == int(attack)).all():
            raise ValueError(f'Category {category} has labels inconsistent with its role.')
        count = int(mask.sum())
        flagged = int(predictions[mask].sum())
        rows.append({'traffic_category': category, 'role': 'attack' if attack else 'normal',
                     'test_count': count, 'predicted_attack_count': flagged,
                     'recall' if attack else 'false_positive_rate': flagged / count})
    return rows


def run_hgb_audit(name, arrays, labels, feature_names, test_categories, args):
    model = HistGradientBoostingClassifier(
        learning_rate=0.1, max_iter=args.max_iter, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0,
        early_stopping=True, scoring='loss', n_iter_no_change=20,
        validation_fraction=None, random_state=args.seed, class_weight='balanced',
    )
    start = time.perf_counter()
    print(f'HGB {name}: feature_count={len(feature_names)}', flush=True)
    with threadpool_limits(limits=args.threads):
        model.fit(arrays['fit'], labels['fit'], X_val=arrays['validation'], y_val=labels['validation'])
        val_probabilities = model.predict_proba(arrays['validation'])[:, 1]
        test_probabilities = model.predict_proba(arrays['test'])[:, 1]
        fit_seconds = time.perf_counter() - start
        importance = permutation_importance(
            model, arrays['validation'], labels['validation'], scoring='average_precision',
            n_repeats=args.repeats, random_state=args.seed, n_jobs=1,
        )
    f1_choice = choose_validation_threshold(labels['validation'], val_probabilities)
    breakdown_thresholds = {'default_0_5': 0.5, 'validation_best_attack_f1': f1_choice['threshold']}
    low_fpr = []
    for target in FPR_TARGETS:
        choice = choose_fpr_threshold(labels['validation'], val_probabilities, target)
        test_point = operating_point(labels['test'], test_probabilities, choice['threshold'])
        low_fpr.append({
            'target_fpr': target, 'validation_selection': choice,
            'validation': operating_point(labels['validation'], val_probabilities, choice['threshold']),
            'test': test_point,
            'test_fpr_within_target': test_point['false_positive_rate'] <= target,
        })
        if target in BREAKDOWN_FPR_TARGETS:
            breakdown_thresholds[f'validation_fpr_le_{target:g}'] = choice['threshold']
    precision, recall, _ = precision_recall_curve(labels['test'], test_probabilities)
    order = np.argsort(-importance.importances_mean, kind='stable')
    ranking = [{'rank': rank, 'feature': feature_names[index],
                'mean_validation_ap_decrease': float(importance.importances_mean[index]),
                'std': float(importance.importances_std[index])}
               for rank, index in enumerate(order, start=1)]
    return {
        'name': name, 'feature_count': len(feature_names), 'feature_names': feature_names,
        'preprocessing': 'raw_cleaned_numeric_features_no_scaling_no_feature_selection',
        'model': 'HistGradientBoostingClassifier', 'model_parameters': model.get_params(),
        'fit_partition': 'saved_fit_only', 'early_stopping_partition': 'saved_validation_only',
        'iterations_completed': int(model.n_iter_), 'fit_and_predict_seconds': fit_seconds,
        'seconds': time.perf_counter() - start,
        'validation_average_precision': float(average_precision_score(labels['validation'], val_probabilities)),
        'test_average_precision': float(average_precision_score(labels['test'], test_probabilities)),
        'test_pr_auc_trapezoidal': float(auc(recall, precision)),
        'validation_best_attack_f1_selection': f1_choice,
        'test_default_0_5': operating_point(labels['test'], test_probabilities, 0.5),
        'test_validation_best_attack_f1': operating_point(labels['test'], test_probabilities, f1_choice['threshold']),
        'low_fpr_operating_points': low_fpr,
        'test_category_breakdown': [
            {'operating_point': key, 'threshold': float(threshold),
             'categories': category_breakdown(test_categories, labels['test'], test_probabilities, threshold)}
            for key, threshold in breakdown_thresholds.items()
        ],
        'permutation_importance': {
            'partition': 'saved_validation_only', 'scoring': 'average_precision',
            'n_repeats': args.repeats, 'random_state': args.seed,
            'baseline_validation_average_precision': float(
                average_precision_score(labels['validation'], val_probabilities)),
            'top_15': ranking[:15], 'all_features': ranking,
        },
    }


def matrix(point):
    return [[point['true_negatives'], point['false_positives']],
            [point['false_negatives'], point['true_positives']]]


def reproduction_check(result, saved):
    checks = {
        'feature_names_equal': result['feature_names'] == saved['feature_names'],
        'iterations_equal': result['iterations_completed'] == saved['iterations_completed'],
        'validation_best_attack_f1_threshold_equal':
            result['validation_best_attack_f1_selection']['threshold']
            == saved['validation_threshold_selection']['threshold'],
        'test_average_precision_equal':
            result['test_average_precision'] == saved['test_default_0_5']['pr_auc'],
        'test_default_0_5_confusion_matrix_equal':
            matrix(result['test_default_0_5']) == saved['test_default_0_5']['confusion_matrix'],
        'test_validation_best_attack_f1_confusion_matrix_equal':
            matrix(result['test_validation_best_attack_f1'])
            == saved['test_validation_selected_threshold']['confusion_matrix'],
    }
    return {
        'compared_with': 'data/bottleneck_diagnosis/summary.json experiment all_traffic_numeric',
        'reason': 'no HGB checkpoint was saved, so the 81-feature model is refit with identical data and parameters',
        'checks': checks, 'exact_reproduction': all(checks.values()),
        'validation_threshold_abs_diff': abs(
            result['validation_best_attack_f1_selection']['threshold']
            - saved['validation_threshold_selection']['threshold']),
        'test_average_precision_abs_diff': abs(
            result['test_average_precision'] - saved['test_default_0_5']['pr_auc']),
    }


def ablation_comparison(full, ablated):
    def pair(first, second):
        return {'traffic_81': first, 'behavior_79_no_ports': second, 'delta_79_minus_81': second - first}

    rows = []
    for with_ports, without_ports in zip(full['low_fpr_operating_points'], ablated['low_fpr_operating_points']):
        rows.append({'target_fpr': with_ports['target_fpr'], **{
            key: pair(with_ports['test'][key], without_ports['test'][key])
            for key in ['attack_precision', 'attack_recall', 'attack_f1', 'false_positive_rate',
                        'false_positives', 'false_negatives']
        }})
    return {
        'test_average_precision': pair(full['test_average_precision'], ablated['test_average_precision']),
        'test_pr_auc_trapezoidal': pair(full['test_pr_auc_trapezoidal'], ablated['test_pr_auc_trapezoidal']),
        'test_attack_f1_default_0_5': pair(full['test_default_0_5']['attack_f1'],
                                           ablated['test_default_0_5']['attack_f1']),
        'test_attack_f1_validation_best_threshold': pair(
            full['test_validation_best_attack_f1']['attack_f1'],
            ablated['test_validation_best_attack_f1']['attack_f1']),
        'test_low_fpr_operating_points': rows,
    }


def audit(args):
    result_dir = ROOT / 'data/attention_bilstm_no_leakage'
    common = json.loads((result_dir / 'preprocessing_results.json').read_text(encoding='utf-8'))
    saved_diagnosis = json.loads(DIAGNOSIS_SUMMARY.read_text(encoding='utf-8'))
    csv_path = Path(common['data']['data_path'])
    if file_hash(csv_path) != common['data_sha256']:
        raise ValueError('CSV fingerprint differs from the original experiment.')
    if args.seed != common['data']['seed']:
        raise ValueError('Audit seed must match the saved stratified split.')
    preprocessing = joblib.load(ROOT / 'models/attention_bilstm_no_leakage/preprocessing.joblib')
    with np.load(result_dir / 'split_indices.npz', allow_pickle=False) as archive:
        splits = {key: archive[key] for key in archive.files}
    with np.load(result_dir / 'bce_test_predictions.npz', allow_pickle=False) as archive:
        prediction_rows = archive['row_indices']
        prediction_targets = archive['targets']
    raw = pd.read_csv(csv_path)
    raw_shape = list(raw.shape)
    if raw_shape != common['data']['raw_shape']:
        raise ValueError('CSV dimensions differ from the recorded experiment.')
    full_feature_names, excluded_columns = select_traffic_features(raw)
    if full_feature_names != preprocessing['feature_names'] or len(full_feature_names) != 81:
        raise ValueError('Pure traffic features differ from saved preprocessing feature order.')
    raw_labels = raw['Label'].to_numpy(copy=True)
    raw_categories = raw['traffic_category'].to_numpy(copy=True)
    raw.drop(columns=common['data']['dropped_columns'], inplace=True)
    raw.drop_duplicates(inplace=True)
    retained_rows = raw.index.to_numpy()
    cleaned_labels = binary_labels(raw['Label'].to_numpy())
    mapping = verify_row_mapping(retained_rows, cleaned_labels, splits, prediction_rows,
                                 prediction_targets, raw_labels, args.seed)
    labels = {key: binary_labels(raw_labels[rows]) for key, rows in splits.items()}
    test_categories = raw_categories[splits['test']]
    category_counts = {str(key): int(value)
                       for key, value in pd.Series(test_categories).value_counts().items()}
    if category_counts != saved_diagnosis['false_positive_attribution']['whole_test_set']['traffic_category']:
        raise ValueError('Test category distribution differs from the saved diagnosis.')
    full_arrays = {key: raw.loc[rows, full_feature_names].to_numpy(dtype=np.float64)
                   for key, rows in splits.items()}
    del raw, raw_labels, raw_categories, cleaned_labels
    gc.collect()

    port_columns = find_port_columns(full_feature_names)
    if port_columns != EXPECTED_PORT_COLUMNS:
        raise ValueError(f'Port columns differ from the expected names: {port_columns}')
    port_evidence = []
    for name in port_columns:
        values = full_arrays['fit'][:, full_feature_names.index(name)]
        port_evidence.append({
            'column': name, 'position_in_81_features': full_feature_names.index(name),
            'fit_min': float(values.min()), 'fit_max': float(values.max()),
            'fit_all_integer_valued': bool((values == np.round(values)).all()),
            'fit_within_0_65535': bool(((values >= 0) & (values <= 65535)).all()),
            'fit_unique_count': int(len(np.unique(values))),
        })
    behavior_names = [name for name in full_feature_names if name not in port_columns]
    keep = [full_feature_names.index(name) for name in behavior_names]
    if len(behavior_names) != 79 or find_port_columns(behavior_names):
        raise ValueError('Port ablation did not leave 79 port-free features.')
    print('PORT_COLUMN_CHECK', json.dumps(port_evidence, indent=2), flush=True)

    full = run_hgb_audit('traffic_81', full_arrays, labels, full_feature_names, test_categories, args)
    full['removed_columns'] = []
    reproduction = reproduction_check(full, next(
        item for item in saved_diagnosis['experiments'] if item['name'] == 'all_traffic_numeric'))
    print('REPRODUCTION_OF_SAVED_81_FEATURE_HGB', json.dumps(reproduction, indent=2), flush=True)
    behavior_arrays = {key: np.ascontiguousarray(values[:, keep]) for key, values in full_arrays.items()}
    del full_arrays
    gc.collect()
    ablated = run_hgb_audit('behavior_79_no_ports', behavior_arrays, labels, behavior_names,
                            test_categories, args)
    ablated['removed_columns'] = port_columns
    return {
        'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                        'numpy': np.__version__, 'pandas': pd.__version__},
        'source': {'csv_path': str(csv_path), 'csv_sha256': common['data_sha256'],
                   'split_path': 'data/attention_bilstm_no_leakage/split_indices.npz',
                   'seed': args.seed, 'raw_shape': raw_shape,
                   'partition_sizes': {key: len(rows) for key, rows in splits.items()},
                   'test_class_counts': {'benign': int((labels['test'] == 0).sum()),
                                         'attack': int((labels['test'] == 1).sum())}},
        'row_mapping_verification': mapping,
        'test_traffic_category_counts': category_counts,
        'feature_policy': {'excluded_columns': excluded_columns, 'port_columns': port_columns,
                           'port_column_evidence': port_evidence,
                           'traffic_81_feature_count': len(full_feature_names),
                           'behavior_79_feature_count': len(behavior_names)},
        'metric_definitions': {
            'average_precision': 'average_precision_score (AP, positive class Attack); reported as PR-AUC',
            'pr_auc_trapezoidal': 'auc(recall, precision) from precision_recall_curve',
            'threshold_rule': 'Attack if probability >= threshold',
            'false_positive_rate': 'FP / (FP + TN) over all Label 0 flows (Benign and Background)',
            'low_fpr_threshold_selection':
                'validation only: smallest unique validation probability whose validation FPR <= target; '
                'test FPR is measured afterwards and is not guaranteed to stay within the target',
            'best_attack_f1_threshold_selection': 'validation only: maximum Attack F1, ties to largest threshold',
            'category_recall': 'flows of one attack category predicted Attack / flows of that category in test',
            'category_false_positive_rate':
                'flows of one normal category predicted Attack / flows of that category in test',
            'permutation_importance':
                'mean decrease of validation AP over repeats; correlated features can share or mask importance',
        },
        'reproduction_of_saved_81_feature_hgb': reproduction,
        'experiments': [full, ablated],
        'port_ablation_comparison': ablation_comparison(full, ablated),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-iter', type=int, default=200)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.max_iter < 1 or args.threads < 1 or args.repeats < 1:
        parser.error('max-iter, threads and repeats must be positive.')
    output = ROOT / 'data/deep_audit/summary.json'
    if output.exists():
        raise FileExistsError('Deep audit summary already exists; preserve it before another run.')
    start = time.perf_counter()
    before = audit_hashes()
    recorded_count = verify_recorded_hashes(before)
    try:
        summary = audit(args)
    finally:
        after = audit_hashes()
        if before != after:
            changed = [path for path in before if before[path] != after.get(path)]
            raise AssertionError(f'Protected files changed: {changed}')
    summary['integrity'] = {
        'all_protected_files_unchanged': True, 'protected_file_count': len(before),
        'files_matching_fingerprints_recorded_by_diagnosis': recorded_count,
        'sha256_before': before, 'sha256_after': after,
    }
    summary['total_seconds'] = time.perf_counter() - start
    output.parent.mkdir(exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(f'DEEP_AUDIT_COMPLETED {output}', flush=True)


if __name__ == '__main__':
    main()

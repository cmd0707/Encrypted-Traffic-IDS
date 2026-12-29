import argparse
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import auc, precision_recall_curve
from threadpoolctl import threadpool_limits

from .deep_audit import EXPECTED_PORT_COLUMNS, find_port_columns
from .diagnose_bottleneck import (
    ROOT, binary_labels, file_hash, select_traffic_features, verify_row_mapping,
)
from .multiclass_and_multiflow_probe import (
    CATEGORY_ORDER, evaluate_probabilities, verify_binary_reproduction,
)

OUTPUT = ROOT / 'data/fingerprint_ablation/summary.json'
DEEP_SUMMARY = ROOT / 'data/deep_audit/summary.json'
MULTICLASS_SUMMARY = ROOT / 'data/multiclass_probe/summary.json'
EXPECTED_SIZES = {'fit': 335840, 'validation': 83960, 'test': 104951}


def protected_inventory():
    paths = []
    for directory, directories, files in os.walk(ROOT):
        directories[:] = [name for name in directories if name != '.git']
        paths.extend(os.path.join(directory, name) for name in files)
    return {os.path.relpath(path, ROOT).replace(os.sep, '/'): file_hash(Path(path))
            for path in sorted(paths)}


def feature_groups(names, excluded):
    ports = find_port_columns(names)
    if len(names) != 81 or len(excluded) != 7 or ports != EXPECTED_PORT_COLUMNS:
        raise ValueError('Expected 81 traffic features, seven excluded columns and two ports.')
    behavior = [name for name in names if name not in ports]
    windows = [name for name in behavior if 'window' in name.lower()]
    headers = [name for name in behavior if 'header' in name.lower()]
    removal_sets = [set(), set(ports), set(ports + windows), set(ports + windows + headers)]
    descriptions = [
        'traffic_81_with_ports', 'behavior_79_no_ports',
        'no_ports_no_window', 'no_ports_no_window_no_header',
    ]
    groups = []
    for index, (description, removed) in enumerate(zip(descriptions, removal_sets)):
        selected = [name for name in names if name not in removed]
        removed_columns = [name for name in names if name in removed]
        groups.append({
            'group_id': index, 'name': f'group_{index}_{description}',
            'feature_count': len(selected), 'feature_names': selected,
            'removed_columns_from_81': removed_columns,
            'removed_columns_from_79': [name for name in behavior if name in removed],
            'excluded_columns': {
                **excluded,
                **{name: 'port' if name in ports else 'window_name_match'
                   if name in windows else 'header_name_match' for name in removed_columns},
            },
        })
    return {
        'full_traffic_feature_count': len(names), 'behavior_feature_count': len(behavior),
        'excluded_identifier_and_target_columns': excluded, 'PORT_COLS': ports,
        'WINDOW_COLS': windows, 'HEADER_COLS': headers,
        'window_header_intersection': [name for name in windows if name in headers],
        'matching_rule': 'case-insensitive window/header substring in the 79 port-free feature names',
        'identifiers_labels_and_categories_are_never_model_inputs': True,
        'groups': groups,
    }


def low_fpr_point(result, target=0.005):
    return next(point for point in result['operating_points'] if point.get('target_fpr') == target)


def background_subset(result, probabilities, rows, positions):
    point = low_fpr_point(result)
    values = probabilities[positions]
    threshold = point['test']['threshold']
    flagged = values >= threshold
    background = next(row for row in point['test_categories'] if row['traffic_category'] == 'Background')
    return {
        'group_id': result['group_id'], 'feature_count': result['feature_count'],
        'sample_count': len(rows), 'target_fpr': 0.005,
        'threshold': threshold, 'selection_partition': 'validation_only',
        'remaining_false_positive_count': int(flagged.sum()),
        'removed_false_positive_count': int((~flagged).sum()),
        'remaining_fraction_of_original_299': float(flagged.mean()),
        'remaining_original_csv_row_indices': rows[flagged].tolist(),
        'mean_attack_probability': float(values.mean()),
        'min_attack_probability': float(values.min()),
        'max_attack_probability': float(values.max()),
        'test_background_false_positive_count': background['predicted_attack_count'],
        'test_background_false_positive_rate': background['false_positive_rate'],
        'test_false_positive_rate': point['test']['false_positive_rate'],
        'test_false_positive_count': point['test']['false_positives'],
        'test_attack_recall': point['test']['attack_recall'],
        'test_attack_f1': point['test']['attack_f1'],
        'per_sample': [
            {'original_csv_record_index': int(row), 'attack_probability': float(value),
             'still_false_positive': bool(prediction)}
            for row, value, prediction in zip(rows, values, flagged)
        ],
    }


def dependency_comparison(baseline, ablated, baseline_subset, ablated_subset):
    pairs = []
    for first, second in zip(baseline['operating_points'], ablated['operating_points']):
        if first['operating_point'] != second['operating_point']:
            raise AssertionError('Operating point order differs between groups.')
        first_f1, second_f1 = first['test']['attack_f1'], second['test']['attack_f1']
        pairs.append({
            'operating_point': first['operating_point'],
            'group_1_threshold': first['test']['threshold'],
            'ablated_threshold': second['test']['threshold'],
            'group_1_attack_f1': first_f1, 'ablated_attack_f1': second_f1,
            'attack_f1_drop_group_1_minus_ablated': first_f1 - second_f1,
            'attack_f1_drop_percentage_points': 100 * (first_f1 - second_f1),
        })
    first_ap, second_ap = baseline['test_average_precision'], ablated['test_average_precision']
    first_remaining = set(baseline_subset['remaining_original_csv_row_indices'])
    second_remaining = set(ablated_subset['remaining_original_csv_row_indices'])
    return {
        'baseline_group_id': 1, 'ablated_group_id': ablated['group_id'],
        'group_1_test_ap': first_ap, 'ablated_test_ap': second_ap,
        'ap_drop_group_1_minus_ablated': first_ap - second_ap,
        'ap_relative_drop_fraction': (first_ap - second_ap) / first_ap,
        'attack_f1_comparisons': pairs,
        'original_299_at_validation_fpr_le_0_005': {
            'group_1_remaining': len(first_remaining), 'ablated_remaining': len(second_remaining),
            'remaining_count_delta_ablated_minus_group_1': len(second_remaining) - len(first_remaining),
            'flagged_by_both': len(first_remaining & second_remaining),
            'no_longer_flagged_vs_group_1': len(first_remaining - second_remaining),
            'newly_flagged_vs_group_1_within_original_299': len(second_remaining - first_remaining),
        },
    }


def ablate(args):
    common = json.loads((ROOT / 'data/attention_bilstm_no_leakage/preprocessing_results.json').read_text(encoding='utf-8'))
    saved = json.loads(DEEP_SUMMARY.read_text(encoding='utf-8'))
    multiclass = json.loads(MULTICLASS_SUMMARY.read_text(encoding='utf-8'))
    references = {item['name']: item for item in saved['experiments']}
    full_reference = references['traffic_81']
    behavior_reference = references['behavior_79_no_ports']
    parameters = full_reference['model_parameters']
    if (parameters != behavior_reference['model_parameters'] or parameters['max_iter'] != 200
            or parameters['random_state'] != args.seed or args.seed != common['data']['seed']):
        raise ValueError('Historical parameters, max_iter or seed do not match.')
    csv_path = ROOT / 'data/ALLFLOWMETER_HIKARI2021.csv'
    if file_hash(csv_path) != common['data_sha256']:
        raise ValueError('CSV fingerprint differs from the saved experiment.')
    split_path = ROOT / 'data/attention_bilstm_no_leakage/split_indices.npz'
    with np.load(split_path, allow_pickle=False) as archive:
        splits = {key: archive[key] for key in archive.files}
    if {key: len(rows) for key, rows in splits.items()} != EXPECTED_SIZES:
        raise ValueError('Saved partition sizes differ from the required experiment.')
    with np.load(ROOT / 'data/attention_bilstm_no_leakage/bce_test_predictions.npz', allow_pickle=False) as archive:
        prediction_rows, prediction_targets = archive['row_indices'], archive['targets']
    raw = pd.read_csv(csv_path)
    if list(raw.shape) != common['data']['raw_shape']:
        raise ValueError('Raw CSV dimensions differ from the saved experiment.')
    names, excluded = select_traffic_features(raw)
    policy = feature_groups(names, excluded)
    groups = policy['groups']
    if names != full_reference['feature_names'] or groups[1]['feature_names'] != behavior_reference['feature_names']:
        raise ValueError('Feature order differs from the historical 81/79-dimensional HGB.')
    raw_labels = raw['Label'].to_numpy(copy=True)
    raw_categories = raw['traffic_category'].to_numpy(copy=True)
    raw.drop(columns=common['data']['dropped_columns'], inplace=True)
    raw.drop_duplicates(inplace=True)
    if list(raw.shape) != common['data']['cleaned_shape']:
        raise ValueError('Cleaned CSV dimensions differ from the saved experiment.')
    mapping = verify_row_mapping(raw.index.to_numpy(), binary_labels(raw['Label'].to_numpy()),
                                 splits, prediction_rows, prediction_targets, raw_labels, args.seed)
    labels = {key: binary_labels(raw_labels[rows]) for key, rows in splits.items()}
    test_categories = raw_categories[splits['test']]
    source = multiclass['stubborn_background_attribution']['binary_81_source']
    source_rows = np.asarray(source['original_csv_row_indices'], dtype=np.int64)
    source_positions = pd.Index(splits['test']).get_indexer(source_rows)
    if len(source_rows) != 299 or len(np.unique(source_rows)) != 299 or (source_positions < 0).any():
        raise ValueError('Historical Background rows are not 299 unique saved test records.')
    np.testing.assert_array_equal(raw_categories[source_rows], np.full(299, 'Background'))
    np.testing.assert_array_equal(raw_labels[source_rows], np.zeros(299, dtype=raw_labels.dtype))
    full_arrays = {key: raw.loc[rows, names].to_numpy(dtype=np.float64) for key, rows in splits.items()}
    del raw, raw_labels, raw_categories
    gc.collect()
    print('FEATURE_AUDIT', json.dumps({key: policy[key] for key in ['PORT_COLS', 'WINDOW_COLS', 'HEADER_COLS']}), flush=True)
    results, subsets = [], []
    for group in groups:
        columns = [names.index(name) for name in group['feature_names']]
        arrays = full_arrays if group['group_id'] == 0 else {
            key: np.ascontiguousarray(values[:, columns]) for key, values in full_arrays.items()}
        model = HistGradientBoostingClassifier(**parameters)
        start = time.perf_counter()
        print(f"GROUP_{group['group_id']}_FIT_STARTED dimensions={group['feature_count']}", flush=True)
        with threadpool_limits(limits=args.threads):
            model.fit(arrays['fit'], labels['fit'], X_val=arrays['validation'], y_val=labels['validation'])
            np.testing.assert_array_equal(model.classes_, [0, 1])
            probabilities = {key: model.predict_proba(arrays[key])[:, 1] for key in ['validation', 'test']}
        result = evaluate_probabilities(group['name'], labels, {'test': test_categories},
                                        probabilities, group['feature_names'], model)
        precision, recall, _ = precision_recall_curve(labels['test'], probabilities['test'])
        result.update(group)
        result['test_pr_auc_trapezoidal'] = float(auc(recall, precision))
        result['seconds'] = time.perf_counter() - start
        if group['group_id'] < 2:
            reference = full_reference if group['group_id'] == 0 else behavior_reference
            reproduction = verify_binary_reproduction(result, reference)
            additional = {
                'model_parameters_equal': result['model_parameters'] == reference['model_parameters'],
                'test_pr_auc_trapezoidal_equal': result['test_pr_auc_trapezoidal'] == reference['test_pr_auc_trapezoidal'],
                'validation_best_f1_selection_equal': result['operating_points'][1]['selection']
                == reference['validation_best_attack_f1_selection'],
            }
            if not all(additional.values()):
                raise AssertionError(f'Additional reproduction checks failed: {additional}')
            reproduction['checks'].update(additional)
            reproduction['test_ap_abs_diff'] = abs(result['test_average_precision'] - reference['test_average_precision'])
            result['historical_reproduction'] = reproduction
        if group['group_id'] == 0:
            point = low_fpr_point(result)
            mask = (test_categories == 'Background') & (probabilities['test'] >= point['test']['threshold'])
            np.testing.assert_array_equal(splits['test'][mask], source_rows)
            if point['test']['threshold'] != source['threshold'] or int(mask.sum()) != 299:
                raise AssertionError('Group 0 does not reproduce the saved 299 Background false positives.')
        results.append(result)
        subsets.append(background_subset(result, probabilities['test'], source_rows, source_positions))
        print(f"GROUP_{group['group_id']}_COMPLETED", json.dumps({
            'test_ap': result['test_average_precision'],
            'test_best_f1': result['operating_points'][1]['test']['attack_f1'],
            'original_299_remaining_at_fpr_0_005': subsets[-1]['remaining_false_positive_count'],
            'iterations': result['iterations_completed'], 'seconds': result['seconds'],
        }), flush=True)
        del arrays, model, probabilities
        gc.collect()
    return {
        'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                        'numpy': np.__version__, 'pandas': pd.__version__, 'threads': args.threads},
        'source': {
            'csv_path': str(csv_path), 'csv_sha256': common['data_sha256'],
            'split_path': split_path.relative_to(ROOT).as_posix(), 'split_sha256': file_hash(split_path),
            'seed': args.seed, 'partition_sizes': EXPECTED_SIZES,
            'partition_class_counts': {key: {'normal': int((values == 0).sum()), 'attack': int((values == 1).sum())}
                                       for key, values in labels.items()},
            'test_category_counts': {category: int((test_categories == category).sum()) for category in CATEGORY_ORDER},
            'historical_binary_reference': DEEP_SUMMARY.relative_to(ROOT).as_posix(),
            'historical_background_reference': MULTICLASS_SUMMARY.relative_to(ROOT).as_posix(),
            'cleaning': 'original saved column removal and deduplication before any ablation; no new split or deduplication',
        },
        'row_mapping_verification': mapping, 'feature_audit': policy,
        'metric_definitions': {
            'pr_auc': 'average_precision_score (AP), positive class Attack',
            'pr_auc_trapezoidal': 'auc(recall, precision) from precision_recall_curve; distinct from AP',
            'threshold_rule': 'Attack if probability >= threshold',
            'best_f1_selection': 'validation-only maximum Attack F1 over all unique probabilities; ties to largest threshold',
            'low_fpr_selection': 'validation-only smallest unique probability with FPR <= target',
            'fpr': 'FP / (FP + TN), Label 0 includes Benign and Background',
            'test_fpr_target_is_not_guaranteed': True,
            'positive_drop_means_degradation_negative_drop_means_improvement': True,
            'permutation_importance_computed': False,
        },
        'experiments': results,
        'fingerprint_dependency_vs_group_1': [
            dependency_comparison(results[1], results[index], subsets[1], subsets[index]) for index in [2, 3]
        ],
        'stubborn_background_check': {
            'original_sample_count': len(source_rows), 'original_csv_row_indices': source_rows.tolist(),
            'all_original_rows_verified_background_and_raw_label_0': True,
            'group_0_reproduces_saved_299_rows_in_exact_test_order': True,
            'source_group_0_threshold': source['threshold'], 'source_target_fpr': 0.005,
            'subset_used_only_for_posthoc_diagnosis_not_model_or_threshold_selection': True,
            'groups': subsets,
        },
        'limitations': [
            'one saved random split, not host-disjoint; no host generalization claim',
            'name-based window/header removal does not remove every possible protocol-stack proxy',
            'models are refit and each FPR threshold is independently selected on validation; count changes are not causal proof',
            'reduced false positives must be interpreted together with attack recall and AP',
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive.')
    if OUTPUT.exists():
        raise FileExistsError('Fingerprint ablation summary already exists; it will not be overwritten.')
    start = time.perf_counter()
    before = protected_inventory()
    recorded = json.loads(MULTICLASS_SUMMARY.read_text(encoding='utf-8'))['integrity']['sha256_after']
    if any(before.get(path) != digest for path, digest in recorded.items()):
        raise AssertionError('Protected files differ from the previous multiclass probe fingerprints.')
    try:
        summary = ablate(args)
    finally:
        after = protected_inventory()
        if before != after:
            changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
            raise AssertionError(f'Protected files changed: {changed}')
    summary['integrity'] = {
        'all_preexisting_workspace_files_unchanged': True, 'protected_file_count': len(before),
        'files_matching_previous_multiclass_probe': len(recorded),
        'scope': 'all workspace files including caches and documents, excluding .git internals',
        'sha256_before': before, 'sha256_after': after,
    }
    summary['total_seconds'] = time.perf_counter() - start
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    after_write = protected_inventory()
    after_write.pop(OUTPUT.relative_to(ROOT).as_posix())
    if before != after_write:
        changed = sorted(path for path in set(before) | set(after_write) if before.get(path) != after_write.get(path))
        raise AssertionError(f'Protected files changed while saving output: {changed}')
    print(f'FINGERPRINT_ABLATION_COMPLETED {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()

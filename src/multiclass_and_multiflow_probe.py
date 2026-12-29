import argparse
import gc
import json
import platform
import re
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from .deep_audit import (
    ATTACK_CATEGORIES, EXPECTED_PORT_COLUMNS, FPR_TARGETS, NORMAL_CATEGORIES,
    category_breakdown, choose_fpr_threshold, find_port_columns, operating_point,
)
from .diagnose_bottleneck import (
    ROOT, binary_labels, choose_validation_threshold, file_hash,
    protected_hashes, select_traffic_features, verify_row_mapping,
)

CATEGORY_ORDER = NORMAL_CATEGORIES + ATTACK_CATEGORIES
OUTPUT = ROOT / 'data/multiclass_probe/summary.json'


def probe_hashes():
    hashes = protected_hashes()
    for directory in ['src', 'models', 'data']:
        for path in sorted((ROOT / directory).rglob('*')):
            if path.is_file():
                hashes[path.relative_to(ROOT).as_posix()] = file_hash(path)
    return hashes


def overlap(first, second):
    shared = len(first & second)
    union = len(first | second)
    return {
        'first_unique_count': len(first), 'second_unique_count': len(second),
        'shared_unique_count': shared, 'union_unique_count': union,
        'jaccard': shared / union if union else 0.0,
        'fraction_of_first_shared': shared / len(first) if first else 0.0,
        'fraction_of_second_shared': shared / len(second) if second else 0.0,
    }


def host_components(raw, origin_hosts, response_hosts):
    hosts = sorted(origin_hosts | response_hosts)
    parent = {host: host for host in hosts}
    size = dict.fromkeys(hosts, 1)

    def find(host):
        while parent[host] != host:
            parent[host] = parent[parent[host]]
            host = parent[host]
        return host

    for origin, response in raw[['originh', 'responh']].dropna().drop_duplicates().itertuples(index=False, name=None):
        first, second = find(origin), find(response)
        if first != second:
            if size[first] < size[second]:
                first, second = second, first
            parent[second] = first
            size[first] += size[second]
    roots = {host: find(host) for host in hosts}
    component_ids = {root: index for index, root in enumerate(sorted(set(roots.values())))}
    membership = {host: component_ids[root] for host, root in roots.items()}
    flow_components = raw['originh'].map(membership).fillna(raw['responh'].map(membership))
    counts = pd.crosstab(flow_components, raw['traffic_category']).reindex(columns=CATEGORY_ORDER, fill_value=0)
    totals = counts.sum(axis=1).sort_values(ascending=False, kind='stable')
    host_counts = pd.Series(list(membership.values())).value_counts()
    coverage = {category: int((counts[category] > 0).sum()) for category in CATEGORY_ORDER}
    necessary = len(component_ids) >= 3 and min(coverage.values()) >= 3
    return {
        'definition': 'undirected originh-responh graph; both-endpoint isolation without dropping flows requires assigning whole connected components',
        'component_count': len(component_ids),
        'flows_with_neither_endpoint': int(flow_components.isna().sum()),
        'largest_component_flow_fraction': float(totals.iloc[0] / len(raw)) if len(totals) else 0.0,
        'components_covering_each_category': coverage,
        'necessary_conditions_for_three_way_all_category_isolation': necessary,
        'necessary_conditions_are_not_a_guarantee_of_balanced_partitions': True,
        'top_10_components': [
            {'component_id': int(component), 'host_count': int(host_counts[component]),
             'flow_count': int(count), 'flow_fraction': float(count / len(raw)),
             'category_counts': {category: int(counts.loc[component, category]) for category in CATEGORY_ORDER}}
            for component, count in totals.iloc[:10].items()
        ],
    }


def scan_structure(raw, splits):
    categories = raw['traffic_category'].to_numpy()
    labels = binary_labels(raw['Label'].to_numpy())
    np.testing.assert_array_equal(labels, np.isin(categories, ATTACK_CATEGORIES).astype(np.int64))
    if set(categories) != set(CATEGORY_ORDER):
        raise ValueError('CSV does not contain exactly the expected six categories.')
    origin_hosts = set(raw['originh'].dropna())
    response_hosts = set(raw['responh'].dropna())
    endpoint_sets = {}
    per_category = []
    for category in CATEGORY_ORDER:
        subset = raw.loc[raw['traffic_category'] == category]
        origins = set(subset['originh'].dropna())
        responses = set(subset['responh'].dropna())
        endpoint_sets[category] = (origins, responses)
        per_category.append({
            'traffic_category': category, 'flow_count': len(subset),
            'originh_unique_count': len(origins), 'responh_unique_count': len(responses),
            'either_endpoint_unique_count': len(origins | responses),
        })
    attack_origins = set().union(*(endpoint_sets[c][0] for c in ATTACK_CATEGORIES))
    attack_responses = set().union(*(endpoint_sets[c][1] for c in ATTACK_CATEGORIES))
    normal_origins = set().union(*(endpoint_sets[c][0] for c in NORMAL_CATEGORIES))
    normal_responses = set().union(*(endpoint_sets[c][1] for c in NORMAL_CATEGORIES))
    starts = np.r_[0, np.flatnonzero(categories[1:] != categories[:-1]) + 1]
    ends = np.r_[starts[1:], len(raw)]
    lengths = ends - starts
    run_categories = categories[starts]
    codes = pd.Categorical(categories, categories=CATEGORY_ORDER).codes
    transitions = np.zeros((6, 6), dtype=np.int64)
    np.add.at(transitions, (codes[starts[1:] - 1], codes[starts[1:]]), 1)
    runs = []
    for category in CATEGORY_ORDER:
        selected = lengths[run_categories == category]
        positions = np.flatnonzero(categories == category)
        runs.append({
            'traffic_category': category, 'contiguous_block_count': len(selected),
            'min_block_length': int(selected.min()), 'max_block_length': int(selected.max()),
            'mean_block_length': float(selected.mean()), 'median_block_length': float(np.median(selected)),
            'first_original_record_index': int(positions[0]), 'last_original_record_index': int(positions[-1]),
        })
    boundaries = [0, int(len(raw) * 0.64), int(len(raw) * 0.8), len(raw)]
    row_order_partitions = {}
    for key, start, stop in zip(['fit', 'validation', 'test'], boundaries[:-1], boundaries[1:]):
        selected = categories[start:stop]
        counts = {category: int((selected == category).sum()) for category in CATEGORY_ORDER}
        row_order_partitions[key] = {
            'start_record_inclusive': start, 'stop_record_exclusive': stop,
            'flow_count': len(selected), 'category_counts': counts,
            'missing_categories': [category for category, count in counts.items() if not count],
        }
    timestamp_columns = [str(name) for name in raw.columns if re.search(
        r'timestamp|datetime|(^|_)(ts|time|date|starttime|endtime|start_time|end_time)($|_)',
        str(name).lower(),
    )]
    split_hosts = {}
    for key, rows in splits.items():
        subset = raw.loc[rows]
        origins = set(subset['originh'].dropna())
        responses = set(subset['responh'].dropna())
        split_hosts[key] = (origins, responses, origins | responses)
    saved_split_overlap = []
    for first, second in [('fit', 'validation'), ('fit', 'test'), ('validation', 'test')]:
        saved_split_overlap.append({
            'first_partition': first, 'second_partition': second,
            **{name: overlap(split_hosts[first][index], split_hosts[second][index])
               for index, name in enumerate(['originh', 'responh', 'either_endpoint'])},
        })
    category_pair_overlap = []
    for index, first in enumerate(CATEGORY_ORDER):
        for second in CATEGORY_ORDER[index + 1:]:
            category_pair_overlap.append({
                'first_category': first, 'second_category': second,
                'originh': overlap(endpoint_sets[first][0], endpoint_sets[second][0]),
                'responh': overlap(endpoint_sets[first][1], endpoint_sets[second][1]),
                'either_endpoint': overlap(set.union(*endpoint_sets[first]), set.union(*endpoint_sets[second])),
            })
    return {
        'scope': 'all original CSV records before dropping columns or deduplicating; read-only',
        'raw_row_count': len(raw),
        'originh_unique_count': len(origin_hosts), 'responh_unique_count': len(response_hosts),
        'either_endpoint_unique_count': len(origin_hosts | response_hosts),
        'missing_originh_count': int(raw['originh'].isna().sum()),
        'missing_responh_count': int(raw['responh'].isna().sum()),
        'per_category': per_category,
        'attack_normal_ip_overlap': {
            'first_set': 'attack', 'second_set': 'normal',
            'originh': overlap(attack_origins, normal_origins),
            'responh': overlap(attack_responses, normal_responses),
            'either_endpoint': overlap(attack_origins | attack_responses, normal_origins | normal_responses),
            'attack_origin_vs_normal_response': overlap(attack_origins, normal_responses),
            'attack_response_vs_normal_origin': overlap(attack_responses, normal_origins),
        },
        'category_pair_ip_overlap': category_pair_overlap,
        'saved_partition_ip_overlap': saved_split_overlap,
        'timestamp_check': {
            'checked_column_names': raw.columns.tolist(), 'candidate_timestamp_columns': timestamp_columns,
            'has_explicit_timestamp_field': bool(timestamp_columns), 'row_order_is_verified_time_order': False,
            'duration_iat_active_idle_are_not_absolute_timestamps': True,
        },
        'row_order': {
            'total_contiguous_blocks': len(starts), 'category_switch_count': len(starts) - 1,
            'per_category_blocks': runs, 'transition_matrix_category_order': list(CATEGORY_ORDER),
            'category_transition_matrix': transitions.tolist(),
            'largest_20_blocks': [
                {'traffic_category': str(run_categories[index]), 'start_record_inclusive': int(starts[index]),
                 'stop_record_exclusive': int(ends[index]), 'flow_count': int(lengths[index])}
                for index in np.argsort(-lengths, kind='stable')[:20]
            ],
            'hypothetical_raw_order_64_16_20_partitions': row_order_partitions,
            'hypothetical_partitions_used_for_training': False,
        },
        'host_isolation': {
            'origin_group_categories_with_fewer_than_three_hosts': [
                row['traffic_category'] for row in per_category if row['originh_unique_count'] < 3],
            'response_group_categories_with_fewer_than_three_hosts': [
                row['traffic_category'] for row in per_category if row['responh_unique_count'] < 3],
            'single_endpoint_grouping_does_not_guarantee_other_endpoint_isolation': True,
            'both_endpoint_connected_components': host_components(raw, origin_hosts, response_hosts),
        },
        'multiflow_leakage_constraints': [
            'split hosts or connected components before constructing multi-flow aggregates',
            'never combine records from saved fit, validation, and test partitions',
            'IP addresses and row indices are structural metadata, never model inputs',
            'row order cannot establish chronology without verified timestamps',
        ],
    }


def aggregate_attack_probabilities(probabilities, class_names):
    benign = list(class_names).index('Benign')
    background = list(class_names).index('Background')
    return np.clip(1.0 - probabilities[:, benign] - probabilities[:, background], 0.0, 1.0)


def evaluate_probabilities(name, labels, categories, probabilities, feature_names, model):
    choice = choose_validation_threshold(labels['validation'], probabilities['validation'])
    selections = [('default_0_5', {'threshold': 0.5, 'selection_partition': 'fixed_not_selected'}),
                  ('validation_best_attack_f1', choice)]
    selections += [(f'validation_fpr_le_{target:g}', choose_fpr_threshold(
        labels['validation'], probabilities['validation'], target)) for target in FPR_TARGETS]
    points = []
    for key, selection in selections:
        threshold = selection['threshold']
        test = operating_point(labels['test'], probabilities['test'], threshold)
        point = {
            'operating_point': key, 'selection': selection,
            'validation': operating_point(labels['validation'], probabilities['validation'], threshold),
            'test': test,
            'test_categories': category_breakdown(categories['test'], labels['test'], probabilities['test'], threshold),
        }
        if 'max_fpr' in selection:
            point['target_fpr'] = selection['max_fpr']
            point['test_fpr_within_target'] = test['false_positive_rate'] <= selection['max_fpr']
        points.append(point)
    return {
        'name': name, 'feature_count': len(feature_names), 'feature_names': feature_names,
        'model_parameters': model.get_params(), 'iterations_completed': int(model.n_iter_),
        'fit_partition': 'saved_fit_only', 'early_stopping_partition': 'saved_validation_only',
        'preprocessing': 'raw_cleaned_numeric_features_no_scaling_no_feature_selection',
        'validation_average_precision': float(average_precision_score(labels['validation'], probabilities['validation'])),
        'test_average_precision': float(average_precision_score(labels['test'], probabilities['test'])),
        'operating_points': points,
    }


def verify_binary_reproduction(result, reference):
    checks = {
        'features': result['feature_names'] == reference['feature_names'],
        'iterations': result['iterations_completed'] == reference['iterations_completed'],
        'test_ap': result['test_average_precision'] == reference['test_average_precision'],
        'validation_ap': result['validation_average_precision'] == reference['validation_average_precision'],
    }
    for point in result['operating_points']:
        key = point['operating_point']
        if key == 'default_0_5':
            saved = reference['test_default_0_5']
        elif key == 'validation_best_attack_f1':
            saved = reference['test_validation_best_attack_f1']
        else:
            row = next(row for row in reference['low_fpr_operating_points'] if row['target_fpr'] == point['target_fpr'])
            saved = row['test']
            checks[key + '_validation'] = point['validation'] == row['validation']
        checks[key + '_test'] = point['test'] == saved
    if not all(checks.values()):
        raise AssertionError(f'Binary reference reproduction failed: {checks}')
    return {'exact_reproduction': True, 'checks': checks,
            'source': 'data/deep_audit/summary.json',
            'reason_for_refit': 'no saved HGB checkpoint or probabilities; refit recovers exact original test rows'}


def background_attribution(class_probabilities, attack_probabilities, result, rows, binary_probabilities):
    attack_indices = [CATEGORY_ORDER.index(category) for category in ATTACK_CATEGORIES]
    best_attack = np.argmax(class_probabilities[:, attack_indices], axis=1)
    best_overall = np.argmax(class_probabilities, axis=1)
    counts = {category: int((best_attack == index).sum()) for index, category in enumerate(ATTACK_CATEGORIES)}
    overall_counts = {category: int((best_overall == index).sum()) for index, category in enumerate(CATEGORY_ORDER)}
    return {
        'sample_count': len(rows), 'original_csv_row_indices': rows.tolist(),
        'mean_aggregated_attack_probability': float(attack_probabilities.mean()),
        'mean_class_probabilities': {category: float(class_probabilities[:, index].mean())
                                     for index, category in enumerate(CATEGORY_ORDER)},
        'highest_probability_attack_subclass_counts': counts,
        'six_class_argmax_counts': overall_counts,
        'highest_attack_subclass_is_conditional_not_a_binary_attack_prediction': True,
        'attack_subclass_probability_ties': int((
            (class_probabilities[:, attack_indices] == class_probabilities[:, attack_indices].max(axis=1, keepdims=True)).sum(axis=1) > 1).sum()),
        'argmax_tie_break': 'first_category_in_reported_category_order',
        'still_flagged_at_operating_points': [
            {'operating_point': point['operating_point'], 'threshold': point['test']['threshold'],
             'predicted_attack_count': int((attack_probabilities >= point['test']['threshold']).sum()),
             'fraction': float((attack_probabilities >= point['test']['threshold']).mean())}
            for point in result['operating_points']
        ],
        'per_sample': [
            {'original_csv_record_index': int(row), 'binary_81_attack_probability': float(binary_probabilities[index]),
             'six_class_probabilities': {category: float(class_probabilities[index, position])
                                         for position, category in enumerate(CATEGORY_ORDER)},
             'aggregated_attack_probability': float(attack_probabilities[index]),
             'highest_probability_attack_subclass': ATTACK_CATEGORIES[best_attack[index]],
             'six_class_argmax': CATEGORY_ORDER[best_overall[index]]}
            for index, row in enumerate(rows)
        ],
    }


def comparison(binary, multiclass):
    pairs = []
    for first, second in zip(binary['operating_points'], multiclass['operating_points']):
        if first['operating_point'] != second['operating_point']:
            raise AssertionError('Operating point ordering differs between models.')
        metrics = ['accuracy', 'attack_precision', 'attack_recall', 'attack_f1',
                   'false_positive_rate', 'false_positives', 'false_negatives']
        pairs.append({
            'operating_point': first['operating_point'],
            'binary_threshold': first['test']['threshold'], 'multiclass_threshold': second['test']['threshold'],
            'delta_multiclass_minus_binary': {key: second['test'][key] - first['test'][key] for key in metrics},
            'attack_category_recall_delta': {
                category: next(row['recall'] for row in second['test_categories'] if row['traffic_category'] == category)
                - next(row['recall'] for row in first['test_categories'] if row['traffic_category'] == category)
                for category in ATTACK_CATEGORIES
            },
        })
    return {'feature_count': binary['feature_count'],
            'test_ap_delta_multiclass_minus_binary': multiclass['test_average_precision'] - binary['test_average_precision'],
            'operating_point_comparisons': pairs}


def probe(args):
    common = json.loads((ROOT / 'data/attention_bilstm_no_leakage/preprocessing_results.json').read_text(encoding='utf-8'))
    saved = json.loads((ROOT / 'data/deep_audit/summary.json').read_text(encoding='utf-8'))
    csv_path = ROOT / 'data/ALLFLOWMETER_HIKARI2021.csv'
    if file_hash(csv_path) != common['data_sha256'] or args.seed != common['data']['seed']:
        raise ValueError('CSV fingerprint or seed differs from the saved experiment.')
    with np.load(ROOT / 'data/attention_bilstm_no_leakage/split_indices.npz', allow_pickle=False) as archive:
        splits = {key: archive[key] for key in archive.files}
    with np.load(ROOT / 'data/attention_bilstm_no_leakage/bce_test_predictions.npz', allow_pickle=False) as archive:
        prediction_rows, prediction_targets = archive['row_indices'], archive['targets']
    raw = pd.read_csv(csv_path)
    if list(raw.shape) != common['data']['raw_shape']:
        raise ValueError('Raw CSV shape differs from the saved experiment.')
    names, excluded = select_traffic_features(raw)
    full_reference = next(item for item in saved['experiments'] if item['name'] == 'traffic_81')
    if names != full_reference['feature_names'] or len(names) != 81:
        raise ValueError('Pure traffic feature order differs from the saved experiment.')
    ports = find_port_columns(names)
    if ports != EXPECTED_PORT_COLUMNS:
        raise ValueError(f'Unexpected port columns: {ports}')
    structure = scan_structure(raw, splits)
    print('STRUCTURAL_SCAN_COMPLETED', json.dumps({
        'originh_unique_count': structure['originh_unique_count'],
        'responh_unique_count': structure['responh_unique_count'],
        'row_blocks': structure['row_order']['total_contiguous_blocks'],
        'timestamp_columns': structure['timestamp_check']['candidate_timestamp_columns'],
        'host_components': structure['host_isolation']['both_endpoint_connected_components']['component_count'],
    }), flush=True)
    raw_labels = raw['Label'].to_numpy(copy=True)
    raw_categories = raw['traffic_category'].to_numpy(copy=True)
    raw.drop(columns=common['data']['dropped_columns'], inplace=True)
    raw.drop_duplicates(inplace=True)
    if list(raw.shape) != common['data']['cleaned_shape']:
        raise ValueError('Cleaned CSV shape differs from the saved experiment.')
    mapping = verify_row_mapping(raw.index.to_numpy(), binary_labels(raw['Label'].to_numpy()),
                                 splits, prediction_rows, prediction_targets, raw_labels, args.seed)
    labels = {key: binary_labels(raw_labels[rows]) for key, rows in splits.items()}
    categories = {key: raw_categories[rows] for key, rows in splits.items()}
    arrays = {key: raw.loc[rows, names].to_numpy(dtype=np.float64) for key, rows in splits.items()}
    del raw, raw_labels, raw_categories
    gc.collect()
    results = []
    comparisons = []
    attribution = {}
    background_mask = None
    background_binary_probabilities = None
    behavior_names = [name for name in names if name not in ports]
    keep = [names.index(name) for name in behavior_names]
    if len(behavior_names) != 79:
        raise ValueError('Port removal did not leave exactly 79 features.')
    for dimension, feature_names in [(81, names), (79, behavior_names)]:
        reference_name = 'traffic_81' if dimension == 81 else 'behavior_79_no_ports'
        reference = next(item for item in saved['experiments'] if item['name'] == reference_name)
        if dimension == 79:
            arrays = {key: np.ascontiguousarray(values[:, keep]) for key, values in arrays.items()}
            gc.collect()
        binary_model = HistGradientBoostingClassifier(**reference['model_parameters'])
        start = time.perf_counter()
        print(f'BINARY_{dimension}_FIT_STARTED', flush=True)
        with threadpool_limits(limits=args.threads):
            binary_model.fit(arrays['fit'], labels['fit'], X_val=arrays['validation'], y_val=labels['validation'])
            binary_probabilities = {key: binary_model.predict_proba(arrays[key])[:, 1] for key in ['validation', 'test']}
        binary_result = evaluate_probabilities(f'binary_{dimension}', labels, categories, binary_probabilities, feature_names, binary_model)
        binary_result['seconds'] = time.perf_counter() - start
        binary_result['reproduction'] = verify_binary_reproduction(binary_result, reference)
        if dimension == 81:
            point = next(point for point in binary_result['operating_points'] if point.get('target_fpr') == 0.005)
            background_mask = (categories['test'] == 'Background') & (binary_probabilities['test'] >= point['test']['threshold'])
            recorded_breakdown = next(item for item in reference['test_category_breakdown'] if item['operating_point'] == 'validation_fpr_le_0.005')
            recorded_count = next(row['predicted_attack_count'] for row in recorded_breakdown['categories'] if row['traffic_category'] == 'Background')
            if int(background_mask.sum()) != recorded_count or recorded_count != 299:
                raise AssertionError('Original Background false positives do not reproduce the expected 299 rows.')
            background_binary_probabilities = binary_probabilities['test'][background_mask].copy()
            attribution['binary_81_source'] = {
                'threshold': point['test']['threshold'], 'selection_partition': 'validation_only',
                'target_fpr': 0.005, 'test_background_false_positive_count': recorded_count,
                'original_csv_row_indices': splits['test'][background_mask].tolist(),
                'test_total_false_positive_count': point['test']['false_positives'],
                'test_false_positive_rate': point['test']['false_positive_rate'],
            }
        results.append(binary_result)
        del binary_model, binary_probabilities
        gc.collect()
        print(f'BINARY_{dimension}_EXACT_REPRODUCTION_COMPLETED', flush=True)
        model = HistGradientBoostingClassifier(**reference['model_parameters'])
        start = time.perf_counter()
        print(f'MULTICLASS_{dimension}_FIT_STARTED', flush=True)
        with threadpool_limits(limits=args.threads):
            model.fit(arrays['fit'], categories['fit'], X_val=arrays['validation'], y_val=categories['validation'])
            native_probabilities = {key: model.predict_proba(arrays[key]) for key in ['validation', 'test']}
        if set(model.classes_) != set(CATEGORY_ORDER):
            raise AssertionError('Six-class model has unexpected classes.')
        aggregated = {key: aggregate_attack_probabilities(values, model.classes_) for key, values in native_probabilities.items()}
        result = evaluate_probabilities(f'multiclass_{dimension}', labels, categories, aggregated, feature_names, model)
        result['seconds'] = time.perf_counter() - start
        order = [list(model.classes_).index(category) for category in CATEGORY_ORDER]
        test_probabilities = native_probabilities['test'][:, order]
        np.testing.assert_allclose(aggregated['test'], test_probabilities[:, 2:].sum(axis=1), atol=1e-15)
        prediction_categories = np.asarray(CATEGORY_ORDER)[np.argmax(test_probabilities, axis=1)]
        fit_counts = {category: int((categories['fit'] == category).sum()) for category in CATEGORY_ORDER}
        result['six_class'] = {
            'native_model_classes': model.classes_.tolist(), 'reported_category_order': list(CATEGORY_ORDER),
            'prediction_rule': 'argmax_of_six_class_probabilities; separate_from_aggregated_binary_threshold',
            'confusion_matrix_rows_true_columns_predicted': confusion_matrix(
                categories['test'], prediction_categories, labels=list(CATEGORY_ORDER)).tolist(),
            'test_accuracy': float((prediction_categories == categories['test']).mean()),
            'test_macro_f1': float(f1_score(categories['test'], prediction_categories, average='macro')),
            'fit_category_counts': fit_counts,
            'balanced_class_weights_fit_only': {category: len(categories['fit']) / (6 * count) for category, count in fit_counts.items()},
        }
        attribution[f'multiclass_{dimension}'] = background_attribution(
            test_probabilities[background_mask], aggregated['test'][background_mask], result,
            splits['test'][background_mask], background_binary_probabilities)
        results.append(result)
        comparisons.append(comparison(binary_result, result))
        print(f'MULTICLASS_{dimension}_COMPLETED', json.dumps({
            'test_ap': result['test_average_precision'],
            'test_best_f1': result['operating_points'][1]['test']['attack_f1'],
            'six_class_accuracy': result['six_class']['test_accuracy'],
        }), flush=True)
        del model, native_probabilities, aggregated, test_probabilities
        gc.collect()
    return {
        'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                        'numpy': np.__version__, 'pandas': pd.__version__, 'threads': args.threads},
        'source': {'csv_path': str(csv_path), 'csv_sha256': common['data_sha256'], 'seed': args.seed,
                   'split_path': 'data/attention_bilstm_no_leakage/split_indices.npz',
                   'binary_reference_path': 'data/deep_audit/summary.json',
                   'partition_sizes': {key: len(rows) for key, rows in splits.items()},
                   'partition_category_counts': {key: {category: int((values == category).sum())
                                                       for category in CATEGORY_ORDER} for key, values in categories.items()}},
        'row_mapping_verification': mapping,
        'feature_policy': {'excluded_columns': excluded, 'removed_port_columns_for_79': ports,
                           'ip_addresses_row_order_and_categories_are_never_features': True},
        'metric_definitions': {
            'pr_auc': 'average_precision_score (AP), positive class Attack',
            'aggregation': 'clip(1 - P(Benign) - P(Background), 0, 1), clipping only for floating-point roundoff',
            'threshold_rule': 'Attack if aggregated probability >= threshold',
            'threshold_selection': 'validation only; maximum Attack F1 or smallest unique probability meeting the validation FPR target',
            'fpr': 'FP / (FP + TN), all Label 0 records including Benign and Background',
            'test_fpr_target_is_not_guaranteed': True,
            'six_class_weighting': 'balanced weights estimated on fit only for each of six classes, not equal to the binary weighting objective',
            'attack_subclass_recall': 'fraction of true subclass flows flagged by aggregated binary threshold, not six-class diagonal recall',
            'permutation_importance_computed': False,
        },
        'experiments': results, 'binary_vs_multiclass_comparison': comparisons,
        'stubborn_background_attribution': attribution, 'multiflow_structure_scan': structure,
        'limitations': ['single saved random split and one model configuration',
                        'existing split is leakage-free for preprocessing, not necessarily host-disjoint',
                        'six-class balanced weighting changes both target granularity and class weighting',
                        'structural scan is not a trained multi-flow experiment'],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive.')
    if OUTPUT.exists():
        raise FileExistsError('Multiclass probe summary already exists; it will not be overwritten.')
    start = time.perf_counter()
    before = probe_hashes()
    recorded = json.loads((ROOT / 'data/deep_audit/summary.json').read_text(encoding='utf-8'))['integrity']['sha256_after']
    if any(before.get(path) != digest for path, digest in recorded.items()):
        raise AssertionError('Protected files differ from the recorded deep audit fingerprints.')
    try:
        summary = probe(args)
    finally:
        after = probe_hashes()
        if before != after:
            changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
            raise AssertionError(f'Protected files changed: {changed}')
    summary['integrity'] = {
        'all_existing_files_unchanged': True, 'protected_file_count': len(before),
        'files_matching_previous_deep_audit': len(recorded), 'sha256_before': before, 'sha256_after': after,
    }
    summary['total_seconds'] = time.perf_counter() - start
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    print(f'MULTICLASS_PROBE_COMPLETED {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()

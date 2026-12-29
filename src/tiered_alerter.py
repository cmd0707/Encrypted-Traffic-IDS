import argparse
import gc
import json
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .audit_gate import AuditGateError, run_audit_gate
from .deep_audit import choose_fpr_threshold, operating_point
from .diagnose_bottleneck import (
    ROOT, binary_labels, choose_validation_threshold, file_hash,
    select_traffic_features, verify_row_mapping,
)
from .fingerprint_ablation import EXPECTED_SIZES, protected_inventory
from .multiclass_and_multiflow_probe import CATEGORY_ORDER

OUTPUT = ROOT / 'data/tiered_ids_demo/summary.json'
REFERENCE = ROOT / 'data/fingerprint_ablation/summary.json'
TIERS = ('NORMAL', 'TIER2_WEB_TRIAGE', 'TIER1_HIGH_CONF_LONGFLOW')
TIER_NOTES = {
    'NORMAL': '低于初筛阈值，放行；不代表已证明无攻击。',
    'TIER2_WEB_TRIAGE': '单流与正常 HTTPS 高度重叠，不独立定罪，需结合频次/会话上下文复核。',
    'TIER1_HIGH_CONF_LONGFLOW': '高置信分数告警，需长连接/周期复核，关注与挖矿形态重叠的背景长连接误报。',
}


class TieredAlerter:
    def __init__(self, t_screen, t_high):
        if not (np.isfinite(t_screen) and np.isfinite(t_high) and 0 <= t_screen < t_high <= 1):
            raise ValueError('Thresholds must satisfy 0 <= t_screen < t_high <= 1.')
        self.t_screen = float(t_screen)
        self.t_high = float(t_high)

    def route(self, probabilities):
        values = np.asarray(probabilities, dtype=np.float64)
        if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError('Probabilities must be a finite one-dimensional array in [0, 1].')
        codes = (values >= self.t_screen).astype(np.int64) + (values >= self.t_high)
        return np.asarray(TIERS)[codes]

    def alert(self, probability, origin_port=None, response_port=None):
        tier = str(self.route([probability])[0])
        has_ports = origin_port is not None or response_port is not None
        return {
            'attack_probability': float(probability), 'tier': tier,
            'note': TIER_NOTES[tier],
            'https_port_443_hint': bool(origin_port == 443 or response_port == 443) if has_ports else None,
            'requires_context_review': tier != 'NORMAL',
            'requires_long_connection_review': tier == 'TIER1_HIGH_CONF_LONGFLOW',
            'requires_periodicity_review': tier == 'TIER1_HIGH_CONF_LONGFLOW',
            'long_connection_or_periodicity_already_verified': False,
            'independent_attack_verdict': False,
        }


def tier_statistics(tiers, categories, https_mask):
    if not (len(tiers) == len(categories) == len(https_mask)):
        raise ValueError('Tier, category and port metadata lengths differ.')
    total = len(tiers)
    counts = {tier: int((tiers == tier).sum()) for tier in TIERS}
    per_category = []
    for category in CATEGORY_ORDER:
        mask = categories == category
        count = int(mask.sum())
        category_counts = {tier: int(((tiers == tier) & mask).sum()) for tier in TIERS}
        per_category.append({
            'traffic_category': category, 'test_count': count,
            'tier_counts': category_counts,
            'fractions_within_category': {tier: value / count if count else 0.0
                                          for tier, value in category_counts.items()},
        })
    return {
        'test_count': total, 'tier_counts': counts,
        'fractions_of_test': {tier: value / total if total else 0.0 for tier, value in counts.items()},
        'per_category': per_category,
        'category_composition_within_tier': {
            tier: {row['traffic_category']: row['tier_counts'][tier] / counts[tier] if counts[tier] else 0.0
                   for row in per_category} for tier in TIERS
        },
        'port_443_context': {
            tier: {'flow_count': counts[tier],
                   'port_443_count': int(((tiers == tier) & https_mask).sum()),
                   'port_443_fraction': float(https_mask[tiers == tier].mean()) if counts[tier] else 0.0}
            for tier in TIERS
        },
        'category_labels_used_only_after_routing_for_evaluation': True,
    }


def strict_gate_self_check():
    process = subprocess.run(
        [sys.executable, '-B', '-m', 'src.audit_gate', '--strict', '--features', 'originh'],
        cwd=ROOT, capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=120,
    )
    passed = process.returncode == 2 and 'originh' in process.stdout + process.stderr and 'FAIL' in process.stdout + process.stderr
    if not passed:
        raise AssertionError(f'Strict gate did not block originh: {process.returncode}, {process.stdout}, {process.stderr}')
    return {'passed': True, 'injected_feature': 'originh', 'expected_exit_code': 2,
            'actual_exit_code': process.returncode, 'stdout': process.stdout, 'stderr': process.stderr}


def run_tiered_demo(dimensions=81, threads=6, strict=True):
    if dimensions not in {81, 79, 76, 70} or threads < 1:
        raise ValueError('Dimensions must be 81/79/76/70 and threads must be positive.')
    saved = json.loads(REFERENCE.read_text(encoding='utf-8'))
    common = json.loads((ROOT / 'data/attention_bilstm_no_leakage/preprocessing_results.json').read_text(encoding='utf-8'))
    reference = next(group for group in saved['experiments'] if group['feature_count'] == dimensions)
    parameters = reference['model_parameters']
    seed = common['data']['seed']
    if parameters['max_iter'] != 200 or parameters['random_state'] != seed:
        raise ValueError('Historical HGB parameters or seed differ from the saved experiment.')
    csv_path = ROOT / 'data/ALLFLOWMETER_HIKARI2021.csv'
    split_path = ROOT / 'data/attention_bilstm_no_leakage/split_indices.npz'
    if file_hash(csv_path) != common['data_sha256'] or file_hash(split_path) != saved['source']['split_sha256']:
        raise ValueError('CSV or saved partition fingerprint differs from the historical experiment.')
    with np.load(split_path, allow_pickle=False) as archive:
        splits = {key: archive[key] for key in archive.files}
    if {key: len(rows) for key, rows in splits.items()} != EXPECTED_SIZES:
        raise ValueError('Saved partition sizes differ from the required experiment.')
    raw = pd.read_csv(csv_path)
    if list(raw.shape) != common['data']['raw_shape']:
        raise ValueError('Raw CSV dimensions differ from the historical experiment.')
    full_names, excluded = select_traffic_features(raw)
    audit = run_audit_gate(raw, full_names, splits, strict,
                           drop_ports=dimensions < 81, drop_window=dimensions <= 76,
                           drop_header=dimensions == 70)
    if audit['status'] == 'FAIL':
        raise AuditGateError(audit)
    names = audit['feature_cols']
    if names != reference['feature_names'] or len(names) != dimensions:
        raise ValueError('Gate feature order differs from the historical feature group.')
    print(f"AUDIT_GATE {audit['status']} dimensions={dimensions}", flush=True)
    for warning in audit['warnings']:
        print('WARN ' + json.dumps(warning, ensure_ascii=True), flush=True)
    strict_check = strict_gate_self_check()
    raw_labels = raw['Label'].to_numpy(copy=True)
    raw_categories = raw['traffic_category'].to_numpy(copy=True)
    test_categories = raw_categories[splits['test']]
    test_ports = raw.loc[splits['test'], ['originp', 'responp']].to_numpy(copy=True)
    https_mask = (test_ports == 443).any(axis=1)
    raw.drop(columns=common['data']['dropped_columns'], inplace=True)
    raw.drop_duplicates(inplace=True)
    if list(raw.shape) != common['data']['cleaned_shape']:
        raise ValueError('Cleaned CSV dimensions differ from the historical experiment.')
    with np.load(ROOT / 'data/attention_bilstm_no_leakage/bce_test_predictions.npz', allow_pickle=False) as archive:
        mapping = verify_row_mapping(raw.index.to_numpy(), binary_labels(raw['Label'].to_numpy()),
                                     splits, archive['row_indices'], archive['targets'], raw_labels, seed)
    fit_labels = binary_labels(raw_labels[splits['fit']])
    validation_labels = binary_labels(raw_labels[splits['validation']])
    arrays = {key: raw.loc[rows, names].to_numpy(dtype=np.float64) for key, rows in splits.items()}
    del raw
    gc.collect()
    model = HistGradientBoostingClassifier(**parameters)
    print(f'HGB_REFIT_STARTED dimensions={dimensions} max_iter=200', flush=True)
    with threadpool_limits(limits=threads):
        model.fit(arrays['fit'], fit_labels, X_val=arrays['validation'], y_val=validation_labels)
        np.testing.assert_array_equal(model.classes_, [0, 1])
        validation_probabilities = model.predict_proba(arrays['validation'])[:, 1]
        screen_choice = choose_validation_threshold(validation_labels, validation_probabilities)
        high_choice = choose_fpr_threshold(validation_labels, validation_probabilities, 0.005)
        historical_screen = reference['operating_points'][1]['selection']
        historical_high = next(point['selection'] for point in reference['operating_points']
                               if point.get('target_fpr') == 0.005)
        if screen_choice != historical_screen or high_choice != historical_high:
            raise AssertionError('Validation-only threshold selections do not exactly reproduce history.')
        alerter = TieredAlerter(historical_screen['threshold'], historical_high['threshold'])
        test_probabilities = model.predict_proba(arrays['test'])[:, 1]
    tiers = alerter.route(test_probabilities)
    statistics = tier_statistics(tiers, test_categories, https_mask)
    test_labels = binary_labels(raw_labels[splits['test']])
    metrics = {
        'validation_average_precision': float(average_precision_score(validation_labels, validation_probabilities)),
        'test_average_precision': float(average_precision_score(test_labels, test_probabilities)),
        'screen': operating_point(test_labels, test_probabilities, alerter.t_screen),
        'high': operating_point(test_labels, test_probabilities, alerter.t_high),
        'validation_high': operating_point(validation_labels, validation_probabilities, alerter.t_high),
    }
    checks = {
        'parameters': model.get_params() == parameters,
        'iterations': int(model.n_iter_) == reference['iterations_completed'],
        'validation_ap': metrics['validation_average_precision'] == reference['validation_average_precision'],
        'test_ap': metrics['test_average_precision'] == reference['test_average_precision'],
        'screen_metrics': metrics['screen'] == reference['operating_points'][1]['test'],
        'high_metrics': metrics['high'] == next(point['test'] for point in reference['operating_points']
                                               if point.get('target_fpr') == 0.005),
        'thresholds_validation_only': True,
    }
    if not all(checks.values()):
        raise AssertionError(f'Historical HGB reproduction failed: {checks}')
    source_rows = np.asarray(saved['stubborn_background_check']['original_csv_row_indices'], dtype=np.int64)
    positions = pd.Index(splits['test']).get_indexer(source_rows)
    if len(source_rows) != 299 or len(np.unique(source_rows)) != 299 or (positions < 0).any():
        raise ValueError('Historical subset must contain 299 unique original CSV test rows.')
    np.testing.assert_array_equal(raw_categories[source_rows], np.full(299, 'Background'))
    np.testing.assert_array_equal(raw_labels[source_rows], np.zeros(299, dtype=raw_labels.dtype))
    subset_tiers = tiers[positions]
    subset_high_rows = source_rows[subset_tiers == TIERS[2]]
    saved_subset = next(group for group in saved['stubborn_background_check']['groups']
                        if group['feature_count'] == dimensions)
    np.testing.assert_array_equal(subset_high_rows, saved_subset['remaining_original_csv_row_indices'])
    if dimensions == 81:
        np.testing.assert_array_equal(splits['test'][(test_categories == 'Background') & (tiers == TIERS[2])], source_rows)
    subset = {
        'original_sample_count': 299, 'all_rows_verified_background_label_0_and_saved_test_members': True,
        'tier_counts': {tier: int((subset_tiers == tier).sum()) for tier in TIERS},
        'tier1_hit_count': len(subset_high_rows), 'tier1_hit_fraction': len(subset_high_rows) / 299,
        'tier1_original_csv_row_indices': subset_high_rows.tolist(),
        'historical_subset_exact_reproduction': True,
        'posthoc_only_not_used_for_model_or_threshold_selection': True,
        'per_sample': [
            {'original_csv_record_index': int(row), **alerter.alert(float(test_probabilities[position]),
                int(test_ports[position, 0]), int(test_ports[position, 1]))}
            for row, position in zip(source_rows, positions)
        ],
    }
    examples = {}
    for tier in TIERS:
        selected = np.flatnonzero(tiers == tier)[:3]
        examples[tier] = [
            {'original_csv_record_index': int(splits['test'][position]),
             **alerter.alert(float(test_probabilities[position]), int(test_ports[position, 0]), int(test_ports[position, 1]))}
            for position in selected
        ]
    return {
        'environment': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                        'numpy': np.__version__, 'pandas': pd.__version__, 'threads': threads},
        'source': {'csv_path': str(csv_path), 'csv_sha256': common['data_sha256'],
                   'split_path': split_path.relative_to(ROOT).as_posix(), 'split_sha256': file_hash(split_path),
                   'partition_sizes': EXPECTED_SIZES, 'seed': seed,
                   'reference_path': REFERENCE.relative_to(ROOT).as_posix(),
                   'cleaning': 'original column removal and deduplication before ablation; no new split'},
        'audit_gate': audit, 'strict_leakage_self_check': strict_check,
        'row_mapping_verification': mapping,
        'model': {'name': 'HistGradientBoostingClassifier', 'feature_count': dimensions,
                  'feature_names': names, 'excluded_columns': excluded, 'parameters': parameters,
                  'iterations_completed': int(model.n_iter_), 'fit_partition': 'saved_fit_only',
                  'early_stopping_partition': 'saved_validation_only',
                  'reason_for_refit': 'no historical HGB checkpoint; identical in-memory refit without saving weights'},
        'thresholds': {'t_screen': alerter.t_screen, 't_high': alerter.t_high,
                       'screen_selection': screen_choice, 'high_selection': high_choice,
                       'test_labels_used_for_threshold_adjustment': False},
        'routing_policy': {
            'NORMAL': 'prob < t_screen', 'TIER2_WEB_TRIAGE': 't_screen <= prob < t_high',
            'TIER1_HIGH_CONF_LONGFLOW': 'prob >= t_high', 'notes': TIER_NOTES,
            'port_443_is_context_only_not_an_extra_routing_condition': True,
            'long_connection_and_periodicity_flags_require_review_not_measured_proof': True,
        },
        'historical_reproduction': {'exact_reproduction': True, 'checks': checks,
                                    'test_ap_abs_diff': abs(metrics['test_average_precision'] - reference['test_average_precision'])},
        'test_statistics': statistics, 'evaluation': metrics,
        'stubborn_background_check': subset, 'alert_examples': examples,
        'limitations': [
            'score-based prototype, not probability calibration or an independent attack verdict',
            'no session aggregation, frequency counting, periodicity detection or automated blocking is implemented',
            'port 443 is only a HTTPS hint; actual TLS or HTTP content is not verified',
            'no verified absolute timestamps and no host-disjoint split; no multi-host generalization claim',
            'validation FPR <= 0.5% does not guarantee test or production FPR <= 0.5%',
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dimensions', type=int, choices=[81, 79, 76, 70], default=81)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--strict', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive.')
    if OUTPUT.exists():
        parser.error('Tiered IDS summary already exists; it will not be overwritten.')
    start = time.perf_counter()
    before = protected_inventory()
    recorded = json.loads(REFERENCE.read_text(encoding='utf-8'))['integrity']['sha256_after']
    unavailable = [path for path in recorded if path not in before]
    changed = [path for path, digest in recorded.items() if path in before and before[path] != digest]
    missing_core = [path for path in unavailable if path.startswith(('src/', 'models/', 'data/'))]
    if changed or missing_core:
        raise AssertionError(f'Historical protected files differ: {changed + missing_core}')
    try:
        summary = run_tiered_demo(args.dimensions, args.threads, args.strict)
    finally:
        after = protected_inventory()
        if before != after:
            changed = sorted(path for path in set(before) | set(after) if before.get(path) != after.get(path))
            raise AssertionError(f'Protected files changed during the demo: {changed}')
    summary['integrity'] = {
        'all_preexisting_workspace_files_unchanged': True, 'protected_file_count': len(before),
        'matching_available_stage_c_fingerprints': len(recorded) - len(unavailable),
        'stage_c_files_already_absent_before_demo': unavailable,
        'scope': 'all current workspace files including caches and documents, excluding .git internals',
        'sha256_before': before, 'sha256_after': after,
    }
    summary['total_seconds'] = time.perf_counter() - start
    OUTPUT.parent.mkdir(exist_ok=True)
    with OUTPUT.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False, ensure_ascii=True)
    after_write = protected_inventory()
    after_write.pop(OUTPUT.relative_to(ROOT).as_posix())
    if before != after_write:
        raise AssertionError('Protected files changed while saving the demo summary.')
    print(f'TIERED IDS: dimensions={args.dimensions} audit={summary["audit_gate"]["status"]}', flush=True)
    print(f't_screen={summary["thresholds"]["t_screen"]:.16f} t_high={summary["thresholds"]["t_high"]:.16f}', flush=True)
    print('Category                    NORMAL          TIER2           TIER1', flush=True)
    for row in summary['test_statistics']['per_category']:
        cells = [f'{row["tier_counts"][tier]:6d} ({100 * row["fractions_within_category"][tier]:6.2f}%)' for tier in TIERS]
        print(f'{row["traffic_category"]:25s} ' + ' '.join(cells), flush=True)
    print('TIERED_IDS_REPORT', json.dumps({
        'audit_status': summary['audit_gate']['status'], 'thresholds': summary['thresholds'],
        'tier_counts': summary['test_statistics']['tier_counts'],
        'per_category': summary['test_statistics']['per_category'],
        'original_299_tier1_hits': summary['stubborn_background_check']['tier1_hit_count'],
        'strict_leakage_blocked': summary['strict_leakage_self_check']['passed'],
        'protected_files_unchanged': len(before),
    }, indent=2, ensure_ascii=True), flush=True)
    print(f'TIERED_IDS_COMPLETED {OUTPUT}', flush=True)


if __name__ == '__main__':
    main()

import argparse
from collections.abc import Mapping
from itertools import combinations
import json
import re
import sys

import numpy as np
import pandas as pd


FORBIDDEN_LEAK_COLS = {
    'Unnamed: 0.1', 'Unnamed: 0', 'uid', 'originh', 'responh',
    'traffic_category', 'Label',
}
PORT_COLS = {'originp', 'responp'}
WINDOW_COLS = {
    'fwd_init_window_size', 'bwd_init_window_size', 'fwd_last_window_size',
}
HEADER_COLS = {
    'fwd_header_size_tot', 'fwd_header_size_min', 'fwd_header_size_max',
    'bwd_header_size_tot', 'bwd_header_size_min', 'bwd_header_size_max',
}
ATTACK_CATEGORIES = (
    'Probing', 'Bruteforce', 'Bruteforce-XML', 'XMRIGCC CryptoMiner',
)
PARTITIONS = ('fit', 'validation', 'test')
HOST_COLS = ('originh', 'responh')


class AuditGateError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__('Audit gate FAIL: ' + '; '.join(report['failures']))


def _new_report():
    return {
        'status': 'PASS', 'checks': [], 'feature_cols': [],
        'removed_feature_cols': [], 'warnings': [], 'failures': [],
    }


def _add_check(report, name, evidence, warnings=(), failures=()):
    status = 'FAIL' if failures else 'WARN' if warnings else 'PASS'
    report['checks'].append({
        'name': name, 'status': status,
        'messages': list(failures) + list(warnings), 'evidence': evidence,
    })
    report['warnings'].extend(warnings)
    report['failures'].extend(failures)


def _finish(report, strict):
    report['status'] = (
        'FAIL' if report['failures'] else 'WARN' if report['warnings'] else 'PASS'
    )
    if strict and report['status'] == 'FAIL':
        raise AuditGateError(report)
    return report


def _fingerprint_check(report, features, drop_ports, drop_window, drop_header):
    groups = {'ports': PORT_COLS, 'window': WINDOW_COLS, 'header': HEADER_COLS}
    switches = {'ports': drop_ports, 'window': drop_window, 'header': drop_header}
    dropped = set().union(*(groups[key] for key in groups if switches[key]))
    report['removed_feature_cols'] = [name for name in features if name in dropped]
    report['feature_cols'] = [name for name in features if name not in dropped]
    remaining = [name for name in report['feature_cols']
                 if name in PORT_COLS | WINDOW_COLS | HEADER_COLS]
    warnings = []
    if remaining:
        warnings.append(
            'Retained fingerprint columns may still proxy protocol-stack information: '
            + ', '.join(remaining) + '. Passing this gate does not remove all proxies.'
        )
    failures = [] if report['feature_cols'] else ['No features remain after fingerprint removal.']
    _add_check(report, 'check4_fingerprint_features', {
        'drop_switches': switches,
        'removed_feature_cols': report['removed_feature_cols'],
        'remaining_fingerprint_cols': remaining,
        'remaining_by_group': {
            key: [name for name in report['feature_cols'] if name in columns]
            for key, columns in groups.items()
        },
        'all_proxies_removed': False,
    }, warnings, failures)


def _time_check(report, df):
    timestamp_cols = []
    for name in df.columns:
        tokens = re.findall(r'[a-z0-9]+', str(name).lower())
        pairs = set(zip(tokens, tokens[1:]))
        if (set(tokens) & {'ts', 'timestamp'}
                or pairs & {('flow', 'start'), ('start', 'time')}):
            timestamp_cols.append(str(name))
    warnings = [
        'Explicit timestamp fields are present, but temporal ordering has NOT been '
        'verified; field presence is not evidence of chronological row order.'
        if timestamp_cols else
        'No explicit timestamp column found; temporal ordering is NOT verified. '
        'Duration/IAT are not absolute timestamps.'
    ]
    evidence = {
        'timestamp_cols': timestamp_cols, 'temporal_order_verified': False,
        'row_count': len(df), 'category_blocks': None, 'category_switches': None,
        'row_order_sliding_window_prohibited': False,
    }
    if 'traffic_category' in df.columns:
        codes, _ = pd.factorize(df['traffic_category'], sort=False)
        switches = int(np.count_nonzero(codes[1:] != codes[:-1]))
        blocks = switches + 1 if len(df) else 0
        evidence.update(category_blocks=blocks, category_switches=switches)
        if len(df) > 10000 and blocks <= 10:
            evidence['row_order_sliding_window_prohibited'] = True
            warnings.append(
                f'{len(df)} rows form only {blocks} contiguous traffic-category blocks '
                f'({switches} switches). Row-order sliding-window aggregation is '
                'PROHIBITED: CSV order may encode categories rather than chronology.'
            )
    else:
        warnings.append('traffic_category is missing; category-block ordering cannot be audited.')
    _add_check(report, 'check2_time_and_category_order', evidence, warnings)


def _validate_splits(df, split_indices):
    evidence = {'index_semantics': 'original CSV df.index labels; selection uses .loc',
                'partition_sizes': {}, 'partition_pairs': []}
    failures = []
    if not df.index.is_unique:
        failures.append('df.index must be unique for original-CSV label-based splits.')
    if not isinstance(split_indices, Mapping):
        failures.append('split_indices must be a mapping of fit/validation/test to integer arrays.')
        return None, evidence, failures
    keys = set(split_indices)
    if 'val' in keys and 'validation' in keys:
        failures.append('split_indices contains both val and validation; alias conflict.')
    normalized = {
        'validation' if key == 'val' else key: value
        for key, value in split_indices.items()
    }
    if set(normalized) != set(PARTITIONS):
        failures.append('split_indices must contain exactly fit, validation (or val), and test.')
    if failures:
        return None, evidence, failures
    splits = {}
    for name in PARTITIONS:
        try:
            rows = np.asarray(normalized[name])
        except (ValueError, TypeError) as error:
            failures.append(f'{name} split has invalid structure: {error}')
            continue
        if rows.ndim != 1 or rows.size == 0 or rows.dtype.kind not in 'iu':
            failures.append(f'{name} split must be a nonempty one-dimensional integer array.')
            continue
        if isinstance(normalized[name], (list, tuple)) and any(
            isinstance(row, (bool, np.bool_)) for row in normalized[name]
        ):
            failures.append(f'{name} split contains boolean values, not integer row labels.')
            continue
        evidence['partition_sizes'][name] = int(rows.size)
        if np.unique(rows).size != rows.size:
            failures.append(f'{name} split contains duplicate row labels.')
        missing = rows[~pd.Index(rows).isin(df.index)]
        if missing.size:
            failures.append(
                f'{name} split contains {missing.size} nonexistent df.index labels: '
                + json.dumps([int(row) for row in missing[:10]])
            )
        splits[name] = rows
    for left, right in combinations(PARTITIONS, 2):
        if left in splits and right in splits:
            overlap = np.intersect1d(splits[left], splits[right])
            if overlap.size:
                failures.append(
                    f'{left}/{right} splits overlap on {overlap.size} row labels: '
                    + json.dumps([int(row) for row in overlap[:10]])
                )
    return (None if failures else splits), evidence, failures


def _host_check(report, df, split_indices):
    warnings, failures = [], []
    available = [name for name in HOST_COLS if name in df.columns]
    evidence = {'minimum_hosts_per_endpoint': 3, 'host_threshold_is_necessary_only': True,
                'attack_host_counts': {}, 'partition_pairs': []}
    if len(available) != len(HOST_COLS):
        warnings.append('Missing originh/responh host fields; complete host isolation cannot be audited.')
    for endpoint in available:
        null_count = int(df[endpoint].isna().sum())
        if null_count:
            warnings.append(f'{endpoint} has {null_count} missing hosts; unique counts exclude nulls.')
    if 'traffic_category' in df.columns:
        for category in ATTACK_CATEGORIES:
            rows = df.loc[df['traffic_category'].eq(category), available]
            counts = {name: int(rows[name].nunique(dropna=True)) if name in available else None
                      for name in HOST_COLS}
            evidence['attack_host_counts'][category] = {'row_count': len(rows), **counts}
            for endpoint in available:
                if counts[endpoint] < 3:
                    warnings.append(
                        f'{category}: {endpoint} has {counts[endpoint]} unique hosts (<3). '
                        'The 3-host threshold is only a necessary condition, not a generalization guarantee.'
                    )
    else:
        warnings.append('traffic_category is missing; attack-specific host diversity cannot be audited.')
    if split_indices is None:
        warnings.append('split_indices not supplied; partition host isolation has not been verified.')
    else:
        splits, split_evidence, failures = _validate_splits(df, split_indices)
        evidence.update(split_evidence)
        if splits is not None and len(available) == len(HOST_COLS):
            hosts = {}
            for name in PARTITIONS:
                partition = df.loc[splits[name], list(HOST_COLS)]
                hosts[name] = {
                    endpoint: set(partition[endpoint].dropna()) for endpoint in HOST_COLS
                }
                hosts[name]['either_endpoint'] = hosts[name]['originh'] | hosts[name]['responh']
            for left, right in combinations(PARTITIONS, 2):
                pair = {'partitions': [left, right]}
                for endpoint in (*HOST_COLS, 'either_endpoint'):
                    a, b = hosts[left][endpoint], hosts[right][endpoint]
                    shared, union = len(a & b), len(a | b)
                    pair[endpoint] = {
                        'shared': shared, 'jaccard': shared / union if union else 0.0,
                        'left_unique': len(a), 'right_unique': len(b), 'union': union,
                    }
                    if shared:
                        warnings.append(
                            f'{left}/{right} {endpoint}: {shared} shared hosts; partitions are '
                            'NOT host-isolated. Even a small Jaccard does not establish generalization.'
                        )
                evidence['partition_pairs'].append(pair)
    _add_check(report, 'check3_host_isolation', evidence, warnings, failures)


def run_audit_gate(df, feature_cols, split_indices=None, strict=True, *,
                   drop_ports=False, drop_window=False, drop_header=False):
    report = _new_report()
    failures = []
    if isinstance(feature_cols, (str, bytes, Mapping)):
        features = []
        failures.append('feature_cols must be a one-dimensional iterable of column-name strings.')
    else:
        try:
            features = list(feature_cols)
        except TypeError:
            features = []
            failures.append('feature_cols must be an iterable of column-name strings.')
    if any(not isinstance(name, str) for name in features):
        failures.append('Every feature name must be a string.')
        features = [name for name in features if isinstance(name, str)]
    forbidden = list(dict.fromkeys(name for name in features if name in FORBIDDEN_LEAK_COLS))
    evidence = {'forbidden_feature_cols': forbidden}
    if forbidden:
        message = 'Forbidden leakage feature columns: ' + ', '.join(forbidden)
        failures.append(message)
        print('Audit gate FAIL: ' + message, file=sys.stderr)
    if not isinstance(df, pd.DataFrame):
        failures.append('df must be a pandas DataFrame.')
    elif not forbidden:
        duplicated = list(dict.fromkeys(name for name in features if features.count(name) > 1))
        missing = [name for name in features if name not in df.columns]
        ambiguous = [str(name) for name in df.columns[df.columns.duplicated()]]
        non_numeric = [name for name in features if name in df.columns
                       and name not in ambiguous and not pd.api.types.is_numeric_dtype(df[name])]
        evidence.update(duplicate_feature_cols=duplicated, missing_feature_cols=missing,
                        duplicate_dataframe_cols=ambiguous, non_numeric_feature_cols=non_numeric)
        for columns, message in (
            (duplicated, 'Duplicate feature columns'), (missing, 'Nonexistent feature columns'),
            (ambiguous, 'Duplicate DataFrame columns'), (non_numeric, 'Non-numeric feature columns'),
        ):
            if columns:
                failures.append(message + ': ' + ', '.join(columns))
    evidence['expensive_checks_skipped'] = bool(failures)
    _add_check(report, 'check1_feature_boundary', evidence, failures=failures)
    if failures:
        _fingerprint_check(report, features, drop_ports, drop_window, drop_header)
        return _finish(report, strict)
    _time_check(report, df)
    _host_check(report, df, split_indices)
    _fingerprint_check(report, features, drop_ports, drop_window, drop_header)
    return _finish(report, strict)


def main(argv=None):
    parser = argparse.ArgumentParser(description='HIKARI IDS stage-D built-in audit gate')
    parser.add_argument('--data')
    parser.add_argument('--features', nargs='+')
    parser.add_argument('--split-indices')
    for group in ('ports', 'window', 'header'):
        parser.add_argument('--drop-' + group, action='store_true')
    parser.add_argument('--strict', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    try:
        from .diagnose_bottleneck import ROOT, select_traffic_features

        df = pd.read_csv(args.data or ROOT / 'data/ALLFLOWMETER_HIKARI2021.csv')
        features = args.features if args.features is not None else select_traffic_features(df)[0]
        splits = None
        if args.split_indices:
            with np.load(args.split_indices, allow_pickle=False) as archive:
                splits = {key: archive[key] for key in archive.files}
        report = run_audit_gate(
            df, features, splits, args.strict, drop_ports=args.drop_ports,
            drop_window=args.drop_window, drop_header=args.drop_header,
        )
    except AuditGateError as error:
        report = error.report
    except (OSError, ValueError, TypeError, KeyError) as error:
        report = _new_report()
        _add_check(report, 'cli_input', {}, failures=[f'{type(error).__name__}: {error}'])
        report = _finish(report, False)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    summary = (f"Audit gate {report['status']}: features={len(report['feature_cols'])}, "
               f"warnings={len(report['warnings'])}, failures={len(report['failures'])}")
    if report['failures']:
        summary += '; ' + '; '.join(report['failures'])
    print(summary.encode('ascii', 'backslashreplace').decode('ascii'), file=sys.stderr)
    return 2 if report['status'] == 'FAIL' else 0


if __name__ == '__main__':
    sys.exit(main())

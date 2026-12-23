from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


@dataclass
class PreparedData:
    X_fit: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_fit: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    fit_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    preprocessing: dict
    metadata: dict


def class_counts(labels):
    return {'Benign': int((labels == 0).sum()), 'Attack': int((labels == 1).sum())}


def split_and_preprocess(X, y, feature_names, seed=42, k=30):
    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.2, stratify=y, random_state=seed
    )
    fit_indices, val_indices = train_test_split(
        train_indices, test_size=0.2, stratify=y[train_indices], random_state=seed
    )
    X_fit = X[fit_indices].copy()
    medians = None
    if not np.isfinite(X).all():
        X_fit[~np.isfinite(X_fit)] = np.nan
        medians = np.nanmedian(X_fit, axis=0)
        if not np.isfinite(medians).all():
            raise ValueError('A training feature has no finite values for median imputation.')
        X_fit = np.where(np.isfinite(X_fit), X_fit, medians)
    scaler = MinMaxScaler()
    X_fit_scaled = scaler.fit_transform(X_fit)
    selector = SelectKBest(f_classif, k=k)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        warnings.simplefilter('ignore', UserWarning)
        X_fit_selected = selector.fit_transform(X_fit_scaled, y[fit_indices])
    selected_features = np.asarray(feature_names)[selector.get_support()].tolist()

    def transform(part_indices):
        values = X[part_indices]
        if medians is not None:
            values = np.where(np.isfinite(values), values, medians)
        return selector.transform(scaler.transform(values)).astype(np.float32)

    return PreparedData(
        X_fit=X_fit_selected.astype(np.float32),
        X_val=transform(val_indices),
        X_test=transform(test_indices),
        y_fit=y[fit_indices], y_val=y[val_indices], y_test=y[test_indices],
        fit_indices=fit_indices, val_indices=val_indices, test_indices=test_indices,
        preprocessing={
            'scaler': scaler, 'selector': selector, 'medians': medians,
            'feature_names': list(feature_names), 'selected_features': selected_features,
        },
        metadata={
            'seed': seed, 'k': k, 'outer_test_fraction': 0.2,
            'validation_fraction_of_outer_train': 0.2,
            'preprocessing_fit_partition': 'fit_only_excluding_validation_and_test',
            'all_counts': class_counts(y),
            'outer_train_counts': class_counts(y[train_indices]),
            'fit_counts': class_counts(y[fit_indices]),
            'validation_counts': class_counts(y[val_indices]),
            'test_counts': class_counts(y[test_indices]),
            'preprocessing_fit_samples': int(scaler.n_samples_seen_),
            'selected_features': selected_features,
            'selected_f_scores': selector.scores_[selector.get_support()].tolist(),
        },
    )


def prepare_data(path: Path, seed=42, k=30):
    df = pd.read_csv(path)
    raw_shape = list(df.shape)
    raw_y = df['Label'].map({0: 0, 1: 1, 2: 0})
    if raw_y.isna().any():
        raise ValueError('Label must contain only 0, 1, or 2.')
    raw_counts = class_counts(raw_y.to_numpy())
    artifacts = [c for c in ['Unnamed: 0.1', 'Unnamed: 0'] if c in df.columns]
    identifiers = [c for c in ['uid', 'originh', 'responh'] if c in df.columns]
    df.drop(columns=artifacts + identifiers, inplace=True)
    before = len(df)
    df.drop_duplicates(inplace=True)
    row_indices = df.index.to_numpy()
    cleaned_shape = list(df.shape)
    y = df['Label'].map({0: 0, 1: 1, 2: 0}).to_numpy(dtype=np.int64)
    category = 'attack_category' if 'attack_category' in df.columns else 'traffic_category'
    features = df.drop(columns=[category, 'Label']).select_dtypes(include=[np.number])
    feature_names = features.columns.tolist()
    X = features.to_numpy(dtype=np.float64)
    del df, features, raw_y
    prepared = split_and_preprocess(X, y, feature_names, seed=seed, k=k)
    prepared.metadata.update({
        'data_path': str(path), 'raw_shape': raw_shape, 'raw_counts': raw_counts,
        'cleaned_shape': cleaned_shape, 'duplicates_removed': before - len(y),
        'dropped_columns': artifacts + identifiers,
        'raw_feature_count': len(feature_names),
    })
    prepared.fit_indices = row_indices[prepared.fit_indices]
    prepared.val_indices = row_indices[prepared.val_indices]
    prepared.test_indices = row_indices[prepared.test_indices]
    return prepared

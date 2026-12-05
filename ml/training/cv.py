"""Labeling rules and patient-grouped cross-validation utilities."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HORIZON_DAYS = 183  # 6 months (6 x 30.44 d); keep one definition across the project


def make_label(
    t0: pd.Timestamp,
    event_date: Optional[pd.Timestamp],
    last_followup: pd.Timestamp,
    horizon_days: int = HORIZON_DAYS,
) -> tuple[Optional[int], str]:
    """Return (y_6m, reason). y_6m is None when the sample must be EXCLUDED from the binary task."""
    if pd.notna(event_date) and event_date <= t0:
        return None, "already_progressed_at_T0"
    end = t0 + pd.Timedelta(days=horizon_days)
    if pd.notna(event_date) and event_date <= end:
        return 1, "event_within_horizon"
    if pd.notna(event_date) or last_followup >= end:
        return 0, "event_free_through_horizon"
    return None, "censored_before_horizon"


def make_tabular_pipeline(k_features: int = 20, c_clf: float = 0.5) -> Pipeline:
    """Leakage-safe sklearn pipeline: imputation, scaling, and feature selection fit inside each CV fold."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(1e-8)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k_features)),
        ("clf", LogisticRegression(C=c_clf, class_weight="balanced", max_iter=2000)),
    ])


def grouped_oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
    k_features: int = 20,
    c_clf: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Patient-grouped, class-stratified CV returning out-of-fold probabilities and fold indices."""
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        assert set(groups[tr]).isdisjoint(groups[te]), "patient appears in both train and test"
        model = make_tabular_pipeline(k_features=min(k_features, X.shape[1]), c_clf=c_clf).fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
        fold_id[te] = k
    return oof, fold_id


def nested_grouped_cv(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    outer_splits: int = 5,
    inner_splits: int = 3,
    seed: int = 42,
    grid: Optional[dict] = None,
) -> tuple[np.ndarray, list[dict]]:
    """Outer loop = unbiased estimate; inner loop = hyperparameter choice on outer-training patients only."""
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    grid = grid or {"select__k": [min(5, X.shape[1]), min(10, X.shape[1]), min(20, X.shape[1])], "clf__C": [0.05, 0.5]}
    outer = StratifiedGroupKFold(n_splits=outer_splits, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan)
    chosen: list[dict] = []
    for tr, te in outer.split(X, y, groups):
        assert set(groups[tr]).isdisjoint(groups[te]), "patient appears in both train and test"
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        search = GridSearchCV(make_tabular_pipeline(), grid, cv=inner, scoring="average_precision", refit=True)
        search.fit(X[tr], y[tr], groups=groups[tr])
        oof[te] = search.predict_proba(X[te])[:, 1]
        chosen.append(search.best_params_)
    return oof, chosen

"""Frozen-feature linear probes (plan Section 6): StandardScaler + L2 multinomial logistic regression.

Settings are fixed in configs/pilot.yaml (`eval.probe`) and never tuned per arm. scikit-learn 1.10 deprecates
`C`; `alpha` is its documented replacement with alpha = 1/C, so alpha=1.0 is the plan's C=1.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler


def fit_probe(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, y_eval: np.ndarray, n_classes: int,
              probe_cfg: dict) -> dict:
    """Fit on (x_train, y_train), evaluate on (x_eval, y_eval). Scores in percent, unrounded."""
    x_train = np.asarray(x_train, dtype=np.float64)
    x_eval = np.asarray(x_eval, dtype=np.float64)
    scaler = StandardScaler().fit(x_train)
    clf = LogisticRegression(alpha=float(probe_cfg["alpha"]), solver=probe_cfg["solver"],
                             max_iter=int(probe_cfg["max_iter"]), class_weight=probe_cfg["class_weight"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(scaler.transform(x_train), y_train)
    n_iter = int(np.max(clf.n_iter_))
    converged = n_iter < int(probe_cfg["max_iter"]) and not any(
        issubclass(w.category, ConvergenceWarning) for w in caught)
    pred = clf.predict(scaler.transform(x_eval))
    labels = list(range(n_classes))
    return {
        "accuracy": 100.0 * accuracy_score(y_eval, pred),
        "macro_f1": 100.0 * f1_score(y_eval, pred, labels=labels, average="macro", zero_division=0),
        "per_class_f1": 100.0 * f1_score(y_eval, pred, labels=labels, average=None, zero_division=0),
        "confusion": confusion_matrix(y_eval, pred, labels=labels),
        "pred": pred.astype(np.int64),
        "n_iter": n_iter,
        "converged": bool(converged),
        "n_train": int(len(y_train)),
    }


def spatial_moments(z: np.ndarray) -> np.ndarray:
    """Per-image spatial mean and (population) std of each channel: z [N, d, H, W] -> [N, 2d]."""
    z = np.asarray(z, dtype=np.float64).reshape(z.shape[0], z.shape[1], -1)
    return np.concatenate([z.mean(axis=2), z.std(axis=2)], axis=1)

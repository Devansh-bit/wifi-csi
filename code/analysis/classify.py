"""Shared classifier + evaluation splits.

Three evaluation regimes, in increasing honesty about the static-fingerprint
assumption a drone breaks:

  random    : stratified i.i.d. split. Optimistic — near-duplicate repetitions
              of one condition leak across train/test.
  grouped   : leakage-controlled. No (gesture,location,orientation) condition
              appears on both sides. Removes repetition leakage.
  cross     : true domain shift. Train on some orientations, test on held-out
              orientations. This is the drone problem in miniature — the
              fingerprint is asked to generalize across a domain it never saw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, train_test_split


@dataclass
class Result:
    """Evaluation outcome for one split regime."""

    regime: str
    accuracy: float
    chance: float
    confusion: np.ndarray
    labels: np.ndarray


def _fit_eval(X, y, tr, te, regime) -> Result:
    clf = RandomForestClassifier(n_estimators=200, random_state=0)
    clf.fit(X[tr], y[tr])
    pred = clf.predict(X[te])
    labels = np.unique(y)
    return Result(
        regime=regime,
        accuracy=float(accuracy_score(y[te], pred)),
        chance=1.0 / len(labels),
        confusion=confusion_matrix(y[te], pred, labels=labels),
        labels=labels,
    )


def random_split(X, y, test_size=0.3, seed=0) -> Result:
    """Stratified i.i.d. split — the optimistic, leakage-prone number."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    return _fit_eval(X, y, tr, te, "random")


def grouped_split(X, y, groups, test_size=0.3, seed=0) -> Result:
    """Leakage-controlled split: no group spans train and test."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(X, y, groups=groups))
    assert set(np.asarray(groups)[tr]).isdisjoint(set(np.asarray(groups)[te]))
    return _fit_eval(X, y, tr, te, "grouped")


def cross_domain_split(X, y, domain, held_out) -> Result:
    """Train on all domains except `held_out`, test only on `held_out`.

    Args:
        X, y: Features and labels.
        domain: Per-sample domain key (e.g. orientation id).
        held_out: Domain value(s) to reserve for test. Scalar or iterable.

    Returns:
        Result for the held-out domain. This is the drone-relevant number.
    """
    domain = np.asarray(domain)
    held = set(np.atleast_1d(held_out).tolist())
    te = np.where(np.isin(domain, list(held)))[0]
    tr = np.where(~np.isin(domain, list(held)))[0]
    return _fit_eval(X, y, tr, te, f"cross(holdout={sorted(held)})")

"""Simulate label noise, rank training examples and lock a retention budget."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .vendor.holdout import require

BUDGETS = (50, 65, 80, 95)
FOLDS = 5
SEEDS = {"flips": 208, "folds": 209, "random": 210, "ties": 211}
MODEL = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "tol": 1e-6}


@dataclass(frozen=True)
class Sample:
    ids: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def subset(self, idx):
        return Sample(self.ids[idx], self.x[idx], self.y[idx])


def sample(data, part):
    rows = [r for r in data["rows"] if r["split"] == part]
    return Sample(
        np.array([r["id"] for r in rows]),
        np.array([[r[c] for c in data["features"]] for r in rows]),
        np.array([int(r["target"]) for r in rows]),
    )


def corrupt(train, percent):
    require(type(percent) is int and 0 <= percent <= 40, "Noise must be 0–40 percent.")
    flips = np.zeros(len(train.y), dtype=bool)
    rng = np.random.default_rng(SEEDS["flips"])
    for label in (0, 1):
        idx = np.flatnonzero(train.y == label)
        flips[rng.permutation(idx)[:len(idx) * percent // 100]] = True
    return Sample(train.ids, train.x, train.y ^ flips), flips


def predict(train, features):
    model = make_pipeline(StandardScaler(), LogisticRegression(**MODEL))
    model.fit(train.x, train.y)
    scores = model.predict_proba(features)[:, 1]
    require(np.isfinite(scores).all(), "Non-finite model output.")
    return scores


def rank(pool):
    """Score each observed label using only the other four folds."""
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=SEEDS["folds"])
    fold_id = np.empty(len(pool.y), dtype=int)
    probability = np.empty(len(pool.y))
    for i, (fit, held) in enumerate(folds.split(pool.x, pool.y)):
        fold_id[held] = i
        probability[held] = predict(pool.subset(fit), pool.x[held])
    agreement = np.where(pool.y == 1, probability, 1 - probability)
    tie = np.random.default_rng(SEEDS["ties"]).random(len(pool.y))
    ranked = np.lexsort((tie, -agreement))
    random = np.random.default_rng(SEEDS["random"]).permutation(len(pool.y))
    return {"ranked": ranked, "random": random}, fold_id, agreement


def prefix(pool, order, percent):
    """Take matching class quotas while preserving the order within each class."""
    labels = pool.y[order]
    keep = np.zeros(len(order), dtype=bool)
    for label in (0, 1):
        mask = labels == label
        keep |= mask & (mask.cumsum() <= mask.sum() * percent // 100)
    return order[keep]


def select(pool, validation):
    orders, fold_id, agreement = rank(pool)
    curve = []
    for pct in BUDGETS:
        candidate = {"percent": pct}
        for method, order in orders.items():
            subset = pool.subset(prefix(pool, order, pct))
            p = predict(subset, validation.x)
            candidate[method] = {
                "ids": subset.ids.tolist(),
                "brier": float(np.mean((validation.y - p) ** 2)),
            }
        curve.append(candidate)
    # Prefer the smaller budget on an exact tie. Random follows the locked budget.
    best = min(curve, key=lambda row: row["ranked"]["brier"])
    locked = {k: prefix(pool, order, best["percent"]) for k, order in orders.items()}
    record = {
        "selected_percent": best["percent"],
        "validation": curve,
        "ranking": {
            key: {"fold": int(fold_id[i]), "agreement": float(agreement[i])}
            for i, key in enumerate(pool.ids.tolist())
        },
    }
    return locked, record

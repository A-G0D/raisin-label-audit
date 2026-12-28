"""Evaluate only after selection. Keep enough evidence to audit each row."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from threadpoolctl import threadpool_limits

from . import study
from .inputs import load
from .vendor import holdout

THRESHOLD = 0.5


def code_hashes():
    root = Path(__file__).resolve().parent
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.py"))
    }


def distances(features, train, test, locked):
    """Maximum CDF gaps. Overlapping samples make ordinary KS p-values inappropriate."""
    samples = {"test": test.x, **{k: train.x[idx] for k, idx in locked.items()}}
    return {
        field: {
            k: float(ks_2samp(train.x[:, j], other[:, j], method="asymp").statistic)
            for k, other in samples.items()
        }
        for j, field in enumerate(features)
    }


def review(data, scores, test):
    group = data["features"][0]
    paired = holdout.analysis(data, scores["ranked"], scores["random"], THRESHOLD, group)
    # Brier score is the primary endpoint, so show it alongside each slice error.
    groups = {}
    for case in paired["cases"]:
        groups.setdefault(case["group"], []).append(case)
    for row in paired["slices"]:
        cases = groups[row["label"]]
        for key in ("a", "b"):
            row["brier_" + key] = np.mean([(r[key] - r["target"]) ** 2 for r in cases])
    return {
        "group": group,
        "scores": scores,
        "summary": {
            name: holdout.metrics(test.y, np.array([p[k] for k in test.ids]), True, THRESHOLD)
            for name, p in scores.items()
        },
        "paired": paired,
    }


def run(path=None, noise=20):
    data = load(path)
    train = study.sample(data, "train")
    pool, flips = study.corrupt(train, noise)
    with threadpool_limits(limits=1):
        locked, selection = study.select(pool, study.sample(data, "validation"))
        test = study.sample(data, "test")
        fits = {k: pool.subset(idx) for k, idx in locked.items()}
        fits.update(full_noisy=pool, full_clean=train)
        scores = {
            k: dict(zip(test.ids.tolist(), study.predict(subset, test.x).tolist()))
            for k, subset in fits.items()
        }
        scores["prevalence"] = dict.fromkeys(test.ids.tolist(), float(pool.y.mean()))
        results = review(data, scores, test)
    audit = {k: v for k, v in data.items() if k != "rows"}
    audit["membership"] = {r["id"]: r["split"] for r in data["rows"]}
    return {
        "protocol": {
            "version": 1,
            "runtime": holdout.VERSIONS,
            "code_sha256": code_hashes(),
            "noise_percent": noise,
            "seeds": study.SEEDS,
            "folds": study.FOLDS,
            "budgets_percent": study.BUDGETS,
            "estimator": {"StandardScaler + LogisticRegression": study.MODEL},
            "selection": "lowest ranked validation Brier, then smallest percent",
            "threshold": THRESHOLD,
            "bootstrap": {"seed": holdout.SEED, "draws": holdout.REPS},
        },
        "audit": audit,
        "training": {
            "observed": dict(zip(pool.ids.tolist(), pool.y.tolist())),
            "flipped": pool.ids[flips].tolist(),
            "retained_flips": {k: int(flips[idx].sum()) for k, idx in locked.items()},
            **selection,
        },
        "test": results,
        "ks_vs_train": distances(data["features"], train, test, locked),
    }

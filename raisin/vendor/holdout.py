"""Selected functions from Holdout engine.py. See LICENSE and SOURCES.md."""

import csv
import hashlib
import io
import json
import math
import platform
import re
from importlib.metadata import version

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

SEED = 42
REPS = 1000
MAX_ROWS = 10000
SPLITS = ("train", "validation", "test")
RESERVED = {"id", "target", "split", "segment"}
VERSIONS = {
    p: version(p) for p in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
}
VERSIONS["python"] = platform.python_version()


class Invalid(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")))


def table(raw):
    require(len(raw.encode()) <= 4_000_000, "CSV exceeds 4 MB.")
    try:
        reader = csv.reader(
            io.StringIO(raw.removeprefix("\ufeff"), newline=""), strict=True
        )
        header = next(reader, [])
        require(
            1 <= len(header) <= 36 and len(set(header)) == len(header),
            "Expected 1–36 unique column names.",
        )
        require(
            all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", c) for c in header),
            "Use letters, digits and underscores for headers. Start with a letter.",
        )
        rows = []
        ids = set()
        require("id" in header, "The id column is required.")
        for i, values in enumerate(reader, 2):
            require(
                len(values) == len(header), f"Row {i} has the wrong number of fields."
            )
            row = dict(zip(header, values))
            key = row["id"]
            require(
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", key),
                f"Invalid id on row {i}.",
            )
            require(key not in ids, f"Duplicate id on row {i}.")
            ids.add(key)
            rows.append(row)
            require(len(rows) <= MAX_ROWS, "Maximum 10,000 rows.")
        return header, rows
    except csv.Error as exc:
        raise Invalid("Malformed CSV.") from exc


def number(value, col, i):
    require(
        len(value) <= 40
        and re.fullmatch(
            r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value
        ),
        f"Expected a number in {col}, row {i}.",
    )
    val = float(value)
    require(
        math.isfinite(val) and abs(val) <= 1e9, f"{col} outside ±1 billion on row {i}."
    )
    if not val:
        require(
            not any(ch in "123456789" for ch in value.lower().split("e")[0]),
            f"Underflow in {col}, row {i}.",
        )
    else:
        require(abs(val) >= 1e-100, f"Rescale tiny numbers in {col}, row {i}.")
    return val


def dataset(raw, task, seed):
    header, rows = table(raw)
    require("target" in header, "The target column is required.")
    require(len(rows) >= 50, "At least 50 rows required.")
    features = [c for c in header if c not in RESERVED]
    require(len(features) <= 32, "Use at most 32 numeric features.")
    require(
        not set(features) & {"prediction", "probability", "score_pred"},
        "Import prediction columns separately as id,prediction.",
    )
    groups = set()
    for i, r in enumerate(rows, 2):
        for c in ["target", *features]:
            r[c] = number(r[c], c, i)
        if task == "binary":
            require(r["target"] in (0, 1), f"Expected target 0 or 1 on row {i}.")
        group = r.setdefault("segment", "All")
        require(
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}", group),
            f"Invalid segment on row {i}.",
        )
        groups.add(group)
    require(len(groups) <= 50, "Use at most 50 segments.")
    y = np.array([r["target"] for r in rows])
    if "split" not in header:

        def partition(idx, frac):
            return train_test_split(
                idx,
                test_size=frac,
                random_state=seed,
                stratify=y[idx] if task == "binary" else None,
            )

        try:
            train, other = partition(np.arange(len(rows)), 0.4)
            val, test = partition(other, 0.5)
        except ValueError as exc:
            raise Invalid(
                "Need more examples per class for stratified splitting."
            ) from exc
        for split, indices in zip(SPLITS, [train, val, test]):
            for i in indices:
                rows[i]["split"] = split
    require(
        {r["split"] for r in rows} == set(SPLITS),
        "Use exactly train, validation and test as split values.",
    )
    counts = {}
    for s in SPLITS:
        labels = [r["target"] for r in rows if r["split"] == s]
        counts[s] = len(labels)
        require(
            len(labels) >= 10 and len(set(labels)) >= 2,
            f"Need 10+ rows and two distinct targets in {s}.",
        )
    warnings = []
    train = [r for r in rows if r["split"] == "train"]
    for c in features:
        x = np.array([r[c] for r in train])
        t = np.array([r["target"] for r in train])
        if np.array_equal(x, t):
            warnings.append(f"{c} copies the training target.")
        elif np.ptp(x) == 0:
            warnings.append(f"{c} is constant on the training split.")
        elif abs(np.corrcoef(x, t)[0, 1]) >= 0.995:
            warnings.append(
                f"{c} is almost perfectly correlated with the training target."
            )
        if re.search(
            r"(^|_)(id|target|label|actual|outcome|future|post|prediction)($|_)",
            c,
            re.IGNORECASE,
        ):
            warnings.append(f"Verify that {c} is known at prediction time.")
    if features:
        keys = {}
        for r in rows:
            keys.setdefault(tuple(r[c] for c in features), set()).add(r["split"])
        duplicates = sum(len(parts) > 1 for parts in keys.values())
        if duplicates:
            warnings.append(
                f"{duplicates} identical feature patterns span multiple splits. Check independence."
            )
    if counts["test"] < 100:
        warnings.append("Fewer than 100 test rows. Interval estimates may be unstable.")
    return {
        "task": task,
        "features": features,
        "rows": rows,
        "counts": counts,
        "warnings": warnings,
        "seed": seed,
        "split": "provided"
        if "split" in header
        else ("stratified" if task == "binary" else "random"),
        "source_sha256": sha(raw),
        "split_sha256": digest([(r["id"], r["split"]) for r in rows]),
    }


def csv_text(rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerows(rows)
    return out.getvalue()


def ratio(x, y):
    if np.ndim(x) == 0:
        return float(x / y) if y else 0.0
    return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y != 0)


def metrics(y, p, binary, t):
    if binary:
        yes = p >= t
        tp = np.sum(yes & (y == 1), axis=-1)
        pos = yes.sum(axis=-1)
        actual = y.sum(axis=-1)
        q = np.clip(p, 1e-15, 1 - 1e-15)
        return {
            "Accuracy": (yes == y).mean(axis=-1),
            "Precision": ratio(tp, pos),
            "Recall": ratio(tp, actual),
            "F1 score": ratio(2 * tp, pos + actual),
            "Brier score": np.mean((p - y) ** 2, axis=-1),
            "Log loss": -np.mean(y * np.log(q) + (1 - y) * np.log1p(-q), axis=-1),
        }
    err = p - y
    mse = np.mean(err**2, axis=-1)
    # A constant decimal sample can have tiny positive variance after rounding.
    var = np.where(np.ptp(y, axis=-1) == 0, 0.0, y.var(axis=-1))
    return {
        "MAE": np.mean(abs(err), axis=-1),
        "RMSE": np.sqrt(mse),
        "R²": np.where(var > 0, 1 - ratio(mse, var), np.nan)[()],
        "Mean bias": err.mean(axis=-1),
        "Median AE": np.median(abs(err), axis=-1),
        "P90 AE": np.quantile(abs(err), 0.9, axis=-1),
    }


def compare(y, a, b, binary, t):
    # Matched draws preserve covariance between predictions, even for nonlinear metrics.
    rng = np.random.default_rng(SEED)
    left, right = [metrics(y, p, binary, t) for p in (a, b)]
    dist = {k: [] for k in left}
    for start in range(0, REPS, 50):
        idx = rng.integers(0, len(y), size=(min(50, REPS - start), len(y)))
        first, second = [metrics(y[idx], p[idx], binary, t) for p in (a, b)]
        for k in left:
            dist[k].extend(first[k] - second[k])
    result = []
    for k in left:
        values = np.array(dist[k])
        valid = values[np.isfinite(values)]
        limits = (
            np.quantile(valid, [0.025, 0.975]).tolist()
            if len(valid) >= 0.95 * REPS
            else [None, None]
        )
        result.append(
            {
                "metric": k,
                "a": left[k],
                "b": right[k],
                "delta": left[k] - right[k],
                "ci": limits,
                "valid": len(valid),
                "direction": "neutral"
                if k == "Mean bias"
                else "up"
                if k in ("Accuracy", "Precision", "Recall", "F1 score", "R²")
                else "down",
            }
        )
    return result


def diagnostics(y, p, binary, t):
    if not binary:
        return {"quantiles": np.quantile(p - y, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist()}
    fpr, tpr, _ = roc_curve(y, p)
    counts = np.bincount((2 * y + (p >= t)).astype(int), minlength=4)
    bins = []
    for i in range(10):
        mask = np.minimum((10 * p).astype(int), 9) == i
        if mask.any():
            bins.append([i, p[mask].mean(), y[mask].mean(), int(mask.sum())])
    return {
        "roc": list(zip(fpr, tpr)),
        "auc": roc_auc_score(y, p),
        "counts": counts.tolist(),
        "bins": bins,
        "ece": sum(abs(x - y1) * n for _, x, y1, n in bins) / len(y),
    }


def analysis(data, left, right, t, group):
    rows = [r for r in data["rows"] if r["split"] == "test"]
    y = np.array([r["target"] for r in rows])
    a, b = [np.array([p[r["id"]] for r in rows]) for p in (left, right)]
    binary = data["task"] == "binary"
    errors = [((p >= t) != y).astype(float) if binary else abs(p - y) for p in (a, b)]
    require(
        group in ["segment", "target", *data["features"]], "Unknown grouping field."
    )
    fields = np.array([r[group] for r in rows])
    if group != "segment" and len({r[group] for r in data["rows"] if r["split"] == "train"}) > 8:
        edges = np.unique(
            np.quantile(
                [r[group] for r in data["rows"] if r["split"] == "train"],
                [0.25, 0.5, 0.75],
            )
        )

        # Keep nearby cut points distinguishable, including small-valued features.
        for precision in range(8, 18):
            bounds = [format(x, f".{precision}g") for x in edges]
            if len(set(bounds)) == len(edges):
                break

        def label(i):
            if i == 0:
                return f"≤ {bounds[0]}"
            if i == len(edges):
                return f"> {bounds[-1]}"
            return f"({bounds[i - 1]}, {bounds[i]}]"

        fields = np.array([label(i) for i in np.searchsorted(edges, fields)])
    labels = fields.astype(str)
    slices = []
    for name in sorted(set(labels)):
        mask = labels == name
        ea, eb = [err[mask].mean() for err in errors]
        slices.append(
            {
                "label": str(name),
                "n": int(mask.sum()),
                "a": ea,
                "b": eb,
                "delta": ea - eb,
                "actual": y[mask].mean(),
            }
        )
    cases = [
        {
            "id": r["id"],
            "segment": r["segment"],
            "group": str(labels[i]),
            "target": y[i],
            "a": a[i],
            "b": b[i],
            "ea": errors[0][i],
            "eb": errors[1][i],
            "features": {c: r[c] for c in data["features"]},
        }
        for i, r in enumerate(rows)
    ]
    return {
        "metrics": compare(y, a, b, binary, t),
        "diagnostics": [diagnostics(y, p, binary, t) for p in (a, b)],
        "slices": sorted(slices, key=lambda g: -g["a"]),
        "cases": cases,
    }

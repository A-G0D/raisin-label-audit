"""One validated binary table shared by training and evaluation."""

import csv
import io
from collections import Counter
from pathlib import Path

from .vendor.holdout import SPLITS, csv_text, dataset, require, sha

EXAMPLE = Path(__file__).resolve().parents[1] / "data" / "raisin.csv"
CHECKSUM = "356c72fcea54229c8d8f2aae945e8e429c5dff39df61bf9fd60f02c408deb511"
SPLIT_SEED = 42


def example_csv(raw):
    require(sha(raw) == CHECKSUM, "The bundled Raisin extract changed.")
    source = csv.reader(io.StringIO(raw))
    header = next(source)
    rows = [["id", *(field.replace(" ", "_") for field in header[:-1]), "target"]]
    for i, row in enumerate(source, 1):
        rows.append([f"R{i:03d}", *row[:-1], {"Kecimen": 0, "Besni": 1}[row[-1]]])
    return csv_text(rows)


def load(path=None):
    source = EXAMPLE if path is None else path
    with source.open("rb") as stream:
        raw = stream.read(4_000_001)
    require(len(raw) <= 4_000_000, "CSV exceeds 4 MB.")
    text = raw.decode("utf-8")
    data = dataset(example_csv(text) if path is None else text, "binary", SPLIT_SEED)
    data["input_sha256"] = sha(text)
    data["source"] = "UCI Raisin, DOI 10.24432/C5660T, CC BY 4.0" if path is None else "custom"
    require(data["split"] == "stratified", "Remove the split column for this protocol.")
    features, rows = data["features"], data["rows"]
    require(features, "Supply numeric features.")
    require(len(rows) <= 3000, "This study accepts up to 3,000 rows.")
    require(all(r["segment"] == "All" for r in rows), "Remove custom segments.")
    vectors = {tuple(r[c] for c in features) for r in rows}
    require(len(vectors) == len(rows), "Repeated feature vectors. Check independence.")
    data["class_counts"] = {}
    for part in SPLITS:
        counts = Counter(int(r["target"]) for r in rows if r["split"] == part)
        data["class_counts"][part] = [counts[0], counts[1]]
    require(min(data["class_counts"]["train"]) >= 15, "Need 15 training rows per class.")
    for field in features:
        train = [r for r in rows if r["split"] == "train"]
        require(any(r[field] != r["target"] for r in train), f"{field} copies target.")
        require(len({r[field] for r in train}) > 1, f"{field} is constant in training.")
    return data

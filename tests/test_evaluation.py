import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from raisin.__main__ import artifacts, verify
from raisin.evaluate import run
from raisin.inputs import load
from raisin.vendor.holdout import Invalid


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run()
        cls.data = load()
        cls.train = [r for r in cls.data["rows"] if r["split"] == "train"]
        cls.test = [r for r in cls.data["rows"] if r["split"] == "test"]

    def test_independent_scores(self):
        review = self.result["test"]
        y = [r["target"] for r in self.test]
        for method, scores in review["scores"].items():
            self.assertEqual(set(scores), {r["id"] for r in self.test})
            p = np.array([scores[r["id"]] for r in self.test])
            expected = review["summary"][method]
            self.assertAlmostEqual(expected["Brier score"], brier_score_loss(y, p))
            self.assertAlmostEqual(expected["Log loss"], log_loss(y, p))
            self.assertAlmostEqual(expected["Accuracy"], accuracy_score(y, p >= .5))
            self.assertAlmostEqual(expected["F1 score"], f1_score(y, p >= .5))
        slices = review["paired"]["slices"]
        n = len(y)
        self.assertEqual(sum(s["n"] for s in slices), n)
        for key, method in [("a", "ranked"), ("b", "random")]:
            weighted = sum(s["n"] * s["brier_" + key] for s in slices) / n
            self.assertAlmostEqual(review["summary"][method]["Brier score"], weighted)

    def test_reconstruct_agreement(self):
        training = self.result["training"]
        ids = [r["id"] for r in self.train]
        self.assertEqual(set(training["observed"]), set(ids))
        flipped = {r["id"] for r in self.train if r["target"] != training["observed"][r["id"]]}
        self.assertEqual(set(training["flipped"]), flipped)
        x = np.array([[r[c] for c in self.data["features"]] for r in self.train])
        y = np.array([training["observed"][key] for key in ids])
        folds = np.array([training["ranking"][key]["fold"] for key in ids])
        cv = [(np.where(folds != i)[0], np.where(folds == i)[0]) for i in range(5)]
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, tol=1e-6))
        p = cross_val_predict(model, x, y, cv=cv, method="predict_proba")
        np.testing.assert_allclose(
            p[np.arange(len(y)), y],
            [training["ranking"][key]["agreement"] for key in ids], atol=1e-8,
        )

    def test_test_rows_cannot_influence_selection(self):
        altered = load()
        for r in altered["rows"]:
            if r["split"] == "test":
                r["target"] = 1 - r["target"]
                r["Area"] += 1_000_000
        with patch("raisin.evaluate.load", return_value=altered):
            rerun = run()
        self.assertEqual(self.result["training"], rerun["training"])
        self.assertEqual(rerun["ks_vs_train"]["Area"]["test"], 1.0)
        self.assertLess(self.result["ks_vs_train"]["Area"]["test"], 1.0)
        self.assertNotEqual(self.result["test"]["scores"], rerun["test"]["scores"])

    def test_zero_noise_control(self):
        result = run(noise=0)
        scores = result["test"]["scores"]
        self.assertEqual(scores["full_clean"], scores["full_noisy"])
        self.assertFalse(result["training"]["flipped"])
        self.assertEqual(result["audit"]["membership"], self.result["audit"]["membership"])

    def test_exact_replay_and_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            files = artifacts(self.result)
            for name, blob in files.items():
                (directory / name).write_bytes(blob)
            verify(directory)
            report = directory / "report.md"
            report.write_text("edited")
            with self.assertRaisesRegex(Invalid, "report.md"):
                verify(directory)
            report.write_bytes(files["report.md"])
            manifest = directory / "manifest.json"
            altered = json.loads(manifest.read_bytes())
            altered["training"]["selected_percent"] = 51
            manifest.write_text(json.dumps(altered, sort_keys=True, indent=2) + "\n")
            with self.assertRaisesRegex(Invalid, "manifest.json"):
                verify(directory)

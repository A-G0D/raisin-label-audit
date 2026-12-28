import unittest
from unittest.mock import patch

import numpy as np

from raisin import study
from raisin.inputs import load


class TestSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.train = study.sample(cls.data, "train")
        cls.val = study.sample(cls.data, "validation")
        cls.pool, cls.flips = study.corrupt(cls.train, 20)

    def test_flips(self):
        self.assertEqual(self.flips.sum(), 108)
        np.testing.assert_array_equal(self.train.y != self.pool.y, self.flips)
        np.testing.assert_array_equal(study.sample(self.data, "train").y, self.train.y)
        self.assertFalse(study.corrupt(self.train, 0)[1].any())
        for bad in [-1, 41, 0.5, True]:
            with self.assertRaises(ValueError):
                study.corrupt(self.train, bad)

    def test_rank_excludes_scored_rows(self):
        with patch.object(study, "predict", wraps=study.predict) as fits:
            _, folds, _ = study.rank(self.pool)
        self.assertEqual(fits.call_count, study.FOLDS)
        for i, call in enumerate(fits.call_args_list):
            train, features = call.args
            np.testing.assert_array_equal(train.ids, self.pool.ids[folds != i])
            np.testing.assert_array_equal(features, self.pool.x[folds == i])

    def test_nested_equal_quotas(self):
        chosen, log = study.select(self.pool, self.val)
        previous = {"random": set(), "ranked": set()}
        by_id = dict(zip(self.pool.ids, self.pool.y))
        for row in log["validation"]:
            for method in previous:
                ids = row[method]["ids"]
                self.assertTrue(previous[method] < set(ids) <= set(by_id))
                previous[method] = set(ids)
                quota = 270 * row["percent"] // 100
                self.assertEqual(len(ids), 2 * quota)
                self.assertEqual(sum(by_id[key] for key in ids), quota)
        best = min(log["validation"], key=lambda row: row["ranked"]["brier"])
        for method in chosen:
            self.assertEqual(self.pool.ids[chosen[method]].tolist(), best[method]["ids"])

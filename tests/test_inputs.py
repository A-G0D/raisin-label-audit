import tempfile
import unittest
from pathlib import Path

from raisin.inputs import EXAMPLE, example_csv, load
from raisin.vendor.holdout import Invalid


class TestInputs(unittest.TestCase):
    def test_stratified(self):
        data = load()
        self.assertEqual(data["class_counts"], {
            "train": [270, 270], "validation": [90, 90], "test": [90, 90],
        })
        self.assertEqual(len(data["features"]), 7)
        self.assertNotIn("id", data["features"])
        self.assertNotIn("target", data["features"])
        self.assertEqual(len({r["id"] for r in data["rows"]}), 900)
        with self.assertRaisesRegex(Invalid, "changed"):
            example_csv(EXAMPLE.read_text() + " ")

    def test_custom(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.csv"
            rows = [f"x{i},{i},{i % 2}" for i in range(100)]
            path.write_text("id,area,target\n" + "\n".join(rows))
            self.assertEqual(load(path)["counts"]["test"], 20)
            for bad, message in [
                ("x0,999,1", "Duplicate id"), ("new,1,0", "Repeated"),
                ("new,nan,1", "number"), ("new,99,3", "0 or 1"),
                ("new,,1", "number"), ("new,1e120,1", "outside"),
            ]:
                path.write_text("id,area,target\n" + "\n".join(rows + [bad]))
                with self.assertRaisesRegex(Invalid, message):
                    load(path)
            path.write_text("id,area,leak,target\n" + "\n".join(r + "," + r[-1] for r in rows))
            with self.assertRaisesRegex(Invalid, "copies target"):
                load(path)

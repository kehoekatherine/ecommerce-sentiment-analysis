import json
import tempfile
import unittest
from pathlib import Path

from train import read_rows, train


class TrainingTest(unittest.TestCase):
    def test_rating_mapping_and_deduplication(self):
        self.assertEqual(read_rows(b"text,stars\nGood,5\ngood!,4\nNeutral,3\nBad,1"),
                         (["good", "bad"], [1, 0]))

    def test_rejects_conflicting_labels(self):
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            read_rows(b"text,label\nGood,positive\nGood!,negative")

    def test_training_produces_versioned_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = train("synthetic.csv", tmp, "quick", "smoke")
            model = json.loads((out / "model.json").read_text())
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertEqual(model["version"], "smoke")
            self.assertGreater(metrics["test"]["rows"], 0)
            self.assertTrue((Path(tmp) / "smoke" / "metrics.json").is_file())
            with self.assertRaises(FileExistsError):
                train("synthetic.csv", tmp, "quick", "smoke")

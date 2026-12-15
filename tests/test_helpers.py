"""Small offline checks; run with python -m unittest discover -s tests -v."""

import math
import unittest

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from da.data import sample_indices
from da.train import evaluate
from reproduce_figures import summarize


class HelperTests(unittest.TestCase):
    def test_sampling_is_balanced_unique_and_repeatable(self):
        labels = np.array([0, 0, 0, 1, 1, 1])

        indices = sample_indices(labels, k=2, seed=22)

        self.assertEqual(len(indices), 4)
        self.assertEqual(len(set(indices)), 4)
        np.testing.assert_array_equal(np.bincount(labels[indices]), [2, 2])
        np.testing.assert_array_equal(indices, sample_indices(labels, k=2, seed=22))

    def test_evaluation_distinguishes_accuracy_from_balanced_accuracy(self):
        logits = torch.tensor([[3.0, 0.0], [3.0, 0.0], [0.0, 3.0], [0.0, 3.0]])
        labels = torch.tensor([0, 0, 0, 1])
        batches = DataLoader(TensorDataset(logits, labels), batch_size=2)

        metrics = evaluate(torch.nn.Identity(), batches, device="cpu", C=2)

        self.assertEqual(metrics["n"], 4)
        self.assertEqual(metrics["confusion"], [[2, 1], [0, 1]])
        self.assertAlmostEqual(metrics["acc"], 0.75)
        self.assertAlmostEqual(metrics["balanced_acc"], 5 / 6)
        self.assertTrue(math.isfinite(metrics["loss"]))

    def test_evaluation_rejects_an_empty_dataset(self):
        empty = TensorDataset(torch.empty((0, 2)), torch.empty(0, dtype=torch.long))

        with self.assertRaisesRegex(ValueError, "empty dataset"):
            evaluate(torch.nn.Identity(), DataLoader(empty), device="cpu", C=2)

    def test_summary_weights_seeds_equally_and_excludes_diagonal(self):
        rows = pd.DataFrame(
            [
                {"method": "full_ft", "source": "mnist", "target": "usps", "k": 1,
                 "seed": 11, "acc": 0.2},
                {"method": "full_ft", "source": "svhn", "target": "usps", "k": 1,
                 "seed": 11, "acc": 0.6},
                {"method": "full_ft", "source": "mnist", "target": "usps", "k": 1,
                 "seed": 22, "acc": 0.9},
                {"method": "source_only", "source": "mnist", "target": "mnist", "k": 0,
                 "seed": 11, "acc": 0.99},
            ]
        )

        summary = summarize(rows)

        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual(row["method"], "full_ft")
        self.assertEqual(row["count"], 2)
        self.assertAlmostEqual(row["accuracy_pct"], 65.0)
        self.assertAlmostEqual(row["sd_pp"], 100 * math.sqrt(0.125))


if __name__ == "__main__":
    unittest.main()

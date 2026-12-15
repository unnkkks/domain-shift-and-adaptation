import json
from pathlib import Path
import unittest
from analyze import load_records, comparison_rows, summarize


class Analysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent / "fixtures" / "analysis"
        if not (root / "config.json").exists():
            raise unittest.SkipTest("Measured historical pilot artifacts are unavailable.")
        cls.config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        cls.rows, _ = comparison_rows(cls.config, load_records(root))

    def test_partial_real_measurements_have_no_invented_repeats(self):
        scores, winners = summarize(self.rows, self.config)
        observed = winners[winners.n_cases > 0]
        self.assertEqual(set(observed.k), {1, 5, 10, 50})
        self.assertTrue((observed.n_seeds == 1).all())
        self.assertTrue(scores.sd_pp.isna().all())
        self.assertTrue(observed.paired_ci95_low_pp.isna().all())
        self.assertTrue(winners.loc[winners.group == "pacs", "winner"].isna().all())
        self.assertEqual(
            observed.set_index("k").winner.to_dict(),
            {1: "partial_ft", 5: "scratch", 10: "scratch", 50: "scratch"},
        )

    def test_missing_method_prevents_incomparable_winner(self):
        subset = self.rows[
            ~((self.rows.group == "digits") & (self.rows.k == 1) & (self.rows.method == "full_ft"))
        ]
        _, winners = summarize(subset, self.config)
        row = winners[(winners.group == "digits") & (winners.k == 1)].iloc[0]
        self.assertEqual(row.n_cases, 0)
        self.assertIsNone(row.winner)


if __name__ == "__main__":
    unittest.main()

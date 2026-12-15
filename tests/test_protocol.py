import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, ConcatDataset
from da.data import manifest_rows, Raw, make_loader, loader, View, transform
from da.models import DigitsCNN, PACSResNet
from da.train import dann, evaluate, seed_all, supervised
from da.diagnostics import domain_probe
from real_data import CFG, batch, digits, digit_splits, photo


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_architecture_matches_guide(self):
        m = DigitsCNN()
        self.assertEqual(m.features(batch()[0][:2]).shape, (2, 128))
        self.assertTrue(all(b[0].bias is None for b in m.blocks))

    def test_parent_manifest_rejects_split_leakage(self):
        base = digit_splits()["train"].base
        y = np.asarray(base.targets)
        data = {"mnist": {"train": Raw(base, y, [0]), "val": Raw(base, y, [1])}}
        rows = manifest_rows(data, "digits")
        self.assertEqual([r["parent_id"] for r in rows], ["mnist:train:0", "mnist:train:1"])
        data["mnist_m"] = {"train": Raw(base, y, [1]), "val": Raw(base, y, [0])}
        with self.assertRaisesRegex(ValueError, "parent crosses"):
            manifest_rows(data, "digits")

    def test_controls_share_init_and_ignore_target_labels(self):
        cfg = {"dann_lr": 0.001, "dann_steps": 2}
        x, y = batch("mnist")
        xt, _ = batch("usps")
        x, y, xt = x[:8], y[:8], xt[:8]
        source = lambda: DataLoader(TensorDataset(x, y), batch_size=4)

        def target(labels):
            return DataLoader(TensorDataset(xt, labels), batch_size=4)

        seed_all(4)
        initial = DigitsCNN()
        outputs = []
        for labels in (torch.full((8,), -1), torch.full((8,), 999)):
            seed_all(8)
            m, h = dann(copy.deepcopy(initial), source(), target(labels), "cpu", cfg)
            outputs.append(m.state_dict())
            self.assertTrue(all(r["source_batch"] == r["target_batch"] == 4 for r in h))
        self.assertTrue(all(torch.equal(outputs[0][k], outputs[1][k]) for k in outputs[0]))

        class ForbiddenTarget:
            def __len__(self):
                return 1

            def __iter__(self):
                raise AssertionError("ERM read target images")

        dann(
            copy.deepcopy(initial),
            source(),
            ForbiddenTarget(),
            "cpu",
            cfg,
            variant="erm_matched",
        )

    def test_predictions_and_probe(self):
        seed_all(42)
        m = DigitsCNN()
        dl = loader(digits(), "digits", CFG)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pred.npz"
            result = evaluate(m, dl, "cpu", 10, p)
            with np.load(p) as pred:
                self.assertEqual(pred["probabilities"].shape, (20, 10))
                np.testing.assert_allclose(pred["probabilities"].sum(1), 1, atol=1e-6)
                np.testing.assert_array_equal(pred["labels"], dl.dataset.labels)
            self.assertEqual(sum(result["predicted_counts"]), 20)
        with torch.no_grad():
            a = m.features(batch("mnist")[0]).numpy()
            b = m.features(batch("usps")[0]).numpy()
        probe = domain_probe(a, b)
        self.assertTrue(0 <= probe["accuracy"] <= 1)
        self.assertEqual(probe["n_train"] + probe["n_test"], 40)

    def test_optimizer_overfits_real_mnist_subset(self):
        raw = digits()
        dl = loader(raw, "digits", CFG, train=True)
        clean = loader(raw, "digits", CFG)
        seed_all(7)
        m, h = supervised(DigitsCNN(), dl, clean, "cpu", 10, 0.001, steps=80)
        result = evaluate(m, clean, "cpu", 10)
        self.assertGreaterEqual(result["acc"], 0.95)
        self.assertLess(result["loss"], 0.2)
        self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))

    def test_resnet_overfits_real_pacs_subset(self):
        raw = photo()
        cfg = {**CFG, "batch_size": 14}
        dl = loader(raw, "pacs", cfg, train=True)
        clean = loader(raw, "pacs", cfg)
        seed_all(7)
        m, h = supervised(PACSResNet(), dl, clean, "cpu", 7, 0.001, steps=80)
        result = evaluate(m, clean, "cpu", 7)
        self.assertGreaterEqual(result["acc"], 0.95)
        self.assertLess(result["loss"], 0.2)
        self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))

    def test_checkpoint_selected_only_on_source_validation(self):
        source = loader(digits(), "digits", CFG, train=True)
        validation = loader(digits(split="val"), "digits", CFG)
        seed_all(7)
        selected, h = supervised(
            DigitsCNN(), source, source, "cpu", 10, 0.001, steps=8, val_dl=validation
        )
        self.assertEqual(selected.training_info["selection"], "source_val")
        self.assertEqual(
            evaluate(selected, validation, "cpu", 10)["acc"],
            max(r["val_acc"] for r in h),
        )
        first_best = next(r["step"] for r in h if r["val_acc"] == max(s["val_acc"] for s in h))
        self.assertEqual(selected.training_info["selected_step"], first_best)

    def test_domain_balancing(self):
        a = digit_splits("mnist")["train"]
        b = digit_splits("usps")["train"]
        ds = ConcatDataset(
            [
                View(a, transform("digits", CFG), indices=np.arange(100)),
                View(b, transform("digits", CFG), indices=np.arange(900)),
            ]
        )
        weights = np.r_[np.full(100, 1 / 100), np.full(900, 1 / 900)]
        dl = make_loader(ds, {"batch_size": 100, "workers": 0}, 2, True, weights=weights)
        fraction = np.mean(np.asarray(list(dl.sampler)) >= 100)
        self.assertGreater(fraction, 0.4)
        self.assertLess(fraction, 0.6)


if __name__ == "__main__":
    unittest.main()

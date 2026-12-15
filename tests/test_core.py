import copy
import unittest
import numpy as np
import torch
from PIL import Image
from da.data import sample_indices, split_indices, loader
from da.models import DigitsCNN, PACSResNet, GRL
from da.train import seed_all, supervised, adabn, tent
from da.diagnostics import distance, cka, median_bandwidth
from real_data import ROOT, CFG, batch, digits, digit_splits, photo


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_nested_split(self):
        y = np.asarray(digit_splits()["train"].base.targets)
        tr, va, te = split_indices(y, 1, 0.2, 0.1)
        self.assertFalse(set(tr) & set(va))
        self.assertFalse(set(tr) & set(te))
        self.assertFalse(set(va) & set(te))
        ix = [sample_indices(y, k, 7) for k in (1, 5, 10, 50)]
        for a, b in zip(ix, ix[1:]):
            self.assertTrue(set(a) <= set(b))
        self.assertEqual(len(ix[-1]), 500)

    def test_shapes_grl(self):
        x, _ = batch()
        self.assertEqual(tuple(DigitsCNN()(x[:3]).shape), (3, 10))
        px, _ = next(iter(loader(photo(), "pacs", CFG)))
        self.assertEqual(tuple(PACSResNet()(px[:3]).shape), (3, 7))
        a = torch.tensor([1.0, 2.0], requires_grad=True)
        GRL.apply(a, 0.25).sum().backward()
        self.assertTrue(torch.allclose(a.grad, torch.full_like(a, -0.25)))

    def test_distances(self):
        seed_all(42)
        m = DigitsCNN().eval()
        with torch.no_grad():
            a = m.features(batch("mnist")[0]).numpy()
            b = m.features(batch("usps")[0]).numpy()
        bw = median_bandwidth(np.concatenate([a, b]))
        dim = a.shape[1]
        self.assertAlmostEqual(distance(a, a, bw)["mmd2"], 0.0, places=7)
        self.assertGreater(distance(a, b, bw)["mmd2"], 0)
        self.assertAlmostEqual(cka(a, a), 1.0, places=7)
        self.assertAlmostEqual(
            distance(a, b, bw)["coral"],
            np.sum((np.cov(a.T) - np.cov(b.T)) ** 2) / (4 * dim**2),
            places=7,
        )

    def test_partial_and_adabn(self):
        raw = digits()
        cfg = {**CFG, "batch_size": 16, "tent_lr": 0.0001, "tent_steps": 1}
        dl = loader(raw, "digits", cfg, train=True)
        unl = loader(raw, "digits", cfg, train=True, hide=True)
        self.assertTrue((next(iter(unl))[1] == -1).all())
        m = DigitsCNN()
        old = copy.deepcopy(m.state_dict())
        supervised(m, dl, dl, "cpu", 10, 0.001, steps=2, partial=True)
        for n, v in m.state_dict().items():
            if n.startswith(("blocks.0.", "blocks.1.")):
                self.assertTrue(torch.equal(old[n], v), n)
        m = DigitsCNN()
        old = {n: p.clone() for n, p in m.named_parameters()}
        adabn(m, unl, "cpu")
        self.assertTrue(all(torch.equal(old[n], p) for n, p in m.named_parameters()))
        m = DigitsCNN()
        old = {n: p.clone() for n, p in m.named_parameters()}
        tent(m, unl, "cpu", cfg)
        self.assertTrue(
            all(torch.equal(old[n], p) for n, p in m.named_parameters() if not p.requires_grad)
        )

    def test_mnist_m_recipe_on_cached_benchmark(self):
        path = ROOT / "mnist_m_train_2026.npz"
        if not path.exists():
            self.skipTest("Prepare MNIST-M and BSDS500 first.")
        mnist = digit_splits()["train"].base
        with np.load(path) as cache:
            self.assertEqual(int(cache["schema"]), 2)
            images = cache["x"][:3]
            backgrounds = cache["background_ids"][:3]
            xy = cache["crop_xy"][:3]
            np.testing.assert_array_equal(cache["y"][:3], np.asarray(mnist.targets)[:3])
        for i, (image, background, (v, u)) in enumerate(zip(images, backgrounds, xy)):
            self.assertIn(str(background).split("/")[0], ("train", "val"))
            p = ROOT / "bsds500_images" / str(background)
            if not p.exists():
                p = ROOT / "BSR" / "BSDS500" / "data" / "images" / str(background)
            with Image.open(p) as source:
                crop = np.asarray(source.convert("RGB"))[u : u + 28, v : v + 28]
            mask = (mnist.data[i].numpy() > 0).astype(np.int16) * 255
            expected = np.abs(crop.astype(np.int16) - mask[..., None]).astype(np.uint8)
            np.testing.assert_array_equal(image, expected)


if __name__ == "__main__":
    unittest.main()

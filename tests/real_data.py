"""Small fixed views of downloaded benchmark images; never download during tests."""

from functools import lru_cache
import os
from pathlib import Path
import unittest
import numpy as np
from torchvision import datasets
from da.data import (
    Raw,
    real_pacs,
    sample_indices,
    split_indices,
    stable_seed,
    loader,
    DOMAINS,
    PACS_CLASSES,
)

ROOT = Path(os.environ.get("DA_TEST_DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
CFG = {"pacs_size": 32, "pacs_imagenet": False, "batch_size": 20, "workers": 0}


@lru_cache(None)
def digit_splits(domain="mnist"):
    constructor = {"mnist": datasets.MNIST, "usps": datasets.USPS}[domain]
    try:
        base = constructor(str(ROOT), train=True, download=False)
        test = constructor(str(ROOT), train=False, download=False)
    except (RuntimeError, FileNotFoundError) as error:
        raise unittest.SkipTest(f"Prepare genuine {domain} data first: {error}")
    labels = np.asarray(base.targets, dtype=int)
    tr, va, _ = split_indices(labels, stable_seed(2026, domain))
    return {
        "train": Raw(base, labels, tr),
        "val": Raw(base, labels, va),
        "test": Raw(test, np.asarray(test.targets, dtype=int)),
    }


def digits(domain="mnist", split="train", k=2):
    raw = digit_splits(domain)[split]
    return Raw(raw, raw.labels, sample_indices(raw.labels, k, 7))


@lru_cache(None)
def pacs_splits():
    manual = ROOT / "pacs"
    complete = all(
        any(
            p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            for p in (manual / d / c).glob("*")
        )
        for d in DOMAINS["pacs"]
        for c in PACS_CLASSES
    )
    if not complete and not (ROOT / "pacs_hf_394113073258" / ".hf_complete").exists():
        raise unittest.SkipTest("Prepare genuine PACS data first.")
    return real_pacs(ROOT, 2026)


def photo(split="train", k=2):
    raw = pacs_splits()["photo"][split]
    return Raw(raw, raw.labels, sample_indices(raw.labels, k, 7))


def batch(domain="mnist", k=2):
    return next(iter(loader(digits(domain, k=k), "digits", CFG)))

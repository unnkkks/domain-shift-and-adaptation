"""Validate complete measured artifacts against the configured experiment protocol."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from da.data import DOMAINS, CLASSES


def expected_jobs(cfg):
    expected = set()

    def add(g, m, s, t, k, seed):
        if (
            m not in ("source_only", "scratch", "full_ft", "partial_ft", "full_ft_aug")
            and "zero_methods" in cfg
            and m not in cfg["zero_methods"]
        ):
            return
        expected.add(f"{g}__{m}__{s}__{t}__k{k}__s{seed}")

    for g in cfg["groups"]:
        domains = DOMAINS[g]
        pairs = (
            [(s, t) for s in domains for t in domains if s != t]
            if cfg["pairs"][g] == "all"
            else cfg["pairs"][g]
        )
        for seed in cfg["seeds"]:
            for s in domains:
                for t in domains:
                    add(g, "source_only", s, t, 0, seed)
            for s, t in pairs:
                for k in cfg["budgets"]:
                    for m in ("scratch", "full_ft", "partial_ft", "full_ft_aug"):
                        add(g, m, "none" if m == "scratch" else s, t, k, seed)
                for m in (
                    "adabn",
                    "tent",
                    "erm_matched",
                    "bn_control",
                    "dann",
                    "dann_pretrained",
                    "source_aug",
                ):
                    add(g, m, s, t, 0, seed)
            for t in {t for s, t in pairs}:
                for m in ("multi_full", "multi_matched"):
                    add(g, m, "multi", t, 0, seed)
                for s in domains:
                    if s != t:
                        add(g, "single_matched", s, t, 0, seed)
    return expected


def verify(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    expected = expected_jobs(cfg)
    paths = {p.stem: p for p in (root / "jobs").glob("*.json")}
    errors = []
    subset = {}
    manifests = {}
    if set(paths) != expected:
        errors.append(
            f"Missing jobs: {len(expected - set(paths))}; unexpected: {len(set(paths) - expected)}"
        )
    for g in cfg["groups"]:
        manifest_path = root / f"manifest_{g}.csv"
        if not manifest_path.exists():
            errors.append(f"{g}: missing manifest")
            manifests[g] = pd.DataFrame(
                columns=["id", "domain", "label", "split", "parent_id", "background_id"]
            )
            continue
        frame = pd.read_csv(manifest_path)
        manifests[g] = frame
        if frame.id.duplicated().any():
            errors.append(f"{g}: duplicate sample IDs")
        parents = frame.dropna(subset=["parent_id"]).groupby("parent_id").split.nunique()
        if (parents > 1).any():
            errors.append(f"{g}: parent IDs cross splits")
        mm = frame[frame.domain == "mnist_m"]
        if len(mm):
            backgrounds = set(mm[mm.split == "test"].background_id.dropna()) & set(
                mm[mm.split != "test"].background_id.dropna()
            )
            if backgrounds:
                errors.append("MNIST-M test backgrounds overlap training backgrounds")
    for key, path in paths.items():
        r = json.loads(path.read_text(encoding="utf-8"))
        c = CLASSES[r["group"]]
        if not all(np.isfinite(r[n]) for n in ("acc", "balanced_acc", "loss", "entropy")):
            errors.append(key + ": nonfinite metric")
        cm = np.asarray(r["confusion"])
        if (
            cm.shape != (c, c)
            or cm.sum() != r["n"]
            or not np.isclose(np.trace(cm) / r["n"], r["acc"])
        ):
            errors.append(key + ": invalid confusion")
        pred = root / r.get("predictions", f"predictions/{key}.npz")
        if not pred.exists():
            errors.append(key + ": missing predictions")
            continue
        with np.load(pred) as z:
            probs = z["probabilities"]
            y = z["labels"]
            predicted = probs.argmax(1)
            if probs.shape != (r["n"], c) or not np.allclose(probs.sum(1), 1, atol=1e-5):
                errors.append(key + ": invalid probabilities")
            if not np.isclose((predicted == y).mean(), r["acc"]):
                errors.append(key + ": predictions disagree with accuracy")
            manifest = manifests[r["group"]].query('domain == @r["target"] and split == "test"')
            if not np.array_equal(y, manifest.label.to_numpy()):
                errors.append(key + ": prediction order disagrees with test manifest")
        if r["k"] > 0:
            ids = r["shot_ids"]
            group = (r["group"], r["target"], r["seed"], r["k"])
            if len(ids) != r["k"] * c or len(set(ids)) != len(ids):
                errors.append(key + ": wrong label budget")
            if group in subset and subset[group] != set(ids):
                errors.append(key + ": methods use different target examples")
            subset[group] = set(ids)
            target_train = manifests[r["group"]].query(
                'domain == @r["target"] and split == "train"'
            )
            if not set(ids) <= set(target_train.id):
                errors.append(key + ": few-shot examples outside train")
        if r["method"] == "source_aug" and r.get("checkpoint") is not None:
            errors.append(key + ": source augmentation references an unused initial checkpoint")
        if (
            r["method"] in ("dann", "bn_control", "erm_matched")
            and r.get("initialization") != "random"
        ):
            errors.append(key + ": wrong initialization")
        if r["method"] in ("dann", "bn_control") and any(
            h["source_batch"] != h["target_batch"] for h in r["history"]
        ):
            errors.append(key + ": unbalanced domain batches")
    for g in cfg["groups"]:
        for t in DOMAINS[g]:
            for seed in cfg["seeds"]:
                sets = [
                    subset[g, t, seed, k]
                    for k in sorted(cfg["budgets"])
                    if (g, t, seed, k) in subset
                ]
                if any(not a <= b for a, b in zip(sets, sets[1:])):
                    errors.append(f"{g}/{t}/{seed}: nonnested budgets")
    for g in cfg["groups"]:
        for name in (
            "accuracy",
            "asymmetry",
            "source_drop",
            "target_gap",
            "macro_learning",
        ):
            if not (root / "plots" / g / (name + ".png")).exists():
                errors.append(f"{g}: missing plot {name}")
        pairs = (
            [(a, b) for a in DOMAINS[g] for b in DOMAINS[g] if a != b]
            if cfg["pairs"][g] == "all"
            else cfg["pairs"][g]
        )
        for source, target in pairs:
            for name in (
                "learning_and_recovery",
                "train_test_loss",
                "confusion",
                "zero_label",
            ):
                if not (root / "plots" / g / f"{source}_to_{target}" / (name + ".png")).exists():
                    errors.append(f"{g}/{source}/{target}: missing plot {name}")
    result = {
        "passed": not errors,
        "expected_jobs": len(expected),
        "completed_jobs": len(paths),
        "figures": len(list((root / "plots").rglob("*.png"))),
        "errors": errors,
    }
    (root / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/real_smoke")
    a = p.parse_args()
    result = verify(a.results)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)

#!/usr/bin/env python3
"""Run experiments, resume by job IDs, and export machine-readable results."""

import argparse
import copy
import json
import platform
import sys
import importlib.metadata
import time
import os
import hashlib
import io
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset
from da.data import (
    DOMAINS,
    CLASSES,
    stable_seed,
    prepare,
    loader,
    View,
    transform,
    make_loader,
    sample_indices,
    manifest_rows,
)
from da.models import model
from da.train import seed_all, supervised, evaluate, adabn, tent, dann
from da.diagnostics import (
    features,
    distance,
    cka,
    bn_changes,
    median_bandwidth,
    domain_probe,
    weight_changes,
)


def atomic_json(path, obj):
    p = Path(path)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(p)


class Runner:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = Path(cfg["out"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.jobs = self.out / "jobs"
        self.jobs.mkdir(exist_ok=True)
        self.ckpts = self.out / "checkpoints"
        self.ckpts.mkdir(exist_ok=True)
        self.emb = self.out / "embeddings"
        self.emb.mkdir(exist_ok=True)
        config = self.out / "config.json"
        if config.exists() and json.loads(config.read_text(encoding="utf-8")) != cfg:
            raise ValueError(f"Config differs from {config}. Use another --out directory.")
        signature = hashlib.sha256()
        for source in [
            Path(__file__),
            *sorted((Path(__file__).parent / "da").glob("*.py")),
        ]:
            signature.update(source.name.encode())
            signature.update(source.read_bytes())
        implementation = self.out / "implementation.json"
        digest = signature.hexdigest()
        if (
            implementation.exists()
            and json.loads(implementation.read_text(encoding="utf-8"))["sha256"] != digest
            and any(self.jobs.glob("*.json"))
        ):
            raise ValueError("Training code changed since this run. Use a new --out directory.")
        atomic_json(
            implementation,
            {"sha256": digest, "protocol_version": cfg.get("protocol_version", 1)},
        )
        atomic_json(config, cfg)
        self.device = torch.device(
            (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
            if cfg["device"] == "auto"
            else cfg["device"]
        )
        self.predictions = self.out / "predictions"
        self.predictions.mkdir(exist_ok=True)
        versions = {}
        for package in (
            "torch",
            "torchvision",
            "numpy",
            "pandas",
            "scipy",
            "scikit-learn",
            "matplotlib",
            "Pillow",
            "datasets",
        ):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        atomic_json(
            self.out / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "device": str(self.device),
                "cuda_available": torch.cuda.is_available(),
                "versions": versions,
                "protocol_version": cfg.get("protocol_version", 1),
            },
        )
        print("Device:", self.device, flush=True)

    def init_group(self, g):
        self.g = g
        self.C = CLASSES[g]
        self.dom = DOMAINS[g]
        self.group_cfg = {
            **self.cfg,
            "batch_size": self.cfg.get("batch_size_by_group", {}).get(g, self.cfg["batch_size"]),
        }
        self.data = prepare(g, self.group_cfg)
        pairs = self.cfg["pairs"][g]
        self.pairs = (
            [(a, b) for a in self.dom for b in self.dom if a != b]
            if pairs == "all"
            else [tuple(x) for x in pairs]
        )
        if any(a == b or a not in self.dom or b not in self.dom for a, b in self.pairs):
            raise ValueError("bad pairs")
        info = []
        for d in self.dom:
            for s, raw in self.data[d].items():
                counts = np.bincount(raw.labels, minlength=self.C)
                info.append(
                    {
                        "group": g,
                        "domain": d,
                        "split": s,
                        "n": len(raw),
                        **{f"class_{i}": int(n) for i, n in enumerate(counts)},
                    }
                )
                if s == "train" and min(counts) < max(self.cfg["budgets"]):
                    raise ValueError(
                        f"{g}/{d}: train min {min(counts)}; cannot run {max(self.cfg['budgets'])}-shot; adjust split or budget, never duplicate images."
                    )
        pd.DataFrame(info).to_csv(self.out / f"data_{g}.csv", index=False)
        rows = manifest_rows(self.data, g)
        manifest = self.out / f"manifest_{g}.csv"
        content = pd.DataFrame(rows).to_csv(index=False, lineterminator="\n")
        if (
            manifest.exists()
            and not pd.read_csv(manifest, low_memory=False).equals(
                pd.read_csv(io.StringIO(content), low_memory=False)
            )
            and any(self.jobs.glob(f"{g}__*.json"))
        ):
            raise ValueError("Dataset manifest changed since this run. Use a new --out directory.")
        manifest.write_bytes(content.encode("utf-8"))
        self.identities = {
            (d, split): [r["id"] for r in rows if r["domain"] == d and r["split"] == split]
            for d in self.dom
            for split in ("train", "val", "test")
        }
        self.feature_k = min(
            self.cfg["feature_per_class"],
            min(
                int(np.bincount(self.data[d]["test"].labels, minlength=self.C).min())
                for d in self.dom
            ),
        )
        self.preview()

    def preview(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(len(self.dom), self.C, figsize=(self.C * 1.15, 5.3), squeeze=False)
        for i, d in enumerate(self.dom):
            raw = self.data[d]["train"]
            ix = sample_indices(raw.labels, 1, self.cfg["split_seed"])
            for c, j in enumerate(ix):
                x, y = raw[j]
                ax[i, c].imshow(x)
                ax[i, c].set_xticks([])
                ax[i, c].set_yticks([])
                if i == 0:
                    ax[i, c].set_title(str(y))
                if c == 0:
                    ax[i, c].set_ylabel(d, rotation=0, ha="right", va="center", fontsize=8)
        fig.suptitle(self.g + " | training samples")
        fig.tight_layout()
        fig.savefig(self.out / f"samples_{self.g}.png", dpi=180)
        plt.close(fig)
        seed_all(self.cfg["split_seed"])
        fig, axes = plt.subplots(len(self.dom), 8, figsize=(12, 6), squeeze=False)
        aug = transform(self.g, self.cfg, True)
        for i, d in enumerate(self.dom):
            x, _ = self.data[d]["train"][0]
            for j in range(8):
                value = aug(x)
                mean, std = (
                    ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                    if self.g == "pacs" and self.cfg["pacs_imagenet"]
                    else ([0.5] * 3, [0.5] * 3)
                )
                value = value * torch.tensor(std)[:, None, None] + torch.tensor(mean)[:, None, None]
                axes[i, j].imshow(value.clamp(0, 1).permute(1, 2, 0))
                axes[i, j].axis("off")
            axes[i, 0].set_title(d, fontsize=8)
        fig.suptitle(self.g + " | strong augmentation check")
        fig.tight_layout()
        fig.savefig(self.out / f"augmentation_{self.g}.png", dpi=160)
        plt.close(fig)

    def dl(self, d, s="train", **kw):
        return loader(self.data[d][s], self.g, self.group_cfg, **kw)

    def new(self, seed, initial=True):
        seed_all(seed)
        return model(self.g, self.cfg, initial).to(self.device)

    def key(self, method, src, tgt, k, seed):
        return f"{self.g}__{method}__{src}__{tgt}__k{k}__s{seed}"

    def has(self, key):
        return (self.jobs / f"{key}.json").exists()

    def record(self, key, method, src, tgt, k, seed, m, history=None, training=None, extra=None):
        result = evaluate(
            m,
            self.dl(tgt, "test"),
            self.device,
            self.C,
            self.predictions / f"{key}.npz",
        )
        row = {
            "group": self.g,
            "method": method,
            "source": src,
            "target": tgt,
            "k": k,
            "seed": seed,
            **result,
            "history": history or [],
        }
        row.update(getattr(m, "training_info", {}))
        row.update(
            source_seed=seed,
            subset_seed=stable_seed(seed, self.g, tgt, "shots"),
            checkpoint=str(self.checkpoint(src, seed))
            if src in self.dom
            and method not in ("dann", "erm_matched", "bn_control", "single_matched")
            else None,
        )
        row.setdefault("n_labeled", 0)
        row.setdefault("n_unlabeled", 0)
        row["role"] = (
            "target_supervised_oracle" if method == "source_only" and src == tgt else "experiment"
        )
        row["test_manifest"] = f"manifest_{self.g}.csv"
        row["predictions"] = f"predictions/{key}.npz"
        if training is not None:
            tr = (
                training
                if isinstance(training, dict)
                else evaluate(m, training, self.device, self.C)
            )
            row.update(
                train_acc=tr["acc"],
                train_loss=tr["loss"],
                overfit_gap=tr["acc"] - row["acc"],
            )
        if extra:
            row.update(extra)
        atomic_json(self.jobs / f"{key}.json", row)
        atomic_json(
            self.out / "progress.json",
            {
                "last_job": key,
                "completed_jobs": len(list(self.jobs.glob("*.json"))),
                "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        print(f"{key}: {row['acc']:.3f}", flush=True)

    def checkpoint(self, d, seed):
        return self.ckpts / f"{self.g}_{d}_{seed}.pt"

    def load(self, d, seed):
        m = self.new(seed, False)
        m.load_state_dict(
            torch.load(self.checkpoint(d, seed), map_location=self.device, weights_only=True)
        )
        return m

    def baseline(self, seed):
        for d in self.dom:
            p = self.checkpoint(d, seed)
            history = []
            if not p.exists():
                print(f"Training baseline: {self.g}/{d}, seed={seed}", flush=True)
                m = self.new(seed)
                dl = self.dl(d, seed=seed, train=True)
                ev = self.dl(d)
                m, history = supervised(
                    m,
                    dl,
                    ev,
                    self.device,
                    self.C,
                    self.cfg["base_lr"][self.g],
                    epochs=self.cfg["base_epochs"][self.g],
                    val_dl=self.dl(d, "val"),
                )
                tmp = p.with_suffix(".tmp")
                torch.save(m.state_dict(), tmp)
                tmp.replace(p)
                atomic_json(
                    p.with_suffix(".history.json"),
                    {"history": history, "training_info": m.training_info},
                )
            else:
                m = self.load(d, seed)
                h = p.with_suffix(".history.json")
                saved = json.loads(h.read_text(encoding="utf-8")) if h.exists() else {}
                history = saved.get("history", [])
                m.training_info = saved.get("training_info", {})
            training = evaluate(m, self.dl(d), self.device, self.C)
            source_val_acc = evaluate(m, self.dl(d, "val"), self.device, self.C)["acc"]
            for t in self.dom:
                key = self.key("source_only", d, t, 0, seed)
                if not self.has(key):
                    self.record(
                        key,
                        "source_only",
                        d,
                        t,
                        0,
                        seed,
                        m,
                        history=history if d == t else None,
                        training=training,
                        extra={
                            "source_val_acc": source_val_acc,
                            "n_source": len(self.data[d]["train"]),
                        },
                    )

    def diag_loader(self, d):
        raw = self.data[d]["test"]
        ix = sample_indices(
            raw.labels,
            self.feature_k,
            stable_seed(self.cfg["split_seed"], d, "features"),
            False,
        )
        return self.dl(d, "test", indices=ix)

    def fewshot(self, seed):
        for src, tgt in self.pairs:
            raw = self.data[tgt]["train"]
            for k in self.cfg["budgets"]:
                ix = sample_indices(raw.labels, k, stable_seed(seed, self.g, tgt, "shots"))
                ev = self.dl(tgt, indices=ix)
                for method in ("scratch", "full_ft", "partial_ft", "full_ft_aug"):
                    s = "none" if method == "scratch" else src
                    key = self.key(method, s, tgt, k, seed)
                    if self.has(key):
                        continue
                    m = self.new(seed, False) if method == "scratch" else self.load(src, seed)
                    diag = (
                        self.cfg["diagnostics"]
                        and method != "scratch"
                        and k in (min(self.cfg["budgets"]), max(self.cfg["budgets"]))
                    )
                    if diag:
                        before = features(m, self.diag_loader(tgt), self.device)[2]
                        old = copy.deepcopy(m)
                    dl = self.dl(
                        tgt,
                        seed=seed,
                        train=True,
                        strong=method == "full_ft_aug",
                        indices=ix,
                    )
                    m, h = supervised(
                        m,
                        dl,
                        ev,
                        self.device,
                        self.C,
                        self.cfg["scratch_lr"] if method == "scratch" else self.cfg["ft_lr"],
                        steps=self.cfg["scratch_steps"]
                        if method == "scratch"
                        else self.cfg["few_steps"],
                        partial=method == "partial_ft",
                    )
                    ex = {
                        "n_labeled": len(ix),
                        "shot_indices": ix.tolist(),
                        "shot_ids": [self.identities[tgt, "train"][j] for j in ix],
                        "n_source": 0 if method == "scratch" else len(self.data[src]["train"]),
                    }
                    if diag:
                        after = features(m, self.diag_loader(tgt), self.device)[2]
                        ex["cka"] = [cka(a, b) for a, b in zip(before, after)]
                        ex["weight_changes"] = weight_changes(old, m)
                    self.record(key, method, s, tgt, k, seed, m, h, ev, ex)

    def zero(self, seed):
        cfg = self.group_cfg
        for src, tgt in self.pairs:
            raw = self.data[tgt]["train"]
            rng = np.random.default_rng(stable_seed(seed, tgt, "unlabeled"))
            ix = rng.permutation(len(raw))[: cfg["unlabeled_limit"]]
            ul = self.dl(tgt, seed=seed, train=True, hide=True, indices=ix)
            for method in (
                "adabn",
                "tent",
                "erm_matched",
                "bn_control",
                "dann",
                "dann_pretrained",
            ):
                if "zero_methods" in cfg and method not in cfg["zero_methods"]:
                    continue
                key = self.key(method, src, tgt, 0, seed)
                if self.has(key):
                    continue
                # Fresh loader for identical seeded order across methods.
                batch = min(cfg["batch_size"], len(ix), len(self.data[src]["train"]))
                ul = self.dl(
                    tgt,
                    seed=seed,
                    train=True,
                    hide=True,
                    indices=ix,
                    batch=batch,
                    full_batch=True,
                )
                m = (
                    self.new(seed, False)
                    if method in ("dann", "erm_matched", "bn_control")
                    else self.load(src, seed)
                )
                before = copy.deepcopy(m) if cfg["diagnostics"] else None
                h = []
                if method == "adabn":
                    m = adabn(m, ul, self.device)
                elif method == "tent":
                    m = tent(m, ul, self.device, cfg)
                else:
                    m, h = dann(
                        m,
                        self.dl(src, seed=seed, train=True, batch=batch, full_batch=True),
                        ul,
                        self.device,
                        cfg,
                        variant=method,
                    )
                ex = {
                    "n_unlabeled": 0 if method == "erm_matched" else len(ix),
                    "unlabeled_indices": [] if method == "erm_matched" else ix.tolist(),
                    "n_source": len(self.data[src]["train"]),
                    "source_val_acc": evaluate(m, self.dl(src, "val"), self.device, self.C)["acc"],
                }
                if before is not None:
                    ex["bn_changes"] = bn_changes(before, m)
                    if method in (
                        "dann",
                        "dann_pretrained",
                        "bn_control",
                        "erm_matched",
                    ):
                        aa, ya, _ = features(before, self.diag_loader(src), self.device)
                        bb, yb, _ = features(before, self.diag_loader(tgt), self.device)
                        a2, _, _ = features(m, self.diag_loader(src), self.device)
                        b2, _, _ = features(m, self.diag_loader(tgt), self.device)
                        ex["probe_before"] = domain_probe(aa, bb, seed)
                        ex["probe_after"] = domain_probe(a2, b2, seed)
                        bw = median_bandwidth(np.concatenate([aa, bb]))
                        ex.update(
                            {
                                "feature_before": distance(aa, bb, bw),
                                "feature_after": distance(a2, b2, bw),
                                "mmd_bandwidth2": bw,
                            }
                        )
                        ex["class_distance_before"] = float(
                            np.mean(
                                [
                                    distance(aa[ya == c], bb[yb == c], bw)["mmd2"]
                                    for c in range(self.C)
                                ]
                            )
                        )
                        ex["class_distance_after"] = float(
                            np.mean(
                                [
                                    distance(a2[ya == c], b2[yb == c], bw)["mmd2"]
                                    for c in range(self.C)
                                ]
                            )
                        )
                        np.savez_compressed(
                            self.emb / f"{key}.npz",
                            source_before=aa,
                            target_before=bb,
                            source_after=a2,
                            target_after=b2,
                            ys=ya,
                            yt=yb,
                        )
                self.record(key, method, src, tgt, 0, seed, m, h, extra=ex)
        for src in sorted(set(a for a, b in self.pairs)):
            if "zero_methods" in cfg and "source_aug" not in cfg["zero_methods"]:
                continue
            targets = [b for a, b in self.pairs if a == src]
            if all(self.has(self.key("source_aug", src, t, 0, seed)) for t in targets):
                continue
            m = self.new(seed)
            dl = self.dl(src, seed=seed, train=True, strong=True)
            m, h = supervised(
                m,
                dl,
                self.dl(src),
                self.device,
                self.C,
                cfg["base_lr"][self.g],
                epochs=cfg["base_epochs"][self.g],
                val_dl=self.dl(src, "val"),
            )
            for t in targets:
                key = self.key("source_aug", src, t, 0, seed)
                if not self.has(key):
                    self.record(
                        key,
                        "source_aug",
                        src,
                        t,
                        0,
                        seed,
                        m,
                        h,
                        extra={
                            "n_source": len(dl.dataset),
                            "checkpoint": None,
                            "initialization": "imagenet"
                            if self.g == "pacs" and cfg["pacs_imagenet"]
                            else "random",
                        },
                    )
        for tgt in sorted(set(b for a, b in self.pairs)):
            sources = [d for d in self.dom if d != tgt]
            k = (
                min(
                    int(np.bincount(self.data[d]["train"].labels, minlength=self.C).min())
                    for d in sources
                )
                // 3
            )
            if k < 1:
                raise ValueError("not enough samples for matched multi-source")
            for method, s in [("multi_full", "multi"), ("multi_matched", "multi")] + [
                ("single_matched", d) for d in sources
            ]:
                if "zero_methods" in cfg and method not in cfg["zero_methods"]:
                    continue
                key = self.key(method, s, tgt, 0, seed)
                if self.has(key):
                    continue
                domains = sources if s == "multi" else [s]
                views = []
                for d in domains:
                    raw = self.data[d]["train"]
                    n = None if method == "multi_full" else k if s == "multi" else 3 * k
                    indices = (
                        None
                        if n is None
                        else sample_indices(raw.labels, n, stable_seed(seed, d, tgt, "matched"))
                    )
                    views.append(View(raw, transform(self.g, cfg), indices))
                ds = ConcatDataset(views)
                weights = (
                    np.concatenate([np.full(len(v), 1 / len(v)) for v in views])
                    if cfg.get("domain_balanced", True)
                    and method == "multi_full"
                    and len(views) > 1
                    else None
                )
                dl = make_loader(ds, cfg, seed, True, weights=weights)
                ev = make_loader(ds, cfg, seed, False)
                m = self.new(seed)
                validation = ConcatDataset(
                    [View(self.data[d]["val"], transform(self.g, cfg)) for d in domains]
                )
                val = make_loader(validation, cfg, seed, False)
                m, h = supervised(
                    m,
                    dl,
                    ev,
                    self.device,
                    self.C,
                    cfg["base_lr"][self.g],
                    epochs=cfg["base_epochs"][self.g],
                    val_dl=val,
                )
                self.record(
                    key,
                    method,
                    s,
                    tgt,
                    0,
                    seed,
                    m,
                    h,
                    training=ev,
                    extra={
                        "n_source": len(ds),
                        "source_domains": domains,
                        "domain_balanced": len(views) > 1 and cfg.get("domain_balanced", True),
                    },
                )

    def common_features(self):
        if not self.cfg["diagnostics"]:
            return
        m = self.new(self.cfg["split_seed"], False)
        zz = {d: features(m, self.diag_loader(d), self.device)[0] for d in self.dom}
        rows = []
        bw = median_bandwidth(np.concatenate(list(zz.values())))
        for a in self.dom:
            for b in self.dom:
                if a != b:
                    rows.append(
                        {
                            "group": self.g,
                            "source": a,
                            "target": b,
                            **distance(zz[a], zz[b], bw),
                            "mmd_bandwidth2": bw,
                        }
                    )
        pd.DataFrame(rows).to_csv(self.out / f"distances_{self.g}.csv", index=False)

    def export(self):
        rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.jobs.glob("*.json"))]
        plain = []
        hist = []
        ckas = []
        bns = []
        align = []
        probes = []
        weights = []
        histograms = []
        for r in rows:
            key = {k: r[k] for k in ("group", "method", "source", "target", "k", "seed")}
            plain.append({k: v for k, v in r.items() if not isinstance(v, (list, dict))})
            for h in r["history"]:
                hist.append({**key, **h})
            for c, n in enumerate(r.get("predicted_counts", [])):
                histograms.append({**key, "class": c, "count": n, "fraction": n / r["n"]})
            for v in r.get("weight_changes", []):
                weights.append({**key, **v})
            if "probe_after" in r:
                probes.append(
                    {
                        **key,
                        **{
                            f"{k}_{state}": v
                            for state in ("before", "after")
                            for k, v in r[f"probe_{state}"].items()
                        },
                    }
                )
            for l, v in enumerate(r.get("cka", [])):
                ckas.append({**key, "layer": l + 1, "cka": v})
            for v in r.get("bn_changes", []):
                bns.append({**key, **v})
            if "feature_before" in r:
                align.append(
                    {
                        **key,
                        **{
                            f"{k}_{s}": v
                            for s in ("before", "after")
                            for k, v in r[f"feature_{s}"].items()
                        },
                        "class_mmd_before": r["class_distance_before"],
                        "class_mmd_after": r["class_distance_after"],
                    }
                )
        for name, data in [
            ("metrics", plain),
            ("history", hist),
            ("cka", ckas),
            ("bn_changes", bns),
            ("alignment", align),
            ("domain_probe", probes),
            ("weight_changes", weights),
            ("prediction_histograms", histograms),
        ]:
            if data:
                pd.DataFrame(data).to_csv(self.out / f"{name}.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/quick_check.json")
    p.add_argument(
        "--stage",
        choices=["prepare", "baseline", "fewshot", "zero", "all"],
        default="all",
    )
    p.add_argument("--out")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.out:
        cfg["out"] = args.out
    r = Runner(cfg)
    atomic_json(
        r.out / "status.json",
        {
            "state": "running",
            "pid": os.getpid(),
            "stage": args.stage,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    try:
        for g in cfg["groups"]:
            r.init_group(g)
            if args.stage == "prepare":
                continue
            for seed in cfg["seeds"]:
                r.baseline(seed)
                if args.stage in ("fewshot", "all"):
                    r.fewshot(seed)
                if args.stage in ("zero", "all"):
                    r.zero(seed)
                r.export()
            if args.stage in ("baseline", "all"):
                r.common_features()
        r.export()
        atomic_json(
            r.out / "status.json",
            {
                "state": "completed",
                "stage": args.stage,
                "jobs": len(list(r.jobs.glob("*.json"))),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
    except BaseException as error:
        atomic_json(
            r.out / "status.json",
            {
                "state": "failed",
                "stage": args.stage,
                "error": str(error),
                "completed_jobs": len(list(r.jobs.glob("*.json"))),
                "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        r.export()
        raise


if __name__ == "__main__":
    main()

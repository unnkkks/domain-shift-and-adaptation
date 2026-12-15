#!/usr/bin/env python3
"""Build all figures from measured CSV/JSON; no generated or imputed scores."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.stats import spearmanr, t

DOM = {
    "digits": ["mnist", "mnist_m", "usps", "svhn"],
    "pacs": ["photo", "art_painting", "cartoon", "sketch"],
}
NAMES = {
    "source_only": "Source only",
    "scratch": "Scratch",
    "full_ft": "Full FT",
    "partial_ft": "Partial FT",
    "full_ft_aug": "Full FT + aug",
    "source_aug": "Source + aug",
    "adabn": "AdaBN",
    "tent": "TENT (offline)",
    "dann": "DANN",
    "erm_matched": "ERM equal steps",
    "bn_control": "Concat BN control",
    "dann_pretrained": "DANN from source",
    "multi_full": "Multi-source",
    "multi_matched": "Multi matched",
    "single_matched": "Single matched",
}
COLORS = {
    "source_only": "#6b7280",
    "scratch": "#777777",
    "full_ft": "#2878b5",
    "partial_ft": "#e17c24",
    "full_ft_aug": "#27966b",
    "source_aug": "#9866bb",
    "adabn": "#d99b2b",
    "tent": "#cd5570",
    "dann": "#258f94",
    "erm_matched": "#a66c00",
    "bn_control": "#6d78ac",
    "dann_pretrained": "#00494b",
    "multi_full": "#4c956c",
    "multi_matched": "#a3bc50",
    "single_matched": "#8c7865",
}
RUN_NOTE = ""
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "figure.facecolor": "white",
        "savefig.bbox": "tight",
    }
)


def get(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def save(fig, folder, name, title):
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    if RUN_NOTE:
        fig.text(0.5, 0.015, RUN_NOTE, ha="center", color="#b32626", fontsize=8, fontweight="bold")
    fig.tight_layout(rect=(0, 0.045 if RUN_NOTE else 0.015, 1, 0.94))
    fig.savefig(folder / f"{name}.png", dpi=180)
    plt.close(fig)


def heat(ax, a, labels, div=False, unit=100):
    x = np.asarray(a) * unit
    kw = (
        {
            "cmap": "RdBu_r",
            "vmin": -max(1, np.nanmax(np.abs(x))),
            "vmax": max(1, np.nanmax(np.abs(x))),
        }
        if div
        else {"cmap": "Blues", "vmin": 0, "vmax": 100}
    )
    im = ax.imshow(x, **kw)
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if np.isfinite(x[i, j]):
                ax.text(
                    j,
                    i,
                    f"{x[i, j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white"
                    if (abs(x[i, j]) > 70 if not div else abs(x[i, j]) > 0.7 * kw["vmax"])
                    else "#202020",
                )
    ax.set_xlabel("Target")
    ax.set_ylabel("Source")
    return im


def expand(metrics):
    base = metrics.query('method == "source_only"')
    direct = metrics[
        metrics.method.isin(
            ["full_ft", "partial_ft", "full_ft_aug", "adabn", "tent", "dann", "source_aug"]
        )
    ][["group", "source", "target"]].drop_duplicates()
    rows = []
    for _, p in direct.iterrows():
        g, s, u = p
        a = metrics[
            (metrics.group == g)
            & (metrics.source == s)
            & (metrics.target == u)
            & (~metrics.method.isin(["single_matched"]))
        ].copy()
        scratch = metrics[
            (metrics.group == g) & (metrics.target == u) & (metrics.method == "scratch")
        ].copy()
        scratch["source"] = s
        multi = metrics[
            (metrics.group == g)
            & (metrics.target == u)
            & (metrics.method.isin(["multi_full", "multi_matched"]))
        ].copy()
        multi["source"] = s
        a = pd.concat([a, scratch, multi], ignore_index=True)
        z = base[(base.group == g) & (base.source == s) & (base.target == u)][
            ["seed", "acc"]
        ].rename(columns={"acc": "zero_acc"})
        o = base[(base.group == g) & (base.source == u) & (base.target == u)][
            ["seed", "acc"]
        ].rename(columns={"acc": "oracle_acc"})
        ss = base[(base.group == g) & (base.source == s) & (base.target == s)][
            ["seed", "acc"]
        ].rename(columns={"acc": "source_acc"})
        a = a.merge(z, on="seed").merge(o, on="seed").merge(ss, on="seed")
        a["gain"] = a.acc - a.zero_acc
        a["target_gap_unstable"] = (a.oracle_acc - a.zero_acc) < 0.01
        a["source_gap_unstable"] = (a.source_acc - a.zero_acc) < 0.01
        a["rho_target"] = a.gain / (a.oracle_acc - a.zero_acc).where(~a.target_gap_unstable)
        a["rho_source"] = a.gain / (a.source_acc - a.zero_acc).where(~a.source_gap_unstable)
        rows.append(a)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def line(ax, d, metric, methods, zero=False):
    for m in methods:
        q = d[d.method == m].copy()
        if zero and m != "scratch" and len(q):
            b = d[d.method == "source_only"].copy()
            b["method"] = m
            q = pd.concat([q, b], ignore_index=True)
        if not len(q) or metric not in q:
            continue
        s = q.groupby("k")[metric].agg(["mean", "std", "count"]).sort_index()
        s = s[s["count"] > 0]
        if not len(s):
            continue
        ax.errorbar(
            s.index,
            s["mean"] * 100,
            yerr=s["std"].fillna(0) * 100,
            marker="o",
            capsize=3,
            lw=1.6,
            label=NAMES[m],
            color=COLORS[m],
        )
    ax.set_xscale("symlog", linthresh=1)
    ks = sorted(d.k.unique())
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("Labeled target images / class")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="best")
    else:
        ax.text(
            0.5,
            0.5,
            "No defined values",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="gray",
        )


def paired_table(df):
    methods = [("full_ft", "scratch"), ("partial_ft", "full_ft"), ("full_ft_aug", "full_ft")]
    rows = []
    for (g, s, u, k), d in df[df.k > 0].groupby(["group", "source", "target", "k"]):
        for a, b in methods:
            v = d[d.method == a][["seed", "acc"]].merge(
                d[d.method == b][["seed", "acc"]], on="seed", suffixes=("_a", "_b")
            )
            delta = v.acc_a - v.acc_b
            n = len(delta)
            if n == 0:
                continue
            mean = delta.mean()
            std = delta.std()
            margin = t.ppf(0.975, n - 1) * std / np.sqrt(n) if n > 1 else np.nan
            rows.append(
                dict(
                    group=g,
                    source=s,
                    target=u,
                    k=k,
                    comparison=f"{a} - {b}",
                    n=n,
                    mean_pp=mean * 100,
                    sd_pp=std * 100,
                    ci95_low_pp=(mean - margin) * 100,
                    ci95_high_pp=(mean + margin) * 100,
                )
            )
    return pd.DataFrame(rows)


def main():
    global RUN_NOTE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="results/full")
    args = p.parse_args()
    root = Path(args.results)
    out = root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    d = get(root / "metrics.csv")
    cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if d.empty:
        raise SystemExit("No metrics.csv — run experiments first")
    status = (
        json.loads((root / "status.json").read_text(encoding="utf-8"))
        if (root / "status.json").exists()
        else {}
    )
    if status.get("state") in ("partial", "failed", "running", "superseded"):
        RUN_NOTE = "INCOMPLETE RUN - MEASURED JOBS ONLY"
    base = d[d.method == "source_only"]
    pair = expand(d)
    few = ["scratch", "full_ft", "partial_ft", "full_ft_aug"]
    zero = [
        "source_only",
        "source_aug",
        "multi_full",
        "multi_matched",
        "adabn",
        "tent",
        "erm_matched",
        "bn_control",
        "dann",
        "dann_pretrained",
    ]
    d.groupby(["group", "method", "source", "target", "k"])[
        ["acc", "balanced_acc", "loss", "entropy"]
    ].agg(["mean", "std", "count"]).to_csv(root / "summary.csv")
    if not pair.empty:
        pair.to_csv(root / "pair_metrics.csv", index=False)
        paired_table(pair).to_csv(root / "paired_comparisons.csv", index=False)
        # Minimum observed budget, never interpolate. Unreached stays explicit.
        thresholds = []
        for (g, s, u, m), q in pair.groupby(["group", "source", "target", "method"]):
            if m == "source_only":
                continue
            q = q[["k", "rho_target"]].dropna()
            if len(q) and m.startswith(("full_ft", "partial_ft")):
                q = pd.concat([q, pd.DataFrame({"k": [0], "rho_target": [0.0]})])
            for cutoff in [0.5, 0.8, 0.9]:
                means = q.groupby("k").rho_target.mean()
                hit = means[means >= cutoff]
                thresholds.append(
                    {
                        "group": g,
                        "source": s,
                        "target": u,
                        "method": m,
                        "threshold": cutoff,
                        "min_observed_k": int(hit.index.min()) if len(hit) else None,
                        "min_observed_total_labels": int(hit.index.min())
                        * (10 if g == "digits" else 7)
                        if len(hit)
                        else None,
                        "status": "reached"
                        if len(hit)
                        else "not reached among evaluated budgets"
                        if len(means)
                        else "undefined (gap below 1 percentage point)",
                    }
                )
        pd.DataFrame(thresholds).to_csv(root / "label_budget.csv", index=False)
    for g, labels in DOM.items():
        b = base[base.group == g]
        dd = d[d.group == g]
        pp = pair[pair.group == g] if not pair.empty else pd.DataFrame()
        if b.empty:
            continue
        folder = out / g
        folder.mkdir(exist_ok=True)
        A = b.pivot_table(index="source", columns="target", values="acc").reindex(
            index=labels, columns=labels
        )
        A.to_csv(root / f"accuracy_matrix_{g}.csv")
        B = A.to_numpy()
        drop = np.diag(B)[:, None] - B
        gap = np.diag(B)[None, :] - B
        for name, mat, ttl, div in [
            ("accuracy", B, "Cross-domain accuracy (%)", False),
            ("asymmetry", B - B.T, "Transfer asymmetry (percentage points)", True),
            ("source_drop", drop, "Drop relative to source accuracy (pp)", True),
            ("target_gap", gap, "Gap to target-supervised baseline (pp)", True),
        ]:
            fig, ax = plt.subplots(figsize=(6, 4.6))
            im = heat(ax, mat, labels, div)
            fig.colorbar(im, ax=ax, shrink=0.8)
            save(fig, folder, name, f"{g.upper()} | {ttl}")
        pd.DataFrame(drop, index=labels, columns=labels).to_csv(root / f"source_drop_{g}.csv")
        pd.DataFrame(gap, index=labels, columns=labels).to_csv(root / f"target_gap_{g}.csv")
        pd.DataFrame(B - B.T, index=labels, columns=labels).to_csv(root / f"asymmetry_{g}.csv")
        distances = get(root / f"distances_{g}.csv")
        if not distances.empty:
            drops = pd.DataFrame(
                [
                    {"source": a, "target": u, "gap": gap[i, j]}
                    for i, a in enumerate(labels)
                    for j, u in enumerate(labels)
                    if i != j
                ]
            )
            q = distances.merge(drops)
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            stat = []
            for ax, x in zip(axs, ["mmd2", "coral"]):
                r, pv = spearmanr(q[x], q.gap)
                stat.append({"distance": x, "spearman_r": r, "p_naive_descriptive_only": pv})
                ax.scatter(q[x], q.gap * 100, s=30)
                ax.set_xlabel(x.upper())
                ax.set_ylabel("Target gap (pp)")
                ax.set_title(f"Spearman r = {r:.2f}")
                ax.axhline(0, color="gray", lw=0.8)
            pd.DataFrame(stat).to_csv(root / f"distance_correlations_{g}.csv", index=False)
            save(fig, folder, "distance_gap", f"{g.upper()} | Domain distance vs transfer gap")
        if not pp.empty:
            for (s, u), q in pp.groupby(["source", "target"]):
                sub = folder / f"{s}_to_{u}"
                sub.mkdir(exist_ok=True)
                fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
                line(axs[0], q, "acc", few, True)
                axs[0].set_ylabel("Target accuracy (%)")
                axs[0].set_ylim(0, 103)
                axs[0].axhline(
                    q.zero_acc.mean() * 100, color="#6b7280", ls=":", label="Source only"
                )
                axs[0].axhline(
                    q.oracle_acc.mean() * 100, color="#333333", ls="--", label="Target supervised"
                )
                axs[0].legend(fontsize=8)
                line(axs[1], q, "rho_target", few, True)
                axs[1].set_ylabel("Recovered target gap (%)")
                axs[1].axhline(100, color="gray", ls="--", lw=1)
                save(fig, sub, "learning_and_recovery", f"{g.upper()} | {s} → {u}")
                fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
                line(axs[0], q, "overfit_gap", few)
                axs[0].set_ylabel("Train − test accuracy (pp)")
                line(axs[1], q, "balanced_acc", few, True)
                axs[1].set_ylabel("Balanced accuracy (%)")
                save(
                    fig, sub, "overfitting_and_balanced", f"{s} → {u} | Generalization diagnostics"
                )
                z = q[q.method.isin(zero)]
                if len(z):
                    st = (
                        z.groupby("method")
                        .acc.agg(["mean", "std"])
                        .reindex([m for m in zero if m in z.method.values])
                    )
                    fig, ax = plt.subplots(figsize=(9, 4.6))
                    ax.bar(
                        [NAMES[m] for m in st.index],
                        st["mean"] * 100,
                        yerr=st["std"].fillna(0) * 100,
                        capsize=3,
                        color=[COLORS[m] for m in st.index],
                    )
                    ax.set_ylim(0, 105)
                    ax.set_ylabel("Target accuracy (%)")
                    ax.tick_params(axis="x", rotation=40)
                    ax.text(
                        0.01,
                        0.98,
                        "Target images: DG = none; AdaBN/TENT/BN/DANN = unlabeled train pool",
                        transform=ax.transAxes,
                        va="top",
                        fontsize=8,
                    )
                    save(fig, sub, "zero_label", f"{s} → {u} | No target labels")
                # Recovery relative to source accuracy and absolute adaptation gain.
                fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
                line(axs[0], q, "rho_source", few, True)
                axs[0].set_ylabel("Recovered original source drop (%)")
                line(axs[1], q, "gain", few, True)
                axs[1].set_ylabel("Accuracy gain over source-only (pp)")
                save(
                    fig,
                    sub,
                    "source_recovery_and_gain",
                    f"{s} → {u} | Alternative recovery measures",
                )
                if "train_loss" in q:
                    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
                    for method in few:
                        z = q[q.method == method]
                        for ax, metric, style in [
                            (axs[0], "train_loss", "-"),
                            (axs[1], "loss", "--"),
                        ]:
                            v = z.groupby("k")[metric].agg(["mean", "std"])
                            if len(v):
                                ax.errorbar(
                                    v.index,
                                    v["mean"],
                                    yerr=v["std"].fillna(0),
                                    marker="o",
                                    ls=style,
                                    label=NAMES[method],
                                    color=COLORS[method],
                                    capsize=3,
                                )
                    for ax, title in zip(
                        axs, ["Clean train cross-entropy", "Independent test cross-entropy"]
                    ):
                        ax.set_title(title)
                        ax.set_xlabel("Labeled target images / class")
                        ax.set_xscale("log")
                        ax.legend(fontsize=8)
                    save(fig, sub, "train_test_loss", f"{s} -> {u} | Loss after fixed adaptation")
                # Final confusion matrices at largest available budget, averaged counts over runs.
                jobs = [
                    json.loads(p.read_text(encoding="utf-8"))
                    for p in (root / "jobs").glob(f"{g}__*__*__{u}__*.json")
                ]
                sel = []
                for m in [
                    "source_only",
                    "scratch",
                    "full_ft",
                    "partial_ft",
                    "full_ft_aug",
                    "adabn",
                    "tent",
                    "dann",
                ]:
                    rr = [
                        r
                        for r in jobs
                        if r["method"] == m and r["source"] == ("none" if m == "scratch" else s)
                    ]
                    if rr:
                        k = max(r["k"] for r in rr)
                        c = np.sum([r["confusion"] for r in rr if r["k"] == k], axis=0)
                        sel.append((m, k, c / c.sum(1, keepdims=True)))
                if sel:
                    fig, axs = plt.subplots(2, 4, figsize=(13, 6.5))
                    for ax in axs.flat:
                        ax.set_visible(False)
                    for ax, (m, k, cm) in zip(axs.flat, sel):
                        ax.set_visible(True)
                        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
                        ax.set_title(f"{NAMES[m]} | k={k}", fontsize=9)
                        ax.set_xlabel("Predicted")
                        ax.set_ylabel("True")
                        ax.grid(False)
                    save(fig, sub, "confusion", f"{s} → {u} | Row-normalized confusion matrices")
            # Macro average over selected directed pairs per seed, then between-seed SD.
            q = (
                pp[pp.method.isin(few + ["source_only"])]
                .groupby(["seed", "method", "k"], as_index=False)[
                    ["acc", "rho_target", "overfit_gap"]
                ]
                .mean()
            )
            fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
            line(axs[0], q, "acc", few, True)
            axs[0].set_ylabel("Mean target accuracy (%)")
            line(axs[1], q, "rho_target", few, True)
            axs[1].set_ylabel("Mean recovered gap (%)")
            save(fig, folder, "macro_learning", f"{g.upper()} | Macro-average over evaluated pairs")
        multi = dd[dd.method.isin(["single_matched", "multi_matched", "multi_full"])]
        if not multi.empty:
            # Single matched is averaged over source domains within each seed; no best-source cherry-picking.
            q = multi.groupby(["target", "method", "seed"], as_index=False).acc.mean()
            st = q.groupby(["target", "method"]).acc.mean().unstack()
            fig, ax = plt.subplots(figsize=(8, 4.5))
            st.rename(columns=NAMES).plot.bar(ax=ax, color=[COLORS[c] for c in st.columns])
            ax.set_ylabel("Target accuracy")
            ax.set_ylim(0, 1.05)
            ax.legend(fontsize=8)
            save(
                fig, folder, "multi_source", f"{g.upper()} | Multi-source and size-matched controls"
            )
        # Paired few-shot contrasts with means/std by seed, macro-average over pairs.
        if not pp.empty:
            pairs = []
            for (s, u, k), z in pp[pp.k > 0].groupby(["source", "target", "k"]):
                for a, b in [
                    ("full_ft", "scratch"),
                    ("partial_ft", "full_ft"),
                    ("full_ft_aug", "full_ft"),
                ]:
                    v = z[z.method == a][["seed", "acc"]].merge(
                        z[z.method == b][["seed", "acc"]], on="seed", suffixes=("_a", "_b")
                    )
                    for _, r in v.iterrows():
                        pairs.append(
                            {
                                "seed": r.seed,
                                "k": k,
                                "comparison": f"{NAMES[a]} − {NAMES[b]}",
                                "diff": r.acc_a - r.acc_b,
                            }
                        )
            if pairs:
                ptab = (
                    pd.DataFrame(pairs)
                    .groupby(["seed", "k", "comparison"], as_index=False)["diff"]
                    .mean()
                )
                fig, ax = plt.subplots(figsize=(8, 4.5))
                for name, z in ptab.groupby("comparison"):
                    v = z.groupby("k")["diff"].agg(["mean", "std"])
                    ax.errorbar(
                        v.index,
                        v["mean"] * 100,
                        yerr=v["std"].fillna(0) * 100,
                        marker="o",
                        capsize=3,
                        label=name,
                    )
                ax.axhline(0, color="gray", lw=1)
                ax.set_xscale("log")
                ks = sorted(ptab.k.unique())
                ax.set_xticks(ks, [str(k) for k in ks])
                ax.set_xlabel("Labeled target images / class")
                ax.set_ylabel("Paired accuracy difference (pp)")
                ax.legend(fontsize=8)
                save(fig, folder, "paired_method_contrasts", f"{g.upper()} | Paired comparisons")
        # CKA and BN diagnostics pooled over evaluated pairs (descriptive).
        for fn, metric, xlabel in [
            ("cka", "cka", "Block"),
            ("bn_changes", "mean_rms", "BN layer"),
            ("bn_changes", "std_rms", "BN layer"),
        ]:
            q = get(root / f"{fn}.csv")
            if q.empty:
                continue
            q = q[q.group == g]
            if q.empty:
                continue
            fig, ax = plt.subplots(figsize=(7, 4))
            for m, sub in q.groupby("method"):
                for k, subk in sub.groupby("k"):
                    y = subk.groupby("layer")[metric].mean()
                    ax.plot(y.index, y, marker="o", label=f"{NAMES[m]} | k={k}")
            ax.set_xlabel(xlabel)
            ax.set_ylabel(metric)
            ax.legend(fontsize=8)
            save(fig, folder, f"{metric}", f"{g.upper()} | {metric} by layer")
        q = get(root / "alignment.csv")
        if not q.empty:
            q = q[q.group == g]
            if not q.empty:
                fig, axs = plt.subplots(1, 3, figsize=(11, 4))
                for ax, m in zip(axs, ["mmd2", "coral", "class_mmd"]):
                    for method, z in q.groupby("method"):
                        for number, (_, r) in enumerate(z.iterrows()):
                            ax.plot(
                                [0, 1],
                                [r[m + "_before"], r[m + "_after"]],
                                marker="o",
                                alpha=0.45,
                                color=COLORS[method],
                                label=NAMES[method] if number == 0 else None,
                            )
                    ax.legend(fontsize=7)
                    ax.set_xticks([0, 1], ["Before", "After"])
                    ax.set_ylabel(m)
                save(
                    fig,
                    folder,
                    "dann_alignment",
                    f"{g.upper()} | Feature alignment and matched controls",
                )
        probes = get(root / "domain_probe.csv")
        if not probes.empty:
            probes = probes[probes.group == g]
            if not probes.empty:
                fig, axs = plt.subplots(1, 2, figsize=(10, 4))
                for method, sub in probes.groupby("method"):
                    for ax, metric in zip(axs, ["accuracy", "feature_std"]):
                        values = [sub[metric + "_before"].mean(), sub[metric + "_after"].mean()]
                        ax.plot([0, 1], values, marker="o", label=NAMES[method])
                axs[0].axhline(0.5, ls="--", color="gray")
                axs[0].set_ylabel("Held-out domain probe accuracy")
                axs[1].set_ylabel("Mean feature standard deviation")
                for ax in axs:
                    ax.set_xticks([0, 1], ["Before", "After"])
                    ax.legend(fontsize=8)
                save(
                    fig,
                    folder,
                    "independent_domain_probe",
                    f"{g.upper()} | Fixed-feature held-out probe and collapse check",
                )
        histogram = get(root / "prediction_histograms.csv")
        if not histogram.empty:
            histogram = histogram[
                (histogram.group == g)
                & histogram.method.isin(["source_only", "adabn", "tent", "dann"])
            ]
            if not histogram.empty:
                for (src, tgt), sub in histogram[histogram.source != histogram.target].groupby(
                    ["source", "target"]
                ):
                    fig, ax = plt.subplots(figsize=(8, 4))
                    for method, z in sub.groupby("method"):
                        v = z.groupby("class").fraction.mean()
                        ax.plot(v.index, v, marker="o", label=NAMES[method])
                    ax.set_xlabel("Predicted class")
                    ax.set_ylabel("Fraction of test predictions")
                    ax.legend(fontsize=8)
                    dest = folder / f"{src}_to_{tgt}"
                    dest.mkdir(exist_ok=True)
                    save(
                        fig,
                        dest,
                        "prediction_histogram",
                        f"{src} -> {tgt} | Prediction collapse diagnostic",
                    )
        changes = get(root / "weight_changes.csv")
        if not changes.empty:
            changes = changes[changes.group == g]
            if not changes.empty:
                fig, ax = plt.subplots(figsize=(10, 4))
                for (method, k), z in changes.groupby(["method", "k"]):
                    v = z.groupby("layer").relative_l2.mean()
                    ax.plot(v.index, v, marker="o", label=f"{NAMES[method]} | k={k}")
                ax.set_ylabel("Relative L2 weight change")
                ax.tick_params(axis="x", rotation=30)
                ax.legend(fontsize=7)
                save(fig, folder, "weight_changes", f"{g.upper()} | Relative parameter changes")
        # TENT: confidence/entropy and accuracy change by pair and seed.
        if not pp.empty:
            q = pp[pp.method == "tent"]
            if not q.empty:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.scatter(q.zero_acc * 100, q.gain * 100)
                ax.axhline(0, color="gray", lw=1)
                ax.set_xlabel("Initial target accuracy (%)")
                ax.set_ylabel("TENT gain (pp)")
                save(fig, folder, "tent_gain", f"{g.upper()} | TENT gain vs initial quality")
                q = q.merge(
                    pp[pp.method == "source_only"][
                        ["source", "target", "seed", "entropy", "wrong_confidence"]
                    ],
                    on=["source", "target", "seed"],
                    suffixes=("_after", "_before"),
                )
                fig, axs = plt.subplots(1, 2, figsize=(9, 4))
                for ax, metric in zip(axs, ["entropy", "wrong_confidence"]):
                    for _, r in q.iterrows():
                        ax.plot(
                            [0, 1],
                            [r[metric + "_before"], r[metric + "_after"]],
                            marker="o",
                            alpha=0.6,
                        )
                    ax.set_xticks([0, 1], ["Before", "After"])
                    ax.set_ylabel(metric)
                save(
                    fig,
                    folder,
                    "tent_confidence",
                    f"{g.upper()} | TENT uncertainty and wrong-answer confidence",
                )
        hist = get(root / "history.csv")
        if not hist.empty and "train_loss" in hist:
            hist = hist[(hist.group == g) & (hist.method == "source_only")]
            fig, ax = plt.subplots(figsize=(7, 4))
            for s, z in hist.groupby("source"):
                q = z.groupby("step").train_loss.mean()
                ax.plot(q.index, q, label=s)
            if "val_loss" in hist:
                for source, z in hist.groupby("source"):
                    q = z.groupby("step").val_loss.mean()
                    ax.plot(q.index, q, ls="--", label=source + " val")
            ax.set_xlabel("Optimization step")
            ax.set_ylabel("Train / source-val cross-entropy")
            ax.legend()
            save(fig, folder, "source_learning", f"{g.upper()} | Source training curves")
        # PCA: fit one projection jointly to before/after feature vectors; colors=class, markers=domain.
        for pth in sorted((root / "embeddings").glob(f"{g}__*.npz")):
            z = np.load(pth)
            chunks = [
                z[n] for n in ("source_before", "target_before", "source_after", "target_after")
            ]
            n = [len(x) for x in chunks]
            coords = np.split(
                PCA(n_components=2).fit_transform(np.concatenate(chunks)), np.cumsum(n)[:-1]
            )
            fig, axs = plt.subplots(1, 2, figsize=(10, 4.5))
            method = pth.stem.split("__")[1]
            method_name = NAMES.get(method, method)
            for ax, (a, b), label in zip(
                axs,
                [(coords[0], coords[1]), (coords[2], coords[3])],
                ["Before " + method_name, "After " + method_name],
            ):
                ax.scatter(
                    a[:, 0],
                    a[:, 1],
                    c=z["ys"],
                    cmap="tab10",
                    vmin=0,
                    vmax=9,
                    marker="o",
                    s=18,
                    alpha=0.7,
                    label="Source",
                )
                ax.scatter(
                    b[:, 0],
                    b[:, 1],
                    c=z["yt"],
                    cmap="tab10",
                    vmin=0,
                    vmax=9,
                    marker="x",
                    s=22,
                    alpha=0.7,
                    label="Target",
                )
                ax.set_title(label)
                ax.set_xlabel("PC1")
                ax.set_ylabel("PC2")
                ax.legend()
            save(
                fig,
                folder,
                "pca_" + pth.stem,
                f"{g.upper()} | Features: class color, domain marker",
            )
    print("Figures:", len(list(out.rglob("*.png"))), "in", out)


if __name__ == "__main__":
    main()

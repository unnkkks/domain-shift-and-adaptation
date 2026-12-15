"""Post-hoc MMD/CORAL for a completed run, using one shared fixed random encoder."""

from pathlib import Path
import argparse
import json
import itertools
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from da.data import prepare, loader, sample_indices, stable_seed, DOMAINS, CLASSES
from da.models import model
from da.train import seed_all
from da.diagnostics import distance, median_bandwidth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    a = p.parse_args()
    out = Path(a.results)
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    group = cfg["groups"][0]
    domains = DOMAINS[group]
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = prepare(group, {**cfg, "workers": 0})
    k = min(
        cfg["feature_per_class"],
        min(
            int(np.bincount(data[d]["test"].labels, minlength=CLASSES[group]).min())
            for d in domains
        ),
    )
    seed_all(cfg["split_seed"])
    net = model(group, cfg, initial=False).to(device).eval()
    z = {}
    samples = []
    saved = {}
    manifest = pd.read_csv(out / f"manifest_{group}.csv", low_memory=False)
    for domain in domains:
        raw = data[domain]["test"]
        idx = sample_indices(
            raw.labels, k, stable_seed(cfg["split_seed"], domain, "features"), False
        )
        parts = []
        labels = []
        with torch.no_grad():
            for x, y in loader(raw, group, {**cfg, "workers": 0}, indices=idx):
                parts.append(net.features(x.to(device)).cpu().numpy())
                labels.append(y.numpy())
        z[domain] = np.concatenate(parts).astype(np.float64)
        labels = np.concatenate(labels)
        assert (np.bincount(labels, minlength=CLASSES[group]) == k).all()
        m = (
            manifest[(manifest.domain == domain) & (manifest.split == "test")]
            .set_index("index")
            .loc[idx]
        )
        assert np.array_equal(m.label.to_numpy(), labels)
        for i, r in zip(idx, m.itertuples()):
            samples.append(
                {"domain": domain, "test_index": int(i), "id": r.id, "label": int(r.label)}
            )
        saved[domain + "_features"] = z[domain]
        saved[domain + "_test_indices"] = idx
        saved[domain + "_labels"] = labels
    pd.DataFrame(samples).to_csv(out / f"diagnostic_samples_{group}.csv", index=False)
    np.savez_compressed(out / f"diagnostic_features_{group}.npz", **saved)
    bw = median_bandwidth(np.concatenate(list(z.values())))
    dists = []
    for s, t in itertools.combinations(domains, 2):
        v = distance(z[s], z[t], bw)
        dim = z[s].shape[1]
        explicit = np.sum((np.cov(z[s], rowvar=False) - np.cov(z[t], rowvar=False)) ** 2) / (
            4 * dim**2
        )
        assert np.isclose(explicit, v["coral"], rtol=1e-8, atol=1e-12)
        dists.append({"source": s, "target": t, **v, "bandwidth2": bw})
    directed = [
        dict(r, source=s, target=t)
        for r in dists
        for s, t in [(r["source"], r["target"]), (r["target"], r["source"])]
    ]
    pd.DataFrame(directed).to_csv(out / f"distances_{group}.csv", index=False)
    base = pd.DataFrame(
        [
            json.loads(f.read_text(encoding="utf-8"))
            for f in (out / "jobs").glob(f"{group}__source_only__*.json")
        ]
    )
    gaps = []
    for seed in cfg["seeds"]:
        b = base[base.seed == seed]
        assert len(b) == 16
        A = b.pivot(index="source", columns="target", values="acc")
        for r in dists:
            s, t = r["source"], r["target"]
            gap = 100 * ((A.loc[t, t] - A.loc[s, t]) + (A.loc[s, s] - A.loc[t, s])) / 2
            gaps.append({**r, "seed": seed, "mean_bidirectional_gap_pp": gap})
    frame = pd.DataFrame(gaps)
    frame.to_csv(out / f"domain_distance_gap_{group}.csv", index=False)
    average = frame.groupby(["source", "target"], as_index=False)[
        ["mmd2", "coral", "mean_bidirectional_gap_pp"]
    ].mean()
    correlations = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, metric in zip(axes, ["mmd2", "coral"]):
        rho = float(spearmanr(average[metric], average.mean_bidirectional_gap_pp).statistic)
        correlations.append(
            {
                "metric": metric,
                "spearman_rho": rho,
                "n_unordered_pairs": 6,
                "interpretation": "Descriptive; dependent domain pairs; not evidence of causality or statistical significance.",
            }
        )
        ax.scatter(average[metric], average.mean_bidirectional_gap_pp)
        for r in average.itertuples():
            ax.annotate(
                r.source + " / " + r.target,
                (getattr(r, metric), r.mean_bidirectional_gap_pp),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
            )
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
        ax.set_xlabel(metric)
        ax.set_ylabel("Mean bidirectional target gap (pp)")
        ax.set_title(f"Spearman rho={rho:.3f}; 6 pairs")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    folder = out / "plots" / group
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / "distance_gap_unordered.png", dpi=180)
    plt.close(fig)
    pd.DataFrame(correlations).to_csv(
        out / f"distance_correlations_unordered_{group}.csv", index=False
    )
    protocol = {
        "group": group,
        "encoder": "One common randomly initialized encoder; eval; no training",
        "encoder_seed": cfg["split_seed"],
        "n_per_class": k,
        "n_per_domain": k * CLASSES[group],
        "feature_dim": int(next(iter(z.values())).shape[1]),
        "bandwidth2": bw,
        "sampling": "Equal class counts; fixed held-out-test subset; post-hoc diagnostics only",
        "mmd": "Biased RBF MMD squared; one pooled median bandwidth",
        "coral": "Squared Frobenius covariance difference / (4*d*d); covariance ddof=1",
        "gap": "Gij=Ajj-Aij; mean of both directions per unordered pair",
        "n_pairs": 6,
        "correlations": correlations,
        "limitations": [
            "Six pairs share domains and are dependent.",
            "A random encoder is an exploratory proxy, not learned semantic features.",
            "No causal or significance claims.",
        ],
    }
    (out / f"diagnostic_protocol_{group}.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(json.dumps(protocol))


if __name__ == "__main__":
    main()

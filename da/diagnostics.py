import numpy as np
import torch
from scipy.spatial.distance import cdist
from .train import bn_layers


def features(m, dl, device):
    m.eval()
    z = []
    ys = []
    reps = []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            z.append(m.features(x).cpu().numpy())
            ys.append(y.numpy())
            rr = m.representations(x)
            if not reps:
                reps = [[] for _ in rr]
            for i, r in enumerate(rr):
                reps[i].append(r.cpu().numpy())
    return np.concatenate(z), np.concatenate(ys), [np.concatenate(r) for r in reps]


def median_bandwidth(z):
    zz = cdist(z, z, "sqeuclidean")
    positive = zz[zz > 0]
    return float(np.median(positive)) if len(positive) else 1.0


def distance(a, b, bandwidth2=None):
    # CORAL loss via Gram matrices (no 2048x2048 covariance materialization).
    ac = a - a.mean(0)
    bc = b - b.mean(0)
    na, nb = max(1, len(a) - 1), max(1, len(b) - 1)
    d = a.shape[1]
    coral = (
        np.sum((ac @ ac.T) ** 2) / na**2
        + np.sum((bc @ bc.T) ** 2) / nb**2
        - 2 * np.sum((ac @ bc.T) ** 2) / (na * nb)
    ) / (4 * d * d)
    aa = cdist(a, a, "sqeuclidean")
    bb = cdist(b, b, "sqeuclidean")
    ab = cdist(a, b, "sqeuclidean")
    scale = median_bandwidth(np.concatenate([a, b])) if bandwidth2 is None else bandwidth2
    mmd = (
        np.exp(-aa / (2 * scale)).mean()
        + np.exp(-bb / (2 * scale)).mean()
        - 2 * np.exp(-ab / (2 * scale)).mean()
    )
    return {"mmd2": max(0.0, float(mmd)), "coral": max(0.0, float(coral))}


def cka(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    ga = a @ a.T
    gb = b @ b.T
    den = np.linalg.norm(ga) * np.linalg.norm(gb)
    return float((ga * gb).sum() / den) if den > 0 else None


def bn_changes(before, after):
    out = []
    for i, (a, b) in enumerate(zip(bn_layers(before), bn_layers(after))):
        out.append(
            {
                "layer": i,
                "mean_rms": float((a.running_mean - b.running_mean).square().mean().sqrt().cpu()),
                "std_rms": float(
                    (a.running_var.sqrt() - b.running_var.sqrt()).square().mean().sqrt().cpu()
                ),
            }
        )
    return out


def domain_probe(a, b, seed=2026):
    """Post-hoc domain discrimination: fresh probe, disjoint balanced held-out IDs."""
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression

    n = min(len(a), len(b))
    if n < 4:
        return {"accuracy": None, "n_train": 0, "n_test": 0}
    rng = np.random.default_rng(seed)
    z = np.concatenate([a[rng.permutation(len(a))[:n]], b[rng.permutation(len(b))[:n]]])
    y = np.repeat([0, 1], n)
    train, test = train_test_split(np.arange(2 * n), test_size=0.3, random_state=seed, stratify=y)
    probe = make_pipeline(
        StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    )
    probe.fit(z[train], y[train])
    return {
        "accuracy": float(probe.score(z[test], y[test])),
        "n_train": len(train),
        "n_test": len(test),
        "feature_std": float(z.std(0).mean()),
    }


def weight_changes(before, after):
    groups = {}
    old = dict(before.named_parameters())
    for name, p in after.named_parameters():
        group = ".".join(name.split(".")[:2]) if name.startswith("blocks.") else name.split(".")[0]
        num, den = groups.get(group, (0.0, 0.0))
        groups[group] = (
            num + float((p.detach() - old[name].detach()).square().sum()),
            den + float(old[name].detach().square().sum()),
        )
    return [
        {"layer": name, "relative_l2": float(np.sqrt(a) / (np.sqrt(b) + 1e-12))}
        for name, (a, b) in groups.items()
    ]

"""Dataset preparation; shared MNIST/MNIST-M split, fixed held-out tests."""

from pathlib import Path
import tarfile
import urllib.request
import json
import hashlib
import os
import socket
import numpy as np
from PIL import Image
import torch
from torch.utils.data import (
    Dataset,
    Subset,
    ConcatDataset,
    DataLoader,
    WeightedRandomSampler,
)
from torchvision import datasets, transforms as T

DOMAINS = {
    "digits": ["mnist", "mnist_m", "usps", "svhn"],
    "pacs": ["photo", "art_painting", "cartoon", "sketch"],
}
CLASSES = {"digits": 10, "pacs": 7}
BSDS = "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
PACS_CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:4], "little")


class Raw(Dataset):
    def __init__(self, base, labels, indices=None):
        self.base = base
        self.indices = np.arange(len(labels)) if indices is None else np.asarray(indices)
        self.labels = np.asarray(labels, dtype=int)[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, _ = self.base[int(self.indices[i])]
        return x.convert("RGB") if isinstance(x, Image.Image) else Image.fromarray(
            np.asarray(x)
        ).convert("RGB"), int(self.labels[i])


class ArrayImages(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.labels = np.asarray(y, dtype=int)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return Image.fromarray(self.x[i]), int(self.labels[i])


class PathImages(Dataset):
    def __init__(self, paths, labels):
        self.paths = paths
        self.labels = np.asarray(labels, dtype=int)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return im.convert("RGB"), int(self.labels[i])


class View(Dataset):
    def __init__(self, raw, transform, indices=None, hide=False):
        self.raw = raw
        self.transform = transform
        self.hide = hide
        self.indices = np.arange(len(raw)) if indices is None else np.asarray(indices, dtype=int)
        self.labels = np.asarray(raw.labels)[self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.raw[int(self.indices[i])]
        return self.transform(x), (-1 if self.hide else y)


def transform(group, cfg, strong=False):
    size = 32 if group == "digits" else cfg["pacs_size"]
    ops = [T.Resize((size, size))]
    if strong:
        if group == "digits":
            ops += [
                T.RandomAffine(15, translate=(0.1, 0.1), scale=(0.85, 1.15), fill=0),
                T.RandomApply([T.ColorJitter(0.25, 0.25)], p=0.8),
            ]
        else:
            ops += [
                T.RandomResizedCrop(size, scale=(0.7, 1.0)),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15),
                T.ColorJitter(0.3, 0.3, 0.3, 0.06),
            ]
    ops += [T.ToTensor()]
    if strong and group == "digits":
        ops += [Noise()]
    if strong and group == "pacs":
        ops += [T.RandomErasing(p=0.25, scale=(0.02, 0.1))]
    if group == "pacs" and cfg["pacs_imagenet"]:
        ops += [T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    else:
        ops += [T.Normalize([0.5] * 3, [0.5] * 3)]
    return T.Compose(ops)


class Noise:
    def __call__(self, x):
        return (x + torch.randn_like(x) * 0.04).clamp(0, 1)


def split_indices(labels, seed, test_frac=0.0, val_frac=0.1):
    r = np.random.default_rng(seed)
    tr = []
    va = []
    te = []
    for c in np.unique(labels):
        ix = r.permutation(np.flatnonzero(labels == c))
        n = len(ix)
        nt = max(1, int(round(n * test_frac))) if test_frac else 0
        nv = max(1, int(round(n * val_frac))) if val_frac else 0
        if nt + nv >= n:
            raise ValueError(f"not enough examples of class {c}")
        te.extend(ix[:nt])
        va.extend(ix[nt : nt + nv])
        tr.extend(ix[nt + nv :])
    return [np.asarray(sorted(x), dtype=int) for x in (tr, va, te)]


def sample_indices(labels, k, seed, strict=True):
    r = np.random.default_rng(seed)
    result = []
    for c in np.unique(labels):
        ix = r.permutation(np.flatnonzero(labels == c))
        if strict and len(ix) < k:
            raise ValueError(f"class {c}: {len(ix)} available, requested {k}")
        result.extend(ix[:k])
    return np.asarray(result, dtype=int)


def limit_raw(raw, k, seed):
    return raw if k is None else Raw(raw, raw.labels, sample_indices(raw.labels, k, seed, False))


def get_backgrounds(root):
    root = Path(root)
    dest = root / "bsds500_images"
    dest.mkdir(parents=True, exist_ok=True)
    # Optional manually extracted BSDS500: data/BSR/BSDS500/data/images/{train,val,test}.
    candidates = [dest, root / "BSR" / "BSDS500" / "data" / "images"]
    for p in candidates:
        if all(list((p / s).glob("*.jpg")) for s in ("train", "val", "test")):
            return p
    archive = root / "BSR_bsds500.tgz"
    if not archive.exists():
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(BSDS, tmp)
        tmp.replace(archive)
    with tarfile.open(archive, "r:gz") as f:
        for member in f:
            parts = Path(member.name).parts
            if (
                member.isfile()
                and "images" in parts
                and parts[-2] in ("train", "val", "test")
                and parts[-1].lower().endswith(".jpg")
            ):
                target = dest / parts[-2] / parts[-1]
                target.parent.mkdir(exist_ok=True)
                with f.extractfile(member) as src:
                    target.write_bytes(src.read())
    if not all(list((dest / s).glob("*.jpg")) for s in ("train", "val", "test")):
        raise RuntimeError("BSDS500: missing image splits")
    return dest


def mnist_m(root, mnist, split, seed):
    path = Path(root) / f"mnist_m_{split}_{seed}.npz"
    valid = False
    if path.exists():
        with np.load(path) as cached:
            valid = (
                all(k in cached for k in ("x", "y", "background_ids", "crop_xy", "schema"))
                and int(cached["schema"]) == 2
                and len(cached["y"]) == len(mnist)
                and np.array_equal(cached["y"], np.asarray(mnist.targets))
            )
    if not valid:
        bg = get_backgrounds(root)
        folders = ["train", "val"] if split == "train" else ["test"]
        paths = [p for s in folders for p in sorted((bg / s).glob("*.jpg"))]
        images = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
        background_ids = []
        crop_xy = []
        r = np.random.default_rng(seed)
        x = np.empty((len(mnist), 28, 28, 3), dtype=np.uint8)
        for i, digit in enumerate(mnist.data.numpy()):
            bi = int(r.integers(len(images)))
            b = images[bi]
            h, w = b.shape[:2]
            u = int(r.integers(h - 27))
            v = int(r.integers(w - 27))
            background_ids.append(str(paths[bi].relative_to(bg)).replace(chr(92), "/"))
            crop_xy.append([v, u])
            # Ganin-style absolute difference with binary digit mask (0/255).
            mask = (digit > 0).astype(np.int16) * 255
            x[i] = np.abs(b[u : u + 28, v : v + 28].astype(np.int16) - mask[..., None]).astype(
                np.uint8
            )
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            x=x,
            y=np.asarray(mnist.targets),
            background_ids=np.asarray(background_ids),
            crop_xy=np.asarray(crop_xy),
            schema=2,
        )
        tmp.replace(path)
    with np.load(path) as a:
        result = ArrayImages(a["x"], a["y"])
        result.background_ids = a["background_ids"].copy()
        result.crop_xy = a["crop_xy"].copy()
    return result


def real_digits(root, seed):
    mtr = datasets.MNIST(root, train=True, download=True)
    mte = datasets.MNIST(root, train=False, download=True)
    out = {}
    for d, train, test in [
        ("mnist", mtr, mte),
        (
            "mnist_m",
            mnist_m(root, mtr, "train", seed),
            mnist_m(root, mte, "test", seed + 1),
        ),
        (
            "usps",
            datasets.USPS(root, train=True, download=True),
            datasets.USPS(root, train=False, download=True),
        ),
        (
            "svhn",
            datasets.SVHN(root, split="train", download=True),
            datasets.SVHN(root, split="test", download=True),
        ),
    ]:
        y = np.asarray(train.targets if hasattr(train, "targets") else train.labels, dtype=int)
        z = np.asarray(test.targets if hasattr(test, "targets") else test.labels, dtype=int)
        tr, va, _ = split_indices(y, stable_seed(seed, "mnist" if d == "mnist_m" else d))
        out[d] = {
            "train": Raw(train, y, tr),
            "val": Raw(train, y, va),
            "test": Raw(test, z),
        }
    return out


def real_pacs(root, seed):
    root = Path(root)
    manual = root / "pacs"
    revision = "394113073258ead631f617d2e13bb377c0715c4b"
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    complete_manual = all(
        all(
            any(p.suffix.lower() in valid_ext for p in (manual / d / c).glob("*"))
            for c in PACS_CLASSES
        )
        for d in DOMAINS["pacs"]
    )
    has_manual = manual.exists() and any(p.is_file() for p in manual.rglob("*"))
    if has_manual and not complete_manual:
        raise ValueError(
            "Incomplete manual PACS in data/pacs. Complete all domain/class folders; HF cache uses a separate directory."
        )
    local = manual if complete_manual else root / ("pacs_hf_" + revision[:12])
    local.mkdir(parents=True, exist_ok=True)
    marker = local / ".hf_complete"
    if not complete_manual:
        if not marker.exists():
            from datasets import load_dataset

            ds = load_dataset(
                "flwrlabs/pacs",
                split="train",
                revision=revision,
                cache_dir=str(root / "hf_cache"),
            )
            names = ds.features["label"].names
            expected = []
            for i, row in enumerate(ds):
                d = row["domain"].lower().replace(" ", "_")
                c = names[int(row["label"])].lower()
                if d not in DOMAINS["pacs"] or c not in PACS_CLASSES:
                    raise ValueError((d, c, names))
                folder = local / d / c
                folder.mkdir(parents=True, exist_ok=True)
                p = folder / f"hf_{i:05d}.jpg"
                if not p.exists():
                    tmp = p.with_suffix(".tmp.jpg")
                    row["image"].convert("RGB").save(tmp, quality=95)
                    tmp.replace(p)
                expected.append(str(p.relative_to(local)).replace(chr(92), "/"))
            tmp = marker.with_suffix(".tmp")
            tmp.write_text(json.dumps({"revision": revision, "files": expected}), encoding="utf-8")
            tmp.replace(marker)
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if meta["revision"] != revision or any(not (local / f).is_file() for f in meta["files"]):
            raise ValueError(
                "PACS cache incomplete or revision changed: repair cache before training"
            )
    out = {}
    for d in DOMAINS["pacs"]:
        paths = []
        labels = []
        for j, c in enumerate(PACS_CLASSES):
            pp = sorted(
                p
                for p in (local / d / c).glob("*")
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
            )
            paths.extend(pp)
            labels.extend([j] * len(pp))
        base = PathImages(paths, labels)
        tr, va, te = split_indices(base.labels, stable_seed(seed, d), 0.2, 0.1)
        out[d] = {
            s: Raw(base, base.labels, ix) for s, ix in zip(("train", "val", "test"), (tr, va, te))
        }
    return out


def prepare(group, cfg):
    root = Path(cfg["data_root"])
    root.mkdir(parents=True, exist_ok=True)
    seed = cfg["split_seed"]
    socket.setdefaulttimeout(60)
    if os.name == "nt":
        import truststore

        truststore.inject_into_ssl()
    data = real_digits(root, seed) if group == "digits" else real_pacs(root, seed)
    for d, splits in data.items():
        for s, raw in splits.items():
            if set(np.unique(raw.labels)) != set(range(CLASSES[group])):
                raise ValueError(f"missing classes {group}/{d}/{s}")
            k = (
                cfg.get("max_train_per_class")
                if s == "train"
                else cfg.get("max_test_per_class")
                if s == "test"
                else None
            )
            splits[s] = limit_raw(raw, k, stable_seed(seed, d, s))
    return data


def loader(
    raw,
    group,
    cfg,
    seed=0,
    train=False,
    strong=False,
    indices=None,
    hide=False,
    batch=None,
    full_batch=False,
):
    ds = View(raw, transform(group, cfg, strong), indices, hide)
    return make_loader(ds, cfg, seed, train, batch, full_batch=full_batch)


def make_loader(ds, cfg, seed, train=False, batch=None, weights=None, full_batch=False):
    g = torch.Generator().manual_seed(seed)
    b = batch or cfg["batch_size"]
    sampler = (
        WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double),
            len(ds),
            replacement=True,
            generator=g,
        )
        if weights is not None
        else None
    )
    workers = cfg["workers"] if len(ds) >= cfg.get("worker_min_samples", 0) else 0
    return DataLoader(
        ds,
        batch_size=b,
        shuffle=train and sampler is None,
        sampler=sampler,
        num_workers=workers,
        persistent_workers=workers > 0,
        generator=g,
        pin_memory=torch.cuda.is_available(),
        drop_last=train and (full_batch or len(ds) > b and len(ds) % b == 1),
    )


def manifest_rows(data, group):
    """Canonical identities after limiting, including shared MNIST parents."""
    rows = []
    for domain, splits in data.items():
        for split, raw in splits.items():
            for index in range(len(raw)):
                base = raw
                original = index
                while isinstance(base, Raw):
                    original = int(base.indices[original])
                    base = base.base
                canonical_split = "test" if split == "test" else "train"
                parent = (
                    f"mnist:{canonical_split}:{original}"
                    if group == "digits" and domain in ("mnist", "mnist_m")
                    else None
                )
                if isinstance(base, PathImages):
                    identity = str(Path(base.paths[original]).as_posix())
                else:
                    identity = f"{domain}:{canonical_split}:{original}"
                row = {
                    "id": identity,
                    "domain": domain,
                    "label": int(raw.labels[index]),
                    "split": split,
                    "index": index,
                    "parent_id": parent,
                    "background_id": None,
                    "crop_x": None,
                    "crop_y": None,
                }
                if hasattr(base, "background_ids"):
                    row.update(
                        background_id=str(base.background_ids[original]),
                        crop_x=int(base.crop_xy[original, 0]),
                        crop_y=int(base.crop_xy[original, 1]),
                    )
                rows.append(row)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("Manifest contains duplicate image IDs")
    parents = {}
    for row in rows:
        parent = row["parent_id"]
        if parent:
            if parent in parents and parents[parent] != row["split"]:
                raise ValueError("MNIST parent crosses global splits")
            parents[parent] = row["split"]
    return rows

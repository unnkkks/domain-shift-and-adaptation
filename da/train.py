import random
import math
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .models import GRL, domain_head


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def evaluate(m, dl, device, C, prediction_path=None):
    m.eval()
    cm = np.zeros((C, C), dtype=np.int64)
    losses = 0.0
    n = 0
    entropy = 0.0
    conf = 0.0
    wrongconf = 0.0
    wrongn = 0
    predictions = []
    truth = []
    with torch.no_grad():
        for x, y in dl:
            x = x.to(device)
            y = y.to(device)
            z = m(x)
            p = z.softmax(1)
            pred = z.argmax(1)
            count = len(y)
            losses += F.cross_entropy(z, y, reduction="sum").item()
            n += count
            entropy += (-p * p.clamp_min(1e-12).log()).sum().item()
            confidence = p.max(1).values
            conf += confidence.sum().item()
            wrong = pred != y
            wrongconf += confidence[wrong].sum().item()
            wrongn += wrong.sum().item()
            if prediction_path is not None:
                predictions.append(p.cpu().numpy())
                truth.append(y.cpu().numpy())
            cm += torch.bincount((C * y + pred).cpu(), minlength=C * C).reshape(C, C).numpy()
    if n == 0:
        raise ValueError("Cannot evaluate an empty dataset")
    if prediction_path is not None:
        np.savez_compressed(
            prediction_path,
            probabilities=np.concatenate(predictions),
            labels=np.concatenate(truth),
            indices=np.arange(n),
        )
    return {
        "predicted_counts": cm.sum(0).tolist(),
        "acc": float(np.trace(cm) / n),
        "balanced_acc": float(np.mean(np.diag(cm) / np.maximum(cm.sum(1), 1))),
        "loss": losses / n,
        "entropy": entropy / n,
        "confidence": conf / n,
        "wrong_confidence": wrongconf / wrongn if wrongn else None,
        "n": n,
        "confusion": cm.tolist(),
    }


def batches(dl):
    if len(dl) == 0:
        raise ValueError("Training loader is empty")
    while True:
        for b in dl:
            yield b


def mode(m, partial=False):
    m.train()
    if partial:
        for layer in m.frozen():
            layer.eval()


def supervised(m, dl, eval_dl, device, C, lr, steps=None, epochs=None, partial=False, val_dl=None):
    m.to(device)
    if partial:
        for b in m.frozen():
            b.requires_grad_(False)
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    history = []
    total = steps if steps is not None else epochs * len(dl)
    stream = batches(dl)
    best = None
    best_acc = -1.0
    best_step = None
    interval = max(1, len(dl)) if epochs is not None and steps is None else max(1, total // 10)
    # Fixed schedule; no target validation labels or test-based stopping.
    for i in range(total):
        mode(m, partial)
        x, y = next(stream)
        x = x.to(device)
        y = y.to(device)
        opt.zero_grad(set_to_none=True)
        z = m(x)
        loss = F.cross_entropy(z, y)
        loss.backward()
        opt.step()
        if (i + 1) % interval == 0 or i + 1 == total:
            row = evaluate(m, eval_dl, device, C)
            entry = {
                "step": i + 1,
                "train_loss": row["loss"],
                "train_acc": row["acc"],
                "batch_loss": loss.item(),
            }
            if val_dl is not None:
                val = evaluate(m, val_dl, device, C)
                entry.update(val_acc=val["acc"], val_loss=val["loss"])
                if val["acc"] > best_acc:
                    best_acc = val["acc"]
                    best_step = i + 1
                    best = {n: v.detach().cpu().clone() for n, v in m.state_dict().items()}
            history.append(entry)
            if epochs is not None:
                print(
                    f"Source training {i + 1}/{total}: train_acc={entry['train_acc']:.4f}, train_loss={entry['train_loss']:.4f}, val_acc={entry.get('val_acc', float('nan')):.4f}",
                    flush=True,
                )
    if best is not None:
        m.load_state_dict(best)
    m.training_info = {
        "steps": total,
        "selected_step": best_step or total,
        "trainable_params": sum(p.numel() for p in m.parameters() if p.requires_grad),
        "lr": lr,
        "selection": "source_val" if val_dl is not None else "fixed_steps",
    }
    return m, history


def bn_layers(m):
    return [b for b in m.modules() if isinstance(b, nn.modules.batchnorm._BatchNorm)]


def adabn(m, dl, device):
    m.eval()
    layers = bn_layers(m)
    saved = [b.momentum for b in layers]
    for b in layers:
        b.reset_running_stats()
        b.momentum = None
        b.train()
    with torch.no_grad():
        for x, _ in dl:
            m(x.to(device))
    for b, mom in zip(layers, saved):
        b.momentum = mom
    m.training_info = {"steps": 0, "trainable_params": 0, "selection": "unlabeled_pool"}
    return m.eval()


def tent(m, dl, device, cfg):
    # Offline calibration variant of TENT: target-batch moments and entropy updates;
    # recompute running moments after tuning for independent held-out test evaluation.
    m.eval()
    m.requires_grad_(False)
    params = []
    layers = bn_layers(m)
    for b in layers:
        b.train()
        b.track_running_stats = False
        for p in (b.weight, b.bias):
            if p is not None:
                p.requires_grad_(True)
                params.append(p)
    opt = torch.optim.Adam(params, lr=cfg["tent_lr"])
    stream = batches(dl)
    for _ in range(cfg["tent_steps"]):
        x, _ = next(stream)
        z = m(x.to(device))
        p = z.softmax(1)
        loss = -(p * z.log_softmax(1)).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    for b in layers:
        b.track_running_stats = True
    m = adabn(m, dl, device)
    m.training_info = {
        "steps": cfg["tent_steps"],
        "trainable_params": sum(p.numel() for p in params),
        "lr": cfg["tent_lr"],
        "selection": "fixed_steps",
        "protocol": "offline_entropy_then_adabn",
    }
    return m


def dann(m, source, target, device, cfg, variant="dann"):
    """Random-init DANN and controls with equal source updates and balanced batches."""
    if variant not in ("dann", "dann_pretrained", "bn_control", "erm_matched"):
        raise ValueError(variant)
    m.train()
    adversarial = variant in ("dann", "dann_pretrained")
    d = domain_head(m.feature_dim).to(device) if adversarial else None
    params = list(m.parameters()) + (list(d.parameters()) if d is not None else [])
    opt = torch.optim.AdamW(params, lr=cfg["dann_lr"], weight_decay=1e-4)
    S, T = batches(source), batches(target)
    hist = []
    for i in range(cfg["dann_steps"]):
        xs, ys = next(S)
        if variant == "erm_matched":
            n = len(xs)
            xs, ys = xs.to(device), ys.to(device)
            xt = None
        else:
            xt, _ = next(T)
            n = len(xs)
            if len(xt) != n:
                raise ValueError("DANN requires equal source/target batches")
            xs, ys, xt = xs.to(device), ys.to(device), xt.to(device)
        p = i / max(1, cfg["dann_steps"] - 1)
        lam = 2 / (1 + math.exp(-10 * p)) - 1
        f = m.features(xs if variant == "erm_matched" else torch.cat([xs, xt]))
        ly = F.cross_entropy(m.head(f[:n]), ys)
        loss = ly
        row = {
            "step": i + 1,
            "source_loss": ly.item(),
            "lambda": lam,
            "source_batch": n,
            "target_batch": 0 if variant == "erm_matched" else n,
        }
        if adversarial:
            dom = d(GRL.apply(f, lam))
            labels = torch.cat(
                [
                    torch.zeros(n, device=device, dtype=torch.long),
                    torch.ones(n, device=device, dtype=torch.long),
                ]
            )
            ld = F.cross_entropy(dom, labels)
            loss = loss + ld
            row.update(
                domain_loss=ld.item(),
                domain_acc=(dom.argmax(1) == labels).float().mean().item(),
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % max(1, cfg["dann_steps"] // 10) == 0 or i + 1 == cfg["dann_steps"]:
            hist.append(row)
    m.training_info = {
        "steps": cfg["dann_steps"],
        "trainable_params": sum(p.numel() for p in m.parameters()),
        "lr": cfg["dann_lr"],
        "selection": "fixed_steps",
        "initialization": "source_checkpoint" if variant == "dann_pretrained" else "random",
    }
    return m.eval(), hist

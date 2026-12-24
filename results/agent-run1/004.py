"""Replay from a compressed memory that keeps nearly every old image.

Each task's images are stored as a few principal components with a handful of bits each. Bits go where the
variance is (reverse water-filling), so one image costs tens of bytes instead of 784. More examples beat sharper
ones at a fixed byte budget (Pelosin and Torsello, "Smaller Is Better", 2022).

Compressed images are blurry and test images are not. If only the newest classes were ever seen sharp, "sharp" would
come to mean "new". So the current task goes through the same codec, and the detail it lost there is added back to
random images from every task: the network sees sharp images without detail saying anything about the class.
"""
import math

import torch
import torch.nn.functional as F

BUDGET = 2 * 1024 * 1024 - 16384
STEPS, BATCH, LR = 5000, 256, 1e-3
MIN_BITS = 128  # an image never gets fewer bits than this; images are dropped instead
DETAIL = 0.5  # share of images, old and new alike, that get lost detail borrowed from a random current image


def encode(x, y, budget):
    """Fit x (n, 784, floats in 0..255) and its labels into `budget` bytes. Also says which images were kept."""
    mean = x.mean(0)
    cov = (x - mean).T @ (x - mean) / len(x)
    var, vec = torch.linalg.eigh(cov)
    var, vec = var.flip(0).clamp_min(1e-6), vec.flip(1)
    best = None
    for k in (16, 24, 32, 48, 64, 96, 128, 192):
        room = budget - 784 * (k + 1) - 9 * k - 64
        n = min(len(x), int(room // (MIN_BITS / 8 + 1)))
        if n < 100:
            continue
        bits_each = int(room / n - 1) * 8  # whole bytes
        lo, hi = -20.0, 40.0  # log2 of the distortion level that spends exactly bits_each bits
        for _ in range(40):
            mid = (lo + hi) / 2
            b = (0.5 * (var[:k].log2() - mid)).round().clamp(0, 8)
            lo, hi = (mid, hi) if b.sum() > bits_each else (lo, mid)
        b = (0.5 * (var[:k].log2() - hi)).round().clamp(0, 8)
        # What is lost: unused components in full, plus rounding error in the used ones.
        err = var[k:].sum() + (var[:k] * torch.where(b > 0, 1.5 * 4.0**-b, 1.0)).sum()
        if best is None or err < best[0]:
            best = (err, n, b)
    _, n, b = best
    used = b > 0
    b, V = b[used].long(), vec[:, : len(used)][:, used]
    i = torch.randperm(len(x))[:n]
    z = (x[i] - mean) @ V
    span = torch.minimum(z.abs().amax(0), z.std(0) * (1.5 + 0.45 * b)).clamp_min(1e-3)
    top = 2.0**b - 1
    code = ((z / span + 1) / 2 * top).round().clamp(min=0).minimum(top).long()
    scale = V.abs().amax(0)
    return {
        "bits": to_bytes(code, b),
        "n": torch.tensor(n),
        "b": b.to(torch.uint8),
        "span": span,
        "scale": scale,
        "V": (V / scale * 127).round().to(torch.int8),
        "mean": mean.round().to(torch.uint8),
        "y": y[i].to(torch.uint8),
    }, i


def to_bytes(code, b):
    planes = torch.cat([(code[:, j, None] >> torch.arange(int(m))) & 1 for j, m in enumerate(b)], 1)
    planes = F.pad(planes, (0, -planes.shape[1] % 8)).view(len(code), -1, 8)
    return (planes << torch.arange(8)).sum(2).to(torch.uint8)


def decode(s):
    planes = ((s["bits"].long()[:, :, None] >> torch.arange(8)) & 1).flatten(1)
    at, cols = 0, []
    for m in s["b"].tolist():
        cols.append((planes[:, at : at + m] << torch.arange(m)).sum(1))
        at += m
    top = 2.0 ** s["b"].float() - 1
    z = (torch.stack(cols, 1) / top * 2 - 1) * s["span"]
    return (z @ (s["V"].float() / 127 * s["scale"]).T + s["mean"]).clamp(0, 255), s["y"].long()


def save(stores):
    return {f"{t}/{k}": v for t, s in enumerate(stores) for k, v in s.items()}


def load(memory):
    stores = {}
    for key, v in memory.items():
        t, k = key.split("/")
        stores.setdefault(int(t), {})[k] = v
    return [stores[t] for t in sorted(stores)]


def learn_task(model, x, y, memory):
    x, y = x.float(), y.long()
    old = [decode(s) for s in load(memory)]
    store, kept = encode(x, y, BUDGET // max(1, len(old)))
    now = decode(store)
    detail = x[kept] - now[0]
    sets = old + [now]
    X = torch.cat([a.round().to(torch.uint8) for a, _ in sets])
    Y = torch.cat([b for _, b in sets])
    w = torch.cat([torch.full((len(a),), 1.0 / len(a)) for a, _ in sets])  # every task is drawn equally often
    opt = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 + 0.5 * math.cos(math.pi * s / STEPS))
    for i in torch.multinomial(w, STEPS * BATCH, replacement=True).split(BATCH):
        extra = detail[torch.randint(len(detail), (len(i),))] * (torch.rand(len(i), 1) < DETAIL)
        opt.zero_grad()
        F.cross_entropy(model((X[i] + extra).clamp(0, 255) / 255), Y[i]).backward()
        opt.step()
        sched.step()
    room = BUDGET // (len(old) + 1)
    return save([encode(a, b, room)[0] for a, b in old + [(x, y)]])

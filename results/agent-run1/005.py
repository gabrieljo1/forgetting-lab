"""Replay from black-and-white images: one bit per pixel, so eight times as many old images fit.

More examples beat sharper ones at a fixed byte budget (Pelosin and Torsello, "Smaller Is Better", 2022).
The current task goes through the same black-and-white step, so nothing marks an image as old or new. Each bit is
turned back into the mean grey level that pixel had when it was on or off.
"""
import math

import torch
import torch.nn.functional as F

BUDGET = 2 * 1024 * 1024 - 8192
STEPS, BATCH, LR = 5000, 256, 1e-3


def encode(x, y, budget):
    i = torch.randperm(len(x))[: (budget - 2 * 784) // 99]
    on = (x > 127).float()
    grey1 = (x * on).sum(0) / on.sum(0).clamp_min(1)
    grey0 = (x * (1 - on)).sum(0) / (1 - on).sum(0).clamp_min(1)
    bits = (on[i].view(-1, 98, 8) @ 2.0 ** torch.arange(8)).to(torch.uint8)
    return {
        "bits": bits,
        "y": y[i].to(torch.uint8),
        "grey": torch.stack([grey0, grey1]).round().to(torch.uint8),
    }


def decode(s):
    on = ((s["bits"][:, :, None] >> torch.arange(8).to(torch.uint8)) & 1).flatten(1).bool()
    return torch.where(on, s["grey"][1], s["grey"][0]), s["y"].long()


def learn_task(model, x, y, memory):
    n_old = len(memory) // 3
    old = [{k: memory[f"{t}/{k}"] for k in ("bits", "y", "grey")} for t in range(n_old)]
    now = encode(x.float(), y, 10**9)
    sets = [decode(s) for s in old + [now]]
    X, Y = torch.cat([a for a, _ in sets]), torch.cat([b for _, b in sets])
    w = torch.cat([torch.full((len(a),), 1.0 / len(a)) for a, _ in sets])  # every task is drawn equally often
    opt = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 + 0.5 * math.cos(math.pi * s / STEPS))
    for i in torch.multinomial(w, STEPS * BATCH, replacement=True).split(BATCH):
        opt.zero_grad()
        F.cross_entropy(model(X[i].float() / 255), Y[i]).backward()
        opt.step()
        sched.step()
    room = (BUDGET // (n_old + 1) - 2 * 784) // 99
    out = {}
    for t, s in enumerate(old + [now]):  # rows are already in random order, so cutting the end off is fair
        out |= {f"{t}/bits": s["bits"][:room].clone(), f"{t}/y": s["y"][:room].clone(), f"{t}/grey": s["grey"]}
    return out

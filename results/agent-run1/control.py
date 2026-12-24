"""Control, written after the run: version 7's training recipe with the baseline's plain 8-bit replay memory.

It shows how much of version 7's gain comes from training longer with pixel blanking, and how much from compression.
"""
import math

import torch
import torch.nn.functional as F

SLOTS = 2600
STEPS, BATCH, LR, DROP = 5000, 256, 1e-3, 0.2


def learn_task(model, x, y, memory):
    n_old = len(memory) // 2
    sets = [(memory[f"x{t}"], memory[f"y{t}"].long()) for t in range(n_old)] + [(x.to(torch.uint8), y)]
    X, Y = torch.cat([a for a, _ in sets]), torch.cat([b for _, b in sets])
    w = torch.cat([torch.full((len(a),), 1.0 / len(a)) for a, _ in sets])
    masks = (torch.rand(4096, 784) >= DROP).float() / (1 - DROP) / 255
    opt = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 + 0.5 * math.cos(math.pi * s / STEPS))
    for i in torch.multinomial(w, STEPS * BATCH, replacement=True).split(BATCH):
        opt.zero_grad()
        F.cross_entropy(model(X[i] * masks[torch.randint(len(masks), (len(i),))]), Y[i]).backward()
        opt.step()
        sched.step()
    out = {}
    for t, (a, b) in enumerate(sets):
        keep = torch.randperm(len(a))[: SLOTS // (n_old + 1)]
        out[f"x{t}"], out[f"y{t}"] = a[keep], b[keep].to(torch.uint8)
    return out

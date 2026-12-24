"""Replay with 4-bit pixels, trained on an even mix of every task seen so far.

Idea: at a fixed byte budget more examples beat sharper ones (Pelosin and Torsello, "Smaller Is Better", 2022),
so store each pixel in 4 bits instead of 8 and keep twice as many images.
"""
import torch
import torch.nn.functional as F

BUDGET = 2 * 1024 * 1024 - 8192  # leave a little room for labels and overheads
STEPS, BATCH, LR = 6000, 128, 1e-3


def pack(x):
    q = ((x.int() + 8) // 17).clamp(0, 15).to(torch.uint8)
    return q[:, ::2] * 16 + q[:, 1::2]


def unpack(p):
    return torch.stack([p // 16, p % 16], 2).flatten(1) * 17


def learn_task(model, x, y, memory):
    n_old = len([k for k in memory if k.startswith("x")])
    xs = [unpack(memory[f"x{t}"]) for t in range(n_old)] + [x.to(torch.uint8)]
    ys = [memory[f"y{t}"].long() for t in range(n_old)] + [y.long()]
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    X, Y = torch.cat(xs), torch.cat(ys)
    # Every task gets the same chance of being drawn, however few of its images are left.
    w = torch.cat([torch.full((len(a),), 1.0 / len(a)) for a in xs])
    order = torch.multinomial(w, STEPS * BATCH, replacement=True)
    for i in order.split(BATCH):
        opt.zero_grad()
        F.cross_entropy(model(X[i].float() / 255), Y[i]).backward()
        opt.step()
        sched.step()
    keep = BUDGET // (393 * (n_old + 1))
    out = {}
    for t, (a, b) in enumerate(zip(xs, ys)):
        i = torch.randperm(len(a))[:keep]
        out[f"x{t}"], out[f"y{t}"] = pack(a[i]), b[i].to(torch.uint8)
    return out

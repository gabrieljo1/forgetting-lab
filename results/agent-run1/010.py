"""Replay from losslessly compressed low-bit images, so nearly every old image fits in memory.

Images are cut to two bits per pixel: a coarse black-or-white plane, then a finer plane. Each bit is predicted from
a few earlier bits it is most tied to (a Chow-Liu tree with extra parents, learned per task, so it needs no picture
layout and works on scrambled pixels), and an arithmetic coder (rANS) stores only what the prediction misses.
When memory runs short the finer plane goes first, then whole images. The current task goes through the same steps,
so nothing marks an image as old or new. More examples beat sharper ones at a fixed byte budget (Pelosin and
Torsello, "Smaller Is Better", 2022).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

BUDGET = 2 * 1024 * 1024 - 8192
STEPS, BATCH, LR = 3500, 256, 2e-3
DROP = 0.2  # share of input pixels blanked at random in training
D, K = 784, 4  # pixels, earlier bits used to predict each bit
FIT = 3000  # images used to choose which bits predict which
RUN = 8  # images coded together in one stream
CUTS = torch.tensor([64, 128, 192])


def entropy(ones, n):
    p = (ones / n.clamp_min(1)).clamp(1e-6, 1 - 1e-6)
    return -n * (p * p.log2() + (1 - p) * (1 - p).log2())


def plan(new, seen):
    """Choose a coding order for the columns of `new`, the parents of each, and the chance it is 1 given them."""
    base = seen.shape[1]
    all_bits = torch.cat([seen, new], 1).long()
    Z = all_bits[:FIT].float()  # a sample is enough to choose the structure; the chances use every image
    n, tot = len(Z), Z.sum(0)
    both = Z[:, base:].T @ Z
    a, b = tot[base:, None], tot[None]
    gain = entropy(a, torch.full_like(a, n)) - entropy(both, b.expand_as(both)) - entropy(a - both, (n - b).expand_as(both))
    order, parents, table = [], [], []
    done = torch.arange(base + D) < base
    best = gain[:, :base].amax(1) if base else torch.zeros(D)
    for _ in range(D):
        j = int(best.argmax())
        can = torch.where(done, gain[j], -1.0).topk(12)
        cand = can.indices[can.values > 0]
        seen_bits, group, chosen = Z[:, cand], all_bits[:FIT, base + j], []
        for k in range(min(K, len(cand))):  # greedily add whichever candidate saves the most given those already chosen
            m = torch.bincount(group, minlength=2 ** (k + 1)).float()[:, None]
            on = torch.zeros(2 ** (k + 1), len(cand)).index_add_(0, group, seen_bits)
            left = 0
            for c in (on, m - on):  # rows alternate between target 0 and target 1 for each context
                left = left + entropy(c[1::2], c[0::2] + c[1::2]).sum(0)
            left[[cand.tolist().index(c) for c in chosen]] = math.inf
            c = int(left.argmin())
            chosen.append(int(cand[c]))
            group = (group // 2 * 2 + seen_bits[:, c].long()) * 2 + group % 2
        chosen += [base + j] * (K - len(chosen))  # not decoded yet, so it always reads as 0
        ctx = torch.zeros(len(new), dtype=torch.long)
        for c in chosen:
            ctx = ctx * 2 + (all_bits[:, c] if c != base + j else 0)
        m = torch.bincount(ctx, minlength=2**K).float()
        o = torch.bincount(ctx[new[:, j]], minlength=2**K).float()
        table.append(((o + 0.4) / (m + 0.8) * 255).round().clamp(0, 255))
        order.append(j)
        parents.append(chosen)
        done[base + j] = True
        best = torch.maximum(best, gain[:, base + j])
        best[order] = -1
    return np.array(order), np.array(parents), torch.stack(table).numpy().astype(np.uint8)


def chance(table):
    """A stored byte back to a chance out of 4096, never quite 0 or 1."""
    p = table.astype(np.float64) / 255
    return np.clip(np.round(4096 / (1 + ((1 - p) / np.maximum(p, 1e-9)))), 2, 4094).astype(np.int64)


def code(new, seen, order, parents, table):
    """Encode columns of `new` given `seen`; both have a multiple of RUN rows. One word stream per RUN rows."""
    n, base = len(new), seen.shape[1]
    f1 = chance(table)
    Z = np.concatenate([seen, np.zeros_like(new)], 1).astype(np.int64)
    probs = np.empty((n, D), np.int64)
    w = 2 ** np.arange(K)[::-1]
    for s, j in enumerate(order):
        probs[:, s] = f1[s][Z[:, parents[s]] @ w]
        Z[:, base + j] = new[:, j]
    bits, L = new[:, order].reshape(-1, RUN, D), n // RUN
    probs = probs.reshape(L, RUN, D)
    state, words = np.full(L, 1 << 16, np.int64), np.zeros((L, RUN * D + 2), np.uint16)
    count, lanes = np.zeros(L, np.int64), np.arange(L)
    for r in range(RUN - 1, -1, -1):
        for s in range(D - 1, -1, -1):
            one, p = bits[:, r, s], probs[:, r, s]
            f, start = np.where(one, p, 4096 - p), np.where(one, 4096 - p, 0)
            full = state >= f << 20
            words[lanes[full], count[full]] = state[full] & 0xFFFF
            count += full
            state = np.where(full, state >> 16, state)
            state = ((state // f) << 12) + state % f + start
    for part in (state & 0xFFFF, state >> 16):
        words[lanes, count] = part
        count += 1
    return np.concatenate([words[i, :c][::-1] for i, c in enumerate(count)]), count.astype(np.uint16)


def uncode(words, count, seen, order, parents, table):
    L, base = len(count), seen.shape[1]
    f1, at = chance(table), np.concatenate([[0], np.cumsum(count.astype(np.int64))[:-1]])
    words = np.append(words.astype(np.int64), 0)
    state = (words[at] << 16) | words[at + 1]
    at, w = at + 2, 2 ** np.arange(K)[::-1]
    out = np.zeros((L, RUN, base + D), np.int64)
    out[:, :, :base] = seen.reshape(L, RUN, base)
    for r in range(RUN):
        Z = out[:, r]
        for s, j in enumerate(order):
            p, low = f1[s][Z[:, parents[s]] @ w], state & 4095
            one = low >= 4096 - p
            state = np.where(one, p, 4096 - p) * (state >> 12) + low - np.where(one, 4096 - p, 0)
            need = state < 1 << 16
            state = np.where(need, (state << 16) | words[np.minimum(at, len(words) - 1)], state)
            at += need
            Z[:, base + j] = one
    return out[:, :, base:].reshape(L * RUN, D).astype(bool)


def encode(x, y):
    n = len(x) // RUN * RUN
    i = torch.randperm(len(x))[:n]
    x, y = x[i], y[i]
    level = torch.bucketize(x, CUTS, right=True)  # 0 to 3
    coarse, fine = level >= 2, level % 2 == 1
    s = {"y": y.to(torch.uint8)}
    for name, new, seen in (("c", coarse, coarse[:, :0]), ("f", fine, coarse)):
        order, parents, table = plan(new, seen)
        words, count = code(new.numpy(), seen.numpy(), order, parents, table)
        for k, v in (("w", words), ("n", count), ("o", order.astype(np.uint16)), ("p", parents.astype(np.uint16)), ("t", table)):
            s[name + k] = torch.from_numpy(v.copy())
    return s


def decode(s):
    """Grey level codes, 0 to 3 for two-bit images and 4 to 5 for one-bit ones, and labels."""
    parts = {k: v.numpy() for k, v in s.items()}
    seen = np.zeros((len(s["y"]), 0), bool)
    get = lambda c, seen: uncode(*(parts[c + k] for k in "wn"), seen, *(parts[c + k].astype(np.int64) for k in "opt"))
    coarse = get("c", seen)
    codes = coarse * 2 + get("f", coarse) if "fw" in parts else coarse + 4
    return torch.from_numpy(codes.astype(np.uint8)), s["y"].long()


def greys(x):
    """For each code, 1024 real pixel values from this task that would have been given that code."""
    x = x[torch.randint(len(x), (300,))].flatten().float()
    level = torch.bucketize(x, CUTS, right=True)
    rows = [x[level == v] for v in range(4)] + [x[level < 2], x[level >= 2]]
    return torch.cat([r[torch.randint(len(r), (1024,))] if len(r) else torch.full((1024,), 85.0 * v) for v, r in enumerate(rows)])


def size(s):
    return sum(v.numel() * v.element_size() for v in s.values())


def trim(s, room):
    """Make a stored task fit in `room` bytes: drop the finer plane first, then images."""
    if size(s) > room:
        s = {k: v for k, v in s.items() if k[0] != "f"}
    if size(s) > room:
        spare = room - (size(s) - 2 * len(s["cw"]) - 2 * len(s["cn"]) - len(s["y"]))
        cost = torch.cumsum(s["cn"].long() * 2 + 2 + RUN, 0)
        keep = int((cost <= spare).sum())
        s["cw"] = s["cw"][: int(s["cn"][:keep].long().sum())].clone()
        s["cn"], s["y"] = s["cn"][:keep].clone(), s["y"][: keep * RUN].clone()
    return s


def learn_task(model, x, y, memory):
    stores = {}
    for key, v in memory.items():
        t, k = key.split("/")
        stores.setdefault(int(t), {})[k] = v
    old = [stores[t] for t in sorted(stores)]
    now = encode(x, y)
    # The current task is shown at the same quality as the old ones.
    sets = [decode(s) for s in [*old, trim(now, BUDGET // max(1, len(old)))]]
    X, Y = torch.cat([a for a, _ in sets]), torch.cat([b for _, b in sets])
    w = torch.cat([torch.full((len(a),), 1.0 / len(a)) for a, _ in sets])  # every task is drawn equally often
    masks = (torch.rand(4096, D) >= DROP).float() / (1 - DROP) / 255  # made once, because random numbers are slow
    # A code covers a range of greys, so each pixel gets a fresh real grey from that range every time it is shown.
    real, pick = greys(x), torch.randint(1024, (4096, D), dtype=torch.int32)
    opt = torch.optim.Adam(model.parameters(), lr=LR, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 + 0.5 * math.cos(math.pi * s / STEPS))
    mean = [p.detach().clone() for p in model.parameters()]
    for step, i in enumerate(torch.multinomial(w, STEPS * BATCH, replacement=True).split(BATCH)):
        at = X[i].int().mul_(1024).add_(pick[torch.randint(len(pick), (len(i),))])
        shown = real.index_select(0, at.view(-1)).view(-1, D)
        opt.zero_grad()
        F.cross_entropy(model(shown * masks[torch.randint(len(masks), (len(i),))]), Y[i]).backward()
        opt.step()
        sched.step()
        if step >= STEPS // 2 and step % 10 == 0:  # average the weights over the second half of training
            with torch.no_grad():
                for m, p in zip(mean, model.parameters()):
                    m.lerp_(p, 1.0 if step == STEPS // 2 else 0.02)
    with torch.no_grad():
        for m, p in zip(mean, model.parameters()):
            p.copy_(m)
    stores = [trim(s, BUDGET // (len(old) + 1)) for s in [*old, now]]
    return {f"{t}/{k}": v for t, s in enumerate(stores) for k, v in s.items()}

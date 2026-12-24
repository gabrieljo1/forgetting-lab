"""Elastic weight consolidation (Kirkpatrick et al., 2017), in its online form (Schwarz et al., 2018).

Weights that mattered for old tasks, by the diagonal Fisher information, are pulled back to their old values.
"""
import torch
import torch.nn.functional as F

STRENGTH = 1000.0
FISHER_IMAGES = 1000


def learn_task(model, x, y, memory):
    names = [n for n, _ in model.named_parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2):
        for i in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss = F.cross_entropy(model(x[i].float() / 255), y[i])
            if memory:
                for n, p in model.named_parameters():
                    loss = loss + STRENGTH / 2 * (memory["fisher." + n] * (p - memory["old." + n]) ** 2).sum()
            loss.backward()
            opt.step()

    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    for i in torch.randperm(len(x))[:FISHER_IMAGES]:
        logp = F.log_softmax(model(x[i : i + 1].float() / 255), dim=1)
        label = torch.multinomial(logp.exp().detach(), 1)
        model.zero_grad()
        F.nll_loss(logp, label[0]).backward()
        for n, p in model.named_parameters():
            fisher[n] += p.grad**2 / FISHER_IMAGES

    kept = {"old." + n: p.detach().clone() for n, p in model.named_parameters()}
    for n in names:
        kept["fisher." + n] = fisher[n] + memory.get("fisher." + n, 0)
    return kept

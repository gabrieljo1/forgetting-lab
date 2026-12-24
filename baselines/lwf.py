"""Learning without forgetting (Li and Hoiem, 2016): keep the old network's answers on the new images."""
import copy

import torch
import torch.nn.functional as F

STRENGTH = 0.3
TEMPERATURE = 2.0


def learn_task(model, x, y, memory):
    seen = memory.get("seen", torch.zeros(10, dtype=torch.bool))
    teacher = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2):
        for i in torch.randperm(len(x)).split(128):
            images = x[i].float() / 255
            logits = model(images)
            loss = F.cross_entropy(logits, y[i])
            if seen.any():
                with torch.no_grad():
                    target = F.softmax(teacher(images)[:, seen] / TEMPERATURE, dim=1)
                answer = F.log_softmax(logits[:, seen] / TEMPERATURE, dim=1)
                loss = loss + STRENGTH * TEMPERATURE**2 * F.kl_div(answer, target, reduction="batchmean")
            opt.zero_grad()
            loss.backward()
            opt.step()
    seen = seen.clone()
    seen[y.unique()] = True
    return {"seen": seen}

"""Plain fine-tuning: train on each task and do nothing about the old ones. The floor to beat."""
import torch
import torch.nn.functional as F


def learn_task(model, x, y, memory):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2):
        for i in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            F.cross_entropy(model(x[i].float() / 255), y[i]).backward()
            opt.step()
    return memory

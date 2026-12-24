"""Experience replay: keep a few old images, shared equally between tasks, and mix them into every batch."""
import torch
import torch.nn.functional as F

SLOTS = 2600  # 784 bytes of image and 8 of label each, just under 2 MiB


def learn_task(model, x, y, memory):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(2):
        for i in torch.randperm(len(x)).split(128):
            loss = F.cross_entropy(model(x[i].float() / 255), y[i])
            if memory:
                j = torch.randint(len(memory["y"]), (len(i),))
                loss = loss + F.cross_entropy(model(memory["x"][j].float() / 255), memory["y"][j])
            opt.zero_grad()
            loss.backward()
            opt.step()

    done = int(memory["tasks"]) if memory else 0
    share = SLOTS // (done + 1)
    new = torch.randperm(len(x))[:share]
    kept_x, kept_y = [x[new]], [y[new]]
    for t in range(done):  # images are stored task by task, so each old block can shrink evenly
        size = len(memory["y"]) // done
        rows = t * size + torch.randperm(size)[:share]
        kept_x.append(memory["x"][rows])
        kept_y.append(memory["y"][rows])
    tasks = torch.tensor(done + 1, dtype=torch.uint8)
    return {"x": torch.cat(kept_x), "y": torch.cat(kept_y), "tasks": tasks}

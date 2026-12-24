import numpy as np
import pytest

NAIVE = """
import torch
import torch.nn.functional as F


def learn_task(model, x, y, memory):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for i in torch.randperm(len(x)).split(64):
        opt.zero_grad()
        F.cross_entropy(model(x[i].float() / 255), y[i]).backward()
        opt.step()
    return memory
"""


@pytest.fixture
def method(tmp_path):
    """Write a proposal and return its path. With no source, it is plain fine-tuning."""

    def write(source=NAIVE):
        path = tmp_path / "method.py"
        path.write_text(source, encoding="utf-8")
        return path

    return write


@pytest.fixture(scope="session")
def digits():
    """Invented ten-class images: each class lights up its own block of pixels. No download needed."""
    rng = np.random.default_rng(0)

    def make(n):
        y = np.arange(n) % 10
        x = rng.integers(0, 60, (n, 784))
        for c in range(10):
            x[y == c, c * 78 : c * 78 + 78] += 180
        return x.astype(np.uint8), y.astype(np.int64)

    return make(2000) + make(500)

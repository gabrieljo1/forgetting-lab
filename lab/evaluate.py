"""Scores a method. The proposal's code never runs in this process."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from lab.guard import Rejected, check_source
from lab.model import new_model
from lab.protocol import MEMORY_BYTES, TASK_SECONDS

RUNNER = Path(__file__).with_name("runner.py")
KEEP_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LD_LIBRARY_PATH")


def _train(source, arrays, seed, seconds):
    """Learn one task in a new process and return its checked weights and memory."""
    with tempfile.TemporaryDirectory(prefix="lab-") as tmp:
        code, given, made = Path(tmp, "method.py"), Path(tmp, "in.npz"), Path(tmp, "out.npz")
        code.write_text(source, encoding="utf-8")
        np.savez(given, **arrays)
        command = [sys.executable, "-I", str(RUNNER), str(code), str(given), str(made), str(seed)]
        env = {k: v for k, v in os.environ.items() if k.upper() in KEEP_ENV}
        try:
            done = subprocess.run(command, cwd=tmp, env=env, timeout=seconds, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace")  # fmt: skip
        except subprocess.TimeoutExpired:
            raise Rejected(f"over the time limit of {seconds} seconds for one task") from None
        if done.returncode:
            raise Rejected((done.stderr.strip().splitlines() or ["the training process died"])[-1][:300])
        try:
            with np.load(made, allow_pickle=False) as f:
                out = {k: f[k] for k in f.files}
        except (ValueError, OSError, EOFError) as e:
            raise Rejected(f"unreadable result: {e}") from None

    memory = {k: v for k, v in out.items() if k.startswith("m:")}
    size = sum(v.nbytes for v in memory.values())
    if size > MEMORY_BYTES:
        raise Rejected(f"memory is {size} bytes, over the limit of {MEMORY_BYTES}")
    weights = {k: v for k, v in out.items() if k.startswith("w:")}
    wanted = {k: v for k, v in arrays.items() if k.startswith("w:")}
    if weights.keys() != wanted.keys() or any(
        weights[k].shape != v.shape or weights[k].dtype != v.dtype for k, v in wanted.items()
    ):
        raise Rejected("the network's shape changed")
    if not all(np.isfinite(v).all() for v in weights.values()):
        raise Rejected("the weights are not finite")
    return weights, memory


@torch.no_grad()
def _accuracy(model, task):
    guess = model(torch.from_numpy(task.eval_x).float() / 255).argmax(1).numpy()
    return float((guess == task.eval_y).mean())


def run_stream(method_path, tasks, *, seed, seconds=TASK_SECONDS):
    """Learn the tasks in order. Entry [t, i] is the accuracy on task i after learning task t."""
    source = Path(method_path).read_text(encoding="utf-8")
    check_source(source)
    seeds = np.random.SeedSequence(seed).generate_state(len(tasks) + 1)
    torch.manual_seed(int(seeds[-1]))
    model = new_model()
    weights = {f"w:{k}": v.numpy() for k, v in model.state_dict().items()}
    memory = {}
    acc = np.full((len(tasks), len(tasks)), np.nan)
    for t, task in enumerate(tasks):
        arrays = {"x": task.train_x, "y": task.train_y} | weights | memory
        weights, memory = _train(source, arrays, int(seeds[t]), seconds)
        model.load_state_dict({k[2:]: torch.from_numpy(v) for k, v in weights.items()})
        acc[t, : t + 1] = [_accuracy(model, old) for old in tasks[: t + 1]]
    return acc


def average_accuracy(acc):
    return float(acc[-1].mean())


def forgetting(acc):
    """How far each task but the last fell from its best earlier accuracy, on average."""
    return float((np.nanmax(acc[:-1, :-1], axis=0) - acc[-1, :-1]).mean())

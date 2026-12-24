"""Turns a digit dataset into a sequence of tasks. The seed decides everything that varies."""
from dataclasses import dataclass

import numpy as np

from lab.protocol import PERMUTED_TASKS


@dataclass(frozen=True)
class Task:
    train_x: np.ndarray
    train_y: np.ndarray
    eval_x: np.ndarray
    eval_y: np.ndarray


def split_tasks(train_x, train_y, eval_x, eval_y, *, seed, n_train):
    """Five tasks of two digits each, in a random order."""
    rng = np.random.default_rng(seed)
    tasks = []
    for pair in rng.permutation(10).reshape(5, 2):
        rows = rng.permutation(np.flatnonzero(np.isin(train_y, pair)))[:n_train]
        held = np.isin(eval_y, pair)
        tasks.append(Task(train_x[rows], train_y[rows], eval_x[held], eval_y[held]))
    return tasks


def permuted_tasks(train_x, train_y, eval_x, eval_y, *, seed, n_train, n_tasks=PERMUTED_TASKS):
    """All ten digits every time, with the pixels scrambled differently for each task."""
    rng = np.random.default_rng(seed)
    tasks = []
    for _ in range(n_tasks):
        pixels = rng.permutation(train_x.shape[1])
        rows = rng.permutation(len(train_x))[:n_train]
        tasks.append(Task(train_x[rows][:, pixels], train_y[rows], eval_x[:, pixels], eval_y))
    return tasks


BENCHMARKS = {"split": split_tasks, "permuted": permuted_tasks}

import numpy as np

from lab.tasks import permuted_tasks, split_tasks


def test_split_covers_every_digit_once_in_an_order_set_by_the_seed(digits):
    def pairs(seed):
        return [tuple(np.unique(t.train_y)) for t in split_tasks(*digits, seed=seed, n_train=100)]

    assert sorted(d for pair in pairs(1) for d in pair) == list(range(10))
    assert pairs(1) == pairs(1)
    assert pairs(1) != pairs(2)


def test_split_scores_each_task_on_its_own_digits(digits):
    for task in split_tasks(*digits, seed=3, n_train=100):
        assert set(task.eval_y) == set(task.train_y)


def test_permuted_scrambles_training_and_scoring_images_the_same_way():
    x, y = np.tile(np.arange(784), (20, 1)), np.arange(20) % 10  # each pixel holds its own position
    tasks = permuted_tasks(x, y, x, y, seed=5, n_train=20, n_tasks=3)
    for task in tasks:
        np.testing.assert_array_equal(task.train_x, task.eval_x)
        assert sorted(task.eval_x[0]) == list(range(784))
    assert not np.array_equal(tasks[0].eval_x, tasks[1].eval_x)

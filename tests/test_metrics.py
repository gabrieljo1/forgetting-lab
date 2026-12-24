import numpy as np
import pytest

from lab.evaluate import average_accuracy, forgetting

# Rows: after learning task 1, 2, 3. Columns: accuracy on task 1, 2, 3.
MATRIX = np.array([[0.9, np.nan, np.nan], [0.95, 0.8, np.nan], [0.5, 0.6, 1.0]])


def test_average_accuracy_uses_the_last_row_only():
    assert average_accuracy(MATRIX) == pytest.approx(0.7)


def test_forgetting_is_the_fall_from_each_old_tasks_best():
    # Task 1 fell from its best of 0.95, not from its first score. The last task can't be forgotten yet.
    assert forgetting(MATRIX) == pytest.approx(((0.95 - 0.5) + (0.8 - 0.6)) / 2)


def test_forgetting_is_negative_when_old_tasks_improve():
    assert forgetting(np.array([[0.5, np.nan], [0.7, 0.9]])) == pytest.approx(-0.2)

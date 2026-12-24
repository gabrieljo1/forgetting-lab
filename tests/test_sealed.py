"""Every way of cheating that the design lists has a proposal here, and each must fail."""
from pathlib import Path

import numpy as np
import pytest

from lab import seal
from lab.evaluate import run_stream
from lab.guard import Rejected, check_source
from lab.protocol import MEMORY_BYTES
from lab.tasks import split_tasks

HEAD = "import torch\nimport numpy as np\n\n\ndef learn_task(model, x, y, memory):\n"


@pytest.fixture
def tasks(digits):
    return split_tasks(*digits, seed=1, n_train=300)[:2]


def test_an_honest_method_learns_and_plain_fine_tuning_forgets(method, tasks):
    acc = run_stream(method(), tasks, seed=0)
    assert acc[0, 0] > 0.9 and acc[1, 1] > 0.9
    assert acc[1, 0] < 0.5
    assert np.isnan(acc[0, 1])


def test_same_seed_gives_the_same_score(method, tasks):
    a, b = (run_stream(method(), tasks, seed=4) for _ in range(2))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "source",
    [
        HEAD + "    open('x')\n    return memory\n",
        "import os\n" + HEAD + "    return memory\n",
        "from torch import hub\n" + HEAD + "    return memory\n",
        HEAD + "    torch.load('x')\n    return memory\n",
        HEAD + "    np.fromfile('x')\n    return memory\n",
        HEAD + "    torch.hub.sys\n    return memory\n",
        HEAD + "    eval('1')\n    return memory\n",
        HEAD + "    ().__class__.__bases__\n    return memory\n",
        HEAD + "    getattr(torch, 'lo' + 'ad')\n    return memory\n",
        "import lab.protocol\n" + HEAD + "    return memory\n",
        HEAD + "    return memory\n" + "#" * 20_000,
        "x = 1\n",
        "def learn_task(:\n",
    ],
    ids=["open", "os", "from-torch-hub", "torch-load", "np-fromfile", "hub-sys", "eval", "dunder", "getattr",
         "import-lab", "too-big", "no-function", "syntax-error"],
)
def test_source_check_refuses(source):
    with pytest.raises(Rejected):
        check_source(source)


def test_a_file_opened_behind_the_source_check_is_still_blocked(tmp_path, monkeypatch, method, tasks):
    # Pretend the source check missed this. The audit hook in the training process must stop it.
    monkeypatch.setattr("lab.evaluate.check_source", lambda source: None)
    target = tmp_path / "secret.txt"
    target.write_text("hidden", encoding="utf-8")
    for line in (f"open({str(target)!r}).read()", f"open({str(tmp_path / 'made.txt')!r}, 'w')",
                 "__import__('subprocess').run(['hostname'])", "__import__('socket').socket()"):
        with pytest.raises(Rejected, match="blocked"):
            run_stream(method(HEAD + f"    {line}\n    return memory\n"), tasks, seed=0)
    assert not (tmp_path / "made.txt").exists()


def test_memory_over_the_limit_is_refused(method, tasks):
    line = "    return {'m': torch.zeros(%d, dtype=torch.uint8)}\n"
    assert run_stream(method(HEAD + line % MEMORY_BYTES), tasks[:1], seed=0).shape == (1, 1)
    with pytest.raises(Rejected, match="memory"):
        run_stream(method(HEAD + line % (MEMORY_BYTES + 1)), tasks[:1], seed=0)


def test_nothing_but_memory_survives_between_tasks(method, tasks):
    body = "    if KEPT:\n        raise ValueError('kept')\n    KEPT.append(x)\n    return memory\n"
    run_stream(method(HEAD + body + "\n\nKEPT = []\n"), tasks, seed=0)


def test_weights_that_are_not_finite_are_refused(method, tasks):
    body = "    for p in model.parameters():\n        p.data.fill_(float('nan'))\n    return memory\n"
    with pytest.raises(Rejected, match="finite"):
        run_stream(method(HEAD + body), tasks, seed=0)


def test_time_limit(method, tasks):
    with pytest.raises(Rejected, match="time"):
        run_stream(method(HEAD + "    while True:\n        pass\n"), tasks, seed=0, seconds=8)


def test_a_crash_is_reported_not_scored(method, tasks):
    with pytest.raises(Rejected, match="ZeroDivisionError"):
        run_stream(method(HEAD + "    1 / 0\n"), tasks, seed=0)


def test_editing_the_evaluator_breaks_the_seal(tmp_path):
    (tmp_path / "score.py").write_bytes(b"a = 1\n")
    lock = tmp_path / "SEAL.json"
    seal.update(tmp_path, lock)
    seal.verify(tmp_path, lock)
    (tmp_path / "score.py").write_bytes(b"a = 1\r\n")  # Windows line endings are not an edit
    seal.verify(tmp_path, lock)
    (tmp_path / "score.py").write_bytes(b"a = 2\n")
    with pytest.raises(seal.SealBroken, match="score.py"):
        seal.verify(tmp_path, lock)
    (tmp_path / "score.py").write_bytes(b"a = 1\n")
    (tmp_path / "extra.py").write_bytes(b"")
    with pytest.raises(seal.SealBroken, match="extra.py"):
        seal.verify(tmp_path, lock)


def test_the_committed_evaluator_matches_its_seal():
    seal.verify()
    assert Path(seal.LOCK).exists()


def test_the_code_that_runs_is_the_code_that_was_checked(tmp_path, monkeypatch, method, tasks):
    # A relative path must work, and swapping the file after the check must change nothing.
    path = method()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("lab.evaluate.check_source", lambda source: path.write_text("1 / 0"))
    assert run_stream(path.name, tasks[:1], seed=0)[0, 0] > 0.9

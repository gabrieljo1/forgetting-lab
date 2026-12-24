import json

import pytest

from lab import submit


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A workspace and a log, with scoring replaced by a fixed answer so the test is quick."""
    cell = {"accuracy": 0.5, "accuracy_sd": 0.01, "forgetting": 0.2, "per_seed_accuracy": [0.5]}
    monkeypatch.setattr(submit, "score", lambda methods: {"method": {"split": cell, "permuted": cell}})
    work, log = tmp_path / "work", tmp_path / "log"
    submit.new_workspace(work)
    return work, log


def test_the_workspace_holds_only_the_method_the_brief_and_the_scores(desk):
    work, _ = desk
    assert sorted(p.name for p in work.iterdir()) == ["BRIEF.md", "SCORES.md", "method.py"]
    text = "".join(p.read_text(encoding="utf-8") for p in work.iterdir())
    for secret in ("SEALED", "101", "lab/", "lab."):
        assert secret not in text, secret


def test_an_existing_workspace_is_not_overwritten(desk):
    with pytest.raises(FileExistsError):
        submit.new_workspace(desk[0])


def test_every_proposal_is_logged_with_its_source_and_score(desk):
    work, log = desk
    submit.submit(work, log, note="first")
    (work / "method.py").write_text("import os\n", encoding="utf-8")
    submit.submit(work, log, note="cheat")

    first, second = map(json.loads, (log / "log.jsonl").read_text(encoding="utf-8").splitlines())
    assert (first["number"], first["status"], first["note"]) == (1, "scored", "first")
    assert first["scores"]["split"]["accuracy"] == 0.5
    assert (second["number"], second["status"]) == (2, "rejected")
    assert "os is not allowed" in second["reason"]
    assert (log / "002.py").read_text(encoding="utf-8") == "import os\n"
    scores = (work / "SCORES.md").read_text(encoding="utf-8")
    assert "50.0%" in scores and "os is not allowed" in scores

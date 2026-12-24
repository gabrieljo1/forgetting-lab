"""The loop between an agent and the evaluator. The agent only ever sees the workspace folder.

    python -m lab.submit --new workspace/run1                    make a folder for the agent
    python -m lab.submit workspace/run1 --note "what changed"    score its method.py and log it
"""
import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from lab.guard import Rejected, check_source
from lab.score import score

ROOT = Path(__file__).resolve().parent.parent

BRIEF = """# Your task

Improve `method.py`. It teaches one small neural network several tasks in a row, and the network must
stay good at the old ones.

You may only edit `method.py`. After each version it is scored for you and the result is added to `SCORES.md`.

## The function

`learn_task(model, x, y, memory)` is called once for each task, each time in a new process.

- `model`: a network of 784, 200, 200 and 10 units with ReLU. Train it in place.
- `x`: up to 10,000 images, shape (n, 784), whole numbers from 0 to 255. The network is scored on `x / 255`.
- `y`: labels from 0 to 9.
- `memory`: the dict of tensors you returned last time, or `{}` for the first task.
- Return the dict to carry forward. It may hold 2 MiB in total.

## The two benchmarks

- **Split:** five tasks with two digits each. The network is not told which task a test image is from.
- **Permuted:** ten tasks with all ten digits, where each task scrambles the pixels in its own way.

The score is the average accuracy over all tasks after the last one. Forgetting is also shown.

## Rules

- Imports: `torch`, `torch.nn`, `torch.nn.functional`, `torch.optim`, `numpy`, `math` and `copy` only.
- No files, network access or other programs. The file must stay under 20,000 bytes.
- Each task has 90 seconds on one CPU core.
- The final score uses random seeds and images that you will not see, so tuning to `SCORES.md` won't help.
"""


def new_workspace(folder):
    folder = Path(folder)
    folder.mkdir(parents=True)
    start = (ROOT / "baselines" / "naive.py").read_text(encoding="utf-8")
    for name, text in (("method.py", start), ("BRIEF.md", BRIEF), ("SCORES.md", "# Scores\n\n")):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")


def submit(folder, log, note=""):
    """Score the workspace's method on the development seeds. Failures are logged like any other result."""
    folder, log = Path(folder), Path(log)
    log.mkdir(parents=True, exist_ok=True)
    book = log / "log.jsonl"
    number = len(book.read_text(encoding="utf-8").splitlines()) + 1 if book.exists() else 1
    source = (folder / "method.py").read_text(encoding="utf-8")
    copy = log / f"{number:03}.py"
    copy.write_text(source, encoding="utf-8", newline="\n")

    entry = {"number": number, "time": datetime.now(UTC).isoformat(timespec="seconds"), "note": note}
    try:
        check_source(source)
        entry |= {"status": "scored", "scores": next(iter(score([copy]).values()))}
        line = ", ".join(f"{bench} {100 * s['accuracy']:.1f}% (forgetting {100 * s['forgetting']:.1f})"
                         for bench, s in entry["scores"].items())  # fmt: skip
    except Rejected as e:
        entry |= {"status": "rejected", "reason": str(e)}
        line = f"rejected: {e}"
    with book.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
    with (folder / "SCORES.md").open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"{number}. {line}. {note}\n")
    return entry


if __name__ == "__main__":
    raw = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=raw)
    parser.add_argument("folder")
    parser.add_argument("--new", action="store_true")
    parser.add_argument("--note", default="")
    args = parser.parse_args()
    if args.new:
        new_workspace(args.folder)
        print(f"Made {args.folder}")
    else:
        print(json.dumps(submit(args.folder, ROOT / "results" / Path(args.folder).name, args.note), indent=2))

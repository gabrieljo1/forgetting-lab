"""Hashes of the evaluator, so an edit to it can't go unnoticed.

    python -m lab.seal            check
    python -m lab.seal --update   re-seal after a deliberate change
"""
import hashlib
import json
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parent
LOCK = LAB.parent / "SEAL.json"


class SealBroken(Exception):
    pass


def _hashes(folder):
    # Git may change line endings on Windows, which is not an edit.
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(Path(folder).glob("*.py"))}  # fmt: skip


def verify(folder=LAB, lock=LOCK):
    sealed, found = json.loads(Path(lock).read_text(encoding="utf-8")), _hashes(folder)
    changed = sorted(k for k in sealed.keys() | found.keys() if sealed.get(k) != found.get(k))
    if changed:
        raise SealBroken("the evaluator has changed: " + ", ".join(changed))


def update(folder=LAB, lock=LOCK):
    Path(lock).write_text(json.dumps(_hashes(folder), indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if "--update" in sys.argv:
        update()
    verify()
    print("The evaluator matches its seal.")

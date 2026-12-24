"""Runs in its own process: trains one task with the proposal, then exits.

It is given the training images, the current weights and the method's memory. It never gets the
evaluation images or their location.
"""
import os
import sys
import sysconfig
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lab.model import new_model  # noqa: E402

BLOCKED = ("socket.", "subprocess.", "shutil.", "winreg.", "ctypes.dlopen", "os.system", "os.exec",
           "os.spawn", "os.posix_spawn", "os.fork", "os.startfile", "os.remove", "os.rename", "os.mkdir",
           "os.rmdir", "os.link", "os.symlink", "os.truncate", "os.putenv", "os.kill")  # fmt: skip


def lock_down():
    """From here on, only reading installed Python libraries is allowed. Audit hooks can't be removed."""
    paths = sysconfig.get_paths()
    libraries = tuple(os.path.normcase(os.path.realpath(paths[k])) + os.sep
                      for k in ("stdlib", "platstdlib", "purelib", "platlib"))  # fmt: skip
    writing = os.O_WRONLY | os.O_RDWR | os.O_CREAT

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            path = os.fsdecode(path) if isinstance(path, (str, bytes)) else ""
            reading = (mode is None or not set(mode) & set("wax+")) and not (flags or 0) & writing
            if not reading or not os.path.normcase(os.path.realpath(path)).startswith(libraries):
                raise PermissionError(f"blocked: {event} {path}")
        elif event.startswith(BLOCKED):
            raise PermissionError(f"blocked: {event}")

    sys.addaudithook(hook)


def warm_up():
    """PyTorch loads some system libraries on first use. Do that before the lock-down, not after."""
    model = new_model()
    for kind in (torch.optim.Adam, torch.optim.SGD):
        optimiser = kind(model.parameters(), lr=0.0)
        model(torch.zeros(2, 784)).sum().backward()
        optimiser.step()


def main(method_path, in_path, out_path, seed):
    torch.set_num_threads(1)
    warm_up()
    torch.manual_seed(seed)
    np.random.seed(seed)
    source = Path(method_path).read_text(encoding="utf-8")
    with np.load(in_path, allow_pickle=False) as f:
        given = {k: torch.from_numpy(f[k]) for k in f.files}
    model = new_model()
    model.load_state_dict({k[2:]: v for k, v in given.items() if k.startswith("w:")})
    memory = {k[2:]: v for k, v in given.items() if k.startswith("m:")}

    with open(out_path, "wb") as out:
        lock_down()
        space = {"__name__": "method"}
        exec(compile(source, "method.py", "exec"), space)
        memory = space["learn_task"](model, given["x"], given["y"], memory) or {}
        arrays = {f"w:{k}": v.detach().numpy() for k, v in model.state_dict().items()}
        arrays |= {f"m:{k}": torch.as_tensor(v).detach().numpy() for k, v in memory.items()}
        np.savez(out, **arrays)


if __name__ == "__main__":
    main(*sys.argv[1:4], int(sys.argv[4]))

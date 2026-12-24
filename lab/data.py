"""MNIST, downloaded once from PyTorch's public mirror and checked against its published MD5s."""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FOLDER = Path(__file__).resolve().parent.parent / "data"
FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
VALIDATION = 10_000


def _read(name):
    path = FOLDER / name
    if not path.exists():
        FOLDER.mkdir(exist_ok=True)
        with urllib.request.urlopen(MIRROR + name, timeout=60) as reply:
            path.write_bytes(reply.read())
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != FILES[name]:
        raise ValueError(f"{path} is damaged. Delete it and run again.")
    data = gzip.decompress(raw)
    if "images" in name:
        return np.frombuffer(data, np.uint8, offset=16).reshape(-1, 784)
    return np.frombuffer(data, np.uint8, offset=8).astype(np.int64)


def load(sealed):
    """Training images, then the images to score on: validation, or the MNIST test set if sealed."""
    train_x, train_y, test_x, test_y = (_read(name) for name in FILES)
    fit, held = slice(None, -VALIDATION), slice(-VALIDATION, None)
    if sealed:
        return train_x[fit], train_y[fit], test_x, test_y
    return train_x[fit], train_y[fit], train_x[held], train_y[held]

import hashlib
import json
import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch


def batches(it, n):
    it = iter(it)
    while block := list(islice(it, n)):
        yield block


def seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dump(path: Path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str), encoding="utf8"
    )
    tmp.replace(path)


def ratio(a, b):
    return float(a / b) if b else None

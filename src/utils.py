import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def digest(path):
    with open(path, "rb") as f:
        hasher = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            hasher.update(block)
        return hasher.hexdigest()


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as handle:
        tmp = Path(handle.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    atomic(
        path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")
    )


def save_pt(path, state):
    atomic(path, lambda p: torch.save(state, p))


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True)

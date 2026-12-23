"""Small, deterministic software-test inputs. No faces or benchmark data."""

import numpy as np
from PIL import Image


def make_pairs(folder, n, seed):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = np.random.default_rng(seed)
    for i in range(n):
        pixels = rng.integers(0, 256, (20, 20, 3), dtype=np.uint8)
        for label in (0, 1):
            img = Image.fromarray(pixels).resize((240, 240))
            if label:
                img.paste((54, 122, 150), (70, 82, 124, 146))
            path = folder / f"{i}_{label}.png"
            img.save(path)
            rows.append(
                dict(path=str(path), label=label, source=str(i), identity="", category="fixture")
            )
    return rows

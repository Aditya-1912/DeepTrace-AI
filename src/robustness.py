from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from scipy.special import expit

from .dataset import loader
from .evaluate import metrics, predict, table
from .preprocessing import jpeg

CASES = [
    *(("jpeg", q) for q in (90, 70, 50, 30)),
    *(("resolution", n) for n in (224, 160, 128, 96)),
    ("blur", 1.2),
    ("brightness", 0.8),
    ("brightness", 1.2),
    ("contrast", 0.8),
    ("contrast", 1.2),
    ("noise", 5),
]


def perturb(image, index, kind, amount, seed):
    if kind == "jpeg":
        return jpeg(image, amount)
    if kind == "resolution":
        return image.resize((amount, amount), Image.Resampling.BILINEAR)
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(amount))
    if kind == "brightness":
        return ImageEnhance.Brightness(image).enhance(amount)
    if kind == "contrast":
        return ImageEnhance.Contrast(image).enhance(amount)
    if kind != "noise":
        raise ValueError("Unknown transformation")
    rgb = np.asarray(image)
    noise = np.random.default_rng(seed + index).normal(0, amount, rgb.shape)
    return Image.fromarray(np.clip(rgb + noise, 0, 255).astype("uint8"))


def robustness(detector, test, cfg, out):
    base = metrics(test.label, test.score, detector.threshold)
    rows = [dict(condition="clean", **base)]
    for kind, amount in CASES:
        change = partial(perturb, kind=kind, amount=amount, seed=cfg["seed"])
        z, _ = predict(detector.model, loader(test, cfg, change=change))
        rows.append(
            dict(
                condition=f"{kind} {amount}",
                **metrics(test.label, expit(z / detector.temperature), detector.threshold),
            )
        )
    frame = pd.DataFrame(rows)
    cols = []
    for field in ("accuracy", "f1", "roc_auc"):
        col = "delta_" + field
        frame[col] = frame[field] - base[field]
        cols.append(col)
    table(frame, out, "robustness")
    ax = frame.set_index("condition")[cols].plot.bar(
        figsize=(11, 5), color=["#2577cf", "#1db5a0", "#734cb5"]
    )
    ax.set_ylabel("Change vs clean (fraction)")
    plt.tight_layout()
    ax.figure.savefig(out / "figures/robustness.png")
    plt.close(ax.figure)
    return frame

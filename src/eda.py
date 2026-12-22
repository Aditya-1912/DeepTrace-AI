import json

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .splitting import near_pairs
from .utils import save_json


def explore(df, out, cfg):
    df.to_csv(out / "manifests/inventory.csv", index=False)
    valid = df[df.phash.notna()] if "phash" in df else df.iloc[:0]
    if valid.empty:
        raise ValueError("All images failed decoding")
    summary = {
        "records": len(df),
        "corrupt": len(df) - len(valid),
        "label_counts": df.label.value_counts().to_dict(),
        "formats": valid.groupby(["label", "format"])
        .size()
        .to_frame("n")
        .reset_index()
        .to_dict("records"),
        "duplicate_files": int(valid.sha256.duplicated().sum()),
        "near_pairs_including_exact": sum(
            1 for _ in near_pairs(valid.phash, cfg["phash_distance"])
        ),
        "face_detection_rate": None if cfg["smoke"] else float((valid.face_count > 0).mean()),
        "multiple_faces": int((valid.face_count > 1).sum()),
        "fixture": cfg["smoke"],
    }
    save_json(out / "results/eda.json", summary)
    cols = [
        "width",
        "height",
        "red",
        "green",
        "blue",
        "bpp",
        "jpeg_quant",
        "border_mean",
        "corner_edges",
    ]
    cols = [col for col in cols if valid[col].notna().any()]
    valid.assign(detected=valid.face_count.gt(0)).groupby("label")[cols + ["detected"]].agg(
        ["mean", "std", "median", "min", "max"]
    ).to_csv(out / "results/shortcuts.csv")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for ax, field in zip(axes.flat, ["width", "height", "bpp", "border_mean", "corner_edges"]):
        sns.histplot(valid, x=field, hue="label", ax=ax, bins=20, element="step")
    for label, part in valid.groupby("label"):
        hist = np.sum([json.loads(v) for v in part.intensity], axis=0)
        axes[1, 2].plot(np.arange(32) * 8, hist / hist.sum(), label=str(label))
    axes[1, 2].set_title("Pixel intensity")
    axes[1, 2].legend()
    fig.suptitle(
        "Software fixtures only"
        if cfg["smoke"]
        else "Acquisition audit • 0 original / 1 manipulated"
    )
    fig.savefig(out / "figures/eda.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    for ax, col in zip(axes, ["red", "green", "blue"]):
        sns.histplot(valid, x=col, hue="label", ax=ax, bins=24, element="step")
    fig.savefig(out / "figures/channels.png")
    plt.close(fig)
    return summary

"""Evaluate a fixed detector on a separately authorized labeled image manifest."""

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.special import expit

from .dataset import inspect, loader
from .evaluate import curves, metrics, predict, table
from .inference import load_detector
from .splitting import groups
from .utils import digest


def check_independent(reference, external, distance):
    if external.empty or set(external.label) != {0, 1}:
        raise ValueError("Need external detections from both classes")
    combined = pd.concat([reference, external], ignore_index=True)
    ids = groups(combined, distance)
    if set(ids[: len(reference)]) & set(ids[len(reference) :]):
        raise ValueError("External records overlap development or test data")


def evaluate_external(run, manifest):
    metadata = json.loads((run / "results/provenance.json").read_text())
    cfg = metadata["config"]
    detector = load_detector(run / "checkpoints/detector.pt")
    if cfg["smoke"] or metadata["run"] != detector.run:
        raise ValueError("Research run required")
    rows = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if (
        not {"path", "source", "label"} <= set(rows)
        or not rows.label.isin(["0", "1"]).all()
        or rows.source.str.strip().eq("").any()
    ):
        raise ValueError("Expected paths, nonempty source IDs, and binary labels")
    rows["path"] = [str((manifest.parent / p).resolve()) for p in rows.path]
    rows.label = rows.label.astype(int)
    inventory = inspect(rows.to_dict("records"), cfg)
    valid = inventory[inventory.error.eq("")].reset_index(drop=True)
    reference = pd.read_csv(run / "manifests/split.csv", dtype=str, keep_default_na=False)
    check_independent(reference, valid, cfg["phash_distance"])
    z, ms = predict(detector.model, loader(valid, {**cfg, "workers": 0}))
    scores = expit(z / detector.temperature)
    values = metrics(valid.label, scores, detector.threshold)
    name = "external_" + digest(manifest)[:12]
    table(
        pd.DataFrame([dict(total=len(rows), scored=len(valid), ms_per_image=ms, **values)]),
        run,
        name,
    )
    curves(valid.label, scores, detector.threshold, name, run)
    return run / f"results/{name}.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(evaluate_external(args.run, args.manifest))

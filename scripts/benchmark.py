"""Measure warm CPU forward latency on a fixed tensor, independent of classification quality."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from src.config import STAGES
from src.models import build, counts
from src.utils import load_pt


@torch.inference_mode()
def benchmark(run):
    torch.set_num_threads(2)
    x = torch.zeros(1, 3, 224, 224)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["stage", "parameters", "trainable", "bytes", "median_ms", "p95_ms", "fixture"])
    for stage in STAGES:
        path = run / f"checkpoints/{stage}.best.pt"
        state = load_pt(path)
        model = build(stage).eval()
        model.load_state_dict(state["model"])
        for _ in range(10):
            model(x)
        timings = []
        for _ in range(50):
            start = perf_counter_ns()
            model(x)
            timings.append((perf_counter_ns() - start) / 1e6)
        writer.writerow(
            [
                stage,
                counts(model)["parameters"],
                counts(model)["trainable"],
                path.stat().st_size,
                round(np.median(timings), 2),
                round(np.percentile(timings, 95), 2),
                state["fixture"],
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    benchmark(parser.parse_args().run)

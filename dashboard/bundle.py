"""Verify a private Colab serving export before loading its tensors or charts."""

import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from src.config import ROOT
from src.serving import FILES, MAX
from src.utils import digest

BUNDLED = ROOT / "model"
MANIFEST_DIGEST = "09ec2347af101216a55dbbbb43425a1a7ab4003e58ca26acba2d1b4a2cd61742"


def verify_model(folder):
    """Verify the exact deployment files in a private clone before loading tensors."""
    manifest = (folder / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST_DIGEST:
        raise ValueError("Incorrect model manifest")
    expected = manifest.decode("ascii").splitlines()
    measured = [f"{digest(folder / name)}  {name}" for name in FILES]
    if measured != expected:
        raise ValueError("Model contents differ from the verified export")
    return folder / "checkpoints/detector.pt"


def unpack(archive, checksum, dest):
    # Use the same bytes for verification and reading. Never extract member paths.
    if archive.stat().st_size > MAX:
        raise ValueError("The serving archive exceeds the size limit.")
    data = archive.read_bytes()
    if len(data) > MAX or hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("The serving archive failed SHA-256 verification.")
    with ZipFile(io.BytesIO(data)) as z:
        if sorted(z.namelist()) != sorted(FILES) or sum(i.file_size for i in z.infolist()) > MAX:
            raise ValueError("Unexpected serving archive contents.")
        for name in FILES:
            target = Path(dest) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(name))


def check_record(row):
    cells = [row[k] for k in ("tn", "fp", "fn", "tp")]
    if not all(math.isfinite(val) and val == int(val) for val in cells):
        raise ValueError("Expected integer counts in the confusion matrix.")
    tn, fp, fn, tp = map(int, cells)
    positives, negatives = tp + fn, tn + fp
    if min(tn, fp, fn, tp) < 0 or not positives or not negatives:
        raise ValueError("The confusion matrix must include both classes.")
    derived = {
        "accuracy": (tp + tn) / (positives + negatives),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / positives,
        "specificity": tn / negatives,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (tp / positives + tn / negatives) / 2,
        "fpr": fp / negatives,
        "fnr": fn / positives,
    }
    if any(not math.isclose(row[key], value, abs_tol=1e-8) for key, value in derived.items()):
        raise ValueError("The classification metrics disagree with the confusion matrix.")
    if not all(0 <= row[key] <= 1 for key in ("roc_auc", "average_precision", "brier")):
        raise ValueError("Invalid evaluation metric.")
    return positives, negatives


def read_results(folder, detector):
    p = folder / "results"
    provenance = json.loads((p / "provenance.json").read_text())
    if provenance["config"]["smoke"] or provenance["run"] != detector.run:
        raise ValueError("The evaluation files do not match the loaded model.")
    validation, test, stress, errors = [
        pd.read_csv(p / (name + ".csv")) for name in ("validation", "test", "robustness", "errors")
    ]
    if (
        len(test) != 1
        or len(validation) != 3
        or "trainable" not in validation
        or set(validation.stage) != {"cnn", "frozen", "finetune"}
    ):
        raise ValueError("Incomplete model comparison.")
    best = max(validation.to_dict("records"), key=lambda r: (r["roc_auc"], r["balanced_accuracy"]))
    if (
        best["stage"] != test.stage.iloc[0]
        or detector.stage != best["stage"]
        or not math.isclose(best["threshold"], detector.threshold)
        or not math.isclose(best["temperature"], detector.temperature)
    ):
        raise ValueError("The selected model and saved operating point disagree.")
    if len({check_record(row) for row in validation.to_dict("records")}) != 1:
        raise ValueError("Validation class counts differ between stages.")
    heldout = test.iloc[0]
    counts = check_record(heldout)
    if (
        len(stress) < 2
        or stress.condition.duplicated().any()
        or "clean" not in set(stress.condition)
    ):
        raise ValueError("Expected unique conditions and a clean reference.")
    reference = stress[stress.condition == "clean"].iloc[0]
    for key in ("tn", "fp", "fn", "tp", "roc_auc", "average_precision", "brier"):
        if not math.isclose(reference[key], heldout[key], abs_tol=1e-8):
            raise ValueError("Robustness reference differs from the test set.")
    for row in stress.to_dict("records"):
        if check_record(row) != counts or any(
            not math.isclose(row[k] - heldout[k], row["delta_" + k], abs_tol=1e-8)
            for k in ("accuracy", "f1", "roc_auc")
        ):
            raise ValueError("Invalid robustness comparison.")
    errors = errors[
        ["category", "format", "face_count", "n", "error_rate", "mean_bpp", "mean_width"]
    ]
    if (
        not errors.error_rate.between(0, 1).all()
        or not ((errors.n > 0) & (errors.n % 1 == 0)).all()
    ):
        raise ValueError("Invalid error group.")
    if errors.n.sum() != sum(counts) or not math.isclose(
        (errors.n * errors.error_rate).sum(), heldout.fp + heldout.fn, abs_tol=1e-8
    ):
        raise ValueError("Error totals differ from the test set.")
    return validation, test, stress, errors

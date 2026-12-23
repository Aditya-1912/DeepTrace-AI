"""Recheck only the 20 reference test pairs using the bundled model and fixed threshold."""

import argparse
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2

from dashboard.bundle import BUNDLED, read_results, verify_model
from src.config import LABELS, ROOT
from src.download_data import ARCHIVES, BASE, fetch
from src.evaluate import metrics
from src.inference import analyze, load_detector
from src.utils import atomic


def reference_pairs():
    with (ROOT / "configs/sample_pairs.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    if [int(r["pair"]) for r in rows] != list(range(1, 21)):
        raise ValueError("Expected 20 fixed test pairs")
    for row in rows:
        for label, kind in enumerate(("real", "fake")):
            name = f"test/{kind}/pair_{int(row['pair']):03d}_{kind}.jpg"
            yield name, label, row["basename_sha256"], row[f"{kind}_sha256"]


def verified_bytes(archive, info, expected):
    if info.file_size > 16_000_000:
        raise ValueError("Image exceeds size limit")
    data = archive.read(info)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Image differs from the original split. Restore the default pairs.")
    return data


def from_export(path):
    # Ignore any labels and prior scores supplied by the ZIP. Use the fixed reference.
    with ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("Duplicate ZIP members")
        for name, label, _, expected in reference_pairs():
            if name not in z.NameToInfo:
                raise ValueError(f"Missing {name}. Restore all 20 default test pairs.")
            yield name, label, verified_bytes(z, z.getinfo(name), expected)


def from_publisher():
    for label, category in enumerate(("wiki", "insight")):
        dest = ROOT / "data" / f"{category}.zip"
        path = fetch(f"{BASE}/{category}.zip", dest, *ARCHIVES[category])
        with ZipFile(path) as z:
            members = {}
            for info in z.infolist():
                member = PurePosixPath(info.filename)
                if info.is_dir() or "__MACOSX" in member.parts:
                    continue
                key = hashlib.sha256(member.name.encode()).hexdigest()
                members.setdefault(key, []).append(info)
            for name, target, key, expected in reference_pairs():
                if target == label:
                    if len(members.get(key, [])) != 1:
                        raise ValueError(f"Missing or ambiguous match for {name}")
                    yield name, target, verified_bytes(z, members[key][0], expected)


def evaluate(images, detector):
    rows = []
    for name, target, data in images:
        try:
            _, _, result = analyze(data, detector)
        except ValueError as exc:
            raise ValueError(f"Cannot score {name}. Incomplete evaluation. {exc}") from exc
        decision = result["label"]
        rows.append(
            dict(
                file=name,
                actual=LABELS[target],
                predicted=LABELS[decision],
                manipulation_score=result["score"],
                threshold=detector.threshold,
                outcome=("True negative", "False positive", "False negative", "True positive")[
                    2 * target + decision
                ],
                face_count=result["face_count"],
            )
        )
    if len(rows) != 40 or {r["file"] for r in rows} != {name for name, *_ in reference_pairs()}:
        raise ValueError("Incomplete evaluation. Expected 40 unique test images.")
    rows.sort(key=lambda r: (Path(r["file"]).stem[:8], r["actual"]))
    stats = metrics(
        [LABELS.index(r["actual"]) for r in rows],
        [r["manipulation_score"] for r in rows],
        detector.threshold,
    )
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--zip", type=Path, help="Default DeepTrace-Image-Pairs.zip from Colab")
    mode.add_argument(
        "--download", action="store_true", help="Cache 2.85 GB from DeepFakeFace under data/"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = load_detector(verify_model(BUNDLED))
    _, original, _, _ = read_results(BUNDLED, model)
    rows, stats = evaluate(from_export(args.zip) if args.zip else from_publisher(), model)
    report = io.StringIO()
    writer = csv.DictWriter(report, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    dest = ROOT / "runs/pairs/predictions.csv"
    atomic(dest, lambda path: path.write_text(report.getvalue(), newline=""))
    print(f"{model.run} | Manipulated is positive | threshold {model.threshold:.2%}")
    print("40 images from the original 630-image test split")
    for key in ("accuracy", "precision", "recall", "f1"):
        print(f"{key:10} {stats[key]:.2%}   full split {original.iloc[0][key]:.2%}")
    print("Rows are actual labels. Columns are predictions (Authentic, Manipulated).")
    print(f"Authentic     {stats['tn']:3} {stats['fp']:3}")
    print(f"Manipulated   {stats['fn']:3} {stats['tp']:3}")
    print(dest)


if __name__ == "__main__":
    main()

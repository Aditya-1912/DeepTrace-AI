"""Offline check of the private clone, including an actual CPU prediction."""

from pathlib import Path

import matplotlib

from dashboard.bundle import BUNDLED, read_results, verify_model
from src.inference import analyze, load_detector


def main():
    detector = load_detector(verify_model(BUNDLED))
    _, test, _, _ = read_results(BUNDLED, detector)
    row = test.iloc[0]
    print(f"Verified {detector.run} on CPU ({detector.stage}, threshold {detector.threshold:.2%}).")
    count = int(row.tn + row.fp + row.fn + row.tp)
    print(f"Saved evaluation: {int(row.tn + row.tp)}/{count} correct ({row.accuracy:.2%}).")
    photo = Path(matplotlib.get_data_path()) / "sample_data/grace_hopper.jpg"
    _, _, result = analyze(photo.read_bytes(), detector)
    print(f"Offline image check passed. Sample manipulation score {result['score']:.2%}.")


if __name__ == "__main__":
    main()

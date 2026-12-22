"""Create portable reports in memory. Never include private originals or paths."""

import json

DISCLAIMER = "Research prototype. A model score or heatmap cannot establish authenticity. Scores near the threshold warrant extra caution."


def report(result, elapsed):
    note = "Only the largest detected face is analyzed. "
    if "frames" in result:
        note += "Video score is the mean across sampled frames with faces. Audio and temporal consistency are not analyzed."
    payload = {
        "application": "DeepTrace AI",
        "scope": note,
        "warning": DISCLAIMER,
        "positive_class": "Manipulated",
        "processing_seconds": round(elapsed, 4),
        "analysis": result,
    }
    return json.dumps(payload, indent=2, allow_nan=False).encode()

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import expit

from .config import LABELS
from .face_detection import faces
from .models import build
from .preprocessing import decode, transform
from .utils import load_pt


@dataclass
class Detector:
    model: torch.nn.Module
    stage: str
    threshold: float
    temperature: float
    size: int
    margin: float
    run: str

    def scores(self, crops):
        if not crops:
            raise ValueError("No face crops to score")
        convert = transform(self.size)
        x = torch.stack([convert(c) for c in crops]).to(next(self.model.parameters()).device)
        self.model.eval()
        with torch.no_grad():
            values = self.model(x).flatten().cpu().double().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Invalid model output")
        return expit(values / self.temperature)

    def decision(self, score):
        if not 0 <= score <= 1:
            raise ValueError("Invalid score")
        label = int(score >= self.threshold)
        return dict(
            label=label,
            category=LABELS[label],
            score=float(score),
            threshold=self.threshold,
            near_threshold=bool(abs(score - self.threshold) <= 0.10),
            stage=self.stage,
            run=self.run,
        )


def load_detector(path, device="cpu", allow_fixture=False):
    obj = load_pt(path)
    if (
        obj.get("schema") != 1
        or obj.get("positive") != "Manipulated"
        or (obj.get("fixture", True) and not allow_fixture)
    ):
        raise ValueError("A trained research checkpoint is required.")
    if not (
        0 < obj["threshold"] < 1
        and math.isfinite(obj["temperature"])
        and obj["temperature"] > 0
        and obj["size"] == 224
        and 0 <= obj["margin"] <= 0.5
    ):
        raise ValueError("Invalid detector settings")
    model = build(obj["stage"])
    model.load_state_dict(obj["model"])
    model.eval().to(device)
    return Detector(
        model, **{k: obj[k] for k in ("stage", "threshold", "temperature", "size", "margin", "run")}
    )


def analyze(data, detector):
    image = decode(data)
    boxes = faces(image, detector.margin)
    if not boxes:
        raise ValueError("No frontal face detected. Try a clearer, front-facing image.")
    crop = image.crop(boxes[0])
    result = detector.decision(detector.scores([crop])[0])
    return image, crop, dict(**result, face_count=len(boxes), box=boxes[0])

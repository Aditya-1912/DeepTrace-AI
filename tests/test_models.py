import numpy as np
import pytest
import torch
from scipy.special import expit
from torch import nn

from src.config import config
from src.evaluate import metrics, tune
from src.explainability import gradcam
from src.inference import Detector, analyze, load_detector
from src.models import build, counts, train_mode
from src.preprocessing import decode
from src.robustness import CASES, perturb
from src.train import fit
from src.utils import digest, load_pt, save_pt


@pytest.mark.parametrize(
    "stage,n,total",
    [("cnn", 421921, 421921), ("frozen", 1281, 4008829), ("finetune", 1122865, 4008829)],
)
def test_architecture_and_step(stage, n, total):
    model = build(stage)
    assert counts(model) == dict(parameters=total, trainable=n)
    train_mode(model, stage)
    if stage != "cnn":
        assert not any(
            m.training for m in model.features.modules() if isinstance(m, nn.BatchNorm2d)
        )
        assert not any(p.requires_grad for p in model.features[0].parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    before = model.classifier[-1].weight.detach().clone()
    logits = model(torch.randn(2, 3, 224, 224))
    assert logits.shape == (2, 1)
    loss = nn.BCEWithLogitsLoss()(logits.flatten(), torch.tensor([0.0, 1.0]))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    opt.step()
    assert not torch.equal(before, model.classifier[-1].weight)


@pytest.mark.parametrize("stage", ["cnn", "frozen", "finetune"])
def test_cam_and_cleanup(stage, face):
    model = build(stage)
    for label in (0, 1):
        with torch.no_grad():
            cam = gradcam(model, decode(face), label)
        assert (
            cam.shape == (224, 224) and np.isfinite(cam).all() and 0 <= cam.min() <= cam.max() <= 1
        )
        assert not model.features[-1]._forward_hooks
        assert all(p.grad is None for p in model.parameters())


def test_signed_cam(face):
    model = nn.Sequential()
    model.add_module("features", nn.Sequential(nn.Conv2d(3, 1, 1, bias=False), nn.ReLU()))
    model.features[0].weight.data.fill_(1.0)
    model.add_module("pool", nn.AdaptiveAvgPool2d(1))
    assert gradcam(model, decode(face), 1).max() == 1.0
    assert gradcam(model, decode(face), 0).max() == 0.0
    model.add_module("broken", nn.Linear(100, 2))
    with pytest.raises(RuntimeError):
        gradcam(model, decode(face), 1)
    assert not model.features[-1]._forward_hooks


def test_training_resume_and_completed_stage(tmp_path, dataset):
    cfg = config(True)
    cfg["epochs"]["cnn"] = 2
    device = torch.device("cpu")
    first = tmp_path / "first"
    control = tmp_path / "control"
    # Interrupt after one epoch by simulating a lost runtime on the second train pass.
    from unittest.mock import patch

    from src.train import epoch

    count = 0

    def fail(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 3:
            raise InterruptedError
        return epoch(*args, **kwargs)

    with patch("src.train.epoch", fail), pytest.raises(InterruptedError):
        fit("cnn", dataset, cfg, first, device)
    path = first / "checkpoints/cnn.last.pt"
    state = load_pt(path)
    assert (
        not state["done"] and state["optimizer"]["state"] and state["scheduler"]["last_epoch"] == 1
    )
    fit("cnn", dataset, cfg, first, device)
    fit("cnn", dataset, cfg, control, device)
    expected = load_pt(control / "checkpoints/cnn.last.pt")
    actual = load_pt(path)
    assert actual["done"] and actual["history"] == expected["history"]
    assert all(torch.equal(v, expected["model"][k]) for k, v in actual["model"].items())
    previous = digest(path)
    fit("cnn", dataset, cfg, first, device)
    assert previous == digest(path)


def test_scores_threshold_and_loading(face, tmp_path):
    model = build("cnn").eval()
    d = Detector(model, "cnn", 0.7, 1.4, 224, 0.2, "software-test")
    im, crop, result = analyze(face, d)
    assert result["face_count"] >= 1
    scores = d.scores([crop, crop])
    assert np.allclose(scores, result["score"], atol=1e-6)
    assert d.decision(0.7)["category"] == "Manipulated" and d.decision(0.6999)["label"] == 0
    with pytest.raises(ValueError):
        analyze(b"broken", d)
    path = tmp_path / "artifact.pt"
    save_pt(
        path,
        dict(**vars(d), schema=1, positive="Manipulated", fixture=True)
        | {"model": model.state_dict()},
    )
    with pytest.raises(ValueError, match="trained"):
        load_detector(path)
    restored = load_detector(path, allow_fixture=True)
    assert restored.scores([crop])[0] == result["score"]
    assert restored.threshold == d.threshold and restored.temperature == d.temperature


def test_calibration_and_metrics():
    z = np.array([-2.0, -1.0, 1.0, 2.0])
    y = np.array([0, 0, 1, 1])
    temp, t = tune(y, z)
    assert 0.25 <= temp <= 8 and t == 0.5
    assert metrics(y, expit(z / temp), t)["roc_auc"] == 1
    result = metrics(y, [0.6, 0.4, 0.3, 0.8], 0.5)
    assert result["fp"] == result["tn"] == result["fn"] == result["tp"] == 1
    for k in [
        "accuracy",
        "precision",
        "specificity",
        "f1",
        "recall",
        "balanced_accuracy",
        "fpr",
        "fnr",
    ]:
        assert result[k] == 0.5


def test_perturbations(face):
    assert len(set(CASES)) == 14
    for kind, amount in CASES:
        altered = perturb(decode(face), 1, kind, amount, 42)
        assert altered.mode == "RGB"
        if kind == "resolution":
            assert altered.size == (amount, amount)
        if kind == "noise":
            assert np.array_equal(altered, perturb(decode(face), 1, kind, amount, 42))


def test_cuda_batch_fallback(monkeypatch, dataset, tmp_path):
    batches = []

    def simulate(stage, df, cfg, *args):
        batches.append(cfg["batch"])
        if cfg["batch"] > 1:
            raise torch.cuda.OutOfMemoryError
        return [{"batch": 1}]

    monkeypatch.setattr("src.train._fit", simulate)
    history = fit("cnn", dataset, config(True), tmp_path, torch.device("cuda"))
    assert batches == [4, 2, 1] and history == [{"batch": 1}]

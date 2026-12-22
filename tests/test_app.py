import json

import cv2
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.inference import Detector
from src.preprocessing import decode
from src.reporting import report
from src.video_processing import analyze_frames, sample


def test_sampling(tmp_path):
    path = tmp_path / "frames.avi"
    video = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 96))
    for i in range(20):
        video.write(np.full((96, 96, 3), i * 10, dtype=np.uint8))
    video.release()
    frames = sample(path.read_bytes(), ".avi", 5)
    assert [i for i, t, im in frames] == [0, 4, 9, 14, 19]
    assert frames[-1][1] == 1.9 and frames[-1][2].getpixel((1, 1))[0] > 180
    for bad in (b"", b"garbage"):
        with pytest.raises(ValueError):
            sample(bad, ".mp4", 3)
    with pytest.raises(ValueError):
        sample(b"invalid", ".avi", 100)


def test_aggregation_and_report(face, monkeypatch):
    d = Detector(None, "cnn", 0.55, 1, 224, 0.2, "fixture")
    monkeypatch.setattr(d, "scores", lambda images: [0.3, 0.9])
    blank = (0, 0.0, Image.new("RGB", (224, 224)))
    with pytest.raises(ValueError, match="No frontal"):
        analyze_frames([blank], d)
    frames = [blank, (1, 0.1, decode(face)), (2, 0.2, decode(face))]
    result, crops = analyze_frames(frames, d)
    assert result["score"] == pytest.approx(0.6)
    assert result["scored"] == len(crops) == 2 and result["sampled"] == 3 and result["label"] == 1
    payload = json.loads(report(result, 1.2))
    assert payload["analysis"]["threshold"] == 0.55 and "Research prototype" in payload["warning"]


def test_app_pages_and_buttons(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPTRACE_RUN", str(tmp_path))
    at = AppTest.from_file("app.py", default_timeout=25).run()
    assert (
        not at.exception
        and not at.error
        and any("Model unavailable" in el.value for el in at.markdown)
    )
    at.button[0].click().run()
    assert at.radio[0].value == "Image Analysis"
    assert not at.metric
    at.radio[0].set_value("Home").run()
    at.button[1].click().run()
    assert at.radio[0].value == "Video Analysis"
    at.slider[0].set_value(9).run()
    assert at.slider[0].value == 9
    assert len(at.radio[0].options) == 6
    for value in at.radio[0].options:
        at.radio[0].set_value(value).run()
        assert not at.exception and not at.error and not at.metric


def test_corrupt_artifact(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPTRACE_RUN", str(tmp_path))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/detector.pt").write_bytes(b"broken")
    at = AppTest.from_file("app.py", default_timeout=25).run()
    assert not at.exception and at.warning and not at.metric


def test_upload_ui_with_isolated_test_double(monkeypatch, face, tmp_path):
    from unittest.mock import MagicMock

    import streamlit as st
    import torch

    from src.models import build

    monkeypatch.setenv("DEEPTRACE_RUN", str(tmp_path))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints/detector.pt").write_bytes(b"software-test")
    torch.manual_seed(42)
    d = Detector(build("cnn").eval(), "cnn", 0.5, 1.0, 224, 0.2, "test-only")
    monkeypatch.setattr("src.inference.load_detector", lambda path: d)
    media = MagicMock()
    media.getvalue.return_value = face
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: media)
    at = AppTest.from_file("app.py", default_timeout=25).run()
    at.radio[0].set_value("Image Analysis").run()
    assert not at.exception and not at.error and len(at.metric) == 4
    assert at.get("download_button")
    media.name = "test.mp4"
    monkeypatch.setattr(
        "src.video_processing.sample", lambda *a: [(0, 0.0, decode(face)), (1, 0.1, decode(face))]
    )
    at.radio[0].set_value("Video Analysis").run()
    assert not at.exception and not at.error and at.get("plotly_chart")
    assert at.selectbox and at.get("download_button")
    at.selectbox[0].select(1).run()
    assert not at.exception and not at.error

import shutil
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.bundle import BUNDLED, read_results, verify_model
from src.inference import load_detector


def test_verified_default_model():
    model = load_detector(verify_model(BUNDLED))
    _, test, _, _ = read_results(BUNDLED, model)
    assert model.run == "dff-1edfb4ccdddc1cf6"
    assert model.threshold == pytest.approx(0.32847587811860496)
    assert test.iloc[0][["tn", "fp", "fn", "tp"]].tolist() == [228, 87, 30, 285]


def test_private_clone_needs_no_release_token(monkeypatch):
    monkeypatch.delenv("DEEPTRACE_RUN", raising=False)
    monkeypatch.delenv("DEEPTRACE_ARTIFACT_URL", raising=False)
    monkeypatch.setenv("DEEPTRACE_GITHUB_TOKEN", "stale-test-placeholder")
    fetch = Mock(side_effect=AssertionError("Unexpected release download"))
    monkeypatch.setattr("dashboard.release.provision_release", fetch)
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert any("Research model loaded" in item.value for item in app.markdown)
    app.radio[0].set_value("Model Performance").run()
    assert not app.exception and not app.error and len(app.dataframe) == 4
    fetch.assert_not_called()


def test_corrupt_clone_disables_scoring(monkeypatch, tmp_path):
    folder = tmp_path / "model"
    shutil.copytree(BUNDLED, folder)
    monkeypatch.setattr("dashboard.bundle.BUNDLED", folder)
    monkeypatch.delenv("DEEPTRACE_RUN", raising=False)
    monkeypatch.delenv("DEEPTRACE_ARTIFACT_URL", raising=False)
    (folder / "checkpoints/detector.pt").write_bytes(b"bad file")
    app = AppTest.from_file("app.py", default_timeout=30).run()
    assert not app.exception and "Scoring disabled" in app.warning[0].value
    assert any("Model unavailable" in item.value for item in app.markdown)
    (folder / "SHA256SUMS").write_text("")
    with pytest.raises(ValueError, match="manifest"):
        verify_model(folder)

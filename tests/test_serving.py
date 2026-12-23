from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from dashboard.bundle import check_record, read_results, unpack
from src.evaluate import metrics
from src.serving import FILES, package, provision


def test_fixture_exclusion(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results/provenance.json").write_text('{"config":{"smoke":true}}')
    with pytest.raises(ValueError, match="fixtures"):
        package(tmp_path)


def test_serving_integrity(monkeypatch, tmp_path):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as z:
        for name in FILES:
            z.writestr(name, b"payload")

    class Response:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def iter_content(self, size):
            yield buffer.getvalue()

    monkeypatch.setattr("src.serving.requests.get", lambda *a, **kw: Response())
    url = "https://example.org/bundle"
    with pytest.raises(ValueError, match="digest"):
        provision(url, "a" * 64, tmp_path)
    assert not (tmp_path / "checkpoints/detector.pt").exists()
    provision(url, sha256(buffer.getvalue()).hexdigest(), tmp_path)
    assert all((tmp_path / name).read_bytes() == b"payload" for name in FILES)
    with ZipFile(buffer, "a") as z:
        z.writestr("../private.png", b"no")
    with pytest.raises(ValueError, match="contents"):
        provision(url, sha256(buffer.getvalue()).hexdigest(), tmp_path)


def test_package_and_dynamic_performance(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from PIL import Image
    from streamlit.testing.v1 import AppTest

    # Exercise the display and packaging contracts without loading a real checkpoint.
    monkeypatch.setenv("DEEPTRACE_RUN", str(tmp_path))
    detector = SimpleNamespace(run="dff-unit-test", stage="cnn", threshold=0.5, temperature=1.0)
    monkeypatch.setattr("src.inference.load_detector", lambda path: detector)
    row = metrics(np.array([0, 0, 1, 1]), np.array([0.2, 0.8, 0.9, 0.6]), 0.5)
    frames = {
        "test": [dict(stage="cnn", **row)],
        "validation": [
            dict(stage=s, temperature=1.0, threshold=0.5, trainable=1, **row)
            for s in ("cnn", "frozen", "finetune")
        ],
        "robustness": [
            dict(condition=c, delta_accuracy=0.0, delta_roc_auc=0.0, delta_f1=0.0, **row)
            for c in ("clean", "jpeg 50")
        ],
        "errors": [
            dict(
                category="fixture",
                format="JPEG",
                face_count=1,
                n=4,
                error_rate=0.25,
                mean_bpp=1.0,
                mean_width=224,
            )
        ],
    }
    for name in FILES:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".csv":
            pd.DataFrame(frames[p.stem]).to_csv(p, index=False)
        elif p.suffix == ".png":
            Image.new("RGB", (96, 96)).save(p)
        elif p.suffix == ".json":
            p.write_text('{"config":{"smoke":false},"run":"dff-unit-test"}')
        else:
            p.write_bytes(b"no actual model")
    (tmp_path / "figures/cam_private.png").write_bytes(b"excluded")
    checksum = package(tmp_path)
    bundle = tmp_path / "exports/serving.zip"
    assert sha256(bundle.read_bytes()).hexdigest() == checksum
    with ZipFile(bundle) as z:
        assert set(z.namelist()) == set(FILES)
        assert not any("cam_" in p or "manifest" in p for p in z.namelist())
    dest = tmp_path / "unpacked"
    unpack(bundle, checksum, dest)
    assert len(read_results(dest, detector)[1]) == 1
    detector.threshold = 0.2
    with pytest.raises(ValueError, match="operating point"):
        read_results(dest, detector)
    detector.threshold = 0.5
    for name, column, value, reason in [
        ("errors", "n", 2, "Error totals"),
        ("robustness", "delta_f1", 0.5, "robustness comparison"),
        ("validation", "accuracy", 0.0, "confusion matrix"),
    ]:
        path = dest / f"results/{name}.csv"
        pd.DataFrame(frames[name]).assign(**{column: value}).to_csv(path, index=False)
        with pytest.raises(ValueError, match=reason):
            read_results(dest, detector)
        pd.DataFrame(frames[name]).to_csv(path, index=False)
    at = AppTest.from_file("app.py", default_timeout=25).run()
    at.radio[0].set_value("Model Performance").run()
    assert not at.exception and not at.error and len(at.dataframe) == 4
    (tmp_path / "results/provenance.json").write_text(
        '{"config":{"smoke":false},"run":"different"}'
    )
    at.run()
    assert at.warning and not at.dataframe


def test_local_bundle_rejects_unexpected_members_and_digest(tmp_path):
    archive = tmp_path / "serving.zip"
    with ZipFile(archive, "w") as z:
        for name in FILES:
            z.writestr(name, b"payload")
        z.writestr("serving.sha256", b"extra")
    dest = tmp_path / "run"
    with pytest.raises(ValueError, match="SHA-256"):
        unpack(archive, "0" * 64, dest)
    with pytest.raises(ValueError, match="unexpected|Unexpected"):
        unpack(archive, sha256(archive.read_bytes()).hexdigest(), dest)
    assert not dest.exists()


@pytest.mark.parametrize(
    ("key", "value"), [("tn", 1.5), ("fn", -1), ("roc_auc", 1.1), ("recall", 0.25)]
)
def test_inconsistent_metrics_rejected(key, value):
    row = metrics([0, 0, 1, 1], [0.1, 0.7, 0.8, 0.9], 0.5)
    row[key] = value
    with pytest.raises(ValueError):
        check_record(row)

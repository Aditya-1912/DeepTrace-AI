from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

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
    monkeypatch.setattr(
        "src.inference.load_detector", lambda path: SimpleNamespace(run="dff-unit-test")
    )
    for name in FILES:
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".csv":
            p.write_text("category,count\nfixture,1\n")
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
    at = AppTest.from_file("app.py", default_timeout=25).run()
    at.radio[0].set_value("Model Performance").run()
    assert not at.exception and not at.error and len(at.dataframe) == 4
    (tmp_path / "results/provenance.json").write_text(
        '{"config":{"smoke":false},"run":"different"}'
    )
    at.run()
    assert at.warning and not at.dataframe

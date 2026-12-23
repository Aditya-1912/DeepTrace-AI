import csv
import hashlib
from zipfile import ZipFile

import nbformat
import pytest

from scripts import evaluate_pairs as pairs
from src.config import ROOT
from src.download_data import ARCHIVES, REVISION


def test_portable_reference_index():
    book = nbformat.read(ROOT / "notebooks/DeepTrace-Get-Images.ipynb", as_version=4)
    nbformat.validate(book)
    scope = {}
    for cell in book.cells:
        if cell.cell_type == "code":
            assert not cell.outputs and cell.execution_count is None
            # Load definitions only. No Colab calls, network access or Drive mount.
            exec(compile(cell.source.removesuffix("main()"), "pairs", "exec"), scope)
    assert not scope["USE_SAVED_SPLIT"]
    assert scope["ARCHIVES"] == ARCHIVES and scope["REVISION"] == REVISION
    assert scope["PAIR_INDEX"] == (ROOT / "configs/sample_pairs.csv").read_text()
    rows = scope["reference_pairs"]({"train": 10, "test": 20})
    assert len(rows) == len({r["sha256"] for r in rows}) == 60
    assert len({r["source"] for r in rows}) == 30
    actual = [
        (r["filename"], int(r["label"]), r["source"], r["sha256"])
        for r in rows
        if r["split"] == "test"
    ]
    assert len(actual) == 40 and actual == list(pairs.reference_pairs())


def test_publisher_and_export_agree_without_training_images(tmp_path, monkeypatch):
    def digest(data):
        return hashlib.sha256(data).hexdigest()

    (tmp_path / "configs").mkdir()
    monkeypatch.setattr(pairs, "ROOT", tmp_path)
    monkeypatch.setattr(pairs, "fetch", lambda url, dest, *_: tmp_path / dest.name)
    export = tmp_path / "export.zip"
    with (
        (tmp_path / "configs/sample_pairs.csv").open("w") as f,
        ZipFile(tmp_path / "wiki.zip", "w") as wiki,
        ZipFile(tmp_path / "insight.zip", "w") as insight,
        ZipFile(export, "w") as sample,
    ):
        writer = csv.writer(f)
        writer.writerow(["split", "pair", "basename_sha256", "real_sha256", "fake_sha256"])
        for i in range(1, 21):
            name = f"example_{i}.jpg"
            data = [f"image_{i}_{label}".encode() for label in range(2)]
            writer.writerow(["test", i, digest(name.encode()), *(digest(d) for d in data)])
            for z, kind, image in zip((wiki, insight), ("real", "fake"), data, strict=True):
                z.writestr("folder/" + name, image)
                sample.writestr(f"test/{kind}/pair_{i:03d}_{kind}.jpg", image)
        sample.writestr("train/fake/pair_001_fake.jpg", b"excluded")
        sample.writestr("labels.csv", b"untrusted")
    direct = list(pairs.from_publisher())
    assert len(direct) == 40 and sorted(direct) == sorted(pairs.from_export(export))
    with ZipFile(export, "w") as sample:
        sample.writestr("test/real/pair_001_real.jpg", b"tampered")
    with pytest.raises(ValueError, match="differs"):
        list(pairs.from_export(export))
    with ZipFile(export, "w"):
        pass
    with pytest.raises(ValueError, match="Missing"):
        list(pairs.from_export(export))

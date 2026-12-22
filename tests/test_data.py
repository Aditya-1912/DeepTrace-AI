import hashlib
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import config
from src.dataset import FaceDataset, inspect, retained
from src.download_data import extract, fetch, index
from src.face_detection import faces
from src.preprocessing import decode, jpeg, transform
from src.splitting import audit, groups, near_pairs, phash, split


def encoded(im, fmt="PNG", **params):
    buf = BytesIO()
    im.save(buf, fmt, **params)
    return buf.getvalue()


def test_decode_modes_and_exif():
    alpha = decode(encoded(Image.new("RGBA", (40, 60), (0, 0, 0, 0))))
    assert alpha.mode == "RGB" and alpha.getpixel((3, 3)) == (255, 255, 255)
    assert decode(encoded(Image.new("L", (40, 60)))).mode == "RGB"
    exif = Image.Exif()
    exif[274] = 6
    assert decode(encoded(alpha, "JPEG", exif=exif)).size == (60, 40)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"corrupt",
        b"X" * 12_000_001,
        encoded(Image.new("L", (10, 10))),
        encoded(Image.new("L", (12001, 32))),
    ],
    ids=["empty", "corrupt", "large", "tiny", "wide"],
)
def test_invalid(data):
    with pytest.raises(ValueError):
        decode(data)


def test_detection_transform_and_hash(face):
    im = decode(face)
    assert faces(im)
    assert not faces(Image.new("RGB", (224, 224)))
    x = transform()(im)
    assert x.shape == (3, 224, 224) and torch.equal(x, transform()(im))
    assert torch.allclose(
        transform()(Image.new("RGB", (224, 224)))[:, 0, 0],
        -torch.tensor([0.485, 0.456, 0.406]) / torch.tensor([0.229, 0.224, 0.225]),
    )
    assert list(near_pairs([phash(im), phash(jpeg(im, 90))], 5)) == [(1, 0)]


def test_dataset_and_split(dataset):
    audit(dataset)
    assert dataset.groupby("source").split.nunique().max() == 1
    assert list(dataset.split.value_counts()) == [22, 4, 4]
    data = FaceDataset(dataset)
    assert len(data) == 30 and data[0][0].shape == (3, 224, 224)
    assert data[0][1] == 0 and data[1][1] == 1
    assert split(dataset, config(True)).split.equals(dataset.split)


@pytest.mark.parametrize(
    "key",
    [
        "source",
        "identity",
        "video",
        "related_source",
        "donor_identity",
        "sha256",
        "phash",
        "crop_sha256",
        "crop_phash",
    ],
)
def test_leakage_rejected(dataset, key):
    df = dataset.copy()
    i, j = [df[df.split == s].index[0] for s in ("train", "test")]
    df.loc[[i, j], key] = "0" * 16
    with pytest.raises(ValueError, match="leakage"):
        audit(df)


def test_transitive_groups_and_official(dataset):
    df = pd.DataFrame(
        dict(
            source=["a", "a", "b", "c"],
            identity=["", "1", "1", ""],
            phash=["0" * 16, "f" * 16, "a" * 16, "a" * 15 + "b"],
        )
    )
    assert len(set(groups(df, 1))) == 1
    df = dataset.assign(official_split=dataset.split)
    assert split(df, config(True)).split.equals(df.split)
    df.loc[0, "official_split"] = "test" if df.split[0] != "test" else "val"
    with pytest.raises(ValueError):
        split(df, config(True))


def test_hamming_band_completeness():
    hashes = ["0" * 16, "000000000000001f", "000000000000003f", "f" * 16]
    assert set(near_pairs(hashes, 5)) == {(1, 0), (2, 1)}


def test_conflicts_and_corrupt(tmp_path, dataset):
    p = tmp_path / "bad.png"
    p.write_bytes(b"broken")
    assert inspect([dict(path=p, label=0)], config(True)).error[0]
    df = dataset.copy()
    df.loc[1, "crop_sha256"] = df.loc[0, "crop_sha256"]
    assert len(retained(df)) == len(df) - 2


def test_archive_matching_and_safety(tmp_path, face):
    paths = {}
    for name in ("wiki", "insight"):
        paths[name] = tmp_path / (name + ".zip")
        with ZipFile(paths[name], "w") as z:
            z.writestr(f"{name}/00/123_1950-01-01_2002.jpg", face)
    rows = extract(paths, tmp_path / "out", 1, 42)
    assert [r["label"] for r in rows] == [0, 1]
    assert rows[0]["source"] == rows[1]["source"] and rows[0]["identity"] == "123"
    with ZipFile(paths["wiki"], "a") as z:
        z.writestr("../illegal.png", face)
    with ZipFile(paths["wiki"]) as z, pytest.raises(ValueError, match="Unsafe"):
        index(z)


def test_resumable_fetch(tmp_path, monkeypatch):
    p = tmp_path / "file.zip"
    p.with_suffix(".part").write_bytes(b"abc")

    class Response:
        status_code = 206
        headers = {"Content-Range": "bytes 3-5/6"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def iter_content(self, size):
            yield b"def"

    def get(url, **kwargs):
        assert kwargs["headers"] == {"Range": "bytes=3-"}
        return Response()

    monkeypatch.setattr("src.download_data.requests.get", get)
    sha = hashlib.sha256(b"abcdef").hexdigest()
    assert fetch("test", p, 6, sha).read_bytes() == b"abcdef"
    assert fetch("test", p, 6, sha) == p
    with pytest.raises(ValueError):
        fetch("test", p, 6, "invalid")


def test_cross_manifest(dataset):
    from src.external import check_independent

    reference = dataset[dataset.split != "test"]
    external = dataset[dataset.split == "test"].copy()
    check_independent(reference, external, 5)
    external.loc[external.index[0], "phash"] = reference.iloc[0].crop_phash
    with pytest.raises(ValueError, match="overlap"):
        check_independent(reference, external, 5)


def test_real_face_preprocessing_parity(tmp_path, face):
    from src.config import config
    from src.dataset import crop_image, loader
    from src.preprocessing import transform

    p = tmp_path / "portrait.jpg"
    p.write_bytes(face)
    full = config()
    record = inspect([dict(path=str(p), label=0, source="permitted-sample")], full)
    assert record.iloc[0].face_count >= 1 and record.iloc[0].jpeg_quant > 0
    image = decode(face)
    expected = image.crop(faces(image, full["margin"])[0])
    assert crop_image(record.iloc[0]).tobytes() == expected.tobytes()
    x, y = next(iter(loader(record, full)))
    assert torch.equal(x[0], transform()(expected)) and y[0] == 0

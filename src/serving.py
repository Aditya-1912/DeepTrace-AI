"""Optional, operator-controlled artifact provisioning for ephemeral hosting."""

import json
import re
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

from .utils import atomic, digest

MAX = 64 * 1024**2
FILES = (
    "checkpoints/detector.pt",
    "results/provenance.json",
    "results/validation.csv",
    "results/test.csv",
    "results/robustness.csv",
    "results/errors.csv",
    "figures/training.png",
    "figures/val_cnn.png",
    "figures/val_frozen.png",
    "figures/val_finetune.png",
    "figures/test.png",
    "figures/robustness.png",
)


def package(run):
    meta = json.loads((run / "results/provenance.json").read_text())
    if meta["config"]["smoke"] or not meta["run"].startswith("dff-"):
        raise ValueError("No serving bundle for software fixtures")
    from .inference import load_detector

    detector = load_detector(run / FILES[0])
    if detector.run != meta["run"]:
        raise ValueError("Detector and evaluation run disagree")
    archive = run / "exports/serving.zip"

    def write(tmp):
        with ZipFile(tmp, "w") as z:
            for name in FILES:
                z.write(run / name, name)
        with ZipFile(tmp) as z:
            if z.testzip() or tmp.stat().st_size > MAX:
                raise ValueError("Invalid serving archive")

    atomic(archive, write)
    checksum = digest(archive)
    (run / "exports/serving.sha256").write_text(checksum + "\n")
    return checksum


def provision(url, expected, folder):
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or not re.fullmatch("[0-9a-f]{64}", expected)
    ):
        raise ValueError("Expected a trusted HTTPS resource and SHA-256")
    folder = Path(folder)
    archive = folder / "serving.zip"

    def download(dest):
        with requests.get(url, stream=True, timeout=(10, 60), allow_redirects=False) as response:
            if response.status_code != 200:
                raise ValueError("Expected a direct download")
            with dest.open("wb") as f:
                for block in response.iter_content(1 << 20):
                    if f.tell() + len(block) > MAX:
                        raise ValueError("Artifact too large")
                    f.write(block)
        if digest(dest) != expected:
            raise ValueError("Invalid serving archive digest")

    atomic(archive, download)
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != sorted(FILES) or sum(i.file_size for i in z.infolist()) > MAX:
            raise ValueError("Unexpected serving archive contents")
        for name in FILES:
            p = folder / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(z.read(name))

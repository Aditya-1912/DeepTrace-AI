import json
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .face_detection import faces
from .preprocessing import decode, transform
from .splitting import phash
from .utils import digest


def inspect(rows, cfg):
    records = []
    for row in tqdm(rows, desc="Decode, detect and fingerprint"):
        rec = dict(row, error="", face_count=0)
        records.append(rec)
        try:
            path = Path(row["path"])
            image = decode(path)
            with Image.open(path) as raw:
                rec["format"] = raw.format
                qt = getattr(raw, "quantization", {})
                rec["jpeg_quant"] = float(np.mean(qt[0])) if 0 in qt else None
            sample = np.asarray(image.resize((64, 64)))
            gray = cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
            edge = cv2.Canny(gray, 50, 150)
            border = np.ones_like(gray, dtype=bool)
            border[5:-5, 5:-5] = False
            rec.update(
                sha256=digest(path),
                phash=phash(image),
                width=image.width,
                height=image.height,
                bpp=8 * path.stat().st_size / (image.width * image.height),
                red=sample[:, :, 0].mean(),
                green=sample[:, :, 1].mean(),
                blue=sample[:, :, 2].mean(),
                border_mean=gray[border].mean(),
                corner_edges=edge[-14:, -18:].mean() / 255,
                intensity=json.dumps(np.histogram(gray, bins=32, range=(0, 256))[0].tolist()),
            )
            boxes = faces(image, cfg["margin"]) if not cfg["smoke"] else [(0, 0, *image.size)]
            if not boxes:
                rec["error"] = "no face"
                continue
            crop = image.crop(boxes[0])
            rec.update(
                face_count=len(boxes),
                box=json.dumps(boxes[0]),
                crop_phash=phash(crop),
                crop_sha256=sha256(crop.tobytes()).hexdigest(),
            )
        except (ValueError, OSError, cv2.error) as exc:
            rec["error"] = str(exc)
    return pd.DataFrame(records)


def retained(df):
    good = df[df.error.eq("")].copy()
    if good.empty:
        raise ValueError("No valid face samples")
    for key in ("sha256", "crop_sha256"):
        conflicts = good.groupby(key).label.transform("nunique") > 1
        good = good.loc[~conflicts]
    # Avoid unmatched images changing the prevalence or introducing a source shortcut.
    counts = good.groupby("source").label.transform("nunique")
    good = good[counts == 2].reset_index(drop=True)
    if good.empty:
        raise ValueError("No usable authentic/manipulated pairs")
    return good


def crop_image(row):
    return decode(row.path).crop(json.loads(row.box))


class FaceRecord(NamedTuple):
    # An importable type is required by spawned workers, unlike pandas' dynamic rows.
    path: str
    box: str
    label: int


class FaceDataset(Dataset):
    def __init__(self, df, size=224, train=False, change=None):
        self.rows = [
            FaceRecord(*row)
            for row in df[["path", "box", "label"]].itertuples(index=False, name=None)
        ]
        self.transform = transform(size, train)
        self.change = change

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        im = crop_image(row)
        if self.change:
            im = self.change(im, i)
        return self.transform(im), float(row.label)


def loader(df, cfg, train=False, change=None):
    return DataLoader(
        FaceDataset(df, cfg["size"], train, change),
        batch_size=cfg["batch"],
        shuffle=train,
        num_workers=cfg["workers"],
        multiprocessing_context="spawn" if cfg["workers"] else None,
        pin_memory=torch.cuda.is_available(),
    )

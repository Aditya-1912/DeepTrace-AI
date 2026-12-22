"""Verified, resumable acquisition of the DFF reference and InsightFace subsets."""

import random
import re
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import requests
from tqdm.auto import tqdm

from .utils import atomic, digest, save_json

REVISION = "eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c"
BASE = f"https://huggingface.co/datasets/OpenRL/DeepFakeFace/resolve/{REVISION}"
ARCHIVES = {
    "wiki": (1766572515, "e83b55d6692d54e5aad38427531fa831bf30d1051ccc4267d4db90f03aaa7136"),
    "insight": (1081375437, "3265a6f1eed49c55068c88929608d31c38db4588d942b9679b5f5ed1479ba5d7"),
}


def fetch(url, dest, size, sha):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if dest.stat().st_size == size and digest(dest) == sha:
            return dest
        raise ValueError(f"Invalid cached archive {dest}. Move it aside and retry.")
    part = dest.with_suffix(".part")
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset >= size:
            break
        try:
            with requests.get(
                url,
                headers={"Range": f"bytes={offset}-"} if offset else {},
                stream=True,
                timeout=(15, 90),
            ) as r:
                r.raise_for_status()
                if r.status_code == 206:
                    if not r.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError("Unexpected range response")
                else:
                    offset = 0
                with (
                    part.open("ab" if offset else "wb") as f,
                    tqdm(
                        total=size, initial=offset, unit="B", unit_scale=True, desc=dest.name
                    ) as bar,
                ):
                    for chunk in r.iter_content(1 << 20):
                        if f.tell() + len(chunk) > size:
                            raise ValueError("Oversize response")
                        f.write(chunk)
                        bar.update(len(chunk))
        except requests.RequestException as exc:
            if attempt == 3 or (
                exc.response is not None and exc.response.status_code in (401, 403, 404)
            ):
                raise RuntimeError(
                    f"Cannot retrieve {dest.name} from Hugging Face. Check network and CDN access."
                ) from None
            time.sleep(2**attempt)
    if not part.exists() or part.stat().st_size != size or digest(part) != sha:
        if part.exists() and part.stat().st_size >= size:
            part.unlink()
        raise ValueError("Archive length or SHA-256 mismatch")
    part.replace(dest)
    return dest


def index(archive):
    files = {}
    for item in archive.infolist():
        name = PurePosixPath(item.filename.replace(chr(92), "/"))
        if (
            "__MACOSX" in name.parts
            or name.name.startswith(".")
            or name.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp")
        ):
            continue
        if item.file_size > 16_000_000 or name.is_absolute() or ".." in name.parts:
            raise ValueError("Unsafe archive entry")
        # Recognize IMDB-WIKI stems even with a dataset-specific prefix/suffix.
        match = re.search(r"(\d+_\d{4}-\d{1,2}-\d{1,2}_\d{4})", name.stem)
        key = match[1] if match else name.stem
        if key in files:
            raise ValueError(f"Ambiguous source identifier {key}")
        files[key] = item
    return files


def extract(paths, folder, pairs, seed):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    with ZipFile(paths["wiki"]) as real, ZipFile(paths["insight"]) as fake:
        sources = [index(real), index(fake)]
        keys = sorted(set(sources[0]) & set(sources[1]))
        save_json(
            folder / "inventory.json",
            dict(
                revision=REVISION,
                archives=ARCHIVES,
                counts=[len(s) for s in sources],
                matched=len(keys),
            ),
        )
        if len(keys) < pairs:
            raise ValueError(
                f"Only {len(keys)} unambiguous source matches for {pairs} requested. Inspect archive filenames before using."
            )
        for i, key in enumerate(random.Random(seed).sample(keys, pairs)):
            identity = key.split("_")[0] if re.match(r"^\d+_\d{4}-", key) else ""
            for y, archive in enumerate((real, fake)):
                item = sources[y][key]
                # Never use untrusted member names as filesystem destinations.
                dest = folder / f"{i:06d}_{y}{Path(item.filename).suffix.lower()}"
                data = archive.read(item)  # checks member CRC
                if not dest.exists() or dest.read_bytes() != data:
                    atomic(dest, lambda p: p.write_bytes(data))
                rows.append(
                    dict(
                        path=str(dest),
                        label=y,
                        source=key,
                        identity=identity,
                        category=("wiki", "insight")[y],
                        member=item.filename,
                    )
                )
    return rows


def acquire(root, cfg):
    root = Path(root)
    if cfg["smoke"]:
        from .fixtures import make_pairs

        return make_pairs(root / "fixtures", cfg["pairs"], cfg["seed"])
    paths = {k: fetch(f"{BASE}/{k}.zip", root / f"{k}.zip", *v) for k, v in ARCHIVES.items()}
    return extract(paths, root / "images", cfg["pairs"], cfg["seed"])

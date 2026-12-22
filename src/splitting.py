"""Group the transitive closure of related records before assigning any split."""

from collections import defaultdict

import cv2
import numpy as np


def phash(image):
    small = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
    low = cv2.dct(small)[:8, :8]
    return np.packbits(low > np.median(low)).tobytes().hex()


def near_pairs(values, distance):
    # At least one of d+1 disjoint bands must match for a distance <= d.
    if not 0 <= distance <= 10:
        raise ValueError("Unsupported pHash radius")
    buckets = defaultdict(list)
    ints = [int(v, 16) for v in values]
    width = 64 // (distance + 1)
    for i, h in enumerate(ints):
        candidates = set()
        for b in range(distance + 1):
            key = (b, (h >> (b * width)) & ((1 << width) - 1))
            candidates.update(buckets[key])
            buckets[key].append(i)
        for j in candidates:
            if (h ^ ints[j]).bit_count() <= distance:
                yield i, j


def groups(df, distance):
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j):
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    for cols in (
        ("source", "video", "related_source"),
        ("identity", "donor_identity"),
        ("sha256", "crop_sha256"),
    ):
        seen = {}
        for col in cols:
            if col not in df:
                continue
            for i, value in enumerate(df[col].fillna("").astype(str)):
                if value.strip():
                    merge(i, seen.setdefault(value, i))
    # Include cross-view matches, e.g. a saved face crop also used as a full image.
    hashes = list(df.phash)
    if "crop_phash" in df:
        hashes += list(df.crop_phash)
    for i, j in near_pairs(hashes, distance):
        merge(i % len(df), j % len(df))
    return np.array([find(i) for i in range(len(df))])


def audit(df, distance=5):
    if (
        df.empty
        or df[["source", "sha256", "phash", "split"]].isna().any().any()
        or not df.label.isin([0, 1]).all()
    ):
        raise ValueError("Incomplete manifest or invalid labels")
    if (
        df.source.astype(str).str.strip().eq("").any()
        or not df.phash.astype(str).str.fullmatch("[a-fA-F0-9]{16}").all()
    ):
        raise ValueError("Incomplete source or perceptual hash")
    if df.groupby(groups(df, distance)).split.nunique().max() > 1:
        raise ValueError("Data leakage across splits")
    if (
        set(df.split) != {"train", "val", "test"}
        or (df.groupby("split").label.nunique() != 2).any()
    ):
        raise ValueError("Both classes are required in all three splits")


def split(df, cfg):
    df = df.reset_index(drop=True).copy()
    d = cfg["phash_distance"]
    df["group"] = groups(df, d)
    if "official_split" in df:
        df["split"] = df.official_split
    else:
        ids, counts = np.unique(df.group, return_counts=True)
        if len(ids) < 3:
            raise ValueError("Need at least three independent groups")
        order = np.random.default_rng(cfg["seed"]).permutation(len(ids))
        order = order[np.argsort(-counts[order], kind="stable")]
        # Every retained source has one image of each class in DFF.
        remaining = np.array([0.7, 0.15, 0.15]) * len(df)
        assignment = {}
        for n, index in enumerate(order):
            available = [k for k in range(3) if k not in assignment.values()]
            k = available[0] if len(ids) - n == len(available) else int(np.argmax(remaining))
            assignment[ids[index]] = k
            remaining[k] -= counts[index]
        df["split"] = df.group.map({i: ("train", "val", "test")[k] for i, k in assignment.items()})
    audit(df, d)
    return df

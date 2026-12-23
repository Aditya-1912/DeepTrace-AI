"""Bounded, single-stream frame sampling. No audio or temporal model."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from .face_detection import faces

MAX_VIDEO_BYTES = 60_000_000


def sample(data, suffix, count):
    suffix = suffix.lower()
    if suffix not in (".mp4", ".mov", ".avi") or not data or len(data) > MAX_VIDEO_BYTES:
        raise ValueError("Use MP4, MOV or AVI up to 60 MB.")
    # Keep playlist and other non-container formats out of the video backend.
    if suffix == ".avi":
        recognized = data[:4] == b"RIFF" and data[8:12] == b"AVI "
    else:
        recognized = data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free")
    if not recognized:
        raise ValueError("The file does not match the selected video container.")
    if not 2 <= count <= 32:
        raise ValueError("Choose 2–32 frames.")
    with TemporaryDirectory() as folder:
        path = Path(folder) / ("upload" + suffix)
        path.write_bytes(data)
        video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
            total = video.get(cv2.CAP_PROP_FRAME_COUNT)
            pixels = video.get(cv2.CAP_PROP_FRAME_WIDTH) * video.get(cv2.CAP_PROP_FRAME_HEIGHT)
            if not video.isOpened() or not (
                0 < fps <= 240 and 1 <= total <= 28800 and 0 < pixels <= 8_400_000
            ):
                raise ValueError("Invalid video, unsupported codec or oversized frames.")
            if total / fps > 120:
                raise ValueError("Use a clip up to two minutes long.")
            frames = []
            for i in np.linspace(0, int(total) - 1, min(count, int(total)), dtype=int):
                video.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, bgr = video.read()
                if not ok or bgr is None or bgr.shape[0] * bgr.shape[1] > 8_400_000:
                    raise ValueError("The clip could not be decoded completely.")
                img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                img.thumbnail((960, 960))
                frames.append((int(i), float(i / fps), img))
            return frames
        except cv2.error as e:
            raise ValueError("Unsupported or damaged video.") from e
        finally:
            video.release()


def analyze_frames(frames, detector):
    detected = []
    for index, seconds, frame in frames:
        boxes = faces(frame, detector.margin)
        if boxes:
            detected.append((index, seconds, frame.crop(boxes[0]), len(boxes)))
    if not detected:
        raise ValueError("No frontal faces in the sampled frames.")
    scores = []
    for i in range(0, len(detected), 8):
        scores.extend(detector.scores([d[2] for d in detected[i : i + 8]]))
    rows = [
        dict(frame=i, seconds=t, faces=n, score=float(score))
        for (i, t, _, n), score in zip(detected, scores)
    ]
    result = detector.decision(float(np.mean(scores)))
    return dict(**result, sampled=len(frames), scored=len(scores), frames=rows), [
        d[2] for d in detected
    ]

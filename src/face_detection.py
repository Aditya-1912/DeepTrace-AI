from threading import local

import cv2
import numpy as np

_cache = local()


def faces(image, margin=0.2):
    """Return largest first, with a proportional margin in original coordinates."""
    if not hasattr(_cache, "detector"):
        _cache.detector = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    scale = min(1.0, 640 / max(image.size))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rects = _cache.detector.detectMultiScale(gray, 1.1, 5, minSize=(36, 36))
    boxes = []
    for x, y, w, h in sorted(rects, key=lambda r: -int(r[2]) * int(r[3])):
        pad = margin * max(w, h)
        boxes.append(
            (
                max(0, round((x - pad) / scale)),
                max(0, round((y - pad) / scale)),
                min(image.width, round((x + w + pad) / scale)),
                min(image.height, round((y + h + pad) / scale)),
            )
        )
    return boxes

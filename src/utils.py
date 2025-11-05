import os
import cv2
from typing import List, Tuple, Optional


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_image_paths(data_dir: str, exts=(".jpg", ".jpeg", ".png")) -> List[Tuple[str, str]]:
    pairs = []
    for root, _, files in os.walk(data_dir):
        label = os.path.basename(root)
        for f in files:
            if f.lower().endswith(exts):
                pairs.append((os.path.join(root, f), label))
    # filter out top-level dir itself
    return [(p, lbl) for (p, lbl) in pairs if os.path.dirname(p) != data_dir]


def detect_and_crop(img_bgr, cascade=None) -> Tuple[Optional[cv2.Mat], Optional[Tuple[int, int, int, int]]]:
    """Detects the largest face using Haar cascade and returns the cropped region.

    Returns (crop, bbox) or (None, None) if not found.
    """
    if cascade is None:
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        cascade = cv2.CascadeClassifier(cascade_path)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))
    if len(faces) == 0:
        return None, None
    # pick largest face
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    crop = img_bgr[y:y + h, x:x + w]
    return crop, (x, y, w, h)


def resize_keep_aspect(img_bgr, target_size=224):
    h, w = img_bgr.shape[:2]
    scale = target_size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    resized = cv2.resize(img_bgr, (nw, nh))
    # pad to square
    top = (target_size - nh) // 2
    bottom = target_size - nh - top
    left = (target_size - nw) // 2
    right = target_size - nw - left
    return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
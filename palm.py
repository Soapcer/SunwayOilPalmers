"""Shared image transformation. Order of LABELS is also the network output order."""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
LABELS = ("Unripe", "Ripe", "Overripe")
FOLDERS = ("Belum Masak", "Masak", "Terlalu Masak")
SOURCE = "https://www.kaggle.com/datasets/ramadanizikri112/ripeness-of-oil-palm-fruit"


def resize(im, side):
    return im.resize((side, side), Image.Resampling.LANCZOS)


def orient(image):
    # Some source EXIF fields cannot be re-serialized. Read only orientation.
    t = Image.Transpose
    move = {2: t.FLIP_LEFT_RIGHT, 3: t.ROTATE_180, 4: t.FLIP_TOP_BOTTOM,
            5: t.TRANSPOSE, 6: t.ROTATE_270, 7: t.TRANSVERSE, 8: t.ROTATE_90}
    operation = move.get(image.getexif().get(274))
    rgb = image.convert("RGB")
    rgb.info.clear()
    return rgb if operation is None else rgb.transpose(operation)


def prepare(image):
    """Apply EXIF, reject very large uploads, decode and keep the whole frame."""
    if image.width * image.height > 40_000_000:
        raise ValueError("Use a photo smaller than 40 megapixels.")
    return resize(orient(image), 256)


def features(image):
    """Return flat pixels and an alternative encoding robust to fruit position."""
    pixels = np.asarray(resize(image, 16), dtype=np.float32).ravel() / 255
    compact = resize(image, 96)
    hsv = np.asarray(compact.convert("HSV"), dtype=np.float32) / 255
    rgb = np.asarray(compact, dtype=np.float32) / 255
    channels = np.dstack([rgb, hsv[:, :, 1:], rgb[:, :, 0] - rgb[:, :, 1],
                          rgb[:, :, 0] - rgb[:, :, 2]])
    parts = []
    for region in (np.s_[:, :], np.s_[24:72, 24:72]):
        # Frequencies, not counts, keep centre and whole-image features comparable.
        colour = hsv[region].reshape(-1, 3)
        hist, _ = np.histogramdd(colour, bins=(12, 4, 4), range=[(0, 1)] * 3)
        parts.append(np.sqrt(hist.ravel() / len(colour)))
        part = channels[region]
        parts.extend([part.mean((0, 1)), part.std((0, 1)),
                      np.percentile(part, [10, 50, 90], axis=(0, 1)).ravel(),
                      np.abs(np.diff(part, axis=0)).mean((0, 1))])
    return pixels, np.concatenate(parts).astype(np.float32)


def predict(bundle, image):
    x = features(prepare(image))[bundle["encoding"]]
    return bundle["pipeline"].predict_proba(x[None, :])[0]

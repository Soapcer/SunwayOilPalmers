"""Read the original ZIP in place. No extraction of arbitrary archive paths."""
from collections import defaultdict
import hashlib
import io
from pathlib import Path, PurePosixPath
import urllib.request
from zipfile import ZipFile, BadZipFile

import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from palm import DATA, OUT, LABELS, FOLDERS, orient, resize, features

URL = ("https://www.kaggle.com/api/v1/datasets/download/ramadanizikri112/"
       "ripeness-of-oil-palm-fruit?datasetVersionNumber=1")
ARCHIVE = DATA / "palm.zip"
SEED = 1033


def obtain():
    DATA.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        tmp = ARCHIVE.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        with ZipFile(tmp) as z:
            if not z.namelist():
                raise ValueError("Empty archive")
        tmp.replace(ARCHIVE)
    with ARCHIVE.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def groups(pixels):
    """Connect highly correlated thumbnail pairs, allowing rotations and flips."""
    grid = pixels.reshape(-1, 16, 16, 3)
    # Exclude letterboxing. Otherwise shared black bars merge unrelated photos.
    grey = grid[:, 3:-3, 3:-3] @ np.array([.299, .587, .114], dtype="f")
    grey -= grey.mean((1, 2), keepdims=True)
    grey /= np.maximum(np.linalg.norm(grey, axis=(1, 2), keepdims=True), 1e-6)
    flat = grey.reshape(len(grid), -1)
    edges = np.eye(len(grid), dtype=bool)
    with threadpool_limits(2):
        for frame in (grey, grey[:, :, ::-1]):
            for r in range(4):
                other = np.rot90(frame, r, axes=(1, 2)).reshape(flat.shape)
                edges |= flat @ other.T >= 0.89
    return connected_components(edges, directed=False)[1]


def split(frame):
    if len(frame) < 500 or frame.y.value_counts().reindex(range(3), fill_value=0).min() < 100:
        raise ValueError("After cleaning, need >=500 images and >=100 in each class.")
    def partitions(rows, seed):
        return StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(
            rows, rows.y, rows.group)
    dev, test = next(partitions(frame, SEED))
    frame["fold"] = -1
    for fold, (_, val) in enumerate(partitions(frame.iloc[dev], SEED + 1)):
        frame.loc[dev[val], "fold"] = fold
    assert (frame.iloc[test].fold == -1).all()
    assert frame.groupby("group").fold.nunique().max() == 1
    assert (pd.crosstab(frame.fold, frame.y).to_numpy() > 0).all()
    return frame


def build():
    digest = obtain()
    OUT.mkdir(exist_ok=True)
    cache = DATA / "prepared.npz"
    # Invalidate if the source or preprocessing code changes.
    key = hashlib.sha256((digest + Path(__file__).read_text()
                          + DATA.parent.joinpath("palm.py").read_text()).encode()).hexdigest()
    if cache.exists() and (DATA / "key").exists() and (DATA / "key").read_text() == key:
        with np.load(cache) as pack:
            return (pd.read_csv(DATA / "audit.csv"), pd.read_csv(DATA / "images.csv"),
                    pack["pixels"], pack["colour"], pack["thumbs"])
    audit, buckets = [], defaultdict(list)
    with ZipFile(ARCHIVE) as z:
        for entry in sorted(z.infolist(), key=lambda e: e.filename):
            if entry.is_dir():
                continue
            path = PurePosixPath(entry.filename)
            y = FOLDERS.index(path.parent.name)
            row = dict(file=str(path), y=y, label=LABELS[y], status="kept")
            audit.append(row)
            try:
                with Image.open(io.BytesIO(z.read(entry))) as im:
                    row.update(width=im.width, height=im.height)
                    rgb = orient(im)
                    row["hash"] = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    thumb = resize(rgb, 256)
            except (OSError, ValueError, BadZipFile, Image.DecompressionBombError) as e:
                row.update(status="corrupt", reason=str(e))
                continue
            bucket = buckets[row["hash"]]
            bucket.append((row, thumb if not bucket else None))
    kept, thumbs = [], []
    for bucket in buckets.values():
        conflicting = len({row["y"] for row, _ in bucket}) > 1
        for i, (row, thumb) in enumerate(bucket):
            if conflicting or i:
                row["status"] = "conflicting labels" if conflicting else "duplicate"
            else:
                kept.append(row)
                thumbs.append(thumb)
    audit = pd.DataFrame(audit)
    audit.to_csv(DATA / "audit.csv", index=False)
    pixels, colour = map(np.stack, zip(*(features(im) for im in thumbs)))
    frame = pd.DataFrame(kept)
    frame["group"] = groups(pixels)
    frame["brightness"] = pixels.mean(1)
    frame["id"] = np.arange(len(frame))
    frame = split(frame)
    frame.to_csv(DATA / "images.csv", index=False)
    thumbs = np.stack([np.asarray(im) for im in thumbs])
    np.savez(cache, pixels=pixels, colour=colour, thumbs=thumbs)
    (DATA / "key").write_text(key)
    return audit, frame, pixels, colour, thumbs


if __name__ == "__main__":
    audit, frame, *arrays = build()
    print(audit.status.value_counts(), frame.group.nunique(), frame.group.value_counts().head())
    print(pd.crosstab(frame.fold, frame.label), [a.shape for a in arrays])
    print(frame.groupby(["label", "width", "height"]).size().nlargest(12))

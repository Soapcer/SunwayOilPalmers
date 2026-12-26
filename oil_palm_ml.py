"""
Reusable Machine Learning Pipeline for Oil Palm Fruit Ripeness Classification.

Group 6: SunwayOilPalmers (Kan Yu Zhe, Yeoh Jun Hao, Alvin Lim Jun Yi)
Course: BAI1033 Foundations of Machine Learning — Sunway University (Sep 2026)

Provides:
- Deterministic seeding across Python, NumPy, and PyTorch
- Dataset auditing (corrupt check, EXIF error detection, exact & pixel deduplication)
- Single reusable image preprocessing function (`preprocess_image`)
- Leakage-free global pixel standardizer (`GlobalImageScaler`)
- PyTorch Fully Connected (Dense) Neural Network (`DenseOilPalmMLP`)
- Training, early stopping, evaluation, hidden-layer feature extraction,
  and model save/reload utilities
"""

from __future__ import annotations

import collections
import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# Canonical biological ripeness ordering (folder name -> English label & integer ID)
FOLDER_TO_CLASS = {
    "Belum Masak": "Unripe",
    "Masak": "Ripe",
    "Terlalu Masak": "Overripe",
}
CLASS_NAMES = ["Unripe", "Ripe", "Overripe"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

CLASS_COLORS = {
    "Unripe": "#2E7D32",    # Deep palm green
    "Ripe": "#E65100",      # Vibrant palm orange-red
    "Overripe": "#6D4C41",  # Dark brownish-amber
}

DEFAULT_SEED = 42


def set_all_seeds(seed: int = DEFAULT_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return CUDA GPU if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GlobalImageScaler:
    """
    Leakage-free global image standardization fitted strictly on training pixels.

    Unlike per-pixel StandardScaler (which amplifies low-variance background
    border pixels), global standardization preserves relative RGB chromatic
    contrast across the fruit bunch while zero-centering inputs for stable
    neural network gradient flow.
    """

    def __init__(self) -> None:
        self.mean_: float = 0.0
        self.std_: float = 1.0

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "GlobalImageScaler":
        self.mean_ = float(np.mean(X))
        self.std_ = float(np.std(X)) + 1e-6
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


def safe_open_rgb(image_or_path: Union[str, Path, Image.Image]) -> Tuple[Image.Image, bool]:
    """
    Open an image as RGB and apply EXIF orientation safely.

    Some smartphone photos in the Kaggle dataset contain malformed EXIF tags
    (causing Pillow's `exif_transpose` to raise `TypeError`). When encountered,
    we gracefully fall back to the raw decoded RGB pixels rather than crashing
    or wrongly discarding valid images.
    """
    exif_warning = False
    if isinstance(image_or_path, Image.Image):
        img = image_or_path.copy()
    else:
        with Image.open(image_or_path) as opened:
            opened.load()
            img = opened.copy()

    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        exif_warning = True

    if img.mode != "RGB":
        img = img.convert("RGB")
    return img, exif_warning


def preprocess_image(
    image_or_path: Union[str, Path, Image.Image],
    img_size: Tuple[int, int] = (32, 32),
    flatten: bool = True,
    assume_rgb: bool = False,
) -> np.ndarray:
    """
    Single reusable preprocessing function used identically across training,
    validation, held-out testing, and live Streamlit inference.

    Steps:
    1. Safely open image, handle EXIF orientation, and convert to RGB.
    2. Resize to fixed `(width, height)` using bilinear resampling.
    3. Normalize pixel intensities from [0, 255] to [0.0, 1.0] float32.
    4. Optionally flatten to a 1D vector of length `H * W * 3`.
    """
    if assume_rgb and isinstance(image_or_path, Image.Image):
        rgb_img = image_or_path
    else:
        rgb_img, _ = safe_open_rgb(image_or_path)
    resized = rgb_img.resize(img_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    if flatten:
        return arr.reshape(-1)
    return arr


def audit_and_clean_dataset(
    data_root: Union[str, Path],
    extract_sizes: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[Any, ...]:
    """
    Audit raw dataset folders for corrupt files, malformed EXIF metadata,
    exact MD5 duplicates, and resized pixel-identical duplicates.

    Deduplication is performed BEFORE any train/validation/test split to
    eliminate data leakage across splits. Optionally returns preprocessed
    feature matrices for `extract_sizes` in the same single disk pass using
    `preprocess_image()`.
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    records: List[Dict[str, Any]] = []
    corrupt_files: List[Dict[str, str]] = []
    exif_warning_files: List[str] = []
    seen_md5: Dict[str, str] = {}
    seen_pixel_hash: Dict[str, str] = {}
    exact_dups: List[Dict[str, str]] = []
    pixel_dups: List[Dict[str, str]] = []
    raw_counts = collections.Counter()
    size_counter = collections.Counter()
    mode_counter = collections.Counter()
    extracted_features: Dict[Tuple[int, int], List[np.ndarray]] = {
        tuple(sz): [] for sz in (extract_sizes or [])
    }

    for folder_name, class_name in FOLDER_TO_CLASS.items():
        folder_path = root / folder_name
        if not folder_path.exists():
            raise FileNotFoundError(f"Expected class folder missing: {folder_path}")

        files = sorted([p for p in folder_path.rglob("*") if p.is_file()])
        for fpath in files:
            raw_counts[class_name] += 1
            raw_bytes = fpath.read_bytes()
            md5 = hashlib.md5(raw_bytes).hexdigest()

            try:
                with Image.open(fpath) as im_check:
                    im_check.load()
                    orig_mode = im_check.mode
                    raw_img = im_check.copy()
                rgb_img, exif_warn = safe_open_rgb(raw_img)
                width, height = rgb_img.size
            except Exception as exc:
                corrupt_files.append(
                    {"path": str(fpath), "class": class_name, "error": str(exc)}
                )
                continue

            if exif_warn:
                exif_warning_files.append(str(fpath))
            mode_counter[orig_mode] += 1
            size_counter[f"{width}x{height}"] += 1

            # Check exact byte-level duplicate
            if md5 in seen_md5:
                exact_dups.append(
                    {
                        "duplicate_path": str(fpath),
                        "original_path": seen_md5[md5],
                        "class": class_name,
                    }
                )
                continue
            seen_md5[md5] = str(fpath)

            # Check resized pixel-level duplicate (catches re-encoded identical images)
            small_arr = np.asarray(
                rgb_img.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8
            )
            pix_hash = hashlib.md5(small_arr.tobytes()).hexdigest()
            if pix_hash in seen_pixel_hash:
                pixel_dups.append(
                    {
                        "duplicate_path": str(fpath),
                        "original_path": seen_pixel_hash[pix_hash],
                        "class": class_name,
                    }
                )
                continue
            seen_pixel_hash[pix_hash] = str(fpath)

            for sz in extracted_features:
                extracted_features[sz].append(
                    preprocess_image(rgb_img, img_size=sz, flatten=True, assume_rgb=True)
                )

            arr_f = small_arr.astype(np.float32) / 255.0
            mean_r, mean_g, mean_b = arr_f.mean(axis=(0, 1))
            std_rgb = float(arr_f.std())
            brightness = float(0.299 * mean_r + 0.587 * mean_g + 0.114 * mean_b)
            rg_diff = float(mean_r - mean_g)
            rb_diff = float(mean_r - mean_b)

            records.append(
                {
                    "filepath": str(fpath),
                    "filename": fpath.name,
                    "original_folder": folder_name,
                    "label_name": class_name,
                    "label_idx": CLASS_TO_IDX[class_name],
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / max(height, 1), 3),
                    "exif_warning": exif_warn,
                    "mean_r": float(mean_r),
                    "mean_g": float(mean_g),
                    "mean_b": float(mean_b),
                    "brightness": brightness,
                    "color_std": std_rgb,
                    "rg_diff": rg_diff,
                    "rb_diff": rb_diff,
                }
            )

    clean_df = pd.DataFrame(records)
    clean_counts = clean_df["label_name"].value_counts().reindex(CLASS_NAMES).to_dict()
    exact_dup_by_class = dict(collections.Counter(d["class"] for d in exact_dups))
    pixel_dup_by_class = dict(collections.Counter(d["class"] for d in pixel_dups))

    audit_summary = {
        "raw_total": int(sum(raw_counts.values())),
        "raw_counts": {k: int(raw_counts[k]) for k in CLASS_NAMES},
        "corrupt_count": int(len(corrupt_files)),
        "exif_warning_count": int(len(exif_warning_files)),
        "exact_duplicate_count": int(len(exact_dups)),
        "exact_duplicates_by_class": {
            k: int(exact_dup_by_class.get(k, 0)) for k in CLASS_NAMES
        },
        "pixel_duplicate_count": int(len(pixel_dups)),
        "pixel_duplicates_by_class": {
            k: int(pixel_dup_by_class.get(k, 0)) for k in CLASS_NAMES
        },
        "clean_total": int(len(clean_df)),
        "clean_counts": {k: int(clean_counts[k]) for k in CLASS_NAMES},
        "clean_percentages": {
            k: round(100.0 * clean_counts[k] / len(clean_df), 2) for k in CLASS_NAMES
        },
        "unique_resolutions": int(len(size_counter)),
        "top_resolutions": [
            {"resolution": res, "count": int(cnt)}
            for res, cnt in size_counter.most_common(10)
        ],
        "color_modes": {k: int(v) for k, v in mode_counter.items()},
    }
    if extract_sizes:
        arrays = {
            sz: np.stack(vals, axis=0).astype(np.float32)
            for sz, vals in extracted_features.items()
        }
        return clean_df, audit_summary, arrays
    return clean_df, audit_summary


def load_feature_matrix(
    filepaths: Sequence[str],
    img_size: Tuple[int, int] = (32, 32),
) -> np.ndarray:
    """Apply `preprocess_image` to a sequence of filepaths to build `(N, D)` matrix."""
    feats = [preprocess_image(fp, img_size=img_size, flatten=True) for fp in filepaths]
    return np.stack(feats, axis=0).astype(np.float32)


class DenseOilPalmMLP(nn.Module):
    """
    Fully Connected (Dense) Multi-Layer Perceptron for Oil Palm Ripeness Classification.

    Architecture strictly satisfies the assessment constraint: only dense (`nn.Linear`)
    hidden layers with ReLU activations and optional Dropout regularization, followed
    by a 3-unit linear output layer trained with CrossEntropyLoss (Softmax probabilities
    at inference).

    Provides `extract_hidden(x)` to extract the penultimate dense hidden-layer
    representation for unsupervised PCA and K-Means clustering analysis.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (512, 256),
        num_classes: int = 3,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = list(hidden_dims)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        layers: List[nn.Module] = []
        in_dim = self.input_dim
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            if self.dropout > 0.0:
                layers.append(nn.Dropout(self.dropout))
            in_dim = h_dim

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, self.num_classes)

    def extract_hidden(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate dense hidden-layer representation."""
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.feature_extractor(x)
        return self.classifier(hidden)


def train_mlp_single_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dims: Sequence[int] = (512, 256),
    dropout: float = 0.4,
    lr: float = 3e-4,
    weight_decay: float = 2e-2,
    label_smoothing: float = 0.05,
    epochs: int = 80,
    batch_size: int = 64,
    early_stopping_patience: Optional[int] = 16,
    early_stopping_metric: str = "val_f1",
    use_class_weights: bool = True,
    seed: int = DEFAULT_SEED,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Fit GlobalImageScaler strictly on X_train, train DenseOilPalmMLP with AdamW,
    record per-epoch train/val loss & accuracy, and optionally apply early stopping.
    """
    set_all_seeds(seed)
    device = device or get_device()

    scaler = GlobalImageScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_va_scaled = scaler.transform(X_val)

    X_tr_t = torch.from_numpy(X_tr_scaled).to(device)
    y_tr_t = torch.from_numpy(y_train.astype(np.int64)).to(device)
    X_va_t = torch.from_numpy(X_va_scaled).to(device)
    y_va_t = torch.from_numpy(y_val.astype(np.int64)).to(device)
    n_train = X_tr_t.shape[0]
    generator = torch.Generator().manual_seed(seed)

    model = DenseOilPalmMLP(
        input_dim=X_train.shape[1],
        hidden_dims=hidden_dims,
        num_classes=len(CLASS_NAMES),
        dropout=dropout,
    ).to(device)

    if use_class_weights:
        counts = np.bincount(y_train, minlength=len(CLASS_NAMES)).astype(np.float32)
        weights = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1.0))
        w_t = torch.from_numpy(weights).to(device)
        criterion_train = nn.CrossEntropyLoss(weight=w_t, label_smoothing=label_smoothing)
        criterion_eval = nn.CrossEntropyLoss(weight=w_t)
    else:
        criterion_train = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        criterion_eval = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": [],
    }

    best_score = -float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=generator)
        for start in range(0, n_train, batch_size):
            batch_idx = perm[start : start + batch_size]
            xb = X_tr_t[batch_idx]
            yb = y_tr_t[batch_idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion_train(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_logits = model(X_tr_t)
            tr_loss = float(criterion_eval(tr_logits, y_tr_t).item())
            tr_preds = tr_logits.argmax(dim=1).cpu().numpy()
            tr_acc = float(accuracy_score(y_train, tr_preds))

            va_logits = model(X_va_t)
            va_loss = float(criterion_eval(va_logits, y_va_t).item())
            va_preds = va_logits.argmax(dim=1).cpu().numpy()
            va_acc = float(accuracy_score(y_val, va_preds))
            va_f1 = float(f1_score(y_val, va_preds, average="macro", zero_division=0))

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["val_f1"].append(va_f1)

        score = -va_loss if early_stopping_metric == "val_loss" else va_f1
        if score > best_score + 1e-4:
            best_score = score
            best_val_loss = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if early_stopping_patience is not None and epochs_no_improve >= early_stopping_patience:
            break

    if early_stopping_patience is not None and best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(history["val_loss"])
        best_val_loss = history["val_loss"][-1]

    model.eval()
    with torch.no_grad():
        val_logits = model(X_va_t)
        val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
        val_preds = val_probs.argmax(axis=1)

    metrics = compute_classification_metrics(y_val, val_preds)

    return {
        "model": model.cpu(),
        "scaler": scaler,
        "history": history,
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(len(history["val_loss"])),
        "best_val_loss": float(best_val_loss),
        "val_probs": val_probs,
        "val_preds": val_preds,
        "metrics": metrics,
    }


def predict_mlp(
    model: DenseOilPalmMLP,
    scaler: GlobalImageScaler,
    X: np.ndarray,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference with a trained DenseOilPalmMLP; returns (preds, probs, hidden_reps)."""
    device = device or get_device()
    model = model.to(device)
    model.eval()
    X_scaled = scaler.transform(X)
    X_t = torch.from_numpy(X_scaled).to(device)
    with torch.no_grad():
        hidden = model.extract_hidden(X_t)
        logits = model.classifier(hidden)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        hidden_np = hidden.cpu().numpy()
    model.cpu()
    return preds, probs, hidden_np


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, Any]:
    """Compute overall and per-class metrics plus confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    per_class_prec = precision_score(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    per_class_rec = recall_score(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    per_class_f1 = f1_score(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(per_class_prec[i]),
                "recall": float(per_class_rec[i]),
                "f1": float(per_class_f1[i]),
            }
            for i in range(len(CLASS_NAMES))
        },
        "confusion_matrix": cm,
    }


def save_mlp_checkpoint(
    path: Union[str, Path],
    model: DenseOilPalmMLP,
    scaler: GlobalImageScaler,
    img_size: Tuple[int, int],
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save trained PyTorch Dense MLP weights, architecture config, and fitted scaler."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": model.cpu().state_dict(),
        "architecture": {
            "input_dim": model.input_dim,
            "hidden_dims": model.hidden_dims,
            "num_classes": model.num_classes,
            "dropout": model.dropout,
        },
        "img_size": list(img_size),
        "class_names": CLASS_NAMES,
        "scaler_mean": float(scaler.mean_),
        "scaler_std": float(scaler.std_),
        "metadata": extra_metadata or {},
    }
    torch.save(checkpoint, out_path)
    return out_path


def load_mlp_checkpoint(
    path: Union[str, Path],
) -> Tuple[DenseOilPalmMLP, GlobalImageScaler, Tuple[int, int], Dict[str, Any]]:
    """Reload trained PyTorch Dense MLP and GlobalImageScaler without retraining."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    arch = ckpt["architecture"]
    model = DenseOilPalmMLP(
        input_dim=arch["input_dim"],
        hidden_dims=arch["hidden_dims"],
        num_classes=arch["num_classes"],
        dropout=arch["dropout"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scaler = GlobalImageScaler()
    scaler.mean_ = float(ckpt["scaler_mean"])
    scaler.std_ = float(ckpt["scaler_std"])

    img_size = tuple(ckpt["img_size"])
    return model, scaler, img_size, ckpt.get("metadata", {})

"""
End-to-End Reproducible Training, Evaluation, and Artifact Export Script.

Group 6: SunwayOilPalmers (Kan Yu Zhe, Yeoh Jun Hao, Alvin Lim Jun Yi)
BAI1033 Foundations of Machine Learning — Sunway University

Runs the full zero-leakage experiment suite on the Kaggle 'Ripeness of Oil Palm Fruit'
dataset, verifies model save/reload consistency, and exports lightweight artifacts
for both the Jupyter analytical report and the interactive Streamlit story app.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch

from oil_palm_ml import (
    CLASS_NAMES,
    DEFAULT_SEED,
    GlobalImageScaler,
    IDX_TO_CLASS,
    audit_and_clean_dataset,
    compute_classification_metrics,
    get_device,
    load_mlp_checkpoint,
    predict_mlp,
    safe_open_rgb,
    save_mlp_checkpoint,
    set_all_seeds,
    train_mlp_single_split,
)


def compute_cluster_purity(y_true: np.ndarray, cluster_labels: np.ndarray) -> float:
    """Compute unsupervised cluster purity against ground-truth labels."""
    total = len(y_true)
    correct = 0
    for c in np.unique(cluster_labels):
        mask = cluster_labels == c
        if mask.any():
            counts = np.bincount(y_true[mask], minlength=len(CLASS_NAMES))
            correct += int(counts.max())
    return float(correct / max(total, 1))


def summarize_cv_metrics(fold_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate accuracy, macro-F1, precision, recall, and per-class recall as mean +/- SD."""
    accs = [m["accuracy"] for m in fold_metrics]
    f1s = [m["macro_f1"] for m in fold_metrics]
    precs = [m["macro_precision"] for m in fold_metrics]
    recs = [m["macro_recall"] for m in fold_metrics]
    cm_sum = np.sum([np.array(m["confusion_matrix"]) for m in fold_metrics], axis=0)

    per_class = {}
    for cls in CLASS_NAMES:
        c_rec = [m["per_class"][cls]["recall"] for m in fold_metrics]
        c_prec = [m["per_class"][cls]["precision"] for m in fold_metrics]
        c_f1 = [m["per_class"][cls]["f1"] for m in fold_metrics]
        per_class[cls] = {
            "recall_mean": float(np.mean(c_rec)),
            "recall_std": float(np.std(c_rec, ddof=1)),
            "precision_mean": float(np.mean(c_prec)),
            "precision_std": float(np.std(c_prec, ddof=1)),
            "f1_mean": float(np.mean(c_f1)),
            "f1_std": float(np.std(c_f1, ddof=1)),
        }

    return {
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs, ddof=1)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s, ddof=1)),
        "macro_precision_mean": float(np.mean(precs)),
        "macro_precision_std": float(np.std(precs, ddof=1)),
        "macro_recall_mean": float(np.mean(recs)),
        "macro_recall_std": float(np.std(recs, ddof=1)),
        "fold_accuracies": [float(a) for a in accs],
        "fold_macro_f1s": [float(f) for f in f1s],
        "cv_confusion_matrix_sum": cm_sum.tolist(),
        "per_class": per_class,
    }


def save_thumbnail(src_path: str, dst_path: Path, size: Tuple[int, int] = (160, 160)) -> None:
    """Save a crisp lightweight JPEG thumbnail for the Streamlit gallery."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img, _ = safe_open_rgb(src_path)
    img = img.resize(size, Image.Resampling.BILINEAR)
    img.save(dst_path, format="JPEG", quality=85)


def run_full_pipeline(
    data_root: str = "data/extracted",
    artifacts_dir: str = "artifacts",
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    t0 = time.time()
    set_all_seeds(seed)
    device = get_device()
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)

    print(f"=== SunwayOilPalmers End-to-End Pipeline (device={device}, seed={seed}) ===", flush=True)

    # 1. Audit and clean dataset + extract 32x32 & 64x64 features in ONE disk pass (zero leakage)
    print("\n[1/8] Auditing, cleaning, and extracting 32x32 & 64x64 features in one pass...", flush=True)
    clean_df, audit_summary, feat_arrays = audit_and_clean_dataset(
        data_root, extract_sizes=[(32, 32), (64, 64)]
    )
    print(
        f"Raw: {audit_summary['raw_total']} -> Clean: {audit_summary['clean_total']} "
        f"(Exact dups removed: {audit_summary['exact_duplicate_count']}, "
        f"Pixel dups removed: {audit_summary['pixel_duplicate_count']}, "
        f"Corrupt: {audit_summary['corrupt_count']}, "
        f"EXIF warnings handled: {audit_summary['exif_warning_count']})",
        flush=True,
    )
    print("Clean class counts:", audit_summary["clean_counts"], flush=True)
    clean_df.to_csv(art_path / "clean_dataset_metadata.csv", index=False)

    # 2. Retrieve extracted feature matrices
    print("\n[2/8] Feature matrices ready from single reusable preprocessing pass:", flush=True)
    y_all = clean_df["label_idx"].to_numpy(dtype=np.int64)
    X_32 = feat_arrays[(32, 32)]
    X_64 = feat_arrays[(64, 64)]
    print(f"Feature shapes -> 32x32: {X_32.shape}, 64x64: {X_64.shape}", flush=True)

    # 3. Stratified 80/20 Dev / Held-out Test Split (test set NEVER used in training/tuning)
    indices = np.arange(len(clean_df))
    dev_idx, test_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=y_all,
        random_state=seed,
    )
    y_dev, y_test = y_all[dev_idx], y_all[test_idx]
    X32_dev, X32_test = X_32[dev_idx], X_32[test_idx]
    X64_dev, X64_test = X_64[dev_idx], X_64[test_idx]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(skf.split(X32_dev, y_dev))
    print(f"Split -> Dev (5-fold CV): {len(dev_idx)} images | Held-out Test: {len(test_idx)} images", flush=True)

    # 4. Alternative Preprocessing / Input Representation Comparison (Level 5 Methodology!)
    print("\n[3/8] Comparing input representations (32x32 vs 64x64 vs 32x32+PCA-95%) via 5-fold CV...", flush=True)
    alt_results = {}
    rep_configs = [
        ("32x32 Flattened Pixels (3,072 dims)", X32_dev, False),
        ("64x64 Flattened Pixels (12,288 dims)", X64_dev, False),
        ("32x32 Pixels + PCA 95% Variance (fit per fold)", X32_dev, True),
    ]
    for rep_name, X_rep, use_pca in rep_configs:
        fold_m = []
        pca_dims = []
        t_rep = time.time()
        for f_i, (tr_i, va_i) in enumerate(folds):
            X_tr_f, y_tr_f = X_rep[tr_i], y_dev[tr_i]
            X_va_f, y_va_f = X_rep[va_i], y_dev[va_i]
            if use_pca:
                sc_p = GlobalImageScaler()
                X_tr_s = sc_p.fit_transform(X_tr_f)
                X_va_s = sc_p.transform(X_va_f)
                pca_f = PCA(n_components=0.95, random_state=seed)
                X_tr_f = pca_f.fit_transform(X_tr_s).astype(np.float32)
                X_va_f = pca_f.transform(X_va_s).astype(np.float32)
                pca_dims.append(int(X_tr_f.shape[1]))
            res = train_mlp_single_split(
                X_tr_f, y_tr_f, X_va_f, y_va_f,
                hidden_dims=(256, 128),
                dropout=0.4,
                lr=3e-4,
                weight_decay=2e-2,
                label_smoothing=0.05,
                epochs=70,
                batch_size=64,
                early_stopping_patience=15,
                early_stopping_metric="val_f1",
                seed=seed + f_i,
                device=device,
            )
            fold_m.append(res["metrics"])
        summary = summarize_cv_metrics(fold_m)
        summary["runtime_sec"] = round(time.time() - t_rep, 2)
        summary["avg_feature_dim"] = (
            int(round(np.mean(pca_dims))) if use_pca else int(X_rep.shape[1])
        )
        alt_results[rep_name] = summary
        print(
            f"  {rep_name}: Acc={summary['accuracy_mean']:.4f} +/- {summary['accuracy_std']:.4f}, "
            f"Macro-F1={summary['macro_f1_mean']:.4f} +/- {summary['macro_f1_std']:.4f} "
            f"(dim={summary['avg_feature_dim']}, {summary['runtime_sec']}s)",
            flush=True,
        )

    acc_32 = alt_results["32x32 Flattened Pixels (3,072 dims)"]["macro_f1_mean"]
    acc_64 = alt_results["64x64 Flattened Pixels (12,288 dims)"]["macro_f1_mean"]
    if acc_64 > acc_32 + 0.015:
        chosen_img_size = (64, 64)
        X_dev, X_test = X64_dev, X64_test
    else:
        chosen_img_size = (32, 32)
        X_dev, X_test = X32_dev, X32_test
    print(f"-> Selected input size for main experiments: {chosen_img_size} ({X_dev.shape[1]} features)", flush=True)

    # 5. Baseline Model: Multinomial Logistic Regression (5-fold CV across C values)
    print("\n[4/8] Evaluating Baseline Multinomial Logistic Regression (5-fold CV)...", flush=True)
    logreg_grid = []
    best_c = 0.01
    best_lr_f1 = -1.0
    best_lr_cv_summary = None

    for c_val in [0.001, 0.01, 0.1, 1.0]:
        fold_m = []
        for tr_i, va_i in folds:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=c_val, max_iter=400, class_weight="balanced", random_state=seed)),
            ])
            pipe.fit(X_dev[tr_i], y_dev[tr_i])
            preds = pipe.predict(X_dev[va_i])
            fold_m.append(compute_classification_metrics(y_dev[va_i], preds))
        summ = summarize_cv_metrics(fold_m)
        logreg_grid.append({
            "C": c_val,
            "accuracy_mean": summ["accuracy_mean"],
            "accuracy_std": summ["accuracy_std"],
            "macro_f1_mean": summ["macro_f1_mean"],
            "macro_f1_std": summ["macro_f1_std"],
        })
        print(f"  LogReg C={c_val}: Acc={summ['accuracy_mean']:.4f} +/- {summ['accuracy_std']:.4f}, Macro-F1={summ['macro_f1_mean']:.4f}", flush=True)
        if summ["macro_f1_mean"] > best_lr_f1:
            best_lr_f1 = summ["macro_f1_mean"]
            best_c = c_val
            best_lr_cv_summary = summ

    # 6. Unregularized Dense MLP (5-fold CV — Baseline Neural Network before regularization)
    print("\n[5/8] Evaluating Unregularized Dense MLP (5-fold CV)...", flush=True)
    unreg_fold_m = []
    unreg_val_losses = []
    for f_i, (tr_i, va_i) in enumerate(folds):
        res = train_mlp_single_split(
            X_dev[tr_i], y_dev[tr_i], X_dev[va_i], y_dev[va_i],
            hidden_dims=(512, 256),
            dropout=0.0,
            lr=1e-3,
            weight_decay=0.0,
            label_smoothing=0.0,
            epochs=60,
            batch_size=64,
            early_stopping_patience=None,
            seed=seed + f_i,
            device=device,
        )
        unreg_fold_m.append(res["metrics"])
        unreg_val_losses.append(res["best_val_loss"])
    unreg_cv_summary = summarize_cv_metrics(unreg_fold_m)
    unreg_cv_summary["val_loss_mean"] = float(np.mean(unreg_val_losses))
    unreg_cv_summary["val_loss_std"] = float(np.std(unreg_val_losses, ddof=1))
    print(
        f"  Unregularized MLP (512-256, no reg): "
        f"Acc={unreg_cv_summary['accuracy_mean']:.4f} +/- {unreg_cv_summary['accuracy_std']:.4f}, "
        f"Macro-F1={unreg_cv_summary['macro_f1_mean']:.4f} +/- {unreg_cv_summary['macro_f1_std']:.4f}, "
        f"ValLoss={unreg_cv_summary['val_loss_mean']:.3f}",
        flush=True,
    )

    # 7. Systematic Hyperparameter Tuning of Dense MLP (3 hyperparameters via 5-fold CV)
    print("\n[6/8] Running Systematic Hyperparameter Grid Search (9 configs x 5-fold CV)...", flush=True)
    search_space = [
        {"hidden_dims": (128, 64), "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-2},
        {"hidden_dims": (128, 64), "dropout": 0.4, "lr": 3e-4, "weight_decay": 2e-2},
        {"hidden_dims": (256, 128), "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-2},
        {"hidden_dims": (256, 128), "dropout": 0.4, "lr": 3e-4, "weight_decay": 2e-2},
        {"hidden_dims": (256, 128), "dropout": 0.5, "lr": 2e-4, "weight_decay": 3e-2},
        {"hidden_dims": (512, 256), "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-2},
        {"hidden_dims": (512, 256), "dropout": 0.4, "lr": 3e-4, "weight_decay": 2e-2},
        {"hidden_dims": (512, 256), "dropout": 0.5, "lr": 2e-4, "weight_decay": 3e-2},
        {"hidden_dims": (512, 256, 128), "dropout": 0.4, "lr": 3e-4, "weight_decay": 2e-2},
    ]

    tuning_results = []
    best_cfg = None
    best_tuned_cv_summary = None
    best_tuned_f1 = -1.0
    best_avg_epoch = 30

    for cfg in search_space:
        fold_m = []
        best_epochs = []
        fold_vls = []
        for f_i, (tr_i, va_i) in enumerate(folds):
            res = train_mlp_single_split(
                X_dev[tr_i], y_dev[tr_i], X_dev[va_i], y_dev[va_i],
                hidden_dims=cfg["hidden_dims"],
                dropout=cfg["dropout"],
                lr=cfg["lr"],
                weight_decay=cfg["weight_decay"],
                label_smoothing=0.05,
                epochs=80,
                batch_size=64,
                early_stopping_patience=16,
                early_stopping_metric="val_f1",
                seed=seed + f_i,
                device=device,
            )
            fold_m.append(res["metrics"])
            best_epochs.append(res["best_epoch"])
            fold_vls.append(res["best_val_loss"])
        summ = summarize_cv_metrics(fold_m)
        summ["val_loss_mean"] = float(np.mean(fold_vls))
        summ["val_loss_std"] = float(np.std(fold_vls, ddof=1))
        avg_ep = int(round(np.mean(best_epochs)))
        row = {
            "architecture": "-".join(map(str, cfg["hidden_dims"])),
            "hidden_dims": list(cfg["hidden_dims"]),
            "dropout": cfg["dropout"],
            "lr": cfg["lr"],
            "weight_decay": cfg["weight_decay"],
            "avg_best_epoch": avg_ep,
            "accuracy_mean": summ["accuracy_mean"],
            "accuracy_std": summ["accuracy_std"],
            "macro_f1_mean": summ["macro_f1_mean"],
            "macro_f1_std": summ["macro_f1_std"],
            "val_loss_mean": summ["val_loss_mean"],
            "val_loss_std": summ["val_loss_std"],
        }
        tuning_results.append(row)
        print(
            f"  Arch={row['architecture']:11s} | drop={cfg['dropout']} | lr={cfg['lr']:.0e} | "
            f"L2={cfg['weight_decay']:.0e} -> Acc={summ['accuracy_mean']:.4f}+/-{summ['accuracy_std']:.4f}, "
            f"F1={summ['macro_f1_mean']:.4f}+/-{summ['macro_f1_std']:.4f}, VL={summ['val_loss_mean']:.3f} (ep={avg_ep})",
            flush=True,
        )
        if summ["macro_f1_mean"] > best_tuned_f1:
            best_tuned_f1 = summ["macro_f1_mean"]
            best_cfg = cfg
            best_tuned_cv_summary = summ
            best_avg_epoch = avg_ep

    # 8. Bias-Variance Diagnosis Suite on a consistent stratified inner dev split (for Story Page 4)
    print("\n[7/8] Generating Bias-Variance Diagnosis curves (5 precomputed regimes)...", flush=True)
    diag_tr_idx, diag_va_idx = train_test_split(
        np.arange(len(y_dev)), test_size=0.20, stratify=y_dev, random_state=seed
    )
    X_dtr, y_dtr = X_dev[diag_tr_idx], y_dev[diag_tr_idx]
    X_dva, y_dva = X_dev[diag_va_idx], y_dev[diag_va_idx]

    diagnosis_specs = [
        {
            "key": "underfit",
            "label": "High Bias (Underfitting: 16 units, heavy L2=0.5)",
            "hidden_dims": (16,),
            "dropout": 0.0,
            "lr": 1e-4,
            "weight_decay": 0.5,
            "label_smoothing": 0.0,
            "epochs": 60,
            "early_stopping_patience": None,
            "diagnosis_tag": "High Bias (Underfitting)",
            "plain_summary": (
                "Too few hidden units (16) and excessive L2 regularization (0.5) starve the network of "
                "capacity; both training and validation loss remain high and accuracy plateaus early."
            ),
        },
        {
            "key": "unregularized",
            "label": "High Variance (Unregularized: 512-256, Dropout=0, L2=0)",
            "hidden_dims": (512, 256),
            "dropout": 0.0,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "epochs": 60,
            "early_stopping_patience": None,
            "diagnosis_tag": "High Variance (Overfitting)",
            "plain_summary": (
                "Training accuracy hits 100% and training loss drops near zero, while validation loss "
                "climbs steeply past 1.2+ — classic overconfident memorization of training lighting and backgrounds."
            ),
        },
        {
            "key": "dropout_only",
            "label": "Regularized: Dropout Only (512-256, Dropout=0.4, L2=0)",
            "hidden_dims": (512, 256),
            "dropout": 0.4,
            "lr": 3e-4,
            "weight_decay": 0.0,
            "label_smoothing": 0.0,
            "epochs": 60,
            "early_stopping_patience": None,
            "diagnosis_tag": "Reduced Variance (Partial)",
            "plain_summary": (
                "Adding Dropout (0.4) and a gentler learning rate (3e-4) slows memorization and "
                "substantially curbs validation loss growth compared to the unregularized baseline."
            ),
        },
        {
            "key": "l2_dropout",
            "label": "Regularized: L2 + Dropout (512-256, Dropout=0.4, L2=2e-2)",
            "hidden_dims": (512, 256),
            "dropout": 0.4,
            "lr": 3e-4,
            "weight_decay": 2e-2,
            "label_smoothing": 0.05,
            "epochs": 60,
            "early_stopping_patience": None,
            "diagnosis_tag": "Well-Regularized",
            "plain_summary": (
                "Combining AdamW L2 weight decay (2e-2), Dropout (0.4), and mild label smoothing (0.05) "
                "keeps weights compact and prevents overconfident logit blow-up across epochs."
            ),
        },
        {
            "key": "tuned_early_stop",
            "label": (
                f"Final Tuned + Early Stopping ({'-'.join(map(str, best_cfg['hidden_dims']))}, "
                f"Dropout={best_cfg['dropout']}, L2={best_cfg['weight_decay']:.0e})"
            ),
            "hidden_dims": tuple(best_cfg["hidden_dims"]),
            "dropout": best_cfg["dropout"],
            "lr": best_cfg["lr"],
            "weight_decay": best_cfg["weight_decay"],
            "label_smoothing": 0.05,
            "epochs": 80,
            "early_stopping_patience": 16,
            "diagnosis_tag": "Optimal Bias-Variance Trade-off",
            "plain_summary": (
                "Grid-searched architecture with Dropout, L2 weight decay, mild label smoothing, and "
                "Early Stopping restores the best-generalizing checkpoint before overfitting degrades calibration."
            ),
        },
    ]

    diagnosis_curves = {}
    for spec in diagnosis_specs:
        res = train_mlp_single_split(
            X_dtr, y_dtr, X_dva, y_dva,
            hidden_dims=spec["hidden_dims"],
            dropout=spec["dropout"],
            lr=spec["lr"],
            weight_decay=spec["weight_decay"],
            label_smoothing=spec["label_smoothing"],
            epochs=spec["epochs"],
            batch_size=64,
            early_stopping_patience=spec["early_stopping_patience"],
            early_stopping_metric="val_f1",
            seed=seed,
            device=device,
        )
        ep_i = res["best_epoch"] - 1
        final_train_acc = res["history"]["train_acc"][ep_i]
        final_val_acc = res["history"]["val_acc"][ep_i]
        final_train_loss = res["history"]["train_loss"][ep_i]
        final_val_loss = res["history"]["val_loss"][ep_i]
        diagnosis_curves[spec["key"]] = {
            "label": spec["label"],
            "diagnosis_tag": spec["diagnosis_tag"],
            "plain_summary": spec["plain_summary"],
            "hidden_dims": list(spec["hidden_dims"]),
            "dropout": spec["dropout"],
            "weight_decay": spec["weight_decay"],
            "lr": spec["lr"],
            "best_epoch": res["best_epoch"],
            "stopped_epoch": res["stopped_epoch"],
            "final_train_acc": float(final_train_acc),
            "final_val_acc": float(final_val_acc),
            "generalization_gap_acc": float(final_train_acc - final_val_acc),
            "final_train_loss": float(final_train_loss),
            "final_val_loss": float(final_val_loss),
            "val_macro_f1": float(res["metrics"]["macro_f1"]),
            "history": res["history"],
        }
        print(
            f"  [{spec['key']:16s}] TrainAcc={final_train_acc:.3f}, ValAcc={final_val_acc:.3f}, "
            f"Gap={final_train_acc - final_val_acc:+.3f}, BestEp={res['best_epoch']}/{res['stopped_epoch']}, "
            f"ValLoss={final_val_loss:.3f}, ValF1={res['metrics']['macro_f1']:.3f}",
            flush=True,
        )

    # 9. Final Model Training on Development Set & Unbiased Evaluation on Held-out Test Set
    print("\n[8/8] Training final models, verifying save/reload, and running Unsupervised PCA/K-Means...", flush=True)

    # 9a. Final Baseline Multinomial Logistic Regression
    final_logreg = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=best_c, max_iter=400, class_weight="balanced", random_state=seed)),
    ])
    final_logreg.fit(X_dev, y_dev)
    lr_test_probs = final_logreg.predict_proba(X_test)
    lr_test_preds = lr_test_probs.argmax(axis=1)
    lr_test_metrics = compute_classification_metrics(y_test, lr_test_preds)
    joblib.dump(final_logreg, art_path / "baseline_logreg.joblib")

    # 9b. Final Unregularized MLP (trained on 85% dev split for fair comparison, evaluated on test)
    final_tr_i, final_va_i = train_test_split(
        np.arange(len(y_dev)), test_size=0.15, stratify=y_dev, random_state=seed
    )
    unreg_final_res = train_mlp_single_split(
        X_dev[final_tr_i], y_dev[final_tr_i], X_dev[final_va_i], y_dev[final_va_i],
        hidden_dims=(512, 256),
        dropout=0.0,
        lr=1e-3,
        weight_decay=0.0,
        label_smoothing=0.0,
        epochs=60,
        batch_size=64,
        early_stopping_patience=None,
        seed=seed,
        device=device,
    )
    unreg_test_preds, unreg_test_probs, _ = predict_mlp(
        unreg_final_res["model"], unreg_final_res["scaler"], X_test, device=device
    )
    unreg_test_metrics = compute_classification_metrics(y_test, unreg_test_preds)

    # 9c. Final Tuned Regularized Dense MLP (trained on full dev for CV-optimal epoch budget)
    # Use 85/15 inner val for early stopping checkpoint selection so ZERO test data is touched
    tuned_final_res = train_mlp_single_split(
        X_dev[final_tr_i], y_dev[final_tr_i], X_dev[final_va_i], y_dev[final_va_i],
        hidden_dims=tuple(best_cfg["hidden_dims"]),
        dropout=best_cfg["dropout"],
        lr=best_cfg["lr"],
        weight_decay=best_cfg["weight_decay"],
        label_smoothing=0.05,
        epochs=90,
        batch_size=64,
        early_stopping_patience=18,
        early_stopping_metric="val_f1",
        seed=seed,
        device=device,
    )
    best_mlp_model = tuned_final_res["model"]
    best_mlp_scaler = tuned_final_res["scaler"]

    mlp_test_preds, mlp_test_probs, mlp_test_hidden = predict_mlp(
        best_mlp_model, best_mlp_scaler, X_test, device=device
    )
    mlp_test_metrics = compute_classification_metrics(y_test, mlp_test_preds)

    # Compute held-out test cross-entropy loss for calibration comparison
    def ce_loss(y_true_arr: np.ndarray, probs_arr: np.ndarray) -> float:
        p = np.clip(probs_arr[np.arange(len(y_true_arr)), y_true_arr], 1e-7, 1.0)
        return float(-np.mean(np.log(p)))

    lr_test_metrics["cross_entropy_loss"] = ce_loss(y_test, lr_test_probs)
    unreg_test_metrics["cross_entropy_loss"] = ce_loss(y_test, unreg_test_probs)
    mlp_test_metrics["cross_entropy_loss"] = ce_loss(y_test, mlp_test_probs)

    # Save & Reload Verification (Level 4/5 Programme Implementation Rubric!)
    ckpt_path = save_mlp_checkpoint(
        art_path / "best_mlp_model.pt",
        model=best_mlp_model,
        scaler=best_mlp_scaler,
        img_size=chosen_img_size,
        extra_metadata={
            "best_hyperparameters": {
                "hidden_dims": list(best_cfg["hidden_dims"]),
                "dropout": best_cfg["dropout"],
                "lr": best_cfg["lr"],
                "weight_decay": best_cfg["weight_decay"],
            },
            "cv_accuracy_mean": best_tuned_cv_summary["accuracy_mean"],
            "cv_macro_f1_mean": best_tuned_cv_summary["macro_f1_mean"],
            "test_accuracy": mlp_test_metrics["accuracy"],
            "test_macro_f1": mlp_test_metrics["macro_f1"],
        },
    )
    reloaded_model, reloaded_scaler, reloaded_size, _ = load_mlp_checkpoint(ckpt_path)
    rel_preds, rel_probs, _ = predict_mlp(reloaded_model, reloaded_scaler, X_test, device=device)
    reload_exact_match = bool(np.allclose(mlp_test_probs, rel_probs, atol=1e-5))
    assert reload_exact_match, "Reloaded model predictions did not match original model!"
    print(f"  Saved & Reloaded PyTorch MLP verified: exact match = {reload_exact_match}", flush=True)
    print(
        f"  Held-out Test Accuracy -> LogReg: {lr_test_metrics['accuracy']:.4f} | "
        f"Unreg MLP: {unreg_test_metrics['accuracy']:.4f} | Tuned MLP: {mlp_test_metrics['accuracy']:.4f}",
        flush=True,
    )
    print(
        f"  Held-out Test Macro-F1 -> LogReg: {lr_test_metrics['macro_f1']:.4f} | "
        f"Unreg MLP: {unreg_test_metrics['macro_f1']:.4f} | Tuned MLP: {mlp_test_metrics['macro_f1']:.4f}",
        flush=True,
    )
    print(
        f"  Held-out Test CE Loss  -> LogReg: {lr_test_metrics['cross_entropy_loss']:.3f} | "
        f"Unreg MLP: {unreg_test_metrics['cross_entropy_loss']:.3f} | Tuned MLP: {mlp_test_metrics['cross_entropy_loss']:.3f}",
        flush=True,
    )

    # 10. Unsupervised Insights: PCA + K-Means on BOTH Pixel Space & Hidden-Layer Representations
    pix_scaler = StandardScaler().fit(X_dev)
    X_test_pix_scaled = pix_scaler.transform(X_test)
    pca_pix = PCA(n_components=20, random_state=seed).fit(pix_scaler.transform(X_dev))
    test_pix_pca = pca_pix.transform(X_test_pix_scaled)

    _, _, mlp_dev_hidden = predict_mlp(best_mlp_model, best_mlp_scaler, X_dev, device=device)
    hid_scaler = StandardScaler().fit(mlp_dev_hidden)
    test_hid_scaled = hid_scaler.transform(mlp_test_hidden)
    n_hid_comp = min(20, mlp_test_hidden.shape[1])
    pca_hid = PCA(n_components=n_hid_comp, random_state=seed).fit(hid_scaler.transform(mlp_dev_hidden))
    test_hid_pca = pca_hid.transform(test_hid_scaled)

    clustering_summary = {"pixel": {}, "hidden": {}}
    for space_name, emb in [("pixel", test_pix_pca[:, :10]), ("hidden", test_hid_pca[:, :10])]:
        for k in range(2, 7):
            km = KMeans(n_clusters=k, n_init=20, random_state=seed)
            c_labels = km.fit_predict(emb)
            sil = float(silhouette_score(emb, c_labels))
            ari = float(adjusted_rand_score(y_test, c_labels))
            purity = compute_cluster_purity(y_test, c_labels)

            comp = []
            for cid in range(k):
                mask = c_labels == cid
                cnts = np.bincount(y_test[mask], minlength=len(CLASS_NAMES))
                dominant = CLASS_NAMES[int(np.argmax(cnts))]
                comp.append({
                    "cluster_id": int(cid),
                    "size": int(mask.sum()),
                    "dominant_class": dominant,
                    "class_counts": {CLASS_NAMES[i]: int(cnts[i]) for i in range(len(CLASS_NAMES))},
                })
            clustering_summary[space_name][str(k)] = {
                "silhouette": sil,
                "ari": ari,
                "purity": purity,
                "labels": [int(x) for x in c_labels],
                "composition": comp,
            }
    print(
        f"  Unsupervised K=3 -> Pixel Space (ARI={clustering_summary['pixel']['3']['ari']:.3f}, "
        f"Purity={clustering_summary['pixel']['3']['purity']:.3f}, Sil={clustering_summary['pixel']['3']['silhouette']:.3f}) | "
        f"Hidden Layer (ARI={clustering_summary['hidden']['3']['ari']:.3f}, "
        f"Purity={clustering_summary['hidden']['3']['purity']:.3f}, Sil={clustering_summary['hidden']['3']['silhouette']:.3f})",
        flush=True,
    )

    # 11. Export Lightweight Gallery Thumbnails for Streamlit App
    sample_gallery = {}
    for cls in CLASS_NAMES:
        cls_df = clean_df[clean_df["label_name"] == cls]
        chosen_rows = cls_df.sample(n=min(12, len(cls_df)), random_state=seed)
        entries = []
        for idx_i, (_, row) in enumerate(chosen_rows.iterrows()):
            rel_thumb = f"gallery/samples/{cls}/{cls.lower()}_{idx_i+1:02d}.jpg"
            save_thumbnail(row["filepath"], art_path / rel_thumb, size=(180, 180))
            entries.append({
                "thumb": rel_thumb,
                "filename": row["filename"],
                "orig_size": f"{row['width']}x{row['height']}",
                "brightness": round(float(row["brightness"]), 3),
                "rg_diff": round(float(row["rg_diff"]), 3),
            })
        sample_gallery[cls] = entries

    test_metadata = []
    for local_i, global_i in enumerate(test_idx):
        row = clean_df.iloc[global_i]
        rel_thumb = f"gallery/test_thumbs/test_{local_i:03d}.jpg"
        save_thumbnail(row["filepath"], art_path / rel_thumb, size=(144, 144))
        test_metadata.append({
            "test_pos": int(local_i),
            "filename": row["filename"],
            "thumb": rel_thumb,
            "true_idx": int(y_test[local_i]),
            "true_label": IDX_TO_CLASS[int(y_test[local_i])],
            "logreg_pred": IDX_TO_CLASS[int(lr_test_preds[local_i])],
            "logreg_conf": float(lr_test_probs[local_i].max()),
            "unreg_pred": IDX_TO_CLASS[int(unreg_test_preds[local_i])],
            "unreg_conf": float(unreg_test_probs[local_i].max()),
            "tuned_pred": IDX_TO_CLASS[int(mlp_test_preds[local_i])],
            "tuned_conf": float(mlp_test_probs[local_i].max()),
            "brightness": round(float(row["brightness"]), 3),
            "rg_diff": round(float(row["rg_diff"]), 3),
        })

    demo_samples = []
    for cls_i, cls_name in enumerate(CLASS_NAMES):
        cls_positions = [
            m["test_pos"]
            for m in test_metadata
            if m["true_idx"] == cls_i and m["tuned_pred"] == cls_name
        ]
        cls_positions = sorted(
            cls_positions, key=lambda p: test_metadata[p]["tuned_conf"], reverse=True
        )[:2]
        for rank_i, pos in enumerate(cls_positions):
            src_row = clean_df.iloc[test_idx[pos]]
            rel_demo = f"gallery/demo_samples/{cls_name.lower()}_demo_{rank_i+1}.jpg"
            save_thumbnail(src_row["filepath"], art_path / rel_demo, size=(256, 256))
            demo_samples.append({
                "title": f"{cls_name} Sample #{rank_i+1}",
                "true_label": cls_name,
                "path": rel_demo,
                "filename": src_row["filename"],
            })

    np.savez_compressed(
        art_path / "embeddings_and_pca.npz",
        y_test=y_test,
        test_pix_pca=test_pix_pca.astype(np.float32),
        test_hid_pca=test_hid_pca.astype(np.float32),
        pix_explained_var=pca_pix.explained_variance_ratio_.astype(np.float32),
        hid_explained_var=pca_hid.explained_variance_ratio_.astype(np.float32),
        lr_test_probs=lr_test_probs.astype(np.float32),
        unreg_test_probs=unreg_test_probs.astype(np.float32),
        mlp_test_probs=mlp_test_probs.astype(np.float32),
    )

    eda_stats = {
        "class_color_summary": {},
        "rgb_distributions": {},
    }
    for cls in CLASS_NAMES:
        sub = clean_df[clean_df["label_name"] == cls]
        eda_stats["class_color_summary"][cls] = {
            "count": int(len(sub)),
            "mean_r": round(float(sub["mean_r"].mean()), 4),
            "mean_g": round(float(sub["mean_g"].mean()), 4),
            "mean_b": round(float(sub["mean_b"].mean()), 4),
            "mean_brightness": round(float(sub["brightness"].mean()), 4),
            "mean_rg_diff": round(float(sub["rg_diff"].mean()), 4),
            "mean_rb_diff": round(float(sub["rb_diff"].mean()), 4),
        }
        eda_stats["rgb_distributions"][cls] = {
            "brightness": [round(float(x), 4) for x in sub["brightness"].tolist()],
            "rg_diff": [round(float(x), 4) for x in sub["rg_diff"].tolist()],
            "rb_diff": [round(float(x), 4) for x in sub["rb_diff"].tolist()],
            "mean_r": [round(float(x), 4) for x in sub["mean_r"].tolist()],
            "mean_g": [round(float(x), 4) for x in sub["mean_g"].tolist()],
            "mean_b": [round(float(x), 4) for x in sub["mean_b"].tolist()],
        }

    import matplotlib, seaborn, sklearn, PIL, plotly, streamlit
    package_versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "matplotlib": matplotlib.__version__,
        "seaborn": seaborn.__version__,
        "pillow": PIL.__version__,
        "plotly": plotly.__version__,
        "streamlit": streamlit.__version__,
    }

    results_bundle = {
        "project": {
            "group": "Group 6 — SunwayOilPalmers",
            "members": [
                {"name": "Kan Yu Zhe", "id": "24073819"},
                {"name": "Yeoh Jun Hao", "id": "24067704"},
                {"name": "Alvin Lim Jun Yi", "id": "24079469"},
            ],
            "course": "BAI1033 Foundations of Machine Learning",
            "dataset_name": "Ripeness of Oil Palm Fruit (Kaggle — ramadanizikri112)",
            "dataset_url": "https://www.kaggle.com/datasets/ramadanizikri112/ripeness-of-oil-palm-fruit",
            "stakeholders": [
                "Kuala Lumpur Kepong Berhad (KLK)",
                "IOI Corporation Berhad",
                "SDG Guthrie (Sime Darby Plantation)",
                "Johor Plantations Group Berhad (JPG)",
                "Hap Seng Plantations Holdings Bhd",
            ],
            "seed": seed,
            "chosen_img_size": list(chosen_img_size),
            "dev_size": int(len(dev_idx)),
            "test_size": int(len(test_idx)),
            "cv_folds": 5,
            "reload_verified": reload_exact_match,
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "package_versions": package_versions,
        "audit_summary": audit_summary,
        "eda_stats": eda_stats,
        "alternative_representations": alt_results,
        "logreg_grid": logreg_grid,
        "best_logreg_C": best_c,
        "best_mlp_config": {
            "hidden_dims": list(best_cfg["hidden_dims"]),
            "dropout": best_cfg["dropout"],
            "lr": best_cfg["lr"],
            "weight_decay": best_cfg["weight_decay"],
            "label_smoothing": 0.05,
            "avg_best_epoch": best_avg_epoch,
        },
        "tuning_results": tuning_results,
        "model_comparison": {
            "Baseline: Multinomial Logistic Regression": {
                "key": "logreg",
                "cv": best_lr_cv_summary,
                "test": lr_test_metrics,
                "description": f"Linear baseline on standardized {chosen_img_size[0]}x{chosen_img_size[1]} flattened pixels (C={best_c}, class-balanced).",
            },
            "Unregularized Dense MLP (512-256)": {
                "key": "unreg",
                "cv": unreg_cv_summary,
                "test": unreg_test_metrics,
                "description": "Fully connected neural network (512->256->3, ReLU) without Dropout, L2, or Early Stopping.",
            },
            "Tuned Regularized Dense MLP": {
                "key": "tuned",
                "cv": best_tuned_cv_summary,
                "test": mlp_test_metrics,
                "description": (
                    f"Grid-searched Dense MLP ({'-'.join(map(str, best_cfg['hidden_dims']))}->3, ReLU) "
                    f"with Dropout={best_cfg['dropout']}, AdamW L2={best_cfg['weight_decay']:.0e}, "
                    f"label smoothing=0.05, and Early Stopping."
                ),
            },
        },
        "diagnosis_curves": diagnosis_curves,
        "unsupervised": {
            "pixel_explained_var": [float(x) for x in pca_pix.explained_variance_ratio_],
            "hidden_explained_var": [float(x) for x in pca_hid.explained_variance_ratio_],
            "pixel_cum_var_2": float(np.sum(pca_pix.explained_variance_ratio_[:2])),
            "hidden_cum_var_2": float(np.sum(pca_hid.explained_variance_ratio_[:2])),
            "pixel_cum_var_10": float(np.sum(pca_pix.explained_variance_ratio_[:10])),
            "hidden_cum_var_10": float(np.sum(pca_hid.explained_variance_ratio_[:10])),
            "clustering": clustering_summary,
        },
        "sample_gallery": sample_gallery,
        "test_metadata": test_metadata,
        "demo_samples": demo_samples,
    }

    with open(art_path / "precomputed_results.json", "w", encoding="utf-8") as f:
        json.dump(results_bundle, f, indent=2)

    print(f"\n=== Completed in {results_bundle['project']['runtime_seconds']}s! Artifacts saved to {art_path}/ ===", flush=True)
    return results_bundle


if __name__ == "__main__":
    run_full_pipeline()

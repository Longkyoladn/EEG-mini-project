"""Step 1.3 (A2): Full-Window Control Training (Distractor CR vs Frequent CR, 39-Fold LOSO)
and Motor-Free Captum Integrated Gradients XAI Audit.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import stats

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.xai_defense.run_rq3_distractor_a1_zeroshot import (  # noqa: E402
    P3A_FRONTAL_ROI,
    _build_roi_indices,
    _mannwhitney_with_effect,
    _paired_wilcoxon_with_effect,
)
from scripts.training.dl2.train_dl2 import _save_cached_fold, _try_load_cached_fold  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    PREDICTION_COLUMNS,
    compute_binary_metrics,
    find_optimal_threshold,
    save_predictions_csv,
)
from src.evaluation.xai_rq3 import (  # noqa: E402
    EOG_ROI,
    LEFT_MOTOR_ROI,
    P300_ROI,
    RIGHT_MOTOR_ROI,
    _sanitize_json,
    _scalar_summary,
    compute_captum_ig,
    get_time_window_masks,
    load_channel_names,
)
from src.training.dataset_dl2 import natural_sort_key  # noqa: E402
from src.training.trainer_dl2 import load_checkpoint_for_eval, train_single_fold  # noqa: E402

ATCNET_MODEL_KWARGS: Dict[str, Any] = {
    "readout": "attn_pool",
    "n_windows": 2,
    "shared_branch": False,
    "tcn_filters": 32,
    "temp_kernel_1": 125,
    "spatial_max_norm": 2.0,
    "cv_dropout": 0.3,
    "at_dropout": 0.3,
    "tcn_dropout": 0.3,
}


def _one_sample_wilcoxon_vs_zero(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n < 2:
        return {"n": n, "wilcoxon_stat": None, "wilcoxon_p": None, "ttest_p": None, "effect_size_r": None}
    nz = arr[arr != 0.0]
    if nz.size == 0:
        return {"n": n, "wilcoxon_stat": 0.0, "wilcoxon_p": 1.0, "ttest_p": 1.0, "effect_size_r": 0.0}
    ranks = stats.rankdata(np.abs(nz))
    t_plus = float(np.sum(ranks[nz > 0.0]))
    t_minus = float(np.sum(ranks[nz < 0.0]))
    r_rb = float((t_plus - t_minus) / max(t_plus + t_minus, 1e-15))
    w_res = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
    t_res = stats.ttest_1samp(arr, 0.0)
    p_val = float(w_res.pvalue)
    z_abs = float(stats.norm.isf(max(p_val, 1e-300) / 2.0))
    z_signed = (1.0 if t_plus >= t_minus else -1.0) * z_abs
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25.0)),
        "q75": float(np.percentile(arr, 75.0)),
        "wilcoxon_stat": float(w_res.statistic),
        "wilcoxon_p": p_val,
        "ttest_p": float(t_res.pvalue),
        "effect_size_r": float(z_signed / math.sqrt(n)),
        "rank_biserial_r": r_rb,
    }


@torch.inference_mode()
def _predict_probs_and_logits(
    model: torch.nn.Module,
    X_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_chunks: List[np.ndarray] = []
    n = int(X_scaled.shape[0])
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(
            np.ascontiguousarray(X_scaled[start : start + batch_size], dtype=np.float32)
        ).to(device)
        lg = model(xb).squeeze(-1).float().cpu().numpy()
        logits_chunks.append(lg)
    logits = np.concatenate(logits_chunks, axis=0).astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    return logits, probs


def _assemble_dist_vs_freq_dataset(
    data_dir: Path,
    dist_dir: Path,
) -> Dict[str, Any]:
    """Assemble Frequent CR (y=0) + Distractor CR (y=1) on full [-200, 800] ms window."""
    X_clean = np.load(data_dir / "X_clean.npy").astype(np.float32, copy=False)
    y_clean = np.load(data_dir / "y.npy").astype(np.int64, copy=False)
    meta_clean = pd.read_csv(data_dir / "metadata.csv")

    freq_mask = y_clean == 0
    X_freq = X_clean[freq_mask]
    meta_freq = meta_clean.loc[freq_mask].reset_index(drop=True)
    y_freq = np.zeros(len(meta_freq), dtype=np.int64)

    X_dist = np.load(dist_dir / "X_distractor_cr.npy").astype(np.float32, copy=False)
    meta_dist = pd.read_csv(dist_dir / "metadata_distractor_cr.csv")
    y_dist = np.ones(len(meta_dist), dtype=np.int64)

    if X_freq.shape[1:] != (127, 251) or X_dist.shape[1:] != (127, 251):
        raise ValueError(f"Unexpected tensor shapes: freq={X_freq.shape}, dist={X_dist.shape}")

    X_all = np.concatenate([X_freq, X_dist], axis=0).astype(np.float32)
    y_all = np.concatenate([y_freq, y_dist], axis=0).astype(np.int64)
    sub_all = np.concatenate(
        [
            meta_freq["subject_id"].astype(str).to_numpy(),
            meta_dist["subject_id"].astype(str).to_numpy(),
        ],
        axis=0,
    )
    uid_all = np.concatenate(
        [
            meta_freq["trial_uid"].astype(str).to_numpy(),
            meta_dist["trial_uid"].astype(str).to_numpy(),
        ],
        axis=0,
    )
    if len(set(uid_all.tolist())) != len(uid_all):
        raise ValueError("Duplicate trial_uid detected after merging Frequent CR and Distractor CR.")

    # Per-subject FA_Dist metadata lookup
    sub_fa_info: Dict[str, Dict[str, Any]] = {}
    for sub_id, grp in meta_dist.groupby("subject_id"):
        sub_fa_info[str(sub_id)] = {
            "fa_dist_rate_pct": float(grp["fa_dist_rate_pct"].iloc[0]),
            "low_fa_subgroup": bool(grp["low_fa_subgroup"].iloc[0]),
        }

    with open(data_dir / "splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    loso_raw = splits["cross_subject_loso"]
    if len(loso_raw) != 39:
        raise ValueError(f"Expected 39 LOSO folds in splits.json, got {len(loso_raw)}")

    available_subs = set(np.unique(sub_all).tolist())
    fold_specs: List[Dict[str, Any]] = []
    for item in loso_raw:
        fold_idx = int(item["fold"])
        tr_subs = [str(s) for s in item["train_subjects"]]
        va_subs = [str(s) for s in item["val_subjects"]]
        te_subs = [str(s) for s in item["test_subjects"]]

        assert len(tr_subs) == 34 and len(va_subs) == 4 and len(te_subs) == 1, (
            f"Fold {fold_idx} subject counts mismatch: {len(tr_subs)}/{len(va_subs)}/{len(te_subs)}"
        )
        tr_s, va_s, te_s = set(tr_subs), set(va_subs), set(te_subs)
        assert not (tr_s & va_s) and not (tr_s & te_s) and not (va_s & te_s), (
            f"Fold {fold_idx}: subject leakage detected!"
        )
        assert (tr_s | va_s | te_s) == available_subs, (
            f"Fold {fold_idx}: subjects do not partition all 39 cohort subjects!"
        )

        tr_idx = np.where(np.isin(sub_all, tr_subs))[0]
        va_idx = np.where(np.isin(sub_all, va_subs))[0]
        te_idx = np.where(np.isin(sub_all, te_subs))[0]

        tr_i, va_i, te_i = set(tr_idx.tolist()), set(va_idx.tolist()), set(te_idx.tolist())
        assert not (tr_i & va_i) and not (tr_i & te_i) and not (va_i & te_i), (
            f"Fold {fold_idx}: trial index overlap detected!"
        )
        assert np.unique(y_all[tr_idx]).size == 2
        assert np.unique(y_all[va_idx]).size == 2
        assert np.unique(y_all[te_idx]).size == 2

        sub_id = te_subs[0]
        fold_specs.append(
            {
                "fold": fold_idx,
                "fold_key": f"{sub_id}_fold{fold_idx}",
                "protocol": "cross_subject_loso",
                "subject_id": sub_id,
                "train_subjects": tr_subs,
                "val_subjects": va_subs,
                "test_subjects": te_subs,
                "train_idx": np.sort(tr_idx),
                "val_idx": np.sort(va_idx),
                "test_idx": np.sort(te_idx),
            }
        )

    return {
        "X": X_all,
        "y": y_all,
        "subject_ids": sub_all,
        "trial_uids": uid_all,
        "n_freq": int(len(y_freq)),
        "n_dist": int(len(y_dist)),
        "sub_fa_info": sub_fa_info,
        "fold_specs": fold_specs,
    }


def _compute_xai_metrics_3d(
    abs_3d: np.ndarray,
    times_ms: np.ndarray,
    win_masks: Dict[str, np.ndarray],
    roi_idx: Dict[str, List[int]],
) -> Dict[str, Any]:
    """Compute per-subject temporal and spatial ROI arrays from (39, 127, 251) |IG|."""
    arr = np.asarray(abs_3d, dtype=np.float64)
    temp_sub = arr.mean(axis=1)  # (39, 251)
    post_mask = times_ms >= 0.0
    sub_peak_ms = np.array(
        [float(times_ms[post_mask][int(np.argmax(row[post_mask]))]) for row in temp_sub],
        dtype=np.float64,
    )
    grand_curve = temp_sub.mean(axis=0)
    grand_peak_ms = float(times_ms[post_mask][int(np.argmax(grand_curve[post_mask]))])

    base_den = temp_sub[:, win_masks["baseline"]].mean(axis=1)
    p300_den = temp_sub[:, win_masks["p300"]].mean(axis=1)
    p300_to_base = p300_den / np.maximum(base_den, 1e-15)

    p300_share_pct = (
        temp_sub[:, win_masks["p300"]].sum(axis=1) / np.maximum(temp_sub.sum(axis=1), 1e-15)
    ) * 100.0

    win = arr[:, :, win_masks["p300"]]
    p300_roi = win[:, roi_idx["p300"], :].mean(axis=(1, 2))
    p3a_roi = win[:, roi_idx["p3a_frontal"], :].mean(axis=(1, 2))
    lm_roi = win[:, roi_idx["left_motor"], :].mean(axis=(1, 2))
    rm_roi = win[:, roi_idx["right_motor"], :].mean(axis=(1, 2))
    eog_roi = win[:, roi_idx["eog"], :].mean(axis=(1, 2))
    all_roi = win.mean(axis=(1, 2))

    motor_lat = (lm_roi - rm_roi) / np.maximum(lm_roi + rm_roi, 1e-15)
    p300_to_lm = p300_roi / np.maximum(lm_roi, 1e-15)
    p3a_to_lm = p3a_roi / np.maximum(lm_roi, 1e-15)
    p3a_to_p300 = p3a_roi / np.maximum(p300_roi, 1e-15)

    return {
        "grand_peak_ms": grand_peak_ms,
        "sub_peak_ms": sub_peak_ms,
        "p300_to_base_ratio": p300_to_base,
        "p300_energy_share_pct": p300_share_pct,
        "p300_parietal": p300_roi,
        "p3a_frontal": p3a_roi,
        "left_motor": lm_roi,
        "right_motor": rm_roi,
        "eog": eog_roi,
        "all_channels": all_roi,
        "motor_laterality": motor_lat,
        "p300_to_left_motor": p300_to_lm,
        "p3a_to_left_motor": p3a_to_lm,
        "p3a_to_p300": p3a_to_p300,
    }


def _compare_two_conditions(
    dist_m: Dict[str, Any],
    tgt_m: Dict[str, Any],
    low_fa_mask: np.ndarray,
    high_fa_mask: np.ndarray,
) -> Dict[str, Any]:
    keys = (
        "sub_peak_ms",
        "p300_to_base_ratio",
        "p300_energy_share_pct",
        "p3a_frontal",
        "p300_parietal",
        "left_motor",
        "right_motor",
        "eog",
        "all_channels",
        "motor_laterality",
        "p300_to_left_motor",
        "p3a_to_left_motor",
        "p3a_to_p300",
    )
    comparisons: Dict[str, Any] = {}
    for k in keys:
        comparisons[k] = {
            "distractor_vs_freq": _scalar_summary(dist_m[k]),
            "target_vs_freq": _scalar_summary(tgt_m[k]),
            "paired_wilcoxon_dist_vs_target": _paired_wilcoxon_with_effect(dist_m[k], tgt_m[k]),
        }

    lat_dist = dist_m["motor_laterality"]
    lat_tgt = tgt_m["motor_laterality"]
    laterality_tests = {
        "dist_all39_vs_zero": _one_sample_wilcoxon_vs_zero(lat_dist),
        "dist_low_fa29_vs_zero": _one_sample_wilcoxon_vs_zero(lat_dist[low_fa_mask]),
        "dist_high_fa10_vs_zero": _one_sample_wilcoxon_vs_zero(lat_dist[high_fa_mask]),
        "dist_low_fa_vs_high_fa_mannwhitney": _mannwhitney_with_effect(
            lat_dist[low_fa_mask], lat_dist[high_fa_mask]
        ),
        "target_all39_vs_zero": _one_sample_wilcoxon_vs_zero(lat_tgt),
        "paired_wilcoxon_dist_vs_target": _paired_wilcoxon_with_effect(lat_dist, lat_tgt),
    }

    return {
        "distractor_grand_peak_ms": dist_m["grand_peak_ms"],
        "target_grand_peak_ms": tgt_m["grand_peak_ms"],
        "metrics": comparisons,
        "motor_laterality_decisive_tests": laterality_tests,
    }


def run_a2_loso(
    data_dir: Path = Path("data/processed"),
    dist_dir: Path = Path("data/processed/distractor_rq3"),
    output_dir: Path = Path("results"),
    *,
    epochs: int = 80,
    patience: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    n_steps: int = 64,
    internal_batch_size: int = 32,
    resume: bool = True,
    device: Optional[str] = None,
) -> Path:
    t_total = time.perf_counter()
    torch_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    ckpt_dir = output_dir / "checkpoints" / "dl2" / "dl2_loso_p300_atcnet_dist_vs_freq"
    cache_dir = ckpt_dir / "cache"
    metrics_dir = output_dir / "metrics" / "dl2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ds = _assemble_dist_vs_freq_dataset(data_dir, dist_dir)
    X_all = ds["X"]
    y_all = ds["y"]
    uid_all = ds["trial_uids"].tolist()
    sub_all = ds["subject_ids"].tolist()
    fold_specs = ds["fold_specs"]
    sub_fa_info = ds["sub_fa_info"]

    print(
        f"[A2 LOSO] Distractor CR vs Frequent CR | N_freq={ds['n_freq']}, "
        f"N_dist={ds['n_dist']}, total={len(y_all)} | folds={len(fold_specs)} | device={torch_device}"
    )

    per_fold_rows: List[Dict[str, Any]] = []
    pred_frames: List[pd.DataFrame] = []

    for idx, spec in enumerate(fold_specs, start=1):
        fold_key = spec["fold_key"]
        sub_id = spec["subject_id"]
        cached = _try_load_cached_fold(ckpt_dir, cache_dir, fold_key) if resume else None

        if cached is not None:
            fm, pred_df = cached
            status_tag = "RESUME"
        else:
            fold_meta = {
                "fold": spec["fold"],
                "subject_id": sub_id,
                "protocol": "cross_subject_loso",
                "fold_key": fold_key,
                "train_subjects": spec["train_subjects"],
                "val_subjects": spec["val_subjects"],
                "test_subjects": spec["test_subjects"],
            }
            res = train_single_fold(
                X=X_all,
                y=y_all,
                train_idx=spec["train_idx"],
                val_idx=spec["val_idx"],
                test_idx=spec["test_idx"],
                model_name="p300_atcnet",
                model_kwargs=ATCNET_MODEL_KWARGS,
                protocol="cross_subject_loso",
                fold_key=fold_key,
                fold_meta=fold_meta,
                trial_uids=uid_all,
                subject_ids=sub_all,
                epochs=epochs,
                patience=patience,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                early_stop_metric="val_roc_auc",
                threshold_metric="balanced_accuracy",
                seed=seed,
                device=torch_device,
                checkpoint_dir=ckpt_dir,
                save_checkpoint=True,
            )
            fm = res["fold_metrics"]
            pred_df = res["predictions_df"]
            _save_cached_fold(cache_dir, fold_key, fm, pred_df)
            status_tag = f"ep={fm['best_epoch']} {fm['train_time_sec']:.1f}s"

        # Compute offline val_f1 threshold & test F1 at val_f1_threshold (plus random PR baseline)
        if "f1_distractor_at_val_f1_thr" not in fm or "val_f1_threshold" not in fm:
            model, scaler, _ = load_checkpoint_for_eval(ckpt_dir / f"{fold_key}.pt", device=torch_device)
            va_idx = spec["val_idx"]
            te_idx = spec["test_idx"]
            _, p_val = _predict_probs_and_logits(model, scaler.transform(X_all[va_idx]), torch_device)
            _, p_test = _predict_probs_and_logits(model, scaler.transform(X_all[te_idx]), torch_device)
            val_f1_thr = float(find_optimal_threshold(y_all[va_idx], p_val, metric="f1_target"))
            m_f1_thr = compute_binary_metrics(y_all[te_idx], p_test, threshold=val_f1_thr)
            fm["val_f1_threshold"] = val_f1_thr
            fm["f1_distractor_at_val_f1_thr"] = float(m_f1_thr["f1_target"])
            fm["balanced_acc_at_val_f1_thr"] = float(m_f1_thr["balanced_accuracy"])
            fm["sensitivity_at_val_f1_thr"] = float(m_f1_thr["sensitivity"])
            fm["specificity_at_val_f1_thr"] = float(m_f1_thr["specificity"])
            fm["random_pr_auc_baseline"] = float(fm["n_pos"] / max(fm["n_samples"], 1))
            fm["fa_dist_rate_pct"] = sub_fa_info[sub_id]["fa_dist_rate_pct"]
            fm["low_fa_subgroup"] = sub_fa_info[sub_id]["low_fa_subgroup"]
            _save_cached_fold(cache_dir, fold_key, fm, pred_df)

        per_fold_rows.append(fm)
        pred_frames.append(pred_df)
        print(
            f"  [{idx:02d}/39] {fold_key} ({status_tag}): "
            f"ROC={fm['roc_auc']:.4f} | PR={fm['pr_auc']:.4f} | "
            f"bAcc={fm['balanced_accuracy']:.4f} | F1_bAcc={fm['f1_target']:.4f} | "
            f"F1_valF1={fm['f1_distractor_at_val_f1_thr']:.4f}"
        )

    all_preds_df = pd.concat(pred_frames, ignore_index=True)
    save_predictions_csv(all_preds_df, metrics_dir / "predictions_dl2_loso_p300_atcnet_dist_vs_freq.csv")

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Full-Window Motor-Free Captum IG Audit across all 39 LOSO folds
    # ------------------------------------------------------------------
    print(f"[A2 XAI] Running Captum IG (n_steps={n_steps}) on 39 LOSO folds...")
    channel_names = load_channel_names(data_dir)
    roi_idx = _build_roi_indices(channel_names)
    times_ms = np.round(np.load(data_dir / "times.npy").astype(np.float64) * 1000.0, 3)
    win_masks = get_time_window_masks(times_ms)

    n_subs = len(fold_specs)
    n_ch, n_t = 127, 251
    rng = np.random.default_rng(seed)

    loso_subjects: List[str] = []
    loso_dist_abs_ig = np.zeros((n_subs, n_ch, n_t), dtype=np.float32)          # zero baseline
    loso_dist_signed_ig = np.zeros((n_subs, n_ch, n_t), dtype=np.float32)       # zero baseline
    loso_dist_abs_ig_trainfreq = np.zeros((n_subs, n_ch, n_t), dtype=np.float32)
    loso_freq_samp_abs_ig = np.zeros((n_subs, n_ch, n_t), dtype=np.float32)     # zero baseline
    loso_spatial_weights_abs = np.zeros((n_subs, n_ch), dtype=np.float32)
    loso_erp_dist = np.zeros((n_subs, n_ch, n_t), dtype=np.float32)
    loso_erp_freq = np.zeros((n_subs, n_ch, n_t), dtype=np.float32)
    dist_rel_deltas: List[np.ndarray] = []

    baseline_zero = np.zeros((1, n_ch, n_t), dtype=np.float32)

    for s_idx, spec in enumerate(fold_specs):
        sub_id = spec["subject_id"]
        fold_key = spec["fold_key"]
        model, scaler, _ = load_checkpoint_for_eval(ckpt_dir / f"{fold_key}.pt", device=torch_device)

        tr_idx = spec["train_idx"]
        te_idx = spec["test_idx"]
        tr_freq_idx = tr_idx[y_all[tr_idx] == 0]
        te_dist_idx = te_idx[y_all[te_idx] == 1]
        te_freq_idx = te_idx[y_all[te_idx] == 0]

        x_tr_freq_sc = scaler.transform(X_all[tr_freq_idx])
        baseline_train_freq = np.mean(x_tr_freq_sc.astype(np.float64), axis=0, keepdims=True).astype(
            np.float32
        )

        x_te_dist_raw = X_all[te_dist_idx]
        x_te_dist_sc = scaler.transform(x_te_dist_raw)
        x_te_freq_raw = X_all[te_freq_idx]
        x_te_freq_sc = scaler.transform(x_te_freq_raw)

        n_samp = min(len(te_dist_idx), len(te_freq_idx))
        samp_pos = np.sort(rng.choice(len(te_freq_idx), size=n_samp, replace=False))

        # 1. Zero-baseline IG (primary per prompt)
        attr_zero, deltas_zero = compute_captum_ig(
            model,
            x_te_dist_sc,
            baseline_zero,
            target=0,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            device=torch_device,
            return_convergence_delta=True,
        )
        logits_dist, _ = _predict_probs_and_logits(model, x_te_dist_sc, torch_device)
        with torch.inference_mode():
            f0 = float(
                model(torch.zeros((1, n_ch, n_t), dtype=torch.float32, device=torch_device))[0, 0].item()
            )
        assert deltas_zero is not None
        rel_delta = np.abs(deltas_zero.astype(np.float64)) / np.maximum(np.abs(logits_dist - f0), 1e-6)
        dist_rel_deltas.append(rel_delta)

        # 2. Train-Frequent-baseline IG (apples-to-apples match with xai_loso_cache.npz)
        attr_trfreq, _ = compute_captum_ig(
            model,
            x_te_dist_sc,
            baseline_train_freq,
            target=0,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            device=torch_device,
            return_convergence_delta=False,
        )

        # 3. Frequent CR sample IG (zero baseline) for Distractor vs Frequent IG sanity check
        attr_freq_zero, _ = compute_captum_ig(
            model,
            x_te_freq_sc[samp_pos],
            baseline_zero,
            target=0,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            device=torch_device,
            return_convergence_delta=False,
        )

        w_sp = model.get_spatial_weights().detach().cpu().numpy().squeeze((1, 3)).astype(np.float32)

        loso_subjects.append(sub_id)
        loso_dist_abs_ig[s_idx] = np.mean(np.abs(attr_zero), axis=0)
        loso_dist_signed_ig[s_idx] = np.mean(attr_zero, axis=0)
        loso_dist_abs_ig_trainfreq[s_idx] = np.mean(np.abs(attr_trfreq), axis=0)
        loso_freq_samp_abs_ig[s_idx] = np.mean(np.abs(attr_freq_zero), axis=0)
        loso_spatial_weights_abs[s_idx] = np.mean(np.abs(w_sp), axis=0)
        loso_erp_dist[s_idx] = np.mean(x_te_dist_raw.astype(np.float64), axis=0).astype(np.float32)
        loso_erp_freq[s_idx] = np.mean(x_te_freq_raw.astype(np.float64), axis=0).astype(np.float32)

        if (s_idx + 1) % 10 == 0 or (s_idx + 1) == n_subs:
            print(f"  [A2 IG] {s_idx + 1}/{n_subs} folds complete ({sub_id})")

    all_rel_deltas = np.concatenate(dist_rel_deltas, axis=0)

    xai_cache_path = metrics_dir / "xai_loso_distractor_cache.npz"
    np.savez(
        xai_cache_path,
        channel_names=np.asarray(channel_names),
        times_ms=times_ms,
        loso_subjects=np.asarray(loso_subjects),
        loso_dist_abs_ig=loso_dist_abs_ig,
        loso_dist_signed_ig=loso_dist_signed_ig,
        loso_dist_abs_ig_trainfreq=loso_dist_abs_ig_trainfreq,
        loso_freq_samp_abs_ig=loso_freq_samp_abs_ig,
        loso_dist_rel_deltas=all_rel_deltas.astype(np.float32),
        loso_spatial_weights_abs=loso_spatial_weights_abs,
        loso_erp_dist=loso_erp_dist,
        loso_erp_freq=loso_erp_freq,
    )

    # ------------------------------------------------------------------
    # Compare against Target vs Frequent (xai_loso_cache.npz, read-only)
    # ------------------------------------------------------------------
    tgt_cache = np.load(metrics_dir / "xai_loso_cache.npz", allow_pickle=False)
    tgt_subs = [str(s) for s in tgt_cache["loso_subjects"].tolist()]
    if tgt_subs != loso_subjects:
        sub_to_pos = {s: i for i, s in enumerate(tgt_subs)}
        reorder = [sub_to_pos[s] for s in loso_subjects]
        tgt_abs_zero = tgt_cache["loso_target_abs_ig_zero"][reorder]
        tgt_abs_trfreq = tgt_cache["loso_target_abs_ig"][reorder]
    else:
        tgt_abs_zero = tgt_cache["loso_target_abs_ig_zero"]
        tgt_abs_trfreq = tgt_cache["loso_target_abs_ig"]

    dist_m_zero = _compute_xai_metrics_3d(loso_dist_abs_ig, times_ms, win_masks, roi_idx)
    tgt_m_zero = _compute_xai_metrics_3d(tgt_abs_zero, times_ms, win_masks, roi_idx)

    dist_m_trfreq = _compute_xai_metrics_3d(loso_dist_abs_ig_trainfreq, times_ms, win_masks, roi_idx)
    tgt_m_trfreq = _compute_xai_metrics_3d(tgt_abs_trfreq, times_ms, win_masks, roi_idx)

    freq_samp_m_zero = _compute_xai_metrics_3d(loso_freq_samp_abs_ig, times_ms, win_masks, roi_idx)

    low_fa_mask = np.array([bool(fm["low_fa_subgroup"]) for fm in per_fold_rows], dtype=bool)
    high_fa_mask = ~low_fa_mask

    # Performance summaries & subgroup sensitivity
    perf_summary: Dict[str, Any] = {}
    for m_key in (
        "roc_auc",
        "pr_auc",
        "balanced_accuracy",
        "f1_target",
        "f1_distractor_at_val_f1_thr",
        "sensitivity",
        "specificity",
        "threshold",
        "val_f1_threshold",
        "random_pr_auc_baseline",
    ):
        vals = np.array([float(r[m_key]) for r in per_fold_rows], dtype=np.float64)
        perf_summary[m_key] = _scalar_summary(vals)

    # Alias f1_distractor clearly
    perf_summary["f1_distractor_at_val_bacc_thr"] = perf_summary["f1_target"]

    subgroup_sensitivity: Dict[str, Any] = {
        "n_low_fa_lt10pct": int(np.sum(low_fa_mask)),
        "n_high_fa_ge10pct": int(np.sum(high_fa_mask)),
        "metrics": {},
    }
    for label, arr in (
        ("roc_auc", np.array([float(r["roc_auc"]) for r in per_fold_rows])),
        ("pr_auc", np.array([float(r["pr_auc"]) for r in per_fold_rows])),
        ("balanced_accuracy", np.array([float(r["balanced_accuracy"]) for r in per_fold_rows])),
        ("f1_distractor_val_bacc", np.array([float(r["f1_target"]) for r in per_fold_rows])),
        ("f1_distractor_val_f1", np.array([float(r["f1_distractor_at_val_f1_thr"]) for r in per_fold_rows])),
        ("motor_laterality_zero_base", dist_m_zero["motor_laterality"]),
        ("motor_laterality_trainfreq_base", dist_m_trfreq["motor_laterality"]),
    ):
        subgroup_sensitivity["metrics"][label] = {
            "low_fa_lt10": _scalar_summary(arr[low_fa_mask]),
            "high_fa_ge10": _scalar_summary(arr[high_fa_mask]),
            "mann_whitney_u": _mannwhitney_with_effect(arr[low_fa_mask], arr[high_fa_mask]),
        }

    # Attach subject-level XAI stats to per_fold_rows for traceability
    per_subject_out: List[Dict[str, Any]] = []
    for i, fm in enumerate(per_fold_rows):
        rec = dict(fm)
        rec["xai_zero_base"] = {
            "peak_latency_ms": float(dist_m_zero["sub_peak_ms"][i]),
            "p300_to_base_ratio": float(dist_m_zero["p300_to_base_ratio"][i]),
            "p3a_frontal": float(dist_m_zero["p3a_frontal"][i]),
            "p300_parietal": float(dist_m_zero["p300_parietal"][i]),
            "left_motor": float(dist_m_zero["left_motor"][i]),
            "right_motor": float(dist_m_zero["right_motor"][i]),
            "eog": float(dist_m_zero["eog"][i]),
            "motor_laterality": float(dist_m_zero["motor_laterality"][i]),
            "p300_to_left_motor": float(dist_m_zero["p300_to_left_motor"][i]),
            "p3a_to_left_motor": float(dist_m_zero["p3a_to_left_motor"][i]),
            "p3a_to_p300": float(dist_m_zero["p3a_to_p300"][i]),
        }
        rec["xai_trainfreq_base"] = {
            "motor_laterality": float(dist_m_trfreq["motor_laterality"][i]),
            "p300_to_left_motor": float(dist_m_trfreq["p300_to_left_motor"][i]),
            "p3a_to_p300": float(dist_m_trfreq["p3a_to_p300"][i]),
        }
        per_subject_out.append(rec)

    # Sanity check inside A2: Distractor CR vs Frequent CR sample IG in 300-600 ms (zero baseline)
    dist_p300_win_intensity = loso_dist_abs_ig[:, :, win_masks["p300"]].mean(axis=(1, 2)).astype(np.float64)
    freq_p300_win_intensity = loso_freq_samp_abs_ig[:, :, win_masks["p300"]].mean(axis=(1, 2)).astype(np.float64)

    out_payload = {
        "experiment": "A2_full_window_distractor_vs_frequent_loso",
        "n_folds": len(fold_specs),
        "n_subjects": n_subs,
        "dataset": {
            "n_frequent_cr": ds["n_freq"],
            "n_distractor_cr": ds["n_dist"],
            "total_trials": int(len(y_all)),
            "window_ms": [-200.0, 800.0],
            "n_times": 251,
        },
        "model_kwargs": ATCNET_MODEL_KWARGS,
        "training_config": {
            "epochs": epochs,
            "patience": patience,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "early_stop_metric": "val_roc_auc",
            "threshold_metric": "balanced_accuracy",
            "seed": seed,
        },
        "rois": {
            "p300_parietal": list(P300_ROI),
            "p3a_frontal": list(P3A_FRONTAL_ROI),
            "left_motor": list(LEFT_MOTOR_ROI),
            "right_motor": list(RIGHT_MOTOR_ROI),
            "eog": list(EOG_ROI),
        },
        "performance_summary_39sub": perf_summary,
        "fa_dist_subgroup_sensitivity": subgroup_sensitivity,
        "ig_completeness_rel_delta_zero_base": {
            "median": float(np.median(all_rel_deltas)),
            "p95": float(np.percentile(all_rel_deltas, 95.0)),
            "max": float(np.max(all_rel_deltas)),
        },
        "ig_distractor_vs_frequent_sample_sanity_zero_base": {
            "distractor_300_600_allch": _scalar_summary(dist_p300_win_intensity),
            "frequent_300_600_allch": _scalar_summary(freq_p300_win_intensity),
            "paired_wilcoxon": _paired_wilcoxon_with_effect(dist_p300_win_intensity, freq_p300_win_intensity),
        },
        "xai_comparison_zero_baseline": _compare_two_conditions(
            dist_m_zero, tgt_m_zero, low_fa_mask, high_fa_mask
        ),
        "xai_comparison_trainfreq_baseline": _compare_two_conditions(
            dist_m_trfreq, tgt_m_trfreq, low_fa_mask, high_fa_mask
        ),
        "per_subject": per_subject_out,
        "xai_cache_path": str(xai_cache_path),
        "elapsed_sec": round(time.perf_counter() - t_total, 2),
    }

    out_json = metrics_dir / "rq3_distractor_a2_loso.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(out_payload), f, indent=2, allow_nan=False)

    print(f"[A2 LOSO] Saved {out_json} & {xai_cache_path} in {out_payload['elapsed_sec']}s")
    return out_json


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Run A2 full-window Distractor CR vs Frequent CR 39-fold LOSO + XAI audit."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--dist-dir", type=Path, default=Path("data/processed/distractor_rq3"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--internal-batch-size", type=int, default=32)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    run_a2_loso(
        data_dir=args.data_dir,
        dist_dir=args.dist_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        n_steps=args.n_steps,
        internal_batch_size=args.internal_batch_size,
        resume=bool(args.resume),
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 3 — Steps 1 & 2: Final Controls (baseline=None CS5 & Clean shared_branch=True CS5).

Strictly read-only on all original raw/processed tensors, splits, and existing checkpoints.
Outputs:
  - data/processed/cnv_control/X_clean_no_baseline.npy  (20886, 127, 251) float32
  - results/metrics/dl2/defense_toolkit/cnv_baseline_none_cs5.json
  - results/metrics/dl2/defense_toolkit/ablation_cs5_clean.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.xai_defense.run_cnv_baseline_audit import (  # noqa: E402
    _locate_subject_vhdrs,
    _paired_stats,
    _reproduce_unbaselined_subject_uv,
    _sanitize_json,
    _summary_stats,
    _train_atcnet_masked_postzero,
    run_sequence_and_tti_audit,
)
from src.evaluation.metrics import (  # noqa: E402
    compute_binary_metrics,
    find_optimal_threshold,
)
from src.training.dataset_dl2 import (  # noqa: E402
    ChannelStandardScaler,
    get_protocol_folds,
    load_eeg_dataset,
    natural_sort_key,
)
from src.training.trainer_dl2 import (  # noqa: E402
    _predict_probabilities_tensor,
    build_model,
    load_checkpoint_for_eval,
    set_seed,
)

PARITY_GATE_SUBJECTS: Tuple[str, ...] = ("sub-01", "sub-16", "sub-38")

ATCNET_INDEP_KWARGS: Dict[str, Any] = {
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

ATCNET_SHARED_KWARGS: Dict[str, Any] = {
    "readout": "attn_pool",
    "n_windows": 2,
    "shared_branch": True,
    "tcn_filters": 32,
    "temp_kernel_1": 125,
    "spatial_max_norm": 2.0,
    "cv_dropout": 0.3,
    "at_dropout": 0.3,
    "tcn_dropout": 0.3,
}


def _save_json(payload: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(payload), f, indent=2, allow_nan=False)


def _paired_stats_with_rrb(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    out = _paired_stats(a, b)
    # _paired_stats already computes rank_biserial_r; add signed effect_size_r if useful
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(va) & np.isfinite(vb)
    va, vb = va[mask], vb[mask]
    n = int(va.size)
    if n >= 2 and out.get("wilcoxon_p") is not None:
        diff = va - vb
        nz = diff[diff != 0.0]
        if nz.size > 0:
            ranks = stats.rankdata(np.abs(nz))
            t_plus = float(np.sum(ranks[nz > 0.0]))
            t_minus = float(np.sum(ranks[nz < 0.0]))
            z_abs = float(stats.norm.isf(max(float(out["wilcoxon_p"]), 1e-300) / 2.0))
            sign = 1.0 if t_plus >= t_minus else -1.0
            out["effect_size_r"] = float(sign * z_abs / math.sqrt(n))
        else:
            out["effect_size_r"] = 0.0
    else:
        out["effect_size_r"] = None
    return out


# ==============================================================================
# STEP 1.1: RECONSTRUCT X_clean_no_baseline.npy + MANDATORY PARITY GATE
# ==============================================================================
def reconstruct_unbaselined_tensor(
    raw_dir: Path,
    data_dir: Path,
    out_npy: Path,
    *,
    force_rebuild: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    meta = pd.read_csv(data_dir / "metadata.csv")
    X_clean = np.load(data_dir / "X_clean.npy", mmap_mode="r")
    clean_subjects = sorted(meta["subject_id"].astype(str).unique().tolist(), key=natural_sort_key)
    sub_col = meta["subject_id"].astype(str).to_numpy()

    if out_npy.exists() and not force_rebuild:
        X_nb = np.load(out_npy, mmap_mode="r")
        if X_nb.shape == X_clean.shape and X_nb.dtype == np.float32:
            print(f"[Step 1.1] Reusing existing {out_npy} ({X_nb.shape}, {X_nb.dtype}) — verifying parity gate...")
            parity_report = _verify_parity_gate(X_nb, X_clean, sub_col, clean_subjects)
            return np.asarray(X_nb, dtype=np.float32), parity_report

    print(f"[Step 1.1] Reconstructing baseline=None tensor for all {len(clean_subjects)} subjects...")
    vhdr_map = _locate_subject_vhdrs(raw_dir, clean_subjects)
    X_nobase = np.empty(X_clean.shape, dtype=np.float32)

    for idx, sub_id in enumerate(clean_subjects, start=1):
        s_mask = sub_col == sub_id
        sub_uids = meta.loc[s_mask, "trial_uid"].astype(str).tolist()
        x_clean_sub_uv = X_clean[s_mask].astype(np.float64) * 1e6
        x_unbase_uv = _reproduce_unbaselined_subject_uv(
            vhdr_map[sub_id], sub_id, sub_uids, x_clean_sub_uv
        )
        X_nobase[s_mask] = (x_unbase_uv * 1e-6).astype(np.float32)

        # Verify per-subject float64 re-baselining parity immediately
        x_rebased_v = X_nobase[s_mask].astype(np.float64) - np.mean(
            X_nobase[s_mask][:, :, :51].astype(np.float64), axis=-1, keepdims=True
        )
        max_err_uv = float(np.max(np.abs(x_rebased_v - X_clean[s_mask].astype(np.float64)))) * 1e6
        if max_err_uv >= 1e-4:
            raise RuntimeError(
                f"[{sub_id}] Parity gate FAILED during reconstruction: max_abs_diff={max_err_uv:.6e} uV"
            )
        if idx % 5 == 0 or idx == len(clean_subjects) or sub_id in PARITY_GATE_SUBJECTS:
            print(f"  [Reconstruct {idx:02d}/39] {sub_id}: n={len(sub_uids)} | parity_err={max_err_uv:.2e} uV")

    out_npy.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = out_npy.with_name(out_npy.stem + ".tmp.npy")
    np.save(tmp_npy, X_nobase)
    tmp_npy.replace(out_npy)
    print(f"[Step 1.1] Saved {out_npy} ({X_nobase.shape}, {X_nobase.dtype})")

    parity_report = _verify_parity_gate(X_nobase, X_clean, sub_col, clean_subjects)
    return X_nobase, parity_report


def _verify_parity_gate(
    X_nobase: np.ndarray,
    X_clean: np.ndarray,
    sub_col: np.ndarray,
    clean_subjects: Sequence[str],
) -> Dict[str, Any]:
    """Verify MNE baseline=(-0.2, 0.0) [51 samples: :51] parity against X_clean.npy."""
    gate_details: Dict[str, Any] = {}
    max_all_uv = 0.0
    for sub_id in clean_subjects:
        s_mask = sub_col == sub_id
        nb_sub = X_nobase[s_mask].astype(np.float64)
        cl_sub = X_clean[s_mask].astype(np.float64)
        rebased = nb_sub - np.mean(nb_sub[:, :, :51], axis=-1, keepdims=True)
        diff_uv = float(np.max(np.abs(rebased - cl_sub))) * 1e6
        allclose_ok = bool(np.allclose(rebased, cl_sub, rtol=1e-4, atol=1e-10))
        max_all_uv = max(max_all_uv, diff_uv)
        if sub_id in PARITY_GATE_SUBJECTS:
            if not allclose_ok or diff_uv >= 1e-4:
                raise RuntimeError(
                    f"[PARITY GATE FAIL] {sub_id}: max_diff={diff_uv:.6e} uV, allclose={allclose_ok}"
                )
            gate_details[sub_id] = {
                "n_trials": int(np.sum(s_mask)),
                "max_abs_diff_uv": diff_uv,
                "allclose": allclose_ok,
                "pass": True,
            }
    if max_all_uv >= 1e-4:
        raise RuntimeError(f"[PARITY GATE FAIL] Cohort max_abs_diff={max_all_uv:.6e} uV >= 1e-4 uV")
    print(
        f"  [Parity Gate PASS] sub-01/16/38 max_diff="
        f"{max(gate_details[s]['max_abs_diff_uv'] for s in PARITY_GATE_SUBJECTS):.2e} uV | "
        f"all-39 max_diff={max_all_uv:.2e} uV"
    )
    return {
        "baseline_samples_used": 51,
        "note": "MNE baseline=(-0.2, 0.0) spans indices 0..50 (51 samples inclusive of t=0.0 ms).",
        "gate_subjects": gate_details,
        "all_39_max_abs_diff_uv": max_all_uv,
        "pass": True,
    }


# ==============================================================================
# EXACT TRAINER_DL2 LOOP RETURNING BOTH VAL & TEST PROBABILITIES
# ==============================================================================
def _train_fold_exact_with_val_probs(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    model_kwargs: Dict[str, Any],
    *,
    fold_idx: int,
    seed: int = 42,
    epochs: int = 80,
    patience: int = 15,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    device: torch.device,
) -> Dict[str, Any]:
    """Exact match to src/training/trainer_dl2.py train_single_fold (GPU-resident FP32)."""
    t0 = time.perf_counter()
    set_seed(seed)

    tr_idx = np.asarray(train_idx, dtype=np.int64).ravel()
    va_idx = np.asarray(val_idx, dtype=np.int64).ravel()
    te_idx = np.asarray(test_idx, dtype=np.int64).ravel()
    assert not (set(tr_idx.tolist()) & set(va_idx.tolist()))
    assert not (set(tr_idx.tolist()) & set(te_idx.tolist()))
    assert not (set(va_idx.tolist()) & set(te_idx.tolist()))

    y_train = np.asarray(y[tr_idx], dtype=np.int64)
    y_val = np.asarray(y[va_idx], dtype=np.int64)
    y_test = np.asarray(y[te_idx], dtype=np.int64)

    n_train = int(tr_idx.size)
    drop_last = n_train > batch_size and (n_train % batch_size == 1)
    eval_bs = max(batch_size, 64)

    scaler = ChannelStandardScaler()
    model, resolved_kwargs = build_model("p300_atcnet", model_kwargs)
    model.to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    pos_weight = torch.tensor([float(n_neg / max(n_pos, 1))], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_metric = -float("inf")
    best_epoch = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    X_train_t = None
    X_val_t = None
    X_test_t = None
    y_train_t = None

    try:
        if device.type == "cuda":
            X_train_t = torch.from_numpy(np.ascontiguousarray(X[tr_idx], dtype=np.float32)).to(device)
            X_val_t = torch.from_numpy(np.ascontiguousarray(X[va_idx], dtype=np.float32)).to(device)
            X_test_t = torch.from_numpy(np.ascontiguousarray(X[te_idx], dtype=np.float32)).to(device)
            y_train_t = (
                torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32))
                .unsqueeze(1)
                .to(device)
            )

            n_ch = int(X_train_t.shape[1])
            mean_g = torch.empty((1, n_ch, 1), dtype=torch.float64, device=device)
            std_g = torch.empty((1, n_ch, 1), dtype=torch.float64, device=device)
            for ch_idx in range(n_ch):
                ch_uv = X_train_t[:, ch_idx, :].to(torch.float64) * scaler.scale_factor
                mean_g[0, ch_idx, 0] = ch_uv.mean()
                std_g[0, ch_idx, 0] = ch_uv.std(correction=0)
            scaler.mean_ = mean_g.detach().cpu().numpy()
            scaler.std_ = std_g.detach().cpu().numpy()
            scaler.n_channels_ = n_ch

            mean_f32 = (mean_g / scaler.scale_factor).to(torch.float32)
            denom_f32 = ((std_g + scaler.eps) / scaler.scale_factor).to(torch.float32)
            X_train_t.sub_(mean_f32).div_(denom_f32)
            X_val_t.sub_(mean_f32).div_(denom_f32)
            X_test_t.sub_(mean_f32).div_(denom_f32)
            del mean_g, std_g, mean_f32, denom_f32
        else:
            X_train_t = torch.from_numpy(scaler.fit_transform(X[tr_idx]))
            X_val_t = torch.from_numpy(scaler.transform(X[va_idx]))
            X_test_t = torch.from_numpy(scaler.transform(X[te_idx]))
            y_train_t = torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1)

        for epoch in range(1, epochs + 1):
            model.train()
            g_dev = torch.Generator(device=device)
            g_dev.manual_seed(int(seed) + int(epoch))
            perm = torch.randperm(n_train, device=device, generator=g_dev)
            if drop_last:
                perm = perm[: (n_train // batch_size) * batch_size]
            for start in range(0, int(perm.numel()), batch_size):
                b_idx = perm[start : start + batch_size]
                xb = X_train_t.index_select(0, b_idx)
                yb = y_train_t.index_select(0, b_idx)
                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                if hasattr(model, "apply_max_norm"):
                    model.apply_max_norm()
            scheduler.step()

            p_val_ep = _predict_probabilities_tensor(model, X_val_t, eval_bs)
            val_m = compute_binary_metrics(y_val, p_val_ep, threshold=0.5)
            mon = val_m["roc_auc"]
            if np.isfinite(mon) and mon > best_val_metric + 1e-4:
                best_val_metric = float(mon)
                best_epoch = int(epoch)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        p_val_best = _predict_probabilities_tensor(model, X_val_t, eval_bs)
        p_test = _predict_probabilities_tensor(model, X_test_t, eval_bs)

        thr_bacc = float(find_optimal_threshold(y_val, p_val_best, metric="balanced_accuracy"))
        thr_val_f1 = float(find_optimal_threshold(y_val, p_val_best, metric="f1_target"))
        m_bacc = compute_binary_metrics(y_test, p_test, threshold=thr_bacc)
        m_vf1 = compute_binary_metrics(y_test, p_test, threshold=thr_val_f1)
    finally:
        del X_train_t, X_val_t, X_test_t, y_train_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed_sec = round(time.perf_counter() - t0, 2)
    fold_rec = {
        "fold": int(fold_idx),
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_roc_auc": best_val_metric,
        "train_time_sec": elapsed_sec,
        "roc_auc": float(m_bacc["roc_auc"]),
        "pr_auc": float(m_bacc["pr_auc"]),
        "balanced_accuracy": float(m_bacc["balanced_accuracy"]),
        "f1_bacc": float(m_bacc["f1_target"]),
        "f1_val_f1": float(m_vf1["f1_target"]),
        "sensitivity": float(m_bacc["sensitivity"]),
        "specificity": float(m_bacc["specificity"]),
        "sensitivity_val_f1": float(m_vf1["sensitivity"]),
        "specificity_val_f1": float(m_vf1["specificity"]),
        "thr_bacc": thr_bacc,
        "thr_val_f1": thr_val_f1,
        "n_samples": int(te_idx.size),
        "n_pos": int(np.sum(y_test == 1)),
        "n_neg": int(np.sum(y_test == 0)),
    }
    return {
        "fold_record": fold_rec,
        "p_test": p_test,
        "thr_bacc": thr_bacc,
        "thr_val_f1": thr_val_f1,
        "resolved_kwargs": resolved_kwargs,
        "n_params": n_params,
    }


def _compute_oof_39_metrics(
    oof_df: pd.DataFrame,
    clean_subjects: Sequence[str],
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for sub_id in clean_subjects:
        sdf = oof_df[oof_df["subject_id"] == sub_id]
        y_t = sdf["y_true"].to_numpy(dtype=np.int64)
        p_t = sdf["y_prob"].to_numpy(dtype=np.float64)
        thr_b = float(sdf["thr_bacc"].iloc[0])
        thr_f = float(sdf["thr_val_f1"].iloc[0])
        mb = compute_binary_metrics(y_t, p_t, threshold=thr_b)
        mf = compute_binary_metrics(y_t, p_t, threshold=thr_f)
        out[sub_id] = {
            "roc_auc": float(mb["roc_auc"]),
            "pr_auc": float(mb["pr_auc"]),
            "balanced_accuracy": float(mb["balanced_accuracy"]),
            "f1_bacc": float(mb["f1_target"]),
            "f1_val_f1": float(mf["f1_target"]),
            "sensitivity": float(mb["sensitivity"]),
            "specificity": float(mb["specificity"]),
        }
    return out


def _get_cs5_clean_reference_oof(
    data_dir: Path,
    metrics_dir: Path,
    ckpt_dir: Path,
    clean_subjects: Sequence[str],
    device: torch.device,
) -> Tuple[Dict[str, Dict[str, float]], Dict[int, float]]:
    """Load read-only CS5 clean predictions and compute Val-F1 thresholds from read-only checkpoints."""
    bundle = load_eeg_dataset(data_dir=data_dir, data_variant="clean")
    cs5_folds = get_protocol_folds(bundle.splits, protocol="cross_subject_5fold")
    val_f1_thr_by_fold: Dict[int, float] = {}
    for sp in cs5_folds:
        fold_idx = int(sp["fold"])
        ckpt_path = ckpt_dir / "dl2_cs5_p300_atcnet_clean" / f"fold{fold_idx}.pt"
        model, scaler, _ = load_checkpoint_for_eval(ckpt_path, device=device)
        va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
        x_va_s = scaler.transform(bundle.X[va_idx])
        x_va_t = torch.from_numpy(np.ascontiguousarray(x_va_s, dtype=np.float32)).to(device)
        try:
            with torch.inference_mode():
                p_va = _predict_probabilities_tensor(model, x_va_t, batch_size=64)
        finally:
            del x_va_t
        val_f1_thr_by_fold[fold_idx] = float(
            find_optimal_threshold(bundle.y[va_idx], p_va, metric="f1_target")
        )

    df_clean = pd.read_csv(metrics_dir / "predictions_dl2_cs5_p300_atcnet_clean.csv").copy()
    df_clean["thr_bacc"] = df_clean["threshold"].astype(float)
    df_clean["thr_val_f1"] = df_clean["fold"].astype(int).map(val_f1_thr_by_fold)
    oof_clean = _compute_oof_39_metrics(df_clean, clean_subjects)
    return oof_clean, val_f1_thr_by_fold


# ==============================================================================
# STEP 1.2: baseline=None CS5 FULL, CARRYOVER-CLEAN OOF, AND UNBASELINED B3
# ==============================================================================
def run_baseline_none_cs5(
    raw_dir: Path,
    data_dir: Path,
    metrics_dir: Path,
    X_nobase: np.ndarray,
    parity_report: Dict[str, Any],
    oof_clean_ref: Dict[str, Dict[str, float]],
    clean_subjects: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    print("[Step 1.2] Training & evaluating baseline=None on CS5 (5 folds)...")
    bundle = load_eeg_dataset(data_dir=data_dir, data_variant="clean")
    cs5_folds = get_protocol_folds(bundle.splits, protocol="cross_subject_5fold")
    meta = bundle.metadata

    # (a) Full-window baseline=None CS5
    fold_records: List[Dict[str, Any]] = []
    oof_chunks: List[pd.DataFrame] = []

    for sp in cs5_folds:
        fold_idx = int(sp["fold"])
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)
        res = _train_fold_exact_with_val_probs(
            X=X_nobase,
            y=bundle.y,
            train_idx=sp["train_idx"],
            val_idx=sp["val_idx"],
            test_idx=te_idx,
            model_kwargs=ATCNET_INDEP_KWARGS,
            fold_idx=fold_idx,
            device=device,
        )
        fr = res["fold_record"]
        fold_records.append(fr)
        oof_chunks.append(
            pd.DataFrame(
                {
                    "trial_uid": meta.iloc[te_idx]["trial_uid"].astype(str).to_numpy(),
                    "subject_id": meta.iloc[te_idx]["subject_id"].astype(str).to_numpy(),
                    "fold": fold_idx,
                    "y_true": bundle.y[te_idx].astype(np.int64),
                    "y_prob": res["p_test"].astype(np.float64),
                    "thr_bacc": res["thr_bacc"],
                    "thr_val_f1": res["thr_val_f1"],
                }
            )
        )
        print(
            f"  [baseline=None CS5] fold{fold_idx}: ROC={fr['roc_auc']:.4f} | "
            f"PR={fr['pr_auc']:.4f} | bAcc={fr['balanced_accuracy']:.4f} | "
            f"F1_bAcc={fr['f1_bacc']:.4f} | F1_valF1={fr['f1_val_f1']:.4f} | ep={fr['best_epoch']}"
        )

    oof_df = pd.concat(oof_chunks, ignore_index=True)
    assert len(oof_df) == len(meta) and oof_df["trial_uid"].is_unique

    metric_keys = ("roc_auc", "pr_auc", "balanced_accuracy", "f1_bacc", "f1_val_f1", "sensitivity", "specificity")
    five_fold_summary = {mk: _summary_stats([r[mk] for r in fold_records]) for mk in metric_keys}
    five_fold_summary["best_epoch"] = _summary_stats([r["best_epoch"] for r in fold_records])

    oof_nobase = _compute_oof_39_metrics(oof_df, clean_subjects)
    oof_summary: Dict[str, Any] = {}
    paired_vs_baselined: Dict[str, Any] = {}
    for mk in metric_keys:
        nb_vals = [oof_nobase[s][mk] for s in clean_subjects]
        cl_vals = [oof_clean_ref[s][mk] for s in clean_subjects]
        oof_summary[mk] = _summary_stats(nb_vals)
        paired_vs_baselined[mk] = _paired_stats_with_rrb(nb_vals, cl_vals)

    # (b) Carryover-clean OOF subset (prev_stim == "Frequent") on baseline=None predictions
    vhdr_map = _locate_subject_vhdrs(raw_dir, clean_subjects)
    _, df_seq = run_sequence_and_tti_audit(raw_dir, clean_subjects, vhdr_map)
    merged_oof = oof_df.merge(
        df_seq[["trial_uid", "prev_stim"]], on="trial_uid", how="left", validate="one_to_one"
    )
    if merged_oof["prev_stim"].isna().any():
        raise RuntimeError("Failed to map trial_uid to prev_stim for carryover-clean OOF!")

    clean_hist_df = merged_oof[merged_oof["prev_stim"] == "Frequent"].copy()
    oof_carryover = _compute_oof_39_metrics(clean_hist_df, clean_subjects)
    carryover_summary: Dict[str, Any] = {}
    carryover_vs_full: Dict[str, Any] = {}
    for mk in metric_keys:
        co_vals = [oof_carryover[s][mk] for s in clean_subjects]
        nb_vals = [oof_nobase[s][mk] for s in clean_subjects]
        carryover_summary[mk] = _summary_stats(co_vals)
        carryover_vs_full[mk] = _paired_stats_with_rrb(co_vals, nb_vals)

    # (c) Unbaselined B3 Probe ([-200, 0) ms ONLY on X_clean_no_baseline.npy, CS5 5 folds)
    print("[Step 1.2c] Running Unbaselined B3 Probe ([-200, 0) ms ONLY on X_clean_no_baseline.npy)...")
    X_pre_means = np.mean(X_nobase[:, :, :50].astype(np.float64) * 1e6, axis=-1)  # (20886, 127) uV
    X_pre_flat = (X_nobase[:, :, :50].astype(np.float64) * 1e6).reshape(len(bundle.y), -1)

    b3_atc_folds: List[Dict[str, Any]] = []
    b3_logreg_mean_folds: List[Dict[str, Any]] = []
    b3_logreg_flat_folds: List[Dict[str, Any]] = []

    for sp in cs5_folds:
        fold_idx = int(sp["fold"])
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)
        y_tr, y_va, y_te = bundle.y[tr_idx], bundle.y[va_idx], bundle.y[te_idx]

        atc_res = _train_atcnet_masked_postzero(
            X_nobase, bundle.y, tr_idx, va_idx, te_idx, fold_idx=fold_idx, device=device
        )
        b3_atc_folds.append(atc_res)
        print(
            f"  [Unbaselined B3 ATCNet] fold{fold_idx}: ROC={atc_res['roc_auc']:.4f} | "
            f"PR={atc_res['pr_auc']:.4f} | bAcc={atc_res['balanced_accuracy']:.4f}"
        )

        for tag, feat_mat, c_val, sink in (
            ("logreg_mean_127", X_pre_means, 0.1, b3_logreg_mean_folds),
            ("logreg_flat_6350", X_pre_flat, 0.01, b3_logreg_flat_folds),
        ):
            sc = StandardScaler()
            X_tr_f = sc.fit_transform(feat_mat[tr_idx])
            X_va_f = sc.transform(feat_mat[va_idx])
            X_te_f = sc.transform(feat_mat[te_idx])
            clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=42)
            clf.fit(X_tr_f, y_tr)
            p_va = clf.predict_proba(X_va_f)[:, 1]
            thr = find_optimal_threshold(y_va, p_va, metric="balanced_accuracy")
            p_te = clf.predict_proba(X_te_f)[:, 1]
            m = compute_binary_metrics(y_te, p_te, threshold=thr)
            sink.append({"fold": fold_idx, **m})

    def _sum_probe(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "per_fold": rows,
            "summary": {
                m: _summary_stats([r[m] for r in rows])
                for m in ("roc_auc", "pr_auc", "balanced_accuracy", "f1_target", "sensitivity", "specificity")
            },
        }

    # Include baselined B3 reference from Stage 2 cnv_baseline_audit.json if present
    b3_baselined_ref = None
    audit_path = metrics_dir / "defense_toolkit" / "cnv_baseline_audit.json"
    if audit_path.exists():
        aj = json.loads(audit_path.read_text(encoding="utf-8"))
        b3_baselined_ref = {
            "atcnet_roc_auc": aj["check4_b3_baseline_only_negative_control"]["p300_atcnet_post_scaling_zeroed"]["summary"]["roc_auc"],
            "logreg_flat_roc_auc": aj["check4_b3_baseline_only_negative_control"]["linear_probes"]["logreg_flat_6350"]["summary"]["roc_auc"],
        }

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "experiment": "Step1_CNV_Decisive_Control_baseline_None_CS5",
        "parity_gate": parity_report,
        "full_window_cs5": {
            "per_fold": fold_records,
            "five_fold_summary": five_fold_summary,
            "oof_39sub_summary": oof_summary,
            "baselined_cs5_clean_oof_39sub": {mk: _summary_stats([oof_clean_ref[s][mk] for s in clean_subjects]) for mk in metric_keys},
            "paired_wilcoxon_39sub_nobase_minus_baselined": paired_vs_baselined,
        },
        "carryover_clean_prev_frequent_oof": {
            "n_trials": int(len(clean_hist_df)),
            "n_target": int((clean_hist_df["y_true"] == 1).sum()),
            "n_frequent": int((clean_hist_df["y_true"] == 0).sum()),
            "oof_39sub_summary": carryover_summary,
            "paired_wilcoxon_39sub_carryover_minus_full_nobase": carryover_vs_full,
        },
        "unbaselined_b3_prestim_only_cs5": {
            "random_pr_baseline": float(np.mean(bundle.y)),
            "p300_atcnet_post_scaling_zeroed": _sum_probe(b3_atc_folds),
            "logreg_channel_mean_127": _sum_probe(b3_logreg_mean_folds),
            "logreg_flat_6350": _sum_probe(b3_logreg_flat_folds),
            "baselined_b3_reference": b3_baselined_ref,
        },
    }


# ==============================================================================
# STEP 2: CLEAN CS5 ABLATION (shared_branch=True + attn_pool) + UNIFIED TABLE
# ==============================================================================
def _load_git_json(commit: str, rel_path: str) -> Dict[str, Any]:
    raw = subprocess.check_output(["git", "show", f"{commit}:{rel_path}"], cwd=_PROJECT_ROOT, text=True)
    return json.loads(raw)


def run_clean_shared_branch_ablation_cs5(
    data_dir: Path,
    metrics_dir: Path,
    oof_clean_ref: Dict[str, Dict[str, float]],
    clean_subjects: Sequence[str],
    device: torch.device,
) -> Dict[str, Any]:
    print("[Step 2] Training P300-ATCNet (attn_pool, shared_branch=True) on CS5 (5 folds)...")
    bundle = load_eeg_dataset(data_dir=data_dir, data_variant="clean")
    cs5_folds = get_protocol_folds(bundle.splits, protocol="cross_subject_5fold")
    meta = bundle.metadata

    fold_records: List[Dict[str, Any]] = []
    oof_chunks: List[pd.DataFrame] = []
    n_params_shared = 0

    for sp in cs5_folds:
        fold_idx = int(sp["fold"])
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)
        res = _train_fold_exact_with_val_probs(
            X=bundle.X,
            y=bundle.y,
            train_idx=sp["train_idx"],
            val_idx=sp["val_idx"],
            test_idx=te_idx,
            model_kwargs=ATCNET_SHARED_KWARGS,
            fold_idx=fold_idx,
            device=device,
        )
        n_params_shared = int(res["n_params"])
        fr = res["fold_record"]
        fold_records.append(fr)
        oof_chunks.append(
            pd.DataFrame(
                {
                    "trial_uid": meta.iloc[te_idx]["trial_uid"].astype(str).to_numpy(),
                    "subject_id": meta.iloc[te_idx]["subject_id"].astype(str).to_numpy(),
                    "fold": fold_idx,
                    "y_true": bundle.y[te_idx].astype(np.int64),
                    "y_prob": res["p_test"].astype(np.float64),
                    "thr_bacc": res["thr_bacc"],
                    "thr_val_f1": res["thr_val_f1"],
                }
            )
        )
        print(
            f"  [shared_branch=True CS5] fold{fold_idx}: ROC={fr['roc_auc']:.4f} | "
            f"PR={fr['pr_auc']:.4f} | bAcc={fr['balanced_accuracy']:.4f} | "
            f"F1_bAcc={fr['f1_bacc']:.4f} | F1_valF1={fr['f1_val_f1']:.4f} | ep={fr['best_epoch']}"
        )

    oof_df = pd.concat(oof_chunks, ignore_index=True)
    metric_keys = ("roc_auc", "pr_auc", "balanced_accuracy", "f1_bacc", "f1_val_f1", "sensitivity", "specificity")
    five_fold_summary = {mk: _summary_stats([r[mk] for r in fold_records]) for mk in metric_keys}
    five_fold_summary["best_epoch"] = _summary_stats([r["best_epoch"] for r in fold_records])

    oof_shared = _compute_oof_39_metrics(oof_df, clean_subjects)
    oof_summary: Dict[str, Any] = {}
    paired_vs_indep: Dict[str, Any] = {}
    for mk in metric_keys:
        sh_vals = [oof_shared[s][mk] for s in clean_subjects]
        in_vals = [oof_clean_ref[s][mk] for s in clean_subjects]
        oof_summary[mk] = _summary_stats(sh_vals)
        paired_vs_indep[mk] = _paired_stats_with_rrb(sh_vals, in_vals)

    # Compile unified CS5 comparison table (5 models)
    indep_main = json.loads((metrics_dir / "metrics_dl2_cs5_p300_atcnet_clean.json").read_text(encoding="utf-8"))
    eegnet_arc = _load_git_json("8bab9f1", "results/metrics/dl2/metrics_pilot_cs5_eegnet.json")
    avg_arc = _load_git_json("8bab9f1", "results/metrics/dl2/metrics_pilot_cs5_atcnet_avg.json")
    last_arc = _load_git_json("8bab9f1", "results/metrics/dl2/metrics_pilot_cs5_atcnet_last.json")
    attn_arc = _load_git_json("8bab9f1", "results/metrics/dl2/metrics_pilot_cs5_atcnet_attn.json")

    def _fmt_row(
        name: str,
        source: str,
        n_params: int,
        j: Dict[str, Any],
    ) -> Dict[str, Any]:
        s = j["summary"]
        ep_vals = [float(f["best_epoch"]) for f in j["per_fold"]]
        return {
            "model_label": name,
            "source": source,
            "n_params": n_params,
            "mean_best_epoch": float(np.mean(ep_vals)),
            "roc_auc": s["roc_auc"],
            "pr_auc": s["pr_auc"],
            "balanced_accuracy": s["balanced_accuracy"],
            "f1_target": s["f1_target"],
            "sensitivity": s["sensitivity"],
            "specificity": s["specificity"],
        }

    # Verify parameter counts directly via build_model
    m_avg, _ = build_model("p300_atcnet", {**ATCNET_INDEP_KWARGS, "readout": "avg_pool"})
    m_last, _ = build_model("p300_atcnet", {**ATCNET_INDEP_KWARGS, "readout": "last_step"})
    m_attn, _ = build_model("p300_atcnet", ATCNET_INDEP_KWARGS)

    unified_table = [
        _fmt_row("EEGNet-v4", "git:8bab9f1:results/metrics/dl2/metrics_pilot_cs5_eegnet.json", 3721, eegnet_arc),
        _fmt_row(
            "P300-ATCNet (avg_pool, shared=False)",
            "git:8bab9f1:results/metrics/dl2/metrics_pilot_cs5_atcnet_avg.json",
            int(sum(p.numel() for p in m_avg.parameters())),
            avg_arc,
        ),
        _fmt_row(
            "P300-ATCNet (last_step, shared=False)",
            "git:8bab9f1:results/metrics/dl2/metrics_pilot_cs5_atcnet_last.json",
            int(sum(p.numel() for p in m_last.parameters())),
            last_arc,
        ),
        _fmt_row(
            "P300-ATCNet (attn_pool, shared=False) [Pilot Ref]",
            "git:8bab9f1:results/metrics/dl2/metrics_pilot_cs5_atcnet_attn.json",
            int(sum(p.numel() for p in m_attn.parameters())),
            attn_arc,
        ),
        _fmt_row(
            "P300-ATCNet (attn_pool, shared=False) [Main Step 5]",
            "results/metrics/dl2/metrics_dl2_cs5_p300_atcnet_clean.json",
            int(sum(p.numel() for p in m_attn.parameters())),
            indep_main,
        ),
        {
            "model_label": "P300-ATCNet (attn_pool, shared=True) [Clean Stage 3]",
            "source": "results/metrics/dl2/defense_toolkit/ablation_cs5_clean.json",
            "n_params": n_params_shared,
            "mean_best_epoch": float(five_fold_summary["best_epoch"]["mean"]),
            "roc_auc": five_fold_summary["roc_auc"],
            "pr_auc": five_fold_summary["pr_auc"],
            "balanced_accuracy": five_fold_summary["balanced_accuracy"],
            "f1_target": five_fold_summary["f1_bacc"],
            "f1_val_f1": five_fold_summary["f1_val_f1"],
            "sensitivity": five_fold_summary["sensitivity"],
            "specificity": five_fold_summary["specificity"],
        },
    ]

    return {
        "experiment": "Step2_Clean_CS5_Ablation_shared_branch_True",
        "model_kwargs": ATCNET_SHARED_KWARGS,
        "n_params_shared": n_params_shared,
        "n_params_indep": int(sum(p.numel() for p in m_attn.parameters())),
        "param_reduction_pct": float(
            (1.0 - n_params_shared / sum(p.numel() for p in m_attn.parameters())) * 100.0
        ),
        "per_fold": fold_records,
        "five_fold_summary": five_fold_summary,
        "oof_39sub_summary": oof_summary,
        "indep_main_oof_39sub": {
            mk: _summary_stats([oof_clean_ref[s][mk] for s in clean_subjects]) for mk in metric_keys
        },
        "paired_wilcoxon_39sub_shared_minus_indep": paired_vs_indep,
        "unified_cs5_table": unified_table,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    parser = argparse.ArgumentParser(description="Stage 3 Steps 1-2: Final CS5 Controls.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/oddball_data"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/dl2"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("results/checkpoints/dl2"))
    parser.add_argument(
        "--nobase-npy",
        type=Path,
        default=Path("data/processed/cnv_control/X_clean_no_baseline.npy"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/metrics/dl2/defense_toolkit"),
    )
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    meta = pd.read_csv(args.data_dir / "metadata.csv")
    clean_subjects = sorted(meta["subject_id"].astype(str).unique().tolist(), key=natural_sort_key)

    X_nobase, parity_report = reconstruct_unbaselined_tensor(
        args.raw_dir, args.data_dir, args.nobase_npy, force_rebuild=args.force_rebuild
    )
    oof_clean_ref, _ = _get_cs5_clean_reference_oof(
        args.data_dir, args.metrics_dir, args.ckpt_dir, clean_subjects, device
    )

    cnv_res = run_baseline_none_cs5(
        args.raw_dir,
        args.data_dir,
        args.metrics_dir,
        X_nobase,
        parity_report,
        oof_clean_ref,
        clean_subjects,
        device,
    )
    _save_json(cnv_res, args.out_dir / "cnv_baseline_none_cs5.json")

    ablation_res = run_clean_shared_branch_ablation_cs5(
        args.data_dir, args.metrics_dir, oof_clean_ref, clean_subjects, device
    )
    _save_json(ablation_res, args.out_dir / "ablation_cs5_clean.json")

    print(f"[Stage 3 Steps 1-2 Complete] Saved JSONs in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

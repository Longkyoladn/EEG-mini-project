"""Step 1.2 (A1): Zero-Shot Probing of Distractor CR via existing 39 LOSO Checkpoints.

Reads existing `dl2_loso_p300_atcnet` checkpoints and evaluates strictly zero-shot
on Frequent CR, Target Hit, and motor-free Distractor CR trials, plus Captum IG
(n_steps=64, zero baseline, raw logit) split by Accepted (P >= tau*) vs Rejected (P < tau*).
"""

from __future__ import annotations

import argparse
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
from sklearn.metrics import average_precision_score, roc_auc_score

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.xai_rq3 import (  # noqa: E402
    EOG_ROI,
    LEFT_MOTOR_ROI,
    P300_ROI,
    RIGHT_MOTOR_ROI,
    _sanitize_json,
    _scalar_summary,
    compute_captum_ig,
    load_channel_names,
)
from src.training.dataset_dl2 import get_protocol_folds, load_eeg_dataset  # noqa: E402
from src.training.trainer_dl2 import load_checkpoint_for_eval  # noqa: E402

P3A_FRONTAL_ROI: Tuple[str, ...] = ("Fz", "F1", "F2", "FC1", "FC2", "FFC1h", "FFC2h", "AFz")


def _build_roi_indices(channel_names: Sequence[str]) -> Dict[str, List[int]]:
    ch_to_idx = {str(ch): idx for idx, ch in enumerate(channel_names)}
    rois = {
        "p300": P300_ROI,
        "p3a_frontal": P3A_FRONTAL_ROI,
        "left_motor": LEFT_MOTOR_ROI,
        "right_motor": RIGHT_MOTOR_ROI,
        "eog": EOG_ROI,
    }
    out: Dict[str, List[int]] = {}
    for name, chs in rois.items():
        missing = [c for c in chs if c not in ch_to_idx]
        if missing:
            raise ValueError(f"ROI '{name}' missing channels: {missing}")
        out[name] = [ch_to_idx[c] for c in chs]
    return out


def _paired_wilcoxon_with_effect(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(va) & np.isfinite(vb)
    va, vb = va[mask], vb[mask]
    n = int(va.size)
    if n < 2:
        return {
            "n": n,
            "mean_diff": None,
            "median_diff": None,
            "wilcoxon_stat": None,
            "wilcoxon_p": None,
            "z_approx": None,
            "effect_size_r": None,
            "rank_biserial_r": None,
        }
    diff = va - vb
    nz = diff[diff != 0.0]
    if nz.size == 0:
        return {
            "n": n,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "wilcoxon_stat": 0.0,
            "wilcoxon_p": 1.0,
            "z_approx": 0.0,
            "effect_size_r": 0.0,
            "rank_biserial_r": 0.0,
        }

    ranks = stats.rankdata(np.abs(nz))
    t_plus = float(np.sum(ranks[nz > 0.0]))
    t_minus = float(np.sum(ranks[nz < 0.0]))
    total_rank_sum = t_plus + t_minus
    rank_biserial_r = float((t_plus - t_minus) / max(total_rank_sum, 1e-15))

    w_res = stats.wilcoxon(va, vb, zero_method="wilcox", alternative="two-sided")
    p_val = float(w_res.pvalue)
    # Signed normal approximation Z from two-sided p-value (capped away from 0)
    p_clamped = max(p_val, 1e-300)
    z_abs = float(stats.norm.isf(p_clamped / 2.0))
    sign = 1.0 if (t_plus >= t_minus) else -1.0
    z_signed = sign * z_abs
    effect_r = float(z_signed / math.sqrt(n))

    return {
        "n": n,
        "n_nonzero": int(nz.size),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff, ddof=1)),
        "median_diff": float(np.median(diff)),
        "wilcoxon_stat": float(w_res.statistic),
        "wilcoxon_p": p_val,
        "z_approx": float(z_signed),
        "effect_size_r": effect_r,
        "rank_biserial_r": rank_biserial_r,
    }


def _mannwhitney_with_effect(g1: Sequence[float], g2: Sequence[float]) -> Dict[str, Any]:
    a = np.asarray(g1, dtype=np.float64).ravel()
    b = np.asarray(g2, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {"n1": int(a.size), "n2": int(b.size), "u_stat": None, "p_value": None, "rank_biserial_r": None}
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    u1 = float(res.statistic)
    r_rb = float((2.0 * u1) / (a.size * b.size) - 1.0)
    return {
        "n1": int(a.size),
        "n2": int(b.size),
        "u_stat": u1,
        "p_value": float(res.pvalue),
        "rank_biserial_r": r_rb,
    }


@torch.inference_mode()
def _forward_logits_and_probs(
    model: torch.nn.Module,
    X_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: List[np.ndarray] = []
    n = int(X_scaled.shape[0])
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(
            np.ascontiguousarray(X_scaled[start : start + batch_size], dtype=np.float32)
        ).to(device)
        lg = model(xb).squeeze(-1).float()
        logits_list.append(lg.cpu().numpy())
    logits = np.concatenate(logits_list, axis=0).astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
    return logits, probs


def _trial_roi_metrics(
    abs_ig: np.ndarray,
    roi_idx: Dict[str, List[int]],
    mask_300_600: np.ndarray,
) -> Dict[str, np.ndarray]:
    win = abs_ig[:, :, mask_300_600]
    p300 = win[:, roi_idx["p300"], :].mean(axis=(1, 2)).astype(np.float64)
    p3a = win[:, roi_idx["p3a_frontal"], :].mean(axis=(1, 2)).astype(np.float64)
    lm = win[:, roi_idx["left_motor"], :].mean(axis=(1, 2)).astype(np.float64)
    rm = win[:, roi_idx["right_motor"], :].mean(axis=(1, 2)).astype(np.float64)
    eog = win[:, roi_idx["eog"], :].mean(axis=(1, 2)).astype(np.float64)
    all_ch = win.mean(axis=(1, 2)).astype(np.float64)
    lat = (lm - rm) / np.maximum(lm + rm, 1e-15)
    return {
        "p300_parietal": p300,
        "p3a_frontal": p3a,
        "left_motor": lm,
        "right_motor": rm,
        "eog": eog,
        "all_channels": all_ch,
        "motor_laterality": lat,
        "p300_to_left_motor": p300 / np.maximum(lm, 1e-15),
        "p3a_to_left_motor": p3a / np.maximum(lm, 1e-15),
        "p3a_to_p300": p3a / np.maximum(p300, 1e-15),
    }


def run_a1_zeroshot(
    data_dir: Path = Path("data/processed"),
    dist_dir: Path = Path("data/processed/distractor_rq3"),
    ckpt_dir: Path = Path("results/checkpoints/dl2/dl2_loso_p300_atcnet"),
    out_json: Path = Path("results/metrics/dl2/rq3_distractor_a1_zeroshot.json"),
    *,
    n_steps: int = 64,
    internal_batch_size: int = 32,
    device: Optional[str] = None,
) -> Path:
    t0 = time.perf_counter()
    torch_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    channel_names = load_channel_names(data_dir)
    roi_idx = _build_roi_indices(channel_names)
    times_ms = np.round(np.load(data_dir / "times.npy").astype(np.float64) * 1000.0, 3)
    mask_300_600 = (times_ms >= 300.0 - 1e-6) & (times_ms <= 600.0 + 1e-6)

    clean_bundle = load_eeg_dataset(data_dir, data_variant="clean")
    loso_folds = get_protocol_folds(clean_bundle.splits, protocol="cross_subject_loso")
    if len(loso_folds) != 39:
        raise ValueError(f"Expected 39 LOSO folds, got {len(loso_folds)}")

    X_dist = np.load(dist_dir / "X_distractor_cr.npy").astype(np.float32, copy=False)
    meta_dist = pd.read_csv(dist_dir / "metadata_distractor_cr.csv")
    if X_dist.shape[0] != len(meta_dist) or X_dist.shape[1:] != (127, 251):
        raise ValueError(f"Invalid X_distractor_cr shape {X_dist.shape} vs metadata {len(meta_dist)}")

    per_subject_rows: List[Dict[str, Any]] = []
    trial_records_roi: Dict[str, List[np.ndarray]] = {
        k: []
        for k in (
            "p300_parietal",
            "p3a_frontal",
            "left_motor",
            "right_motor",
            "eog",
            "all_channels",
            "motor_laterality",
            "p300_to_left_motor",
            "p3a_to_left_motor",
            "p3a_to_p300",
        )
    }
    trial_accepted_flags: List[np.ndarray] = []
    trial_rel_deltas: List[np.ndarray] = []

    print(f"[A1 Zero-Shot] Running 39 LOSO folds on {torch_device} (N_dist={len(meta_dist)})...")
    for f_idx, spec in enumerate(loso_folds, start=1):
        sub_id = str(spec["subject_id"])
        fold_key = str(spec["fold_key"])
        ckpt_path = ckpt_dir / f"{fold_key}.pt"
        model, scaler, ckpt = load_checkpoint_for_eval(ckpt_path, device=torch_device)
        tau_star = float(ckpt["best_threshold"])

        te_idx = np.asarray(spec["test_idx"], dtype=np.int64)
        te_freq_idx = te_idx[clean_bundle.y[te_idx] == 0]
        te_tgt_idx = te_idx[clean_bundle.y[te_idx] == 1]

        dist_mask = (meta_dist["subject_id"].astype(str) == sub_id).to_numpy()
        dist_sub_meta = meta_dist.loc[dist_mask].reset_index(drop=True)
        if len(dist_sub_meta) == 0:
            raise RuntimeError(f"[{sub_id}] No Distractor CR trials found.")

        fa_dist_rate_pct = float(dist_sub_meta["fa_dist_rate_pct"].iloc[0])
        low_fa_subgroup = bool(dist_sub_meta["low_fa_subgroup"].iloc[0])

        x_freq_sc = scaler.transform(clean_bundle.X[te_freq_idx])
        x_tgt_sc = scaler.transform(clean_bundle.X[te_tgt_idx])
        x_dist_sc = scaler.transform(X_dist[dist_mask])

        lg_freq, pr_freq = _forward_logits_and_probs(model, x_freq_sc, torch_device)
        lg_tgt, pr_tgt = _forward_logits_and_probs(model, x_tgt_sc, torch_device)
        lg_dist, pr_dist = _forward_logits_and_probs(model, x_dist_sc, torch_device)

        fpr_freq = float(np.mean(pr_freq >= tau_star))
        call_rate_dist = float(np.mean(pr_dist >= tau_star))
        tpr_tgt = float(np.mean(pr_tgt >= tau_star))

        y_df = np.concatenate([np.zeros(len(pr_freq), dtype=np.int64), np.ones(len(pr_dist), dtype=np.int64)])
        p_df = np.concatenate([pr_freq, pr_dist])
        zs_df_roc = float(roc_auc_score(y_df, p_df))
        zs_df_pr = float(average_precision_score(y_df, p_df))
        zs_df_rand_pr = float(len(pr_dist) / (len(pr_dist) + len(pr_freq)))

        y_td = np.concatenate([np.zeros(len(pr_dist), dtype=np.int64), np.ones(len(pr_tgt), dtype=np.int64)])
        p_td = np.concatenate([pr_dist, pr_tgt])
        zs_td_roc = float(roc_auc_score(y_td, p_td))
        zs_td_pr = float(average_precision_score(y_td, p_td))

        # Captum IG on Distractor CR with zero baseline, raw logit (target=0), n_steps=64
        baseline_zero = np.zeros((1, 127, 251), dtype=np.float32)
        attr_dist, deltas_dist = compute_captum_ig(
            model,
            x_dist_sc,
            baseline_zero,
            target=0,
            n_steps=n_steps,
            internal_batch_size=internal_batch_size,
            device=torch_device,
            return_convergence_delta=True,
        )
        with torch.inference_mode():
            f0 = float(model(torch.zeros((1, 127, 251), dtype=torch.float32, device=torch_device))[0, 0].item())
        assert deltas_dist is not None
        rel_delta = np.abs(deltas_dist.astype(np.float64)) / np.maximum(np.abs(lg_dist - f0), 1e-6)
        trial_rel_deltas.append(rel_delta)

        abs_ig = np.abs(attr_dist)
        t_rois = _trial_roi_metrics(abs_ig, roi_idx, mask_300_600)
        accepted_mask = pr_dist >= tau_star
        rejected_mask = ~accepted_mask

        for k, arr in t_rois.items():
            trial_records_roi[k].append(arr)
        trial_accepted_flags.append(accepted_mask)

        # Subject-level ROI summary (all, accepted, rejected)
        sub_abs_mean = np.mean(abs_ig, axis=0, keepdims=True)
        sub_roi_all = _trial_roi_metrics(sub_abs_mean, roi_idx, mask_300_600)

        acc_roi = None
        if np.any(accepted_mask):
            acc_mean = np.mean(abs_ig[accepted_mask], axis=0, keepdims=True)
            acc_roi = {k: float(v[0]) for k, v in _trial_roi_metrics(acc_mean, roi_idx, mask_300_600).items()}

        rej_roi = None
        if np.any(rejected_mask):
            rej_mean = np.mean(abs_ig[rejected_mask], axis=0, keepdims=True)
            rej_roi = {k: float(v[0]) for k, v in _trial_roi_metrics(rej_mean, roi_idx, mask_300_600).items()}

        per_subject_rows.append(
            {
                "subject_id": sub_id,
                "fold_key": fold_key,
                "tau_star": tau_star,
                "fa_dist_rate_pct": fa_dist_rate_pct,
                "low_fa_subgroup": low_fa_subgroup,
                "n_freq": int(len(pr_freq)),
                "n_target": int(len(pr_tgt)),
                "n_dist_cr": int(len(pr_dist)),
                "n_dist_accepted": int(np.sum(accepted_mask)),
                "n_dist_rejected": int(np.sum(rejected_mask)),
                "logit_freq_mean": float(np.mean(lg_freq)),
                "logit_dist_mean": float(np.mean(lg_dist)),
                "logit_tgt_mean": float(np.mean(lg_tgt)),
                "prob_freq_mean": float(np.mean(pr_freq)),
                "prob_dist_mean": float(np.mean(pr_dist)),
                "prob_tgt_mean": float(np.mean(pr_tgt)),
                "fpr_freq": fpr_freq,
                "call_rate_distractor_cr": call_rate_dist,
                "tpr_target": tpr_tgt,
                "zeroshot_dist_vs_freq_roc_auc": zs_df_roc,
                "zeroshot_dist_vs_freq_pr_auc": zs_df_pr,
                "zeroshot_dist_vs_freq_random_pr": zs_df_rand_pr,
                "zeroshot_tgt_vs_dist_roc_auc": zs_td_roc,
                "zeroshot_tgt_vs_dist_pr_auc": zs_td_pr,
                "ig_rel_delta_median": float(np.median(rel_delta)),
                "ig_rel_delta_max": float(np.max(rel_delta)),
                "ig_all_roi_300_600": {k: float(v[0]) for k, v in sub_roi_all.items()},
                "ig_accepted_roi_300_600": acc_roi,
                "ig_rejected_roi_300_600": rej_roi,
            }
        )

        if f_idx % 10 == 0 or f_idx == 39:
            print(
                f"  [{f_idx:02d}/39] {sub_id}: P(T|Freq)={np.mean(pr_freq):.3f}, "
                f"P(T|Dist)={np.mean(pr_dist):.3f}, P(T|Tgt)={np.mean(pr_tgt):.3f}, "
                f"CallRate_Dist={call_rate_dist:.3f}, AUC(D vs F)={zs_df_roc:.3f}"
            )

    # Aggregate subject-level distributions (N=39)
    def _col(name: str) -> np.ndarray:
        return np.array([r[name] for r in per_subject_rows], dtype=np.float64)

    metrics_summary = {
        key: _scalar_summary(_col(key))
        for key in (
            "logit_freq_mean",
            "logit_dist_mean",
            "logit_tgt_mean",
            "prob_freq_mean",
            "prob_dist_mean",
            "prob_tgt_mean",
            "fpr_freq",
            "call_rate_distractor_cr",
            "tpr_target",
            "zeroshot_dist_vs_freq_roc_auc",
            "zeroshot_dist_vs_freq_pr_auc",
            "zeroshot_dist_vs_freq_random_pr",
            "zeroshot_tgt_vs_dist_roc_auc",
            "zeroshot_tgt_vs_dist_pr_auc",
        )
    }

    wilcoxon_tests = {
        "prob_dist_vs_freq": _paired_wilcoxon_with_effect(_col("prob_dist_mean"), _col("prob_freq_mean")),
        "prob_dist_vs_target": _paired_wilcoxon_with_effect(_col("prob_dist_mean"), _col("prob_tgt_mean")),
        "logit_dist_vs_freq": _paired_wilcoxon_with_effect(_col("logit_dist_mean"), _col("logit_freq_mean")),
        "logit_dist_vs_target": _paired_wilcoxon_with_effect(_col("logit_dist_mean"), _col("logit_tgt_mean")),
        "call_rate_dist_vs_fpr_freq": _paired_wilcoxon_with_effect(_col("call_rate_distractor_cr"), _col("fpr_freq")),
        "call_rate_dist_vs_tpr_target": _paired_wilcoxon_with_effect(_col("call_rate_distractor_cr"), _col("tpr_target")),
    }

    # Subgroup FA_Dist < 10% vs >= 10%
    low_fa_mask = np.array([r["low_fa_subgroup"] for r in per_subject_rows], dtype=bool)
    high_fa_mask = ~low_fa_mask
    sub_lat_all = np.array([r["ig_all_roi_300_600"]["motor_laterality"] for r in per_subject_rows], dtype=np.float64)
    subgroup_comparison = {
        "n_low_fa_lt10pct": int(np.sum(low_fa_mask)),
        "n_high_fa_ge10pct": int(np.sum(high_fa_mask)),
        "metrics": {},
    }
    for m_name, arr in (
        ("prob_dist_mean", _col("prob_dist_mean")),
        ("call_rate_distractor_cr", _col("call_rate_distractor_cr")),
        ("zeroshot_dist_vs_freq_roc_auc", _col("zeroshot_dist_vs_freq_roc_auc")),
        ("zeroshot_tgt_vs_dist_roc_auc", _col("zeroshot_tgt_vs_dist_roc_auc")),
        ("ig_motor_laterality", sub_lat_all),
    ):
        subgroup_comparison["metrics"][m_name] = {
            "low_fa_lt10": _scalar_summary(arr[low_fa_mask]),
            "high_fa_ge10": _scalar_summary(arr[high_fa_mask]),
            "mann_whitney_u": _mannwhitney_with_effect(arr[low_fa_mask], arr[high_fa_mask]),
        }

    # IG Analysis: All Distractor CR (N=39) + Accepted vs Rejected (paired & trial-level)
    roi_keys = list(trial_records_roi.keys())
    ig_all_subjects_summary = {
        k: _scalar_summary(np.array([r["ig_all_roi_300_600"][k] for r in per_subject_rows], dtype=np.float64))
        for k in roi_keys
    }

    paired_acc_rej_rows = [
        r for r in per_subject_rows if r["ig_accepted_roi_300_600"] is not None and r["ig_rejected_roi_300_600"] is not None
    ]
    ig_paired_acc_vs_rej: Dict[str, Any] = {"n_subjects_with_both": len(paired_acc_rej_rows), "rois": {}}
    for k in roi_keys:
        a_vals = np.array([r["ig_accepted_roi_300_600"][k] for r in paired_acc_rej_rows], dtype=np.float64)
        r_vals = np.array([r["ig_rejected_roi_300_600"][k] for r in paired_acc_rej_rows], dtype=np.float64)
        ig_paired_acc_vs_rej["rois"][k] = {
            "accepted": _scalar_summary(a_vals),
            "rejected": _scalar_summary(r_vals),
            "paired_wilcoxon": _paired_wilcoxon_with_effect(a_vals, r_vals),
        }

    acc_flags_all = np.concatenate(trial_accepted_flags, axis=0)
    ig_trial_acc_vs_rej: Dict[str, Any] = {
        "n_accepted_trials": int(np.sum(acc_flags_all)),
        "n_rejected_trials": int(np.sum(~acc_flags_all)),
        "rois": {},
    }
    for k in roi_keys:
        vals = np.concatenate(trial_records_roi[k], axis=0)
        va = vals[acc_flags_all]
        vr = vals[~acc_flags_all]
        ig_trial_acc_vs_rej["rois"][k] = {
            "accepted": _scalar_summary(va),
            "rejected": _scalar_summary(vr),
            "mann_whitney_u": _mannwhitney_with_effect(va, vr),
        }

    all_rel_deltas = np.concatenate(trial_rel_deltas, axis=0)
    payload = {
        "experiment": "A1_zeroshot_distractor_probing",
        "n_subjects": len(per_subject_rows),
        "n_distractor_cr_trials": int(len(acc_flags_all)),
        "ig_config": {
            "n_steps": int(n_steps),
            "baseline": "zero",
            "target": "raw_logit (target=0)",
            "window_ms": [300.0, 600.0],
        },
        "rois": {
            "p300_parietal": list(P300_ROI),
            "p3a_frontal": list(P3A_FRONTAL_ROI),
            "left_motor": list(LEFT_MOTOR_ROI),
            "right_motor": list(RIGHT_MOTOR_ROI),
            "eog": list(EOG_ROI),
        },
        "completeness_rel_delta": {
            "median": float(np.median(all_rel_deltas)),
            "p95": float(np.percentile(all_rel_deltas, 95.0)),
            "max": float(np.max(all_rel_deltas)),
        },
        "behavioral_prob_metrics_39sub": metrics_summary,
        "wilcoxon_tests": wilcoxon_tests,
        "fa_dist_subgroup_comparison": subgroup_comparison,
        "ig_distractor_cr_all_39sub": ig_all_subjects_summary,
        "ig_accepted_vs_rejected_subject_paired": ig_paired_acc_vs_rej,
        "ig_accepted_vs_rejected_trial_level": ig_trial_acc_vs_rej,
        "per_subject": per_subject_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(payload), f, indent=2, allow_nan=False)

    print(f"[A1 Zero-Shot] Completed in {payload['elapsed_sec']}s -> {out_json}")
    return out_json


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run A1 zero-shot probing of Distractor CR.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--dist-dir", type=Path, default=Path("data/processed/distractor_rq3"))
    parser.add_argument(
        "--ckpt-dir", type=Path, default=Path("results/checkpoints/dl2/dl2_loso_p300_atcnet")
    )
    parser.add_argument(
        "--out-json", type=Path, default=Path("results/metrics/dl2/rq3_distractor_a1_zeroshot.json")
    )
    parser.add_argument("--n-steps", type=int, default=64)
    parser.add_argument("--internal-batch-size", type=int, default=32)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    run_a1_zeroshot(
        data_dir=args.data_dir,
        dist_dir=args.dist_dir,
        ckpt_dir=args.ckpt_dir,
        out_json=args.out_json,
        n_steps=args.n_steps,
        internal_batch_size=args.internal_batch_size,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stage 2 — Part 1: CNV, Sequence Carryover & Baseline-Only Negative Control Audit.

Strictly read-only on all raw/processed data and existing checkpoints/metrics.
Outputs JSON report to `results/metrics/dl2/defense_toolkit/cnv_baseline_audit.json`.

Checks implemented:
  1. Sequence & Target-to-Target Interval (TTI) Audit across all 39 clean raw `*_events.tsv`
     with unmarked pause guard (`SOA > 2.5 s` treated as block break in addition to
     `S 10`, `S 12`, and `__BOUNDARY__`).
  2. Pre-stimulus `[-200, 0] ms` CNV slope & late-minus-early shift across all 39 subjects
     (`X_clean.npy`), plus unbaselined (`baseline=None`) raw amplitude & slope check on
     10 deterministic subjects reusing `src/preprocessing/pipeline.py` V2.5.
  3. Zero-cost carryover control on existing 39-fold LOSO predictions (`predictions_dl2_loso_p300_atcnet.csv`).
  4. Baseline-only negative control (B3, `[-200, 0) ms` ONLY, 5-fold CS5):
     (a) P300-ATCNet trained from scratch on `(127, 251)` with `[:, :, 50:] = 0.0` AFTER train-only scaling;
     (b) Regularized Logistic Regression & LDA on `X[:, :, :50]` (flattened & engineered features).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.metrics import (  # noqa: E402
    compute_binary_metrics,
    find_optimal_threshold,
)
from src.preprocessing.pipeline import (  # noqa: E402
    CANONICAL_127_CHANNELS,
    CONFIG as PIPELINE_CONFIG,
    _locate_events_tsv,
    detect_and_handle_bad_channels,
    extract_behaviorally_clean_events,
    extract_subject_id,
    normalize_boundary_annotations,
    setup_channel_montage,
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
    set_seed,
)

mne.set_log_level("WARNING")

UNMARKED_PAUSE_SOA_SEC: float = 2.5

UNBASELINED_10_SUBJECTS: Tuple[str, ...] = (
    "sub-01",
    "sub-03",
    "sub-05",
    "sub-08",
    "sub-11",
    "sub-16",
    "sub-20",
    "sub-27",
    "sub-35",
    "sub-38",
)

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

AUDIT_CHANNELS: Tuple[str, ...] = ("Fz", "Cz", "Pz", "C3")

STIM_MAP: Dict[str, str] = {
    "S  5": "Frequent",
    "S  6": "Target",
    "S  7": "Distractor",
}
BREAK_CODES = {"S 10", "S 12", "__BOUNDARY__"}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _summary_stats(vals: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "min": None,
            "max": None,
        }
    q25 = float(np.percentile(arr, 25.0))
    q75 = float(np.percentile(arr, 75.0))
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": q25,
        "q75": q75,
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _paired_stats(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    mask = np.isfinite(va) & np.isfinite(vb)
    va, vb = va[mask], vb[mask]
    n = int(va.size)
    if n < 2:
        return {
            "n": n,
            "mean_diff": None,
            "std_diff": None,
            "median_diff": None,
            "wilcoxon_stat": None,
            "wilcoxon_p": None,
            "ttest_p": None,
            "cohens_d_paired": None,
            "rank_biserial_r": None,
        }
    diff = va - vb
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    cohens_d = float(mean_d / std_d) if std_d > 1e-15 else 0.0
    nz = diff[diff != 0.0]
    if nz.size == 0:
        return {
            "n": n,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "median_diff": 0.0,
            "wilcoxon_stat": 0.0,
            "wilcoxon_p": 1.0,
            "ttest_p": 1.0,
            "cohens_d_paired": 0.0,
            "rank_biserial_r": 0.0,
        }
    ranks = stats.rankdata(np.abs(nz))
    t_plus = float(np.sum(ranks[nz > 0.0]))
    t_minus = float(np.sum(ranks[nz < 0.0]))
    r_rb = float((t_plus - t_minus) / max(t_plus + t_minus, 1e-15))
    w_res = stats.wilcoxon(va, vb, zero_method="wilcox", alternative="two-sided")
    t_res = stats.ttest_rel(va, vb)
    return {
        "n": n,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "median_diff": float(np.median(diff)),
        "wilcoxon_stat": float(w_res.statistic),
        "wilcoxon_p": float(w_res.pvalue),
        "ttest_p": float(t_res.pvalue),
        "cohens_d_paired": cohens_d,
        "rank_biserial_r": r_rb,
    }


def _locate_subject_vhdrs(raw_dir: Path, clean_subjects: Sequence[str]) -> Dict[str, Path]:
    vhdr_map: Dict[str, Path] = {}
    for p in sorted(raw_dir.rglob("*.vhdr"), key=natural_sort_key):
        sid = extract_subject_id(p)
        if sid in set(clean_subjects):
            vhdr_map[sid] = p
    missing = [s for s in clean_subjects if s not in vhdr_map]
    if missing:
        raise FileNotFoundError(f"Missing .vhdr files for clean subjects: {missing}")
    return vhdr_map


# ==============================================================================
# CHECK 1: SEQUENCE & TARGET-TO-TARGET INTERVAL (TTI) AUDIT (39 SUBJECTS)
# ==============================================================================
def run_sequence_and_tti_audit(
    raw_dir: Path,
    clean_subjects: Sequence[str],
    vhdr_map: Dict[str, Path],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    print("[Check 1] Running Sequence & TTI Audit across 39 raw *_events.tsv...")
    silent_logger = logging.getLogger("cnv_audit_silent")
    silent_logger.handlers.clear()
    silent_logger.addHandler(logging.NullHandler())

    rt_min = float(PIPELINE_CONFIG["BEHAVIOR"]["rt_min_sec"])
    rt_max = float(PIPELINE_CONFIG["BEHAVIOR"]["rt_max_sec"])

    stim_classes = ("Frequent", "Target", "Distractor")
    pooled_trans = {p: {c: 0 for c in stim_classes} for p in stim_classes}
    per_sub_trans_probs: Dict[str, List[float]] = {
        "P(Target|Target)": [],
        "P(Target|Distractor)": [],
        "P(Target|Frequent)": [],
        "P(Distractor|Target)": [],
    }

    trial_rows: List[Dict[str, Any]] = []
    unmarked_pauses: List[Dict[str, Any]] = []
    explicit_breaks_count = 0
    total_raw_stimuli = 0
    total_valid_transitions = 0

    for sub_id in clean_subjects:
        vhdr_path = vhdr_map[sub_id]
        raw_hdr = mne.io.read_raw_brainvision(vhdr_path, preload=False, verbose=False)
        sfreq = float(raw_hdr.info["sfreq"])
        boundary_sec = normalize_boundary_annotations(raw_hdr, silent_logger, sub_id)

        ev_path = _locate_events_tsv(vhdr_path, sub_id)
        df_ev = pd.read_csv(ev_path, sep="\t")

        timeline: List[Tuple[float, int, str]] = []
        for _, row in df_ev.iterrows():
            onset_val = float(row["onset"])
            code_val = str(row["event_type"])
            priority = 0 if code_val in BREAK_CODES else 1
            timeline.append((onset_val, priority, code_val))
        for b_sec in boundary_sec:
            timeline.append((float(b_sec), 0, "__BOUNDARY__"))
        timeline.sort(key=lambda item: (item[0], item[1]))

        records = [(t, c) for t, _, c in timeline]
        stim_idx = [i for i, (_, c) in enumerate(records) if c in STIM_MAP]
        total_raw_stimuli += len(stim_idx)

        sub_trans = {p: {c: 0 for c in stim_classes} for p in stim_classes}
        prev_stim: Optional[str] = None
        prev_stim_time: Optional[float] = None
        last_target_idx_in_block: Optional[int] = None
        last_target_time_in_block: Optional[float] = None
        last_deviant_idx_in_block: Optional[int] = None
        last_deviant_time_in_block: Optional[float] = None
        consec_freq_count = 0
        block_trial_pos = 0

        for k, idx_rec in enumerate(stim_idx):
            t_stim, code = records[idx_rec]
            curr_stim = STIM_MAP[code]

            # Check whether an explicit break marker occurred between prev stim and curr stim
            has_explicit_break = False
            if k > 0:
                prev_idx_rec = stim_idx[k - 1]
                for mid in range(prev_idx_rec + 1, idx_rec):
                    if records[mid][1] in BREAK_CODES:
                        has_explicit_break = True
                        break

            soa_sec = float(t_stim - prev_stim_time) if prev_stim_time is not None else None
            is_unmarked_pause = bool(
                not has_explicit_break and soa_sec is not None and soa_sec > UNMARKED_PAUSE_SOA_SEC
            )
            if has_explicit_break:
                explicit_breaks_count += 1
            if is_unmarked_pause:
                unmarked_pauses.append(
                    {
                        "subject_id": sub_id,
                        "onset_sec": round(t_stim, 3),
                        "soa_sec": round(float(soa_sec), 3),
                        "prev_stim": prev_stim,
                        "curr_stim": curr_stim,
                    }
                )

            if prev_stim is None or has_explicit_break or is_unmarked_pause:
                effective_prev = "Break/Start"
                last_target_idx_in_block = None
                last_target_time_in_block = None
                last_deviant_idx_in_block = None
                last_deviant_time_in_block = None
                consec_freq_count = 0
                block_trial_pos = 0
            else:
                effective_prev = prev_stim
                pooled_trans[prev_stim][curr_stim] += 1
                sub_trans[prev_stim][curr_stim] += 1
                total_valid_transitions += 1

            # Behavioral classification matching pipeline.py / extract_distractor_cr.py
            j_end = stim_idx[k + 1] if k + 1 < len(stim_idx) else len(records)
            resps: List[float] = []
            for j in range(idx_rec + 1, j_end):
                t_j, c_j = records[j]
                if c_j in BREAK_CODES:
                    break
                if c_j == "S  1":
                    rt_sec = round(t_j - t_stim, 6)
                    if rt_sec >= 0.0:
                        resps.append(rt_sec)

            if code == "S  5":
                beh_class = "Frequent_FA" if any(r <= rt_max for r in resps) else "Frequent_CR"
            elif code == "S  6":
                if resps and (rt_min <= resps[0] <= rt_max):
                    beh_class = "Target_Hit"
                elif resps and resps[0] < rt_min:
                    beh_class = "Target_Anticipation"
                else:
                    beh_class = "Target_Miss"
            else:
                beh_class = "Distractor_FA" if any(r <= rt_max for r in resps) else "Distractor_CR"

            sample_0based = max(0, int(round(t_stim * sfreq)) - 1)
            trial_uid = f"{sub_id}_{sample_0based}"

            tti_target_trials = (
                int(block_trial_pos - last_target_idx_in_block)
                if last_target_idx_in_block is not None
                else None
            )
            tti_target_sec = (
                float(t_stim - last_target_time_in_block)
                if last_target_time_in_block is not None
                else None
            )
            tti_deviant_trials = (
                int(block_trial_pos - last_deviant_idx_in_block)
                if last_deviant_idx_in_block is not None
                else None
            )
            tti_deviant_sec = (
                float(t_stim - last_deviant_time_in_block)
                if last_deviant_time_in_block is not None
                else None
            )

            trial_rows.append(
                {
                    "trial_uid": trial_uid,
                    "subject_id": sub_id,
                    "onset_sec": float(t_stim),
                    "stim_type": curr_stim,
                    "beh_class": beh_class,
                    "prev_stim": effective_prev,
                    "soa_sec": soa_sec if not (has_explicit_break or is_unmarked_pause) else np.nan,
                    "consec_prev_frequent": int(consec_freq_count),
                    "tti_target_trials": tti_target_trials,
                    "tti_target_sec": tti_target_sec,
                    "tti_deviant_trials": tti_deviant_trials,
                    "tti_deviant_sec": tti_deviant_sec,
                }
            )

            # Update state AFTER recording current trial
            if curr_stim == "Target":
                last_target_idx_in_block = block_trial_pos
                last_target_time_in_block = t_stim
                last_deviant_idx_in_block = block_trial_pos
                last_deviant_time_in_block = t_stim
                consec_freq_count = 0
            elif curr_stim == "Distractor":
                last_deviant_idx_in_block = block_trial_pos
                last_deviant_time_in_block = t_stim
                consec_freq_count = 0
            else:
                consec_freq_count += 1

            prev_stim = curr_stim
            prev_stim_time = t_stim
            block_trial_pos += 1

        # Per-subject transition probabilities
        t_tot = sum(sub_trans["Target"].values())
        d_tot = sum(sub_trans["Distractor"].values())
        f_tot = sum(sub_trans["Frequent"].values())
        per_sub_trans_probs["P(Target|Target)"].append(sub_trans["Target"]["Target"] / t_tot if t_tot else np.nan)
        per_sub_trans_probs["P(Target|Distractor)"].append(sub_trans["Distractor"]["Target"] / d_tot if d_tot else np.nan)
        per_sub_trans_probs["P(Target|Frequent)"].append(sub_trans["Frequent"]["Target"] / f_tot if f_tot else np.nan)
        per_sub_trans_probs["P(Distractor|Target)"].append(sub_trans["Target"]["Distractor"] / t_tot if t_tot else np.nan)

    df_seq = pd.DataFrame(trial_rows)

    # Pooled transition probability matrix
    pooled_probs: Dict[str, Dict[str, float]] = {}
    for p in stim_classes:
        denom = sum(pooled_trans[p].values())
        pooled_probs[p] = {c: (pooled_trans[p][c] / denom if denom > 0 else 0.0) for c in stim_classes}

    p_tgt_given_tgt = pooled_probs["Target"]["Target"]
    p_dist_given_tgt = pooled_probs["Target"]["Distractor"]
    p_tgt_given_dist = pooled_probs["Distractor"]["Target"]
    p_tgt_given_freq = pooled_probs["Frequent"]["Target"]

    # TTI distribution for Frequent_CR, Target_Hit, Distractor_CR (trial-level + 39-subject means)
    tti_summary: Dict[str, Any] = {}
    per_sub_tti: Dict[str, Dict[str, List[float]]] = {}
    for bcls in ("Frequent_CR", "Target_Hit", "Distractor_CR"):
        sub_df = df_seq[df_seq["beh_class"] == bcls]
        prev_counts = sub_df["prev_stim"].value_counts().to_dict()
        tti_summary[bcls] = {
            "n_trials": int(len(sub_df)),
            "prev_stim_counts": {str(k): int(v) for k, v in prev_counts.items()},
            "prev_stim_pct": {
                str(k): float(v / max(len(sub_df), 1) * 100.0) for k, v in prev_counts.items()
            },
            "trial_level": {
                "tti_target_trials": _summary_stats(sub_df["tti_target_trials"].dropna()),
                "tti_target_sec": _summary_stats(sub_df["tti_target_sec"].dropna()),
                "tti_deviant_trials": _summary_stats(sub_df["tti_deviant_trials"].dropna()),
                "tti_deviant_sec": _summary_stats(sub_df["tti_deviant_sec"].dropna()),
            },
        }
        per_sub_tti[bcls] = {}
        for metric in ("tti_target_trials", "tti_target_sec", "tti_deviant_trials", "tti_deviant_sec"):
            sub_means = [
                float(sub_df.loc[sub_df["subject_id"] == s, metric].dropna().mean())
                for s in clean_subjects
            ]
            per_sub_tti[bcls][metric] = sub_means
            tti_summary[bcls][f"per_subject_{metric}"] = _summary_stats(sub_means)

    tti_comparisons = {
        "target_hit_vs_frequent_cr": {
            m: _paired_stats(per_sub_tti["Target_Hit"][m], per_sub_tti["Frequent_CR"][m])
            for m in ("tti_target_trials", "tti_target_sec", "tti_deviant_trials", "tti_deviant_sec")
        },
        "distractor_cr_vs_frequent_cr": {
            m: _paired_stats(per_sub_tti["Distractor_CR"][m], per_sub_tti["Frequent_CR"][m])
            for m in ("tti_target_trials", "tti_target_sec", "tti_deviant_trials", "tti_deviant_sec")
        },
    }

    p_tgt_tgt_zero = bool(pooled_trans["Target"]["Target"] == 0)
    unequal_history = bool(
        abs(p_tgt_given_freq - p_tgt_given_tgt) > 0.05
        or abs(p_tgt_given_dist - p_tgt_given_tgt) > 0.05
    )

    result = {
        "n_subjects": len(clean_subjects),
        "total_raw_stimuli": int(total_raw_stimuli),
        "total_valid_transitions": int(total_valid_transitions),
        "explicit_break_transitions": int(explicit_breaks_count),
        "unmarked_pauses_soa_gt_2_5s": {
            "threshold_sec": UNMARKED_PAUSE_SOA_SEC,
            "count": len(unmarked_pauses),
            "events": unmarked_pauses,
        },
        "pooled_transition_counts": pooled_trans,
        "pooled_transition_probs": pooled_probs,
        "key_transition_probs": {
            "P(Target|Target)": {
                "pooled": float(p_tgt_given_tgt),
                "per_subject": _summary_stats(per_sub_trans_probs["P(Target|Target)"]),
            },
            "P(Target|Distractor)": {
                "pooled": float(p_tgt_given_dist),
                "per_subject": _summary_stats(per_sub_trans_probs["P(Target|Distractor)"]),
            },
            "P(Target|Frequent)": {
                "pooled": float(p_tgt_given_freq),
                "per_subject": _summary_stats(per_sub_trans_probs["P(Target|Frequent)"]),
            },
            "P(Distractor|Target)": {
                "pooled": float(p_dist_given_tgt),
                "per_subject": _summary_stats(per_sub_trans_probs["P(Distractor|Target)"]),
            },
        },
        "forbids_back_to_back_targets": p_tgt_tgt_zero,
        "creates_unequal_trial_histories": unequal_history,
        "tti_by_behavioral_class": tti_summary,
        "tti_paired_comparisons_39sub": tti_comparisons,
    }
    print(
        f"  [Check 1] P(T|T)={p_tgt_given_tgt:.4f}, P(T|D)={p_tgt_given_dist:.4f}, "
        f"P(T|F)={p_tgt_given_freq:.4f}, P(D|T)={p_dist_given_tgt:.4f} | "
        f"Unmarked pauses (>2.5s): {len(unmarked_pauses)}"
    )
    return result, df_seq


# ==============================================================================
# CHECK 2: PRE-STIMULUS [-200, 0] MS CNV SLOPE & UNBASELINED OFFSET CHECK
# ==============================================================================
def _compute_prestim_features_uv(
    x_uv: np.ndarray,
    times_sec: np.ndarray,
    ch_indices: Dict[str, int],
) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute pre-stimulus slope (uV/s), shift (uV), and mean (uV) for target channels."""
    t_ms = times_sec * 1000.0
    base_mask = t_ms <= 0.0 + 1e-6  # indices 0..50 (-200 to 0 ms inclusive, matching MNE baseline)
    early_mask = (t_ms >= -200.0 - 1e-6) & (t_ms < -100.0 - 1e-6)  # -200 to -104 ms (25 samples)
    late_mask = (t_ms >= -100.0 - 1e-6) & (t_ms <= 0.0 + 1e-6)  # -100 to 0 ms (26 samples)

    t_base = times_sec[base_mask]
    dt = t_base - np.mean(t_base)
    denom = float(np.sum(dt ** 2))

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for ch_name, ch_idx in ch_indices.items():
        sig = x_uv[:, ch_idx, :].astype(np.float64)
        seg = sig[:, base_mask]
        slope_uv_s = np.sum(seg * dt[None, :], axis=1) / denom
        mean_uv = np.mean(seg, axis=1)
        shift_uv = np.mean(sig[:, late_mask], axis=1) - np.mean(sig[:, early_mask], axis=1)
        out[ch_name] = {
            "slope_uv_s": slope_uv_s,
            "shift_uv": shift_uv,
            "mean_uv": mean_uv,
        }
    return out


def _reproduce_unbaselined_subject_uv(
    vhdr_path: Path,
    sub_id: str,
    target_uids: Sequence[str],
    x_clean_sub_uv: np.ndarray,
) -> np.ndarray:
    """Reproduce exact V2.5 post-ICA continuous raw and epoch with `baseline=None`."""
    silent_logger = logging.getLogger("cnv_unbaselined_silent")
    silent_logger.handlers.clear()
    silent_logger.addHandler(logging.NullHandler())

    cfg = PIPELINE_CONFIG
    events_tsv_path = _locate_events_tsv(vhdr_path, sub_id)

    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)
    orig_sfreq = float(raw.info["sfreq"])
    boundary_onsets_sec = normalize_boundary_annotations(raw, silent_logger, sub_id)

    ev_df = pd.read_csv(events_tsv_path, sep="\t")
    stim_mask = ev_df["event_type"].astype(str).isin(["S  5", "S  6", "S  7"])
    stim_onsets = ev_df.loc[stim_mask, "onset"].astype(float)
    pad_sec = float(cfg.get("CROP_PAD_SEC", 5.0))
    crop_tmin = max(0.0, float(stim_onsets.min()) - pad_sec)
    crop_tmax = min(float(raw.times[-1]), float(stim_onsets.max()) + pad_sec)
    raw.crop(tmin=crop_tmin, tmax=crop_tmax)

    no_pos_chs = setup_channel_montage(
        raw,
        vhdr_path,
        cfg["CHANNEL_ALIASES"],
        silent_logger,
        montage_name=cfg.get("MONTAGE", "colin27_1005"),
    )
    raw.reorder_channels(list(CANONICAL_127_CHANNELS))

    detect_and_handle_bad_channels(
        raw, cfg["BAD_CHANNELS"], silent_logger, sub_id, no_position_chs=no_pos_chs
    )
    if cfg["BAD_CHANNELS"].get("interpolate", True) and len(raw.info["bads"]) > 0:
        raw.interpolate_bads(reset_bads=True, verbose=False)

    beh_cfg = cfg["BEHAVIOR"]
    events_1000hz, df_events_meta = extract_behaviorally_clean_events(
        events_tsv_path=events_tsv_path,
        sub_id=sub_id,
        vmrk_boundary_sec=boundary_onsets_sec,
        sfreq=orig_sfreq,
        rt_min=float(beh_cfg["rt_min_sec"]),
        rt_max=float(beh_cfg["rt_max_sec"]),
        rt_fast_ms=float(beh_cfg["rt_fast_ms"]),
        rt_slow_ms=float(beh_cfg["rt_slow_ms"]),
    )

    resample_freq = float(cfg["RESAMPLE_FREQ"])
    if orig_sfreq != resample_freq:
        raw, events_res = raw.resample(resample_freq, events=events_1000hz, verbose=False)
    else:
        events_res = events_1000hz.copy()

    filter_cfg = cfg["FILTER"]
    if filter_cfg.get("use_notch", True):
        raw.notch_filter(
            freqs=filter_cfg["notch_freq"],
            picks="eeg",
            method="fir",
            phase="zero",
            verbose=False,
        )
    raw.filter(
        l_freq=filter_cfg["l_freq"],
        h_freq=filter_cfg["h_freq"],
        picks="eeg",
        method="fir",
        phase="zero",
        verbose=False,
    )
    raw.set_eeg_reference(ref_channels=cfg["REFERENCE"], projection=False, verbose=False)
    raw.reorder_channels(list(CANONICAL_127_CHANNELS))

    ica_cfg = cfg["ICA"]
    raw_for_ica = raw.copy().filter(
        l_freq=ica_cfg["high_pass"], h_freq=None, picks="eeg", verbose=False
    )
    data_rank = int(mne.compute_rank(raw_for_ica, rank="info")["eeg"])
    fit_n_comp = min(int(ica_cfg["n_components"]), data_rank)
    ica = mne.preprocessing.ICA(
        n_components=fit_n_comp,
        method=ica_cfg["method"],
        random_state=ica_cfg["random_state"],
        max_iter="auto",
        verbose=False,
    )
    ica.fit(raw_for_ica, reject_by_annotation=True, verbose=False)
    avail_eog = [ch for ch in ica_cfg["eog_channels"] if ch in raw.ch_names]
    eog_inds: List[int] = []
    if avail_eog:
        found_inds, _ = ica.find_bads_eog(
            raw, ch_name=avail_eog, threshold=ica_cfg["threshold"], verbose=False
        )
        eog_inds = sorted(set(int(ic) for ic in found_inds))
    ica.exclude = eog_inds
    ica.apply(raw, verbose=False)
    raw.reorder_channels(list(CANONICAL_127_CHANNELS))

    epoch_cfg = cfg["EPOCHS"]
    epochs_nobase = mne.Epochs(
        raw,
        events=events_res,
        event_id={"Frequent": 1, "Target": 2},
        tmin=epoch_cfg["tmin"],
        tmax=epoch_cfg["tmax"],
        baseline=None,
        reject=None,
        reject_by_annotation=True,
        metadata=df_events_meta.copy(),
        preload=True,
        verbose=False,
    )
    meta_sub = epochs_nobase.metadata.reset_index(drop=True)
    uid_to_pos = {str(u): idx for idx, u in enumerate(meta_sub["trial_uid"].astype(str))}
    missing_uids = [u for u in target_uids if u not in uid_to_pos]
    if missing_uids:
        raise RuntimeError(f"[{sub_id}] Missing {len(missing_uids)} clean UIDs in unbaselined epochs!")

    sel_pos = [uid_to_pos[u] for u in target_uids]
    x_unbase_uv = (epochs_nobase.get_data(copy=True)[sel_pos] * 1e6).astype(np.float64)

    # Parity check against X_clean.npy after applying [-200, 0] ms baseline subtraction
    x_rebased_uv = x_unbase_uv - np.mean(x_unbase_uv[:, :, :51], axis=2, keepdims=True)
    max_diff_uv = float(np.max(np.abs(x_rebased_uv - x_clean_sub_uv.astype(np.float64))))
    if max_diff_uv > 5e-3:
        raise RuntimeError(
            f"[{sub_id}] Unbaselined reproduction diverged from X_clean.npy: max_diff={max_diff_uv:.6f} uV"
        )
    return x_unbase_uv


def run_cnv_slope_and_unbaselined_audit(
    data_dir: Path,
    clean_subjects: Sequence[str],
    vhdr_map: Dict[str, Path],
    df_seq: pd.DataFrame,
) -> Dict[str, Any]:
    print("[Check 2] Running Pre-stimulus [-200, 0] ms CNV Slope (39 subs) & Unbaselined (10 subs)...")
    X_clean = np.load(data_dir / "X_clean.npy", mmap_mode="r")
    y = np.load(data_dir / "y.npy")
    meta = pd.read_csv(data_dir / "metadata.csv")
    times = np.load(data_dir / "times.npy").astype(np.float64)
    with open(data_dir / "channel_names.json", "r", encoding="utf-8") as f:
        ch_names = json.load(f)

    ch_idx = {ch: ch_names.index(ch) for ch in AUDIT_CHANNELS}

    # Join seq info onto metadata (verify 100% trial_uid alignment)
    seq_lookup = df_seq.set_index("trial_uid")
    meta_uids = meta["trial_uid"].astype(str).tolist()
    missing = [u for u in meta_uids if u not in seq_lookup.index]
    if missing:
        raise RuntimeError(f"{len(missing)} metadata trial_uids missing from raw sequence audit!")

    # (a) 39-subject baseline-corrected slope & late-minus-early shift
    per_sub_clean_39: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        ch: {
            "target_slope": [],
            "freq_slope": [],
            "target_shift": [],
            "freq_shift": [],
        }
        for ch in AUDIT_CHANNELS
    }
    sub_col = meta["subject_id"].astype(str).to_numpy()

    for sub_id in clean_subjects:
        s_mask = sub_col == sub_id
        x_sub_uv = X_clean[s_mask].astype(np.float64) * 1e6
        y_sub = y[s_mask]
        feats = _compute_prestim_features_uv(x_sub_uv, times, ch_idx)
        t_mask = y_sub == 1
        f_mask = y_sub == 0
        for ch in AUDIT_CHANNELS:
            per_sub_clean_39[ch]["target_slope"].append(float(np.mean(feats[ch]["slope_uv_s"][t_mask])))
            per_sub_clean_39[ch]["freq_slope"].append(float(np.mean(feats[ch]["slope_uv_s"][f_mask])))
            per_sub_clean_39[ch]["target_shift"].append(float(np.mean(feats[ch]["shift_uv"][t_mask])))
            per_sub_clean_39[ch]["freq_shift"].append(float(np.mean(feats[ch]["shift_uv"][f_mask])))

    clean_39_report: Dict[str, Any] = {}
    for ch in AUDIT_CHANNELS:
        ts = per_sub_clean_39[ch]["target_slope"]
        fs = per_sub_clean_39[ch]["freq_slope"]
        tsh = per_sub_clean_39[ch]["target_shift"]
        fsh = per_sub_clean_39[ch]["freq_shift"]
        clean_39_report[ch] = {
            "linear_slope_uv_per_sec": {
                "target_hit": _summary_stats(ts),
                "frequent_cr": _summary_stats(fs),
                "paired_target_vs_freq": _paired_stats(ts, fs),
            },
            "late_minus_early_shift_uv": {
                "target_hit": _summary_stats(tsh),
                "frequent_cr": _summary_stats(fsh),
                "paired_target_vs_freq": _paired_stats(tsh, fsh),
            },
        }

    # (b) 10-subject unbaselined (baseline=None) check
    p300_mask = (times * 1000.0 >= 300.0 - 1e-6) & (times * 1000.0 <= 600.0 + 1e-6)
    per_sub_unbase: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        ch: {
            "tgt_mean": [],
            "freq_mean": [],
            "tgt_slope": [],
            "freq_slope": [],
            "freq_post_tgt_mean": [],
            "freq_after_2plus_freq_mean": [],
            "freq_post_tgt_slope": [],
            "freq_after_2plus_freq_slope": [],
        }
        for ch in AUDIT_CHANNELS
    }
    p300_peak_unbase: Dict[str, List[float]] = {"Pz": [], "Cz": []}
    p300_peak_baselined: Dict[str, List[float]] = {"Pz": [], "Cz": []}
    parity_max_diff_uv: Dict[str, float] = {}

    for sub_id in UNBASELINED_10_SUBJECTS:
        s_mask = sub_col == sub_id
        sub_uids = meta.loc[s_mask, "trial_uid"].astype(str).tolist()
        y_sub = y[s_mask]
        x_clean_sub_uv = X_clean[s_mask].astype(np.float64) * 1e6

        x_unbase_uv = _reproduce_unbaselined_subject_uv(
            vhdr_map[sub_id], sub_id, sub_uids, x_clean_sub_uv
        )
        x_rebased_uv = x_unbase_uv - np.mean(x_unbase_uv[:, :, :51], axis=2, keepdims=True)
        parity_max_diff_uv[sub_id] = float(np.max(np.abs(x_rebased_uv - x_clean_sub_uv)))

        feats = _compute_prestim_features_uv(x_unbase_uv, times, ch_idx)
        sub_seq = seq_lookup.loc[sub_uids]
        prev_arr = sub_seq["prev_stim"].astype(str).to_numpy()
        consec_freq_arr = sub_seq["consec_prev_frequent"].to_numpy(dtype=np.int64)

        t_mask = y_sub == 1
        f_mask = y_sub == 0
        f_post_tgt_mask = f_mask & (prev_arr == "Target")
        f_after_2freq_mask = f_mask & (prev_arr == "Frequent") & (consec_freq_arr >= 2)

        for ch in AUDIT_CHANNELS:
            per_sub_unbase[ch]["tgt_mean"].append(float(np.mean(feats[ch]["mean_uv"][t_mask])))
            per_sub_unbase[ch]["freq_mean"].append(float(np.mean(feats[ch]["mean_uv"][f_mask])))
            per_sub_unbase[ch]["tgt_slope"].append(float(np.mean(feats[ch]["slope_uv_s"][t_mask])))
            per_sub_unbase[ch]["freq_slope"].append(float(np.mean(feats[ch]["slope_uv_s"][f_mask])))
            per_sub_unbase[ch]["freq_post_tgt_mean"].append(
                float(np.mean(feats[ch]["mean_uv"][f_post_tgt_mask]))
                if np.any(f_post_tgt_mask)
                else np.nan
            )
            per_sub_unbase[ch]["freq_after_2plus_freq_mean"].append(
                float(np.mean(feats[ch]["mean_uv"][f_after_2freq_mask]))
                if np.any(f_after_2freq_mask)
                else np.nan
            )
            per_sub_unbase[ch]["freq_post_tgt_slope"].append(
                float(np.mean(feats[ch]["slope_uv_s"][f_post_tgt_mask]))
                if np.any(f_post_tgt_mask)
                else np.nan
            )
            per_sub_unbase[ch]["freq_after_2plus_freq_slope"].append(
                float(np.mean(feats[ch]["slope_uv_s"][f_after_2freq_mask]))
                if np.any(f_after_2freq_mask)
                else np.nan
            )

        for ch in ("Pz", "Cz"):
            c_idx = ch_idx[ch]
            erp_diff_unbase = np.mean(x_unbase_uv[t_mask, c_idx, :], axis=0) - np.mean(
                x_unbase_uv[f_mask, c_idx, :], axis=0
            )
            erp_diff_base = np.mean(x_clean_sub_uv[t_mask, c_idx, :], axis=0) - np.mean(
                x_clean_sub_uv[f_mask, c_idx, :], axis=0
            )
            p300_peak_unbase[ch].append(float(np.max(erp_diff_unbase[p300_mask])))
            p300_peak_baselined[ch].append(float(np.max(erp_diff_base[p300_mask])))

        print(
            f"  [Unbaselined] {sub_id}: parity_err={parity_max_diff_uv[sub_id]:.2e} uV | "
            f"Pz base T-F={per_sub_unbase['Pz']['tgt_mean'][-1] - per_sub_unbase['Pz']['freq_mean'][-1]:+.3f} uV | "
            f"Pz P300 peak={p300_peak_baselined['Pz'][-1]:.2f} uV"
        )

    unbase_report: Dict[str, Any] = {}
    pz_peak_mean_base = float(np.mean(p300_peak_baselined["Pz"]))
    cz_peak_mean_base = float(np.mean(p300_peak_baselined["Cz"]))

    for ch in AUDIT_CHANNELS:
        d = per_sub_unbase[ch]
        tf_pair = _paired_stats(d["tgt_mean"], d["freq_mean"])
        ff_pair = _paired_stats(d["freq_post_tgt_mean"], d["freq_after_2plus_freq_mean"])
        abs_tf_diff = abs(tf_pair["mean_diff"]) if tf_pair["mean_diff"] is not None else 0.0
        abs_ff_diff = abs(ff_pair["mean_diff"]) if ff_pair["mean_diff"] is not None else 0.0

        unbase_report[ch] = {
            "raw_mean_uv": {
                "target_hit": _summary_stats(d["tgt_mean"]),
                "frequent_cr": _summary_stats(d["freq_mean"]),
                "paired_target_vs_freq": tf_pair,
                "pct_of_pz_p300_peak": float(abs_tf_diff / max(pz_peak_mean_base, 1e-12) * 100.0),
                "freq_post_target": _summary_stats(d["freq_post_tgt_mean"]),
                "freq_after_2plus_frequent": _summary_stats(d["freq_after_2plus_freq_mean"]),
                "paired_freq_post_tgt_vs_2plus_freq": ff_pair,
                "seq_offset_pct_of_pz_p300_peak": float(
                    abs_ff_diff / max(pz_peak_mean_base, 1e-12) * 100.0
                ),
            },
            "slope_uv_per_sec": {
                "target_hit": _summary_stats(d["tgt_slope"]),
                "frequent_cr": _summary_stats(d["freq_slope"]),
                "paired_target_vs_freq": _paired_stats(d["tgt_slope"], d["freq_slope"]),
                "freq_post_target": _summary_stats(d["freq_post_tgt_slope"]),
                "freq_after_2plus_frequent": _summary_stats(d["freq_after_2plus_freq_slope"]),
                "paired_freq_post_tgt_vs_2plus_freq": _paired_stats(
                    d["freq_post_tgt_slope"], d["freq_after_2plus_freq_slope"]
                ),
            },
        }

    return {
        "n_subjects_baselined": len(clean_subjects),
        "baselined_39sub": clean_39_report,
        "unbaselined_10sub": {
            "subjects": list(UNBASELINED_10_SUBJECTS),
            "parity_max_diff_vs_X_clean_uv": parity_max_diff_uv,
            "p300_peak_amplitude_uv": {
                "Pz_baselined": _summary_stats(p300_peak_baselined["Pz"]),
                "Pz_unbaselined": _summary_stats(p300_peak_unbase["Pz"]),
                "Cz_baselined": _summary_stats(p300_peak_baselined["Cz"]),
                "Cz_unbaselined": _summary_stats(p300_peak_unbase["Cz"]),
                "Pz_mean_baselined_uv": pz_peak_mean_base,
                "Cz_mean_baselined_uv": cz_peak_mean_base,
            },
            "channels": unbase_report,
        },
    }


# ==============================================================================
# CHECK 3: ZERO-COST CARRYOVER CONTROL ON 39-FOLD LOSO PREDICTIONS
# ==============================================================================
def run_carryover_control(
    pred_csv: Path,
    clean_subjects: Sequence[str],
    df_seq: pd.DataFrame,
) -> Dict[str, Any]:
    print("[Check 3] Running Zero-Cost Carryover Control on 39-fold LOSO predictions...")
    df_pred = pd.read_csv(pred_csv)
    if len(df_pred) != 20886:
        raise ValueError(f"Expected 20886 LOSO prediction rows, got {len(df_pred)}")

    seq_cols = df_seq[["trial_uid", "prev_stim", "consec_prev_frequent", "tti_target_trials", "tti_deviant_trials"]].copy()
    merged = df_pred.merge(seq_cols, on="trial_uid", how="left", validate="one_to_one")
    if merged["prev_stim"].isna().any():
        n_miss = int(merged["prev_stim"].isna().sum())
        raise RuntimeError(f"Failed to map {n_miss} LOSO prediction trials to raw *_events.tsv!")

    subsets = {
        "full_loso": np.ones(len(merged), dtype=bool),
        "carryover_clean_excl_post_deviant_freq": ~(
            (merged["y_true"] == 0) & (merged["prev_stim"].isin(["Target", "Distractor"]))
        ),
        "strict_history_matched_prev_frequent": (merged["prev_stim"] == "Frequent").to_numpy(),
    }

    metrics_keys = ("roc_auc", "pr_auc", "balanced_accuracy", "f1_target", "sensitivity", "specificity")
    per_sub_metrics: Dict[str, Dict[str, List[float]]] = {
        sname: {m: [] for m in metrics_keys} for sname in subsets
    }
    subset_counts: Dict[str, Dict[str, int]] = {}

    for sname, mask in subsets.items():
        sub_df = merged.loc[mask]
        subset_counts[sname] = {
            "total_trials": int(len(sub_df)),
            "n_target": int((sub_df["y_true"] == 1).sum()),
            "n_frequent": int((sub_df["y_true"] == 0).sum()),
        }
        for sub_id in clean_subjects:
            sdf = sub_df[sub_df["subject_id"] == sub_id]
            thr = float(sdf["threshold"].iloc[0])
            m = compute_binary_metrics(
                sdf["y_true"].to_numpy(dtype=np.int64),
                sdf["y_prob"].to_numpy(dtype=np.float64),
                threshold=thr,
            )
            for mk in metrics_keys:
                per_sub_metrics[sname][mk].append(float(m[mk]))

    out: Dict[str, Any] = {
        "n_subjects": len(clean_subjects),
        "prev_stim_breakdown_in_loso": {
            "Target": {str(k): int(v) for k, v in merged.loc[merged["y_true"] == 1, "prev_stim"].value_counts().items()},
            "Frequent": {str(k): int(v) for k, v in merged.loc[merged["y_true"] == 0, "prev_stim"].value_counts().items()},
        },
        "subset_counts": subset_counts,
        "summary": {},
        "comparisons_vs_full_loso": {},
    }
    for sname in subsets:
        out["summary"][sname] = {
            mk: _summary_stats(per_sub_metrics[sname][mk]) for mk in metrics_keys
        }
    for sname in ("carryover_clean_excl_post_deviant_freq", "strict_history_matched_prev_frequent"):
        out["comparisons_vs_full_loso"][sname] = {
            mk: _paired_stats(per_sub_metrics[sname][mk], per_sub_metrics["full_loso"][mk])
            for mk in metrics_keys
        }

    for sname in subsets:
        s = out["summary"][sname]
        print(
            f"  [Carryover] {sname}: N={subset_counts[sname]['total_trials']} "
            f"(T={subset_counts[sname]['n_target']}, F={subset_counts[sname]['n_frequent']}) | "
            f"ROC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
            f"PR={s['pr_auc']['mean']:.4f}±{s['pr_auc']['std']:.4f} | "
            f"bAcc={s['balanced_accuracy']['mean']:.4f}"
        )
    return out


# ==============================================================================
# CHECK 4: BASELINE-ONLY NEGATIVE CONTROL (B3, [-200, 0) MS, CS5 5-FOLD)
# ==============================================================================
def _train_atcnet_masked_postzero(
    X: np.ndarray,
    y: np.ndarray,
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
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
    """Train P300-ATCNet on full (127, 251) with t >= 0 ms ([:, :, 50:]) zeroed AFTER scaling."""
    t0 = time.perf_counter()
    set_seed(seed)

    tr_idx = np.asarray(train_idx, dtype=np.int64)
    va_idx = np.asarray(val_idx, dtype=np.int64)
    te_idx = np.asarray(test_idx, dtype=np.int64)
    y_train = np.asarray(y[tr_idx], dtype=np.int64)
    y_val = np.asarray(y[va_idx], dtype=np.int64)
    y_test = np.asarray(y[te_idx], dtype=np.int64)

    scaler = ChannelStandardScaler()
    X_tr_s = scaler.fit_transform(X[tr_idx])
    X_va_s = scaler.transform(X[va_idx])
    X_te_s = scaler.transform(X[te_idx])

    # Zero out t >= 0 ms AFTER train-only scaling so (0 - mean)/std leak is impossible
    X_tr_s[:, :, 50:] = 0.0
    X_va_s[:, :, 50:] = 0.0
    X_te_s[:, :, 50:] = 0.0

    X_train_t = torch.from_numpy(np.ascontiguousarray(X_tr_s, dtype=np.float32)).to(device)
    X_val_t = torch.from_numpy(np.ascontiguousarray(X_va_s, dtype=np.float32)).to(device)
    X_test_t = torch.from_numpy(np.ascontiguousarray(X_te_s, dtype=np.float32)).to(device)
    y_train_t = torch.from_numpy(np.ascontiguousarray(y_train, dtype=np.float32)).unsqueeze(1).to(device)

    model, _ = build_model("p300_atcnet", ATCNET_MODEL_KWARGS)
    model.to(device)

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    pos_weight = torch.tensor([float(n_neg / max(n_pos, 1))], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    n_train = int(tr_idx.size)
    drop_last = n_train > batch_size and (n_train % batch_size == 1)
    best_val_metric = -float("inf")
    best_epoch = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0

    try:
        for epoch in range(1, epochs + 1):
            model.train()
            g_gpu = torch.Generator(device=device)
            g_gpu.manual_seed(int(seed) + int(epoch))
            perm = torch.randperm(n_train, device=device, generator=g_gpu)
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

            p_val_ep = _predict_probabilities_tensor(model, X_val_t, max(batch_size, 64))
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
        p_val_best = _predict_probabilities_tensor(model, X_val_t, max(batch_size, 64))
        thr = find_optimal_threshold(y_val, p_val_best, metric="balanced_accuracy")
        p_test = _predict_probabilities_tensor(model, X_test_t, max(batch_size, 64))
        test_m = compute_binary_metrics(y_test, p_test, threshold=thr)
    finally:
        del X_train_t, X_val_t, X_test_t, y_train_t
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "fold": int(fold_idx),
        "best_epoch": best_epoch,
        "best_val_roc_auc": best_val_metric,
        "train_time_sec": round(time.perf_counter() - t0, 2),
        **test_m,
    }


def _extract_prestim_engineered_features(X_pre: np.ndarray, times_pre_sec: np.ndarray) -> np.ndarray:
    """Extract (N, 127 * 4) = [mean, std, slope, late_minus_early] from [-200, 0) ms."""
    x_uv = X_pre.astype(np.float64) * 1e6
    dt = times_pre_sec - np.mean(times_pre_sec)
    denom = float(np.sum(dt ** 2))

    mean_f = np.mean(x_uv, axis=2)
    std_f = np.std(x_uv, axis=2)
    slope_f = np.sum(x_uv * dt[None, None, :], axis=2) / denom
    # [-200, -100) vs [-100, 0) -> 25 and 25 samples
    shift_f = np.mean(x_uv[:, :, 25:], axis=2) - np.mean(x_uv[:, :, :25], axis=2)
    return np.concatenate([mean_f, std_f, slope_f, shift_f], axis=1)


def run_baseline_only_negative_control(data_dir: Path, device: torch.device) -> Dict[str, Any]:
    print("[Check 4 / B3] Running Baseline-Only [-200, 0) ms Negative Control on CS5...")
    bundle = load_eeg_dataset(data_dir=data_dir, data_variant="clean")
    cs5_folds = get_protocol_folds(bundle.splits, protocol="cross_subject_5fold")
    times = np.load(data_dir / "times.npy").astype(np.float64)
    times_pre = times[:50]  # -0.200 to -0.004 s (50 samples)

    X_pre_flat = (bundle.X[:, :, :50].astype(np.float64) * 1e6).reshape(len(bundle.y), -1)
    X_pre_eng = _extract_prestim_engineered_features(bundle.X[:, :, :50], times_pre)

    atcnet_folds: List[Dict[str, Any]] = []
    probe_results: Dict[str, List[Dict[str, Any]]] = {
        "logreg_flat_6350": [],
        "lda_flat_6350": [],
        "logreg_eng_508": [],
        "lda_eng_508": [],
    }

    for spec in cs5_folds:
        fold_idx = int(spec["fold"])
        tr_idx = np.asarray(spec["train_idx"], dtype=np.int64)
        va_idx = np.asarray(spec["val_idx"], dtype=np.int64)
        te_idx = np.asarray(spec["test_idx"], dtype=np.int64)
        y_tr = bundle.y[tr_idx]
        y_va = bundle.y[va_idx]
        y_te = bundle.y[te_idx]

        # (a) P300-ATCNet on (127, 251) with post-scaling zeroing [:, :, 50:] = 0.0
        atc_res = _train_atcnet_masked_postzero(
            bundle.X, bundle.y, tr_idx, va_idx, te_idx, fold_idx=fold_idx, device=device
        )
        atcnet_folds.append(atc_res)
        print(
            f"  [B3 ATCNet] fold{fold_idx}: ROC={atc_res['roc_auc']:.4f} | "
            f"PR={atc_res['pr_auc']:.4f} | bAcc={atc_res['balanced_accuracy']:.4f} | "
            f"ep={atc_res['best_epoch']}"
        )

        # (b) Linear probes on raw [-200, 0) ms slice (fit StandardScaler on train_idx ONLY)
        for feat_tag, X_feat, c_reg in (
            ("flat_6350", X_pre_flat, 0.01),
            ("eng_508", X_pre_eng, 0.1),
        ):
            sc = StandardScaler()
            X_tr_f = sc.fit_transform(X_feat[tr_idx])
            X_va_f = sc.transform(X_feat[va_idx])
            X_te_f = sc.transform(X_feat[te_idx])

            lr_clf = LogisticRegression(
                C=c_reg, class_weight="balanced", max_iter=1000, random_state=42
            )
            lr_clf.fit(X_tr_f, y_tr)
            p_va_lr = lr_clf.predict_proba(X_va_f)[:, 1]
            thr_lr = find_optimal_threshold(y_va, p_va_lr, metric="balanced_accuracy")
            p_te_lr = lr_clf.predict_proba(X_te_f)[:, 1]
            m_lr = compute_binary_metrics(y_te, p_te_lr, threshold=thr_lr)
            probe_results[f"logreg_{feat_tag}"].append({"fold": fold_idx, **m_lr})

            lda_clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            lda_clf.fit(X_tr_f, y_tr)
            p_va_lda = lda_clf.predict_proba(X_va_f)[:, 1]
            thr_lda = find_optimal_threshold(y_va, p_va_lda, metric="balanced_accuracy")
            p_te_lda = lda_clf.predict_proba(X_te_f)[:, 1]
            m_lda = compute_binary_metrics(y_te, p_te_lda, threshold=thr_lda)
            probe_results[f"lda_{feat_tag}"].append({"fold": fold_idx, **m_lda})

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _summarize_folds(folds: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            m: _summary_stats([f[m] for f in folds])
            for m in ("roc_auc", "pr_auc", "balanced_accuracy", "f1_target", "sensitivity", "specificity")
        }

    atc_sum = _summarize_folds(atcnet_folds)
    probes_out = {
        name: {"per_fold": f_list, "summary": _summarize_folds(f_list)}
        for name, f_list in probe_results.items()
    }

    print(
        f"  [B3 Summary] ATCNet: ROC={atc_sum['roc_auc']['mean']:.4f}±{atc_sum['roc_auc']['std']:.4f}, "
        f"PR={atc_sum['pr_auc']['mean']:.4f}±{atc_sum['pr_auc']['std']:.4f}"
    )
    for pname, pval in probes_out.items():
        ps = pval["summary"]
        print(
            f"  [B3 Summary] {pname}: ROC={ps['roc_auc']['mean']:.4f}±{ps['roc_auc']['std']:.4f}, "
            f"PR={ps['pr_auc']['mean']:.4f}±{ps['pr_auc']['std']:.4f}"
        )

    return {
        "protocol": "cross_subject_5fold",
        "window_ms": [-200.0, -4.0],
        "n_prestim_samples": 50,
        "random_pr_baseline": float(np.mean(bundle.y)),
        "p300_atcnet_post_scaling_zeroed": {
            "per_fold": atcnet_folds,
            "summary": atc_sum,
        },
        "linear_probes": probes_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Stage 2 Part 1: CNV & Baseline Audit.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/oddball_data"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--loso-pred-csv",
        type=Path,
        default=Path("results/metrics/dl2/predictions_dl2_loso_p300_atcnet.csv"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/metrics/dl2/defense_toolkit/cnv_baseline_audit.json"),
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    meta = pd.read_csv(args.data_dir / "metadata.csv")
    clean_subjects = sorted(meta["subject_id"].astype(str).unique().tolist(), key=natural_sort_key)
    vhdr_map = _locate_subject_vhdrs(args.raw_dir, clean_subjects)

    check1, df_seq = run_sequence_and_tti_audit(args.raw_dir, clean_subjects, vhdr_map)
    check2 = run_cnv_slope_and_unbaselined_audit(args.data_dir, clean_subjects, vhdr_map, df_seq)
    check3 = run_carryover_control(args.loso_pred_csv, clean_subjects, df_seq)
    check4 = run_baseline_only_negative_control(args.data_dir, device)

    payload = {
        "audit": "Stage2_Part1_CNV_and_Baseline_Audit",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "check1_sequence_and_tti": check1,
        "check2_cnv_slope_and_unbaselined": check2,
        "check3_zero_cost_carryover_control": check3,
        "check4_b3_baseline_only_negative_control": check4,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(payload), f, indent=2, allow_nan=False)
    print(f"[Part 1 Complete] Saved {args.out_json} in {payload['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

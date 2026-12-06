"""Stage 3.5 — Surgical Disentanglement of Pre-Stimulus 0.6738
(Tanner 0.5 Hz Ringing vs. Carryover vs. CNV) + Post-Stimulus-Only baseline=None CS5.

Strictly read-only on all raw/processed tensors, splits, existing checkpoints, and fig1-fig8.
Saves ONLY:
  - results/metrics/dl2/defense_toolkit/cnv_tanner_disentanglement.json
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import signal, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.xai_defense.run_cnv_baseline_audit import (  # noqa: E402
    UNBASELINED_10_SUBJECTS,
    _locate_subject_vhdrs,
    _sanitize_json,
    _summary_stats,
    _train_atcnet_masked_postzero,
    run_sequence_and_tti_audit,
)
from scripts.xai_defense.run_final_controls_cs5 import (  # noqa: E402
    ATCNET_INDEP_KWARGS,
    _compute_oof_39_metrics,
    _get_cs5_clean_reference_oof,
    _paired_stats_with_rrb,
    _train_fold_exact_with_val_probs,
)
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

SFREQ: float = 250.0
TEST1_CHANNELS: Tuple[str, ...] = ("Fz", "Cz", "Pz", "CPz", "C3", "C4")
TEST2_CHANNELS: Tuple[str, ...] = ("Fz", "Cz", "Pz", "CPz")


def _save_json(payload: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(payload), f, indent=2, allow_nan=False)


# ==============================================================================
# TEST 1: DECOMPOSE UNBASELINED B3 (0.6668 / 0.6738) BY CARRYOVER & SPATIAL MAP
# ==============================================================================
def run_test1_decompose_unbaselined_b3(
    X_nobase: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    cs5_folds: List[Dict[str, Any]],
    clean_subjects: Sequence[str],
    channel_names: Sequence[str],
    is_prev_freq: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    print("[Test 1] Decomposing unbaselined B3 [-200, 0) ms by carryover & spatial profile...")
    X_pre_means = np.mean(X_nobase[:, :, :50].astype(np.float64) * 1e6, axis=-1)  # (20886, 127) uV

    folds_1a: List[Dict[str, Any]] = []
    folds_1b: List[Dict[str, Any]] = []
    folds_1c_lr: List[Dict[str, Any]] = []
    folds_1c_atc: List[Dict[str, Any]] = []

    for sp in cs5_folds:
        fold_idx = int(sp["fold"])
        tr_idx = np.asarray(sp["train_idx"], dtype=np.int64)
        va_idx = np.asarray(sp["val_idx"], dtype=np.int64)
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)

        # (1a) All trials (N = 20,886)
        sc_all = StandardScaler()
        X_tr_a = sc_all.fit_transform(X_pre_means[tr_idx])
        X_va_a = sc_all.transform(X_pre_means[va_idx])
        X_te_a = sc_all.transform(X_pre_means[te_idx])

        clf_all = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
        clf_all.fit(X_tr_a, y[tr_idx])
        thr_a = find_optimal_threshold(y[va_idx], clf_all.predict_proba(X_va_a)[:, 1], metric="balanced_accuracy")
        p_te_a = clf_all.predict_proba(X_te_a)[:, 1]
        m_1a = compute_binary_metrics(y[te_idx], p_te_a, threshold=thr_a)
        folds_1a.append({"fold": fold_idx, **m_1a})

        # (1b) Eval-only Carryover-Clean (same clf_all, test filtered to prev_stim == Frequent)
        te_pf_mask = is_prev_freq[te_idx]
        m_1b = compute_binary_metrics(y[te_idx][te_pf_mask], p_te_a[te_pf_mask], threshold=thr_a)
        folds_1b.append({"fold": fold_idx, **m_1b})

        # (1c) Train+Eval Carryover-Clean (Train, Val, Test ALL restricted to prev_stim == Frequent)
        tr_cf = tr_idx[is_prev_freq[tr_idx]]
        va_cf = va_idx[is_prev_freq[va_idx]]
        te_cf = te_idx[is_prev_freq[te_idx]]

        sc_cf = StandardScaler()
        X_tr_c = sc_cf.fit_transform(X_pre_means[tr_cf])
        X_va_c = sc_cf.transform(X_pre_means[va_cf])
        X_te_c = sc_cf.transform(X_pre_means[te_cf])

        clf_cf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
        clf_cf.fit(X_tr_c, y[tr_cf])
        thr_c = find_optimal_threshold(y[va_cf], clf_cf.predict_proba(X_va_c)[:, 1], metric="balanced_accuracy")
        p_te_c = clf_cf.predict_proba(X_te_c)[:, 1]
        m_1c_lr = compute_binary_metrics(y[te_cf], p_te_c, threshold=thr_c)
        folds_1c_lr.append({"fold": fold_idx, **m_1c_lr})

        # (1c-ATCNet) P300-ATCNet with t >= 0 ms zeroed post-scaling on Train+Eval prev_stim == Frequent
        m_1c_atc = _train_atcnet_masked_postzero(
            X_nobase, y, tr_cf, va_cf, te_cf, fold_idx=fold_idx, device=device
        )
        folds_1c_atc.append(m_1c_atc)
        print(
            f"  [Test 1] fold{fold_idx}: LR_All={m_1a['roc_auc']:.4f} | "
            f"LR_EvalClean={m_1b['roc_auc']:.4f} | LR_TrEvalClean={m_1c_lr['roc_auc']:.4f} | "
            f"ATC_TrEvalClean={m_1c_atc['roc_auc']:.4f}"
        )

    def _sum_folds(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "per_fold": rows,
            "summary": {
                m: _summary_stats([r[m] for r in rows])
                for m in ("roc_auc", "pr_auc", "balanced_accuracy", "f1_target", "sensitivity", "specificity")
            },
        }

    # 1.2 Spatial Fingerprint across all 127 channels (N = 39)
    sub_col = meta["subject_id"].astype(str).to_numpy()
    spatial_out: Dict[str, Any] = {}

    for set_name, set_mask in (
        ("all_trials", np.ones(len(y), dtype=bool)),
        ("prev_frequent_only", is_prev_freq),
    ):
        sub_diffs = np.zeros((len(clean_subjects), 127), dtype=np.float64)
        for s_i, sub_id in enumerate(clean_subjects):
            s_m = (sub_col == sub_id) & set_mask
            t_m = s_m & (y == 1)
            f_m = s_m & (y == 0)
            sub_diffs[s_i] = np.mean(X_pre_means[t_m], axis=0) - np.mean(X_pre_means[f_m], axis=0)

        ch_stats: List[Dict[str, Any]] = []
        named_stats: Dict[str, Any] = {}
        for ch_idx, ch_name in enumerate(channel_names):
            vals = sub_diffs[:, ch_idx]
            w_res = stats.wilcoxon(vals, zero_method="wilcox", alternative="two-sided")
            st = {
                "channel": ch_name,
                **_summary_stats(vals),
                "wilcoxon_p_vs_zero": float(w_res.pvalue),
            }
            ch_stats.append(st)
            if ch_name in TEST1_CHANNELS:
                named_stats[ch_name] = st

        top10 = sorted(ch_stats, key=lambda d: abs(float(d["mean"])), reverse=True)[:10]
        spatial_out[set_name] = {
            "n_trials": int(np.sum(set_mask)),
            "n_target": int(np.sum(set_mask & (y == 1))),
            "n_frequent": int(np.sum(set_mask & (y == 0))),
            "key_channels": named_stats,
            "top10_abs_diff_channels": top10,
        }

    return {
        "n_trials_all": int(len(y)),
        "n_trials_prev_frequent": int(np.sum(is_prev_freq)),
        "random_pr_all": float(np.mean(y)),
        "random_pr_prev_frequent": float(np.mean(y[is_prev_freq])),
        "logreg_1a_all_trials": _sum_folds(folds_1a),
        "logreg_1b_eval_only_prev_frequent": _sum_folds(folds_1b),
        "logreg_1c_train_eval_prev_frequent": _sum_folds(folds_1c_lr),
        "atcnet_1c_train_eval_prev_frequent": _sum_folds(folds_1c_atc),
        "spatial_fingerprint_39sub": spatial_out,
    }


# ==============================================================================
# TEST 2: TANNER (2015) CAUSAL VS ZERO-PHASE & 0.1 HZ FILTER DISENTANGLEMENT
# ==============================================================================
def _build_strictly_causal_sos(sfreq: float = SFREQ) -> Tuple[np.ndarray, np.ndarray]:
    b_n, a_n = signal.iirnotch(50.0, Q=30.0, fs=sfreq)
    sos_n = signal.tf2sos(b_n, a_n)
    sos_bp = signal.butter(4, [0.5, 40.0], btype="bandpass", fs=sfreq, output="sos")
    return sos_n, sos_bp


def _apply_strictly_causal_filter(
    data_2d: np.ndarray,
    sos_n: np.ndarray,
    sos_bp: np.ndarray,
) -> np.ndarray:
    """Apply forward-only IIR notch + 0.5-40 Hz Butterworth with causal t=0 initial state."""
    x = np.asarray(data_2d, dtype=np.float64)
    zi_n_base = signal.sosfilt_zi(sos_n)
    zi_n = zi_n_base[:, None, :] * x[:, 0][None, :, None]
    y_n, _ = signal.sosfilt(sos_n, x, axis=-1, zi=zi_n)

    zi_bp_base = signal.sosfilt_zi(sos_bp)
    zi_bp = zi_bp_base[:, None, :] * y_n[:, 0][None, :, None]
    y_bp, _ = signal.sosfilt(sos_bp, y_n, axis=-1, zi=zi_bp)
    return y_bp


def _verify_causality_impulse_gate() -> Dict[str, Any]:
    sos_n, sos_bp = _build_strictly_causal_sos(SFREQ)
    imp = np.zeros((1, 251), dtype=np.float64)
    imp[0, 170] = 1.0  # t = -200 + 170 * 4 = +480 ms
    out_imp = _apply_strictly_causal_filter(imp, sos_n, sos_bp)[0]

    max_pre_imp = float(np.max(np.abs(out_imp[:170])))
    max_pre_stim = float(np.max(np.abs(out_imp[:50])))
    max_post_imp = float(np.max(np.abs(out_imp[170:])))

    const_sig = np.full((1, 251), 100.0e-6, dtype=np.float64)
    out_const = _apply_strictly_causal_filter(const_sig, sos_n, sos_bp)[0]
    max_dc_leak = float(np.max(np.abs(out_const)))

    if max_pre_imp != 0.0 or max_pre_stim != 0.0 or max_post_imp <= 0.0:
        raise RuntimeError(
            f"[CAUSALITY GATE FAIL] max_pre_imp={max_pre_imp}, max_pre_stim={max_pre_stim}, max_post_imp={max_post_imp}"
        )

    print(
        f"  [Causality Gate PASS] pre_impulse(<480ms)={max_pre_imp:.1e}, "
        f"pre_stim([-200,0)ms)={max_pre_stim:.1e}, post_impulse={max_post_imp:.4f}, dc_leak={max_dc_leak:.2e}"
    )
    return {
        "filter_spec": "50 Hz causal IIR notch (Q=30, sosfilt) + 0.5-40 Hz 4th-order Butterworth bandpass (sosfilt, causal zi=sosfilt_zi*x[0])",
        "impulse_index": 170,
        "impulse_time_ms": 480.0,
        "max_abs_before_impulse": max_pre_imp,
        "max_abs_pre_stimulus": max_pre_stim,
        "max_abs_from_impulse_onward": max_post_imp,
        "constant_dc_startup_max_abs": max_dc_leak,
        "pass": True,
    }


def _reproduce_3filter_branches_subject(
    vhdr_path: Path,
    sub_id: str,
    target_uids: Sequence[str],
    x_nobase_sub_v: np.ndarray,
    sos_n: np.ndarray,
    sos_bp: np.ndarray,
) -> Dict[str, np.ndarray]:
    silent_logger = logging.getLogger("tanner_test2_silent")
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
    raw.crop(
        tmin=max(0.0, float(stim_onsets.min()) - pad_sec),
        tmax=min(float(raw.times[-1]), float(stim_onsets.max()) + pad_sec),
    )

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
        raw_res, events_res = raw.resample(resample_freq, events=events_1000hz, verbose=False)
    else:
        raw_res, events_res = raw, events_1000hz.copy()

    # Branch A: 0.5-40 Hz zero-phase (exact V2.5 reference) -> fit single FastICA
    raw_a = raw_res.copy()
    raw_a.notch_filter(freqs=cfg["FILTER"]["notch_freq"], picks="eeg", method="fir", phase="zero", verbose=False)
    raw_a.filter(l_freq=0.5, h_freq=40.0, picks="eeg", method="fir", phase="zero", verbose=False)
    raw_a.set_eeg_reference(ref_channels=cfg["REFERENCE"], projection=False, verbose=False)
    raw_a.reorder_channels(list(CANONICAL_127_CHANNELS))

    ica_cfg = cfg["ICA"]
    raw_for_ica = raw_a.copy().filter(l_freq=ica_cfg["high_pass"], h_freq=None, picks="eeg", verbose=False)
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
    avail_eog = [ch for ch in ica_cfg["eog_channels"] if ch in raw_a.ch_names]
    eog_inds: List[int] = []
    if avail_eog:
        found_inds, _ = ica.find_bads_eog(
            raw_a, ch_name=avail_eog, threshold=ica_cfg["threshold"], verbose=False
        )
        eog_inds = sorted(set(int(ic) for ic in found_inds))
    ica.exclude = eog_inds

    # Branch B: 0.1-40 Hz zero-phase (identical V2.5 ICA unmixing)
    raw_b = raw_res.copy()
    raw_b.notch_filter(freqs=cfg["FILTER"]["notch_freq"], picks="eeg", method="fir", phase="zero", verbose=False)
    raw_b.filter(l_freq=0.1, h_freq=40.0, picks="eeg", method="fir", phase="zero", verbose=False)
    raw_b.set_eeg_reference(ref_channels=cfg["REFERENCE"], projection=False, verbose=False)
    raw_b.reorder_channels(list(CANONICAL_127_CHANNELS))

    # Branch C: 0.5-40 Hz strictly causal (identical V2.5 ICA unmixing)
    raw_c = raw_res.copy()
    eeg_picks = mne.pick_types(raw_c.info, eeg=True, exclude=[])
    raw_c._data[eeg_picks] = _apply_strictly_causal_filter(
        raw_c.get_data(picks=eeg_picks), sos_n, sos_bp
    )
    raw_c.set_eeg_reference(ref_channels=cfg["REFERENCE"], projection=False, verbose=False)
    raw_c.reorder_channels(list(CANONICAL_127_CHANNELS))

    # Apply the identical V2.5 ICA object to all 3 branches
    out_uv: Dict[str, np.ndarray] = {}
    epoch_cfg = cfg["EPOCHS"]
    for b_name, r_obj in (
        ("0.5hz_zero", raw_a),
        ("0.1hz_zero", raw_b),
        ("0.5hz_causal", raw_c),
    ):
        ica.apply(r_obj, verbose=False)
        r_obj.reorder_channels(list(CANONICAL_127_CHANNELS))
        ep = mne.Epochs(
            r_obj,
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
        meta_ep = ep.metadata.reset_index(drop=True)
        uid_to_pos = {str(u): idx for idx, u in enumerate(meta_ep["trial_uid"].astype(str))}
        sel_pos = [uid_to_pos[u] for u in target_uids]
        arr_uv = (ep.get_data(copy=True)[sel_pos] * 1e6).astype(np.float64)
        out_uv[b_name] = arr_uv

    # Parity check Branch A against X_clean_no_baseline.npy
    max_diff_a_uv = float(np.max(np.abs(out_uv["0.5hz_zero"] - x_nobase_sub_v.astype(np.float64) * 1e6)))
    if max_diff_a_uv >= 1e-3:
        raise RuntimeError(f"[{sub_id}] Branch A diverged from X_clean_no_baseline.npy: {max_diff_a_uv:.6e} uV")
    return out_uv


def run_test2_tanner_factorial(
    raw_dir: Path,
    X_nobase: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    channel_names: Sequence[str],
    times_sec: np.ndarray,
    is_prev_freq: np.ndarray,
) -> Dict[str, Any]:
    print("[Test 2] Running Tanner (2015) 3x2 Causal vs Zero-Phase & 0.1 Hz Filter Disentanglement (10 subs)...")
    causality_gate = _verify_causality_impulse_gate()
    sos_n, sos_bp = _build_strictly_causal_sos(SFREQ)

    vhdr_map = _locate_subject_vhdrs(raw_dir, list(UNBASELINED_10_SUBJECTS))
    sub_col = meta["subject_id"].astype(str).to_numpy()
    ch_idx = {ch: channel_names.index(ch) for ch in TEST2_CHANNELS}
    p300_mask = (times_sec * 1000.0 >= 300.0 - 1e-6) & (times_sec * 1000.0 <= 600.0 + 1e-6)

    branches = ("0.5hz_zero", "0.1hz_zero", "0.5hz_causal")
    branch_trials_uv: Dict[str, List[np.ndarray]] = {b: [] for b in branches}
    sub_labels: List[np.ndarray] = []
    sub_prev_freq: List[np.ndarray] = []
    sub_groups: List[np.ndarray] = []

    for sub_id in UNBASELINED_10_SUBJECTS:
        s_mask = sub_col == sub_id
        sub_uids = meta.loc[s_mask, "trial_uid"].astype(str).tolist()
        out_b = _reproduce_3filter_branches_subject(
            vhdr_map[sub_id], sub_id, sub_uids, X_nobase[s_mask], sos_n, sos_bp
        )
        for b in branches:
            branch_trials_uv[b].append(out_b[b])
        sub_labels.append(y[s_mask])
        sub_prev_freq.append(is_prev_freq[s_mask])
        sub_groups.append(np.full(int(np.sum(s_mask)), sub_id, dtype=object))
        pz_idx = ch_idx["Pz"]
        t_m = y[s_mask] == 1
        f_m = y[s_mask] == 0
        d_a = float(np.mean(out_b["0.5hz_zero"][t_m, pz_idx, :50]) - np.mean(out_b["0.5hz_zero"][f_m, pz_idx, :50]))
        d_b = float(np.mean(out_b["0.1hz_zero"][t_m, pz_idx, :50]) - np.mean(out_b["0.1hz_zero"][f_m, pz_idx, :50]))
        d_c = float(np.mean(out_b["0.5hz_causal"][t_m, pz_idx, :50]) - np.mean(out_b["0.5hz_causal"][f_m, pz_idx, :50]))
        print(
            f"  [Test 2] {sub_id} Pz[-200,0) T-F: 0.5Hz_zero={d_a:+.3f} uV | "
            f"0.1Hz_zero={d_b:+.3f} uV | 0.5Hz_causal={d_c:+.3f} uV"
        )

    y_10 = np.concatenate(sub_labels, axis=0)
    pf_10 = np.concatenate(sub_prev_freq, axis=0)
    grp_10 = np.concatenate(sub_groups, axis=0)

    factorial_results: Dict[str, Any] = {}
    for b in branches:
        X_b_uv = np.concatenate(branch_trials_uv[b], axis=0)  # (N_10, 127, 251) uV
        pre_means_b = np.mean(X_b_uv[:, :, :50], axis=-1)  # (N_10, 127) uV
        branch_entry: Dict[str, Any] = {}

        for cond_name, cond_mask in (
            ("all_trials", np.ones(len(y_10), dtype=bool)),
            ("prev_frequent_only", pf_10),
        ):
            # Per-subject (N=10) pre-stimulus T-F at Fz, Cz, Pz, CPz + Pz P300 peak
            ch_diffs: Dict[str, List[float]] = {ch: [] for ch in TEST2_CHANNELS}
            pz_peaks: List[float] = []
            for sub_id in UNBASELINED_10_SUBJECTS:
                sm = (grp_10 == sub_id) & cond_mask
                tm = sm & (y_10 == 1)
                fm = sm & (y_10 == 0)
                for ch in TEST2_CHANNELS:
                    ci = ch_idx[ch]
                    ch_diffs[ch].append(float(np.mean(pre_means_b[tm, ci]) - np.mean(pre_means_b[fm, ci])))
                pz_i = ch_idx["Pz"]
                erp_diff = np.mean(X_b_uv[tm, pz_i, :], axis=0) - np.mean(X_b_uv[fm, pz_i, :], axis=0)
                pz_peaks.append(float(np.max(erp_diff[p300_mask])))

            pz_peak_mean = float(np.mean(pz_peaks))
            ch_report: Dict[str, Any] = {}
            for ch in TEST2_CHANNELS:
                vals = ch_diffs[ch]
                w_res = stats.wilcoxon(vals, zero_method="wilcox", alternative="two-sided")
                st = _summary_stats(vals)
                ch_report[ch] = {
                    **st,
                    "wilcoxon_p_vs_zero": float(w_res.pvalue),
                    "pct_of_pz_p300_peak": float(abs(float(st["mean"])) / max(pz_peak_mean, 1e-12) * 100.0),
                }

            # 5-fold GroupKFold (grouped by subject_id, 2 test subjects per fold) LogReg pre-stimulus decodability
            gkf = GroupKFold(n_splits=5)
            idx_sub = np.where(cond_mask)[0]
            y_sub = y_10[idx_sub]
            g_sub = grp_10[idx_sub]
            X_feat = pre_means_b[idx_sub]

            fold_rocs: List[float] = []
            fold_prs: List[float] = []
            for tr_p, te_p in gkf.split(X_feat, y_sub, g_sub):
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_feat[tr_p])
                X_te = sc.transform(X_feat[te_p])
                clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
                clf.fit(X_tr, y_sub[tr_p])
                p_te = clf.predict_proba(X_te)[:, 1]
                fold_rocs.append(float(roc_auc_score(y_sub[te_p], p_te)))
                fold_prs.append(float(average_precision_score(y_sub[te_p], p_te)))

            branch_entry[cond_name] = {
                "n_trials": int(np.sum(cond_mask)),
                "pz_p300_peak_uv": _summary_stats(pz_peaks),
                "prestim_target_minus_freq_uv": ch_report,
                "groupkfold5_logreg_prestim": {
                    "roc_auc": _summary_stats(fold_rocs),
                    "pr_auc": _summary_stats(fold_prs),
                    "random_pr_baseline": float(np.mean(y_sub)),
                    "per_fold_roc_auc": fold_rocs,
                    "per_fold_pr_auc": fold_prs,
                },
            }
        factorial_results[b] = branch_entry

    return {
        "n_subjects": len(UNBASELINED_10_SUBJECTS),
        "subjects": list(UNBASELINED_10_SUBJECTS),
        "causality_impulse_gate": causality_gate,
        "branches": factorial_results,
    }


# ==============================================================================
# TEST 3: POST-STIMULUS-ONLY [+4, +800] MS baseline=None CS5 (ALL 39 SUBJECTS)
# ==============================================================================
def _train_fold_post_stim_only(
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
    """Exact trainer_dl2 loop with X[:, :, :51] = 0.0 AFTER Train-only scaling."""
    t0 = time.perf_counter()
    set_seed(seed)

    tr_idx = np.asarray(train_idx, dtype=np.int64).ravel()
    va_idx = np.asarray(val_idx, dtype=np.int64).ravel()
    te_idx = np.asarray(test_idx, dtype=np.int64).ravel()
    y_train = np.asarray(y[tr_idx], dtype=np.int64)
    y_val = np.asarray(y[va_idx], dtype=np.int64)
    y_test = np.asarray(y[te_idx], dtype=np.int64)

    n_train = int(tr_idx.size)
    drop_last = n_train > batch_size and (n_train % batch_size == 1)
    eval_bs = max(batch_size, 64)

    scaler = ChannelStandardScaler()
    model, _ = build_model("p300_atcnet", model_kwargs)
    model.to(device)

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
            y_train_t = torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1).to(device)

            n_ch = int(X_train_t.shape[1])
            mean_g = torch.empty((1, n_ch, 1), dtype=torch.float64, device=device)
            std_g = torch.empty((1, n_ch, 1), dtype=torch.float64, device=device)
            for ch_idx in range(n_ch):
                ch_uv = X_train_t[:, ch_idx, :].to(torch.float64) * scaler.scale_factor
                mean_g[0, ch_idx, 0] = ch_uv.mean()
                std_g[0, ch_idx, 0] = ch_uv.std(correction=0)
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

        # Zero out entire [-200, 0] ms baseline window (indices 0..50 inclusive of t=0) AFTER scaling
        X_train_t[:, :, :51] = 0.0
        X_val_t[:, :, :51] = 0.0
        X_test_t[:, :, :51] = 0.0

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

    fold_rec = {
        "fold": int(fold_idx),
        "best_epoch": best_epoch,
        "best_val_roc_auc": best_val_metric,
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "roc_auc": float(m_bacc["roc_auc"]),
        "pr_auc": float(m_bacc["pr_auc"]),
        "balanced_accuracy": float(m_bacc["balanced_accuracy"]),
        "f1_bacc": float(m_bacc["f1_target"]),
        "f1_val_f1": float(m_vf1["f1_target"]),
        "sensitivity": float(m_bacc["sensitivity"]),
        "specificity": float(m_bacc["specificity"]),
        "thr_bacc": thr_bacc,
        "thr_val_f1": thr_val_f1,
    }
    return {
        "fold_record": fold_rec,
        "p_test": p_test,
        "thr_bacc": thr_bacc,
        "thr_val_f1": thr_val_f1,
    }


def run_test3_post_stim_only_nobase_cs5(
    data_dir: Path,
    metrics_dir: Path,
    ckpt_dir: Path,
    X_nobase: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    cs5_folds: List[Dict[str, Any]],
    clean_subjects: Sequence[str],
    is_prev_freq: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    print("[Test 3] Training P300-ATCNet on baseline=None with [-200, 0] ms zeroed post-scaling (CS5)...")
    fold_records: List[Dict[str, Any]] = []
    oof_chunks: List[pd.DataFrame] = []

    for sp in cs5_folds:
        fold_idx = int(sp["fold"])
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)
        res = _train_fold_post_stim_only(
            X=X_nobase,
            y=y,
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
                    "y_true": y[te_idx].astype(np.int64),
                    "y_prob": res["p_test"].astype(np.float64),
                    "thr_bacc": res["thr_bacc"],
                    "thr_val_f1": res["thr_val_f1"],
                    "is_prev_freq": is_prev_freq[te_idx],
                }
            )
        )
        print(
            f"  [Post-Stim-Only nobase] fold{fold_idx}: ROC={fr['roc_auc']:.4f} | "
            f"PR={fr['pr_auc']:.4f} | bAcc={fr['balanced_accuracy']:.4f} | "
            f"F1_bAcc={fr['f1_bacc']:.4f} | F1_valF1={fr['f1_val_f1']:.4f} | ep={fr['best_epoch']}"
        )

    oof_df = pd.concat(oof_chunks, ignore_index=True)
    metric_keys = ("roc_auc", "pr_auc", "balanced_accuracy", "f1_bacc", "f1_val_f1", "sensitivity", "specificity")
    five_fold_summary = {mk: _summary_stats([r[mk] for r in fold_records]) for mk in metric_keys}
    five_fold_summary["best_epoch"] = _summary_stats([r["best_epoch"] for r in fold_records])

    oof_post = _compute_oof_39_metrics(oof_df, clean_subjects)
    oof_post_summary = {mk: _summary_stats([oof_post[s][mk] for s in clean_subjects]) for mk in metric_keys}

    oof_post_cf_df = oof_df[oof_df["is_prev_freq"].astype(bool)].copy()
    oof_post_cf = _compute_oof_39_metrics(oof_post_cf_df, clean_subjects)
    oof_post_cf_summary = {mk: _summary_stats([oof_post_cf[s][mk] for s in clean_subjects]) for mk in metric_keys}

    # Reference 1: Main Baselined CS5 (read-only)
    oof_baselined, _ = _get_cs5_clean_reference_oof(
        data_dir, metrics_dir, ckpt_dir, clean_subjects, device
    )

    # Reference 2: Unmasked baseline=None CS5 (reproduced deterministically in memory for exact N=39 OOF Wilcoxon)
    print("  [Test 3] Reproducing Unmasked baseline=None OOF in memory for exact N=39 Wilcoxon...")
    unm_chunks: List[pd.DataFrame] = []
    unm_folds: List[Dict[str, Any]] = []
    for sp in cs5_folds:
        fold_idx = int(sp["fold"])
        te_idx = np.asarray(sp["test_idx"], dtype=np.int64)
        res_u = _train_fold_exact_with_val_probs(
            X=X_nobase,
            y=y,
            train_idx=sp["train_idx"],
            val_idx=sp["val_idx"],
            test_idx=te_idx,
            model_kwargs=ATCNET_INDEP_KWARGS,
            fold_idx=fold_idx,
            device=device,
        )
        unm_folds.append(res_u["fold_record"])
        unm_chunks.append(
            pd.DataFrame(
                {
                    "trial_uid": meta.iloc[te_idx]["trial_uid"].astype(str).to_numpy(),
                    "subject_id": meta.iloc[te_idx]["subject_id"].astype(str).to_numpy(),
                    "fold": fold_idx,
                    "y_true": y[te_idx].astype(np.int64),
                    "y_prob": res_u["p_test"].astype(np.float64),
                    "thr_bacc": res_u["thr_bacc"],
                    "thr_val_f1": res_u["thr_val_f1"],
                }
            )
        )
    oof_unmasked = _compute_oof_39_metrics(pd.concat(unm_chunks, ignore_index=True), clean_subjects)

    # Verify exact reproduction against Stage 3 cnv_baseline_none_cs5.json
    saved_nb = json.loads((metrics_dir / "defense_toolkit" / "cnv_baseline_none_cs5.json").read_text(encoding="utf-8"))
    repro_roc_diff = abs(
        float(np.mean([r["roc_auc"] for r in unm_folds]))
        - float(saved_nb["full_window_cs5"]["five_fold_summary"]["roc_auc"]["mean"])
    )
    print(f"  [Test 3] Unmasked baseline=None parity diff vs Stage 3 JSON: {repro_roc_diff:.2e}")

    paired_vs_baselined = {
        mk: _paired_stats_with_rrb([oof_post[s][mk] for s in clean_subjects], [oof_baselined[s][mk] for s in clean_subjects])
        for mk in metric_keys
    }
    paired_vs_unmasked = {
        mk: _paired_stats_with_rrb([oof_post[s][mk] for s in clean_subjects], [oof_unmasked[s][mk] for s in clean_subjects])
        for mk in metric_keys
    }
    paired_cf_vs_full_post = {
        mk: _paired_stats_with_rrb([oof_post_cf[s][mk] for s in clean_subjects], [oof_post[s][mk] for s in clean_subjects])
        for mk in metric_keys
    }

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "window_kept_ms": [4.0, 800.0],
        "zeroed_indices": [0, 50],
        "per_fold": fold_records,
        "five_fold_summary": five_fold_summary,
        "full_oof_39sub": oof_post_summary,
        "carryover_clean_prev_frequent_oof_39sub": {
            "n_trials": int(len(oof_post_cf_df)),
            "n_target": int((oof_post_cf_df["y_true"] == 1).sum()),
            "n_frequent": int((oof_post_cf_df["y_true"] == 0).sum()),
            "summary": oof_post_cf_summary,
            "paired_vs_full_post_stim_only": paired_cf_vs_full_post,
        },
        "references_oof_39sub": {
            "main_baselined_cs5": {
                mk: _summary_stats([oof_baselined[s][mk] for s in clean_subjects]) for mk in metric_keys
            },
            "unmasked_baseline_none_cs5": {
                mk: _summary_stats([oof_unmasked[s][mk] for s in clean_subjects]) for mk in metric_keys
            },
            "unmasked_repro_roc_diff": repro_roc_diff,
        },
        "paired_wilcoxon_39sub_post_only_minus_main_baselined": paired_vs_baselined,
        "paired_wilcoxon_39sub_post_only_minus_unmasked_nobase": paired_vs_unmasked,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

    parser = argparse.ArgumentParser(description="Stage 3.5: CNV vs Tanner Ringing Disentanglement.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/oddball_data"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--nobase-npy",
        type=Path,
        default=Path("data/processed/cnv_control/X_clean_no_baseline.npy"),
    )
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/dl2"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("results/checkpoints/dl2"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/metrics/dl2/defense_toolkit/cnv_tanner_disentanglement.json"),
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))

    bundle = load_eeg_dataset(data_dir=args.data_dir, data_variant="clean")
    X_nobase = np.load(args.nobase_npy, mmap_mode="r")
    if X_nobase.shape != bundle.X.shape:
        raise ValueError(f"Shape mismatch: X_nobase={X_nobase.shape} vs X_clean={bundle.X.shape}")

    meta = bundle.metadata
    clean_subjects = sorted(meta["subject_id"].astype(str).unique().tolist(), key=natural_sort_key)
    cs5_folds = get_protocol_folds(bundle.splits, protocol="cross_subject_5fold")
    with open(args.data_dir / "channel_names.json", "r", encoding="utf-8") as f:
        channel_names = json.load(f)
    times_sec = np.load(args.data_dir / "times.npy").astype(np.float64)

    vhdr_map = _locate_subject_vhdrs(args.raw_dir, clean_subjects)
    _, df_seq = run_sequence_and_tti_audit(args.raw_dir, clean_subjects, vhdr_map)
    seq_merged = meta[["trial_uid"]].merge(
        df_seq[["trial_uid", "prev_stim"]], on="trial_uid", how="left", validate="one_to_one"
    )
    if seq_merged["prev_stim"].isna().any():
        raise RuntimeError("Failed to align trial_uid to prev_stim!")
    is_prev_freq = (seq_merged["prev_stim"].astype(str).to_numpy() == "Frequent")

    test1_res = run_test1_decompose_unbaselined_b3(
        X_nobase, bundle.y, meta, cs5_folds, clean_subjects, channel_names, is_prev_freq, device
    )
    test2_res = run_test2_tanner_factorial(
        args.raw_dir, X_nobase, bundle.y, meta, channel_names, times_sec, is_prev_freq
    )
    test3_res = run_test3_post_stim_only_nobase_cs5(
        args.data_dir,
        args.metrics_dir,
        args.ckpt_dir,
        X_nobase,
        bundle.y,
        meta,
        cs5_folds,
        clean_subjects,
        is_prev_freq,
        device,
    )

    payload = {
        "experiment": "Stage3_5_CNV_and_Tanner_Ringing_Disentanglement",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "test1_decompose_unbaselined_b3": test1_res,
        "test2_tanner_causal_vs_zerophase_3x2": test2_res,
        "test3_post_stim_only_baseline_none_cs5": test3_res,
    }
    _save_json(payload, args.out_json)
    print(f"[Stage 3.5 Complete] Saved {args.out_json} in {payload['elapsed_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

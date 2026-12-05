"""Deterministic Distractor CR (S  7) extraction + Mandatory V2.5 Parity Gate.

Reuses helper functions from `src/preprocessing/pipeline.py` without modifying
any existing processed files or checkpoints.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mne
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.preprocessing.pipeline import (  # noqa: E402
    CANONICAL_127_CHANNELS,
    CONFIG,
    _locate_events_tsv,
    _to_json_serializable,
    detect_and_handle_bad_channels,
    extract_subject_id,
    get_canonical_127_channels,
    natural_sort_key,
    normalize_boundary_annotations,
    parse_drop_log_reasons,
    setup_channel_montage,
    validate_channels_tsv,
)

mne.set_log_level("WARNING")

PARITY_GATE_SUBJECTS: Tuple[str, ...] = ("sub-01", "sub-08", "sub-16", "sub-38")

DIST_METADATA_COLUMNS: List[str] = [
    "trial_uid",
    "subject_id",
    "trial_idx",
    "onset_sample",
    "onset_sec",
    "event_type",
    "label",
    "fa_dist_rate_pct",
    "low_fa_subgroup",
]


def _build_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("Distractor_CR_Pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger


def extract_all_behavioral_events(
    events_tsv_path: Path,
    sub_id: str,
    vmrk_boundary_sec: Optional[List[float]] = None,
    sfreq: float = 1000.0,
    rt_min: float = 0.100,
    rt_max: float = 1.500,
    rt_fast_ms: float = 450.0,
    rt_slow_ms: float = 550.0,
) -> Tuple[np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """Exact sequential boundary/break-aware event parser matching `pipeline.py`.

    Returns:
        events_ft_1000hz: (N_ft, 3) array with codes 1=Frequent, 2=Target
        df_ft_meta: DataFrame matching `pipeline.py` Frequent+Target metadata
        events_dist_1000hz: (N_dist, 3) array with code 3=Distractor CR
        df_dist_meta: DataFrame for Distractor CR
        dist_beh_stats: Raw behavioral Distractor stats (n_dist_raw, n_dist_fa, fa_dist_rate_pct, ...)
    """
    df = pd.read_csv(events_tsv_path, sep="\t")
    stim_codes = {"S  5", "S  6", "S  7"}
    break_codes = {"S 10", "S 12", "__BOUNDARY__"}

    timeline: List[Tuple[float, int, str]] = []
    for _, row in df.iterrows():
        onset_val = float(row["onset"])
        code_val = str(row["event_type"])
        priority = 0 if code_val in break_codes else 1
        timeline.append((onset_val, priority, code_val))

    for b_sec in vmrk_boundary_sec or []:
        timeline.append((float(b_sec), 0, "__BOUNDARY__"))

    timeline.sort(key=lambda item: (item[0], item[1]))
    records = [(t, c) for t, _, c in timeline]
    stim_idx = [i for i, (_, c) in enumerate(records) if c in stim_codes]

    ft_events: List[List[int]] = []
    ft_meta_rows: List[Dict[str, Any]] = []
    dist_events: List[List[int]] = []
    dist_meta_rows: List[Dict[str, Any]] = []

    seen_ft_uids = set()
    seen_dist_uids = set()
    n_dist_raw = 0
    n_dist_fa = 0
    n_dist_cr = 0

    for k, i in enumerate(stim_idx):
        t_stim, code = records[i]
        j_end = stim_idx[k + 1] if k + 1 < len(stim_idx) else len(records)
        resps: List[float] = []
        for j in range(i + 1, j_end):
            t_j, c_j = records[j]
            if c_j in break_codes:
                break
            if c_j == "S  1":
                rt_sec = round(t_j - t_stim, 6)
                if rt_sec >= 0.0:
                    resps.append(rt_sec)

        sample_0based = max(0, int(round(t_stim * sfreq)) - 1)
        onset_sec = float(sample_0based / sfreq)
        trial_uid = f"{sub_id}_{sample_0based}"

        if code == "S  5" and not any(r <= rt_max for r in resps):
            if trial_uid in seen_ft_uids:
                raise ValueError(f"[{sub_id}] Duplicate Frequent trial_uid: {trial_uid}")
            seen_ft_uids.add(trial_uid)
            ft_events.append([sample_0based, 0, 1])
            ft_meta_rows.append(
                {
                    "trial_uid": trial_uid,
                    "subject_id": sub_id,
                    "trial_idx": -1,
                    "onset_sample": int(sample_0based),
                    "onset_sec": onset_sec,
                    "event_type": "Frequent",
                    "label": 0,
                    "rt_ms": np.nan,
                    "rt_group": "na",
                }
            )
        elif code == "S  6" and resps and (rt_min <= resps[0] <= rt_max):
            if trial_uid in seen_ft_uids:
                raise ValueError(f"[{sub_id}] Duplicate Target trial_uid: {trial_uid}")
            seen_ft_uids.add(trial_uid)
            rt_ms = round(float(resps[0] * 1000.0), 3)
            if rt_ms < rt_fast_ms:
                rt_group = "fast"
            elif rt_ms <= rt_slow_ms:
                rt_group = "mid"
            else:
                rt_group = "slow"
            ft_events.append([sample_0based, 0, 2])
            ft_meta_rows.append(
                {
                    "trial_uid": trial_uid,
                    "subject_id": sub_id,
                    "trial_idx": -1,
                    "onset_sample": int(sample_0based),
                    "onset_sec": onset_sec,
                    "event_type": "Target",
                    "label": 1,
                    "rt_ms": rt_ms,
                    "rt_group": rt_group,
                }
            )
        elif code == "S  7":
            n_dist_raw += 1
            if any(r <= rt_max for r in resps):
                n_dist_fa += 1
            else:
                if trial_uid in seen_dist_uids:
                    raise ValueError(f"[{sub_id}] Duplicate Distractor trial_uid: {trial_uid}")
                seen_dist_uids.add(trial_uid)
                n_dist_cr += 1
                dist_events.append([sample_0based, 0, 3])
                dist_meta_rows.append(
                    {
                        "trial_uid": trial_uid,
                        "subject_id": sub_id,
                        "trial_idx": -1,
                        "onset_sample": int(sample_0based),
                        "onset_sec": onset_sec,
                        "event_type": "Distractor_CR",
                        "label": 1,
                    }
                )

    fa_dist_rate_pct = round(100.0 * n_dist_fa / max(n_dist_raw, 1), 4)
    low_fa_subgroup = bool(fa_dist_rate_pct < 10.0)
    for row in dist_meta_rows:
        row["fa_dist_rate_pct"] = fa_dist_rate_pct
        row["low_fa_subgroup"] = low_fa_subgroup

    events_ft_arr = np.asarray(ft_events, dtype=np.int64)
    df_ft = pd.DataFrame(ft_meta_rows)
    events_dist_arr = (
        np.asarray(dist_events, dtype=np.int64)
        if dist_events
        else np.empty((0, 3), dtype=np.int64)
    )
    df_dist = pd.DataFrame(dist_meta_rows, columns=DIST_METADATA_COLUMNS)
    dist_beh_stats = {
        "n_dist_raw": int(n_dist_raw),
        "n_dist_fa": int(n_dist_fa),
        "n_dist_cr_behavioral": int(n_dist_cr),
        "fa_dist_rate_pct": float(fa_dist_rate_pct),
        "low_fa_subgroup": low_fa_subgroup,
    }
    return events_ft_arr, df_ft, events_dist_arr, df_dist, dist_beh_stats


def process_subject_v25_for_distractor(
    vhdr_path: Path,
    config: Dict[str, Any],
    reference_channel_order: List[str],
    logger: logging.Logger,
    *,
    also_epoch_ft: bool = False,
) -> Dict[str, Any]:
    """Run exact V2.5 continuous preprocessing on one subject and epoch Distractor CR."""
    sub_id = extract_subject_id(vhdr_path)
    events_tsv_path = _locate_events_tsv(vhdr_path, sub_id)

    # 1. Read raw BrainVision & validate _channels.tsv
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)
    orig_sfreq = float(raw.info["sfreq"])
    validate_channels_tsv(vhdr_path, raw.ch_names, logger)

    # 2. Boundary annotations -> 'BAD boundary'
    boundary_onsets_sec = normalize_boundary_annotations(raw, logger, sub_id)

    # 3. Crop to [min(S5/S6/S7)-5s, max(S5/S6/S7)+5s] BEFORE filtering/bad-ch/ICA
    ev_df = pd.read_csv(events_tsv_path, sep="\t")
    stim_mask = ev_df["event_type"].astype(str).isin(["S  5", "S  6", "S  7"])
    stim_onsets = ev_df.loc[stim_mask, "onset"].astype(float)
    if stim_onsets.empty:
        raise ValueError(f"[{sub_id}] No S  5 / S  6 / S  7 stimuli found.")

    pad_sec = float(config.get("CROP_PAD_SEC", 5.0))
    crop_tmin = max(0.0, float(stim_onsets.min()) - pad_sec)
    crop_tmax = min(float(raw.times[-1]), float(stim_onsets.max()) + pad_sec)
    raw.crop(tmin=crop_tmin, tmax=crop_tmax)

    # 4. Channel aliases + colin27_1005 montage + canonical 127 order
    no_position_chs = setup_channel_montage(
        raw,
        vhdr_path,
        config["CHANNEL_ALIASES"],
        logger,
        montage_name=config.get("MONTAGE", "colin27_1005"),
    )
    if set(raw.ch_names) != set(reference_channel_order):
        raise ValueError(f"[{sub_id}] Channel set mismatch against canonical 127.")
    raw.reorder_channels(reference_channel_order)

    # 5. Bad channel detection & interpolation BEFORE average reference
    bad_channels = detect_and_handle_bad_channels(
        raw,
        config["BAD_CHANNELS"],
        logger,
        sub_id,
        no_position_chs=no_position_chs,
    )
    if config["BAD_CHANNELS"].get("interpolate", True) and len(raw.info["bads"]) > 0:
        raw.interpolate_bads(reset_bads=True, verbose=False)

    # 6. Behavioral event parsing at 1000 Hz
    beh_cfg = config.get("BEHAVIOR", {})
    events_ft_1000, df_ft_meta, events_dist_1000, df_dist_meta, dist_beh_stats = (
        extract_all_behavioral_events(
            events_tsv_path=events_tsv_path,
            sub_id=sub_id,
            vmrk_boundary_sec=boundary_onsets_sec,
            sfreq=orig_sfreq,
            rt_min=float(beh_cfg.get("rt_min_sec", 0.100)),
            rt_max=float(beh_cfg.get("rt_max_sec", 1.500)),
            rt_fast_ms=float(beh_cfg.get("rt_fast_ms", 450.0)),
            rt_slow_ms=float(beh_cfg.get("rt_slow_ms", 550.0)),
        )
    )

    events_combined_1000 = (
        np.vstack([events_ft_1000, events_dist_1000])
        if len(events_dist_1000) > 0
        else events_ft_1000.copy()
    )
    # Keep sorted by sample; track source class tag cleanly via event code (1, 2, 3)
    if events_combined_1000[:, 0].min() < raw.first_samp or events_combined_1000[:, 0].max() > raw.last_samp:
        raise RuntimeError(f"[{sub_id}] Event sample outside cropped raw bounds.")

    # 7. Resample to 250 Hz synchronously with events
    resample_freq = float(config["RESAMPLE_FREQ"])
    if orig_sfreq != resample_freq:
        raw, events_combined_res = raw.resample(
            resample_freq, events=events_combined_1000, verbose=False
        )
    else:
        events_combined_res = events_combined_1000.copy()

    n_ft = len(events_ft_1000)
    events_ft_res = events_combined_res[:n_ft]
    events_dist_res = events_combined_res[n_ft:]

    # 8. Notch 50 Hz + Bandpass 0.5-40 Hz (zero-phase FIR)
    filter_cfg = config["FILTER"]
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

    # 9. Average Reference + lock canonical order
    raw.set_eeg_reference(ref_channels=config["REFERENCE"], projection=False, verbose=False)
    raw.reorder_channels(reference_channel_order)

    # 10. FastICA fit on 1.0 Hz highpass copy with reject_by_annotation=True
    ica_cfg = config["ICA"]
    raw_for_ica = raw.copy().filter(
        l_freq=ica_cfg["high_pass"],
        h_freq=None,
        picks="eeg",
        verbose=False,
    )
    data_rank = int(mne.compute_rank(raw_for_ica, rank="info")["eeg"])
    fit_n_components = min(int(ica_cfg["n_components"]), data_rank)

    ica = mne.preprocessing.ICA(
        n_components=fit_n_components,
        method=ica_cfg["method"],
        random_state=ica_cfg["random_state"],
        max_iter="auto",
        verbose=False,
    )
    ica.fit(raw_for_ica, reject_by_annotation=True, verbose=False)

    available_eog = [ch for ch in ica_cfg["eog_channels"] if ch in raw.ch_names]
    eog_inds: List[int] = []
    if available_eog:
        found_inds, _ = ica.find_bads_eog(
            raw,
            ch_name=available_eog,
            threshold=ica_cfg["threshold"],
            verbose=False,
        )
        eog_inds = sorted(set(int(ic) for ic in found_inds))

    ica.exclude = eog_inds
    ica.apply(raw, verbose=False)
    raw.reorder_channels(reference_channel_order)

    epoch_cfg = config["EPOCHS"]
    reject_criteria = dict(eeg=float(epoch_cfg["reject_amp"]))

    # 11. Epoch Distractor CR
    epochs_dist = mne.Epochs(
        raw,
        events=events_dist_res,
        event_id={"Distractor_CR": 3},
        tmin=epoch_cfg["tmin"],
        tmax=epoch_cfg["tmax"],
        baseline=tuple(epoch_cfg["baseline"]),
        reject=reject_criteria,
        reject_by_annotation=True,
        metadata=df_dist_meta.copy(),
        preload=True,
        verbose=False,
    )
    if list(epochs_dist.ch_names) != reference_channel_order:
        raise RuntimeError(f"[{sub_id}] Distractor epoch channel order mismatch.")

    X_dist = epochs_dist.get_data().astype(np.float32)
    meta_dist = epochs_dist.metadata.reset_index(drop=True).copy()
    meta_dist["trial_idx"] = np.arange(len(meta_dist), dtype=np.int64)
    meta_dist = meta_dist[DIST_METADATA_COLUMNS]

    drop_dist = parse_drop_log_reasons(epochs_dist, raw)
    stats = {
        "subject_id": sub_id,
        "bad_channels_interpolated": bad_channels,
        "data_rank": data_rank,
        "ica_eog_excluded": eog_inds,
        **dist_beh_stats,
        "n_dist_cr_kept": int(len(meta_dist)),
        "dist_drop_rate_pct": round(
            (dist_beh_stats["n_dist_cr_behavioral"] - len(meta_dist))
            / max(dist_beh_stats["n_dist_cr_behavioral"], 1)
            * 100.0,
            2,
        ),
        "dist_amp_rejected": int(drop_dist["amplitude_rejected"]),
        "dist_annot_rejected": int(drop_dist["annotation_rejected"]),
        "dist_boundary_or_other": int(drop_dist["boundary_or_other"]),
    }

    result: Dict[str, Any] = {
        "X_dist": X_dist,
        "meta_dist": meta_dist,
        "stats": stats,
    }

    if also_epoch_ft:
        epochs_ft = mne.Epochs(
            raw,
            events=events_ft_res,
            event_id={"Frequent": 1, "Target": 2},
            tmin=epoch_cfg["tmin"],
            tmax=epoch_cfg["tmax"],
            baseline=tuple(epoch_cfg["baseline"]),
            reject=reject_criteria,
            reject_by_annotation=True,
            metadata=df_ft_meta.copy(),
            preload=True,
            verbose=False,
        )
        if list(epochs_ft.ch_names) != reference_channel_order:
            raise RuntimeError(f"[{sub_id}] FT epoch channel order mismatch.")
        meta_ft = epochs_ft.metadata.reset_index(drop=True).copy()
        meta_ft["trial_idx"] = np.arange(len(meta_ft), dtype=np.int64)
        result["X_ft"] = epochs_ft.get_data().astype(np.float32)
        result["meta_ft"] = meta_ft

    return result


def _save_dist_cache(
    cache_path: Path,
    X_dist: np.ndarray,
    meta_dist: pd.DataFrame,
    stats: Dict[str, Any],
    channel_names: List[str],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".tmp.npz")
    payload = {
        "X_dist": X_dist.astype(np.float32),
        "meta_dist_json": np.array(meta_dist.to_json(orient="records")),
        "stats_json": np.array(json.dumps(_to_json_serializable(stats))),
        "channel_names": np.array(channel_names),
    }
    with open(tmp_path, "wb") as f:
        np.savez(f, **payload)
    tmp_path.replace(cache_path)


def _load_dist_cache(
    cache_path: Path,
    expected_channels: List[str],
    expected_n_times: int,
) -> Optional[Dict[str, Any]]:
    if not cache_path.exists():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as d:
            if d["channel_names"].tolist() != expected_channels:
                return None
            X_dist = np.asarray(d["X_dist"], dtype=np.float32)
            if X_dist.ndim != 3 or X_dist.shape[1:] != (len(expected_channels), expected_n_times):
                return None
            meta_records = json.loads(str(d["meta_dist_json"].item()))
            stats = json.loads(str(d["stats_json"].item()))
        meta_dist = pd.DataFrame(meta_records, columns=DIST_METADATA_COLUMNS)
        return {"X_dist": X_dist, "meta_dist": meta_dist, "stats": stats}
    except Exception:
        return None


def run_parity_gate(
    vhdr_map: Dict[str, Path],
    config: Dict[str, Any],
    reference_channel_order: List[str],
    processed_dir: Path,
    out_dir: Path,
    logger: logging.Logger,
    parity_subjects: Sequence[str] = PARITY_GATE_SUBJECTS,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Run MANDATORY Parity Gate comparing reproduced Frequent+Target vs on-disk X_clean.npy."""
    logger.info("=" * 72)
    logger.info(f"RUNNING MANDATORY V2.5 PARITY GATE on {list(parity_subjects)}")
    logger.info("=" * 72)

    X_disk_all = np.load(processed_dir / "X_clean.npy", mmap_mode="r")
    meta_disk_all = pd.read_csv(processed_dir / "metadata.csv")

    gate_records: Dict[str, Any] = {}
    cached_outputs: Dict[str, Dict[str, Any]] = {}
    gate_passed = True
    failure_reasons: List[str] = []

    for sub_id in parity_subjects:
        if sub_id not in vhdr_map:
            raise FileNotFoundError(f"Missing raw .vhdr for parity gate subject {sub_id}")

        res = process_subject_v25_for_distractor(
            vhdr_path=vhdr_map[sub_id],
            config=config,
            reference_channel_order=reference_channel_order,
            logger=logger,
            also_epoch_ft=True,
        )
        X_repro = res["X_ft"]
        meta_repro = res["meta_ft"]

        disk_mask = (meta_disk_all["subject_id"].astype(str) == sub_id).to_numpy()
        disk_idx = np.where(disk_mask)[0]
        X_disk = np.asarray(X_disk_all[disk_idx], dtype=np.float32)
        meta_disk = meta_disk_all.iloc[disk_idx].reset_index(drop=True)

        n_repro = int(len(meta_repro))
        n_disk = int(len(meta_disk))
        count_match = n_repro == n_disk

        uid_match = (
            meta_repro["trial_uid"].astype(str).tolist()
            == meta_disk["trial_uid"].astype(str).tolist()
        )
        label_match = np.array_equal(
            meta_repro["label"].to_numpy(dtype=np.int64),
            meta_disk["label"].to_numpy(dtype=np.int64),
        )
        onset_match = np.array_equal(
            meta_repro["onset_sample"].to_numpy(dtype=np.int64),
            meta_disk["onset_sample"].to_numpy(dtype=np.int64),
        ) and np.allclose(
            meta_repro["onset_sec"].to_numpy(dtype=np.float64),
            meta_disk["onset_sec"].to_numpy(dtype=np.float64),
            atol=1e-9,
        )

        if count_match and X_repro.shape == X_disk.shape:
            abs_diff_uv = np.abs(X_repro.astype(np.float64) - X_disk.astype(np.float64)) * 1e6
            max_abs_diff_uv = float(np.max(abs_diff_uv))
            mean_abs_diff_uv = float(np.mean(abs_diff_uv))
            allclose_ok = bool(np.allclose(X_repro, X_disk, rtol=1e-4, atol=1e-7))
        else:
            max_abs_diff_uv = float("inf")
            mean_abs_diff_uv = float("inf")
            allclose_ok = False

        sub_ok = bool(
            count_match
            and uid_match
            and label_match
            and onset_match
            and allclose_ok
            and (max_abs_diff_uv <= 0.5)
        )
        if not sub_ok:
            gate_passed = False
            failure_reasons.append(
                f"{sub_id}: count_match={count_match} ({n_repro} vs {n_disk}), "
                f"uid_match={uid_match}, label_match={label_match}, onset_match={onset_match}, "
                f"allclose_ok={allclose_ok}, max_abs_diff_uV={max_abs_diff_uv:.6f}"
            )

        gate_records[sub_id] = {
            "passed": sub_ok,
            "n_epochs_repro": n_repro,
            "n_epochs_disk": n_disk,
            "count_match": bool(count_match),
            "trial_uid_match": bool(uid_match),
            "label_match": bool(label_match),
            "onset_match": bool(onset_match),
            "allclose_rtol1e4_atol1e7": bool(allclose_ok),
            "max_abs_diff_uV": max_abs_diff_uv,
            "mean_abs_diff_uV": mean_abs_diff_uv,
            "bad_channels_interpolated": res["stats"]["bad_channels_interpolated"],
            "ica_eog_excluded": res["stats"]["ica_eog_excluded"],
            "n_dist_cr_kept": res["stats"]["n_dist_cr_kept"],
            "fa_dist_rate_pct": res["stats"]["fa_dist_rate_pct"],
        }
        logger.info(
            f"[PARITY {sub_id}] pass={sub_ok} | N={n_repro}/{n_disk} | "
            f"uid={uid_match} lbl={label_match} ts={onset_match} | "
            f"max_diff={max_abs_diff_uv:.6f} uV | mean_diff={mean_abs_diff_uv:.6f} uV"
        )
        cached_outputs[sub_id] = {
            "X_dist": res["X_dist"],
            "meta_dist": res["meta_dist"],
            "stats": res["stats"],
        }

    gate_payload = {
        "parity_gate_passed": gate_passed,
        "criteria": {
            "rtol": 1e-4,
            "atol_volts": 1e-7,
            "hard_stop_max_abs_diff_uV": 0.5,
        },
        "failure_reasons": failure_reasons,
        "subjects": gate_records,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    gate_path = out_dir / "distractor_parity_gate.json"
    with open(gate_path, "w", encoding="utf-8") as f:
        json.dump(_to_json_serializable(gate_payload), f, indent=2)

    if not gate_passed:
        raise RuntimeError(
            "MANDATORY PARITY GATE FAILED! Halting before full extraction.\n"
            + "\n".join(failure_reasons)
        )

    logger.info("PARITY GATE PASSED across all 4 edge-case subjects!")
    return gate_payload, cached_outputs


def run_extraction(
    data_dir: Path = Path("data/processed"),
    raw_dir: Path = Path("data/raw/oddball_data"),
    out_dir: Path = Path("data/processed/distractor_rq3"),
    *,
    resume: bool = True,
    parity_only: bool = False,
) -> Path:
    t0 = time.perf_counter()
    logger = _build_logger(out_dir / "extract_distractor_cr.log")

    meta_clean = pd.read_csv(data_dir / "metadata.csv")
    clean_subjects = sorted(meta_clean["subject_id"].astype(str).unique().tolist(), key=natural_sort_key)
    if len(clean_subjects) != 39:
        raise ValueError(f"Expected 39 clean subjects in metadata.csv, got {len(clean_subjects)}")

    all_vhdr_files = sorted(list(raw_dir.rglob("*.vhdr")), key=natural_sort_key)
    vhdr_map = {extract_subject_id(p): p for p in all_vhdr_files}
    missing_raw = [s for s in clean_subjects if s not in vhdr_map]
    if missing_raw:
        raise FileNotFoundError(f"Missing raw .vhdr files for subjects: {missing_raw}")

    cfg = dict(CONFIG)
    cfg["RAW_DIR"] = raw_dir
    cfg["PROCESSED_DIR"] = data_dir
    reference_channel_order = get_canonical_127_channels(
        raw_dir, channel_aliases=cfg["CHANNEL_ALIASES"], logger=logger
    )
    if reference_channel_order != CANONICAL_127_CHANNELS:
        raise RuntimeError("Canonical 127 channel order mismatch against CANONICAL_127_CHANNELS.")

    expected_n_times = int(
        np.round((float(cfg["EPOCHS"]["tmax"]) - float(cfg["EPOCHS"]["tmin"])) * float(cfg["RESAMPLE_FREQ"]))
    ) + 1

    # Step 1: MANDATORY PARITY GATE
    gate_payload, gate_cached = run_parity_gate(
        vhdr_map=vhdr_map,
        config=cfg,
        reference_channel_order=reference_channel_order,
        processed_dir=data_dir,
        out_dir=out_dir,
        logger=logger,
    )
    if parity_only:
        logger.info("Parity-only mode complete. Exiting cleanly.")
        return out_dir / "distractor_parity_gate.json"

    # Step 2: Full 39-subject extraction (using gate_cached for the 4 gate subjects)
    per_sub_dir = out_dir / "per_subject"
    dist_arrays: List[np.ndarray] = []
    dist_metas: List[pd.DataFrame] = []
    per_subject_stats: List[Dict[str, Any]] = []

    for idx, sub_id in enumerate(clean_subjects, start=1):
        cache_path = per_sub_dir / f"{sub_id}_dist.npz"
        if sub_id in gate_cached:
            sub_out = gate_cached[sub_id]
            _save_dist_cache(
                cache_path,
                sub_out["X_dist"],
                sub_out["meta_dist"],
                sub_out["stats"],
                reference_channel_order,
            )
            src_tag = "parity_gate"
        else:
            loaded = (
                _load_dist_cache(cache_path, reference_channel_order, expected_n_times)
                if resume
                else None
            )
            if loaded is not None:
                sub_out = loaded
                src_tag = "cache"
            else:
                sub_out = process_subject_v25_for_distractor(
                    vhdr_path=vhdr_map[sub_id],
                    config=cfg,
                    reference_channel_order=reference_channel_order,
                    logger=logger,
                    also_epoch_ft=False,
                )
                _save_dist_cache(
                    cache_path,
                    sub_out["X_dist"],
                    sub_out["meta_dist"],
                    sub_out["stats"],
                    reference_channel_order,
                )
                src_tag = "fresh"

        X_s = sub_out["X_dist"]
        m_s = sub_out["meta_dist"]
        st_s = sub_out["stats"]

        if len(m_s) == 0:
            raise RuntimeError(f"[{sub_id}] Zero clean Distractor CR epochs kept!")
        if not np.isfinite(X_s).all():
            raise ValueError(f"[{sub_id}] NaN/Inf in X_dist!")

        dist_arrays.append(X_s)
        dist_metas.append(m_s)
        per_subject_stats.append(st_s)
        logger.info(
            f"[{idx:02d}/39] {sub_id} ({src_tag}): kept={st_s['n_dist_cr_kept']}/"
            f"{st_s['n_dist_cr_behavioral']} (raw={st_s['n_dist_raw']}, "
            f"FA={st_s['n_dist_fa']} [{st_s['fa_dist_rate_pct']:.2f}%], "
            f"low_fa={st_s['low_fa_subgroup']})"
        )

    X_all = np.concatenate(dist_arrays, axis=0).astype(np.float32)
    meta_all = pd.concat(dist_metas, ignore_index=True)[DIST_METADATA_COLUMNS]

    assert X_all.shape == (len(meta_all), 127, expected_n_times)
    assert meta_all["trial_uid"].is_unique
    assert np.isfinite(X_all).all()

    np.save(out_dir / "X_distractor_cr.npy", X_all)
    meta_all.to_csv(out_dir / "metadata_distractor_cr.csv", index=False)

    per_sub_counts = meta_all.groupby("subject_id").size().to_numpy(dtype=np.float64)
    n_low_fa = sum(1 for st in per_subject_stats if st["low_fa_subgroup"])
    n_high_fa = len(per_subject_stats) - n_low_fa
    elapsed_sec = round(time.perf_counter() - t0, 2)

    gate_payload["extraction_summary"] = {
        "n_subjects": len(per_subject_stats),
        "total_distractor_cr_kept": int(len(meta_all)),
        "shape": list(X_all.shape),
        "dtype": str(X_all.dtype),
        "per_subject_kept_mean": float(np.mean(per_sub_counts)),
        "per_subject_kept_std": float(np.std(per_sub_counts, ddof=1)),
        "per_subject_kept_median": float(np.median(per_sub_counts)),
        "per_subject_kept_q25": float(np.percentile(per_sub_counts, 25.0)),
        "per_subject_kept_q75": float(np.percentile(per_sub_counts, 75.0)),
        "per_subject_kept_min": int(np.min(per_sub_counts)),
        "per_subject_kept_max": int(np.max(per_sub_counts)),
        "n_low_fa_subjects_lt10pct": int(n_low_fa),
        "n_high_fa_subjects_ge10pct": int(n_high_fa),
        "elapsed_sec": elapsed_sec,
        "per_subject": per_subject_stats,
    }
    with open(out_dir / "distractor_parity_gate.json", "w", encoding="utf-8") as f:
        json.dump(_to_json_serializable(gate_payload), f, indent=2)

    logger.info(
        f"Saved X_distractor_cr.npy {X_all.shape} & metadata_distractor_cr.csv "
        f"({len(meta_all)} rows, {n_low_fa} low-FA / {n_high_fa} high-FA) in {elapsed_sec}s"
    )
    return out_dir / "X_distractor_cr.npy"


def main(argv: Optional[Sequence[str]] = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Extract Distractor CR with V2.5 Parity Gate.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/oddball_data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/distractor_rq3"))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--parity-only", action="store_true")
    args = parser.parse_args(argv)

    run_extraction(
        data_dir=args.data_dir,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        resume=bool(args.resume),
        parity_only=bool(args.parity_only),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

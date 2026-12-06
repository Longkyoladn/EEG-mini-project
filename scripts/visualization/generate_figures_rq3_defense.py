"""Stage 3 — Step 3: Publication-Grade 300 DPI Paper Figures (fig7 & fig8).

Strictly read-only on `fig1`–`fig6`, processed data, and existing checkpoints/metrics.
Outputs (300 DPI PNG + vector PDF):
  - results/figures/paper/fig7_rq3_distractor_control.{png,pdf}
  - results/figures/paper/fig8_defense_proof_toolkit.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.lines import Line2D

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.xai_defense.run_rq3_distractor_a1_zeroshot import P3A_FRONTAL_ROI  # noqa: E402
from src.evaluation.visualization import (  # noqa: E402
    OKABE_ITO,
    _add_sig_bracket,
    _fmt_p_text,
    _p_to_stars,
    _plot_topomap_clean,
    _save_figure,
    setup_publication_style,
)
from src.evaluation.xai_rq3 import (  # noqa: E402
    EOG_ROI,
    LEFT_MOTOR_ROI,
    P300_ROI,
    create_colin27_info,
    get_time_window_masks,
    load_channel_names,
)


def _get_exact_topomap_xy(info: mne.Info) -> np.ndarray:
    """Extract exact 2D (x, y) sensor coordinates used by mne.viz.plot_topomap."""
    fig_tmp, ax_tmp = plt.subplots(figsize=(2, 2))
    mne.viz.plot_topomap(
        np.zeros(len(info["ch_names"])),
        info,
        axes=ax_tmp,
        sensors=True,
        contours=0,
        outlines="head",
        extrapolate="head",
        show=False,
    )
    coords = None
    for coll in ax_tmp.collections:
        offs = coll.get_offsets()
        if len(offs) == len(info["ch_names"]):
            coords = np.asarray(offs, dtype=np.float64).copy()
            break
    plt.close(fig_tmp)
    if coords is None:
        raise RuntimeError("Could not extract 2D sensor coordinates from MNE plot_topomap.")
    return coords


# ==============================================================================
# FIGURE 7 — RQ3 MOTOR-FREE DISTRACTOR CR CONTROL (4-PANEL)
# ==============================================================================
def plot_fig7_rq3_distractor_control(
    metrics_dir: Path,
    data_dir: Path,
    out_dir: Path,
) -> Tuple[Path, Path]:
    setup_publication_style()

    a1 = json.loads((metrics_dir / "rq3_distractor_a1_zeroshot.json").read_text(encoding="utf-8"))
    a2 = json.loads((metrics_dir / "rq3_distractor_a2_loso.json").read_text(encoding="utf-8"))
    b4 = json.loads((metrics_dir / "defense_toolkit" / "b4_statistical_proof.json").read_text(encoding="utf-8"))
    b5 = json.loads((metrics_dir / "defense_toolkit" / "b5_xai_faithfulness.json").read_text(encoding="utf-8"))
    loso_j = json.loads((metrics_dir / "metrics_dl2_loso_p300_atcnet.json").read_text(encoding="utf-8"))

    tgt_cache = np.load(metrics_dir / "xai_loso_cache.npz", allow_pickle=False)
    dist_cache = np.load(metrics_dir / "xai_loso_distractor_cache.npz", allow_pickle=False)

    channel_names = load_channel_names(data_dir)
    info = create_colin27_info(channel_names)
    sensor_xy = _get_exact_topomap_xy(info)
    ch_to_idx = {ch: i for i, ch in enumerate(channel_names)}

    times_ms = dist_cache["times_ms"].astype(np.float64)
    win_masks = get_time_window_masks(times_ms)
    mask_300_600 = win_masks["p300"]

    fig = plt.figure(figsize=(14.4, 10.2), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.26, figure=fig)

    # ------------------------------------------------------------------
    # PANEL A: A1 Zero-Shot Hierarchy (P(Target | class), N=39)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    p_freq = np.array([float(r["prob_freq_mean"]) for r in a1["per_subject"]], dtype=np.float64)
    p_dist = np.array([float(r["prob_dist_mean"]) for r in a1["per_subject"]], dtype=np.float64)
    p_tgt = np.array([float(r["prob_tgt_mean"]) for r in a1["per_subject"]], dtype=np.float64)

    cols_a = [OKABE_ITO["blue"], OKABE_ITO["yellow"], OKABE_ITO["orange"]]
    bp = ax_a.boxplot(
        [p_freq, p_dist, p_tgt],
        positions=[0, 1, 2],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", lw=1.8),
        whiskerprops=dict(lw=1.0, color=OKABE_ITO["black"]),
        capprops=dict(lw=1.0, color=OKABE_ITO["black"]),
    )
    for patch, col in zip(bp["boxes"], cols_a):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        patch.set_edgecolor(OKABE_ITO["black"])
        patch.set_linewidth(0.8)

    rng_j = np.random.default_rng(42)
    jit = rng_j.uniform(-0.07, 0.07, size=len(p_freq))
    for i in range(len(p_freq)):
        ax_a.plot(
            [0 + jit[i], 1 + jit[i], 2 + jit[i]],
            [p_freq[i], p_dist[i], p_tgt[i]],
            color=OKABE_ITO["grey"],
            alpha=0.22,
            lw=0.75,
            zorder=1,
        )
    for x_pos, vals, col in zip([0, 1, 2], [p_freq, p_dist, p_tgt], cols_a):
        ax_a.scatter(
            x_pos + jit,
            vals,
            s=18,
            color=col,
            edgecolors="white",
            linewidths=0.4,
            alpha=0.88,
            zorder=3,
        )

    means_a = [float(np.mean(p_freq)), float(np.mean(p_dist)), float(np.mean(p_tgt))]
    for x_pos, mv in zip([0, 1, 2], means_a):
        ax_a.text(
            x_pos + 0.25,
            mv,
            f"μ={mv:.3f}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=OKABE_ITO["black"],
        )

    p_df = float(a1["wilcoxon_tests"]["prob_dist_vs_freq"]["wilcoxon_p"])
    p_dt = float(a1["wilcoxon_tests"]["prob_dist_vs_target"]["wilcoxon_p"])
    _add_sig_bracket(ax_a, 0, 1, 0.96, 0.025, f"**** ({_fmt_p_text(p_df)})", fontsize=7.8)
    _add_sig_bracket(ax_a, 1, 2, 1.045, 0.025, f"**** ({_fmt_p_text(p_dt)})", fontsize=7.8)

    zs_roc = float(a1["behavioral_prob_metrics_39sub"]["zeroshot_dist_vs_freq_roc_auc"]["mean"])
    zs_pr = float(a1["behavioral_prob_metrics_39sub"]["zeroshot_dist_vs_freq_pr_auc"]["mean"])
    ax_a.text(
        0.97,
        0.04,
        f"Zero-Shot Dist vs Freq:\nROC-AUC = {zs_roc:.3f}\nPR-AUC = {zs_pr:.3f}",
        transform=ax_a.transAxes,
        va="bottom",
        ha="right",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F9FAFB", edgecolor="#D1D5DB", alpha=0.95),
    )

    ax_a.set_xticks([0, 1, 2])
    ax_a.set_xticklabels(["Frequent CR\n(y = 0)", "Distractor CR\n(Motor-Free)", "Target Hit\n(y = 1)"])
    ax_a.set_xlim(-0.45, 2.58)
    ax_a.set_ylim(-0.03, 1.15)
    ax_a.set_ylabel("Mean Predicted P(Target | Trial)")
    ax_a.set_title("A. A1 Zero-Shot P(Target) Hierarchy (N = 39 LOSO)", pad=10)
    ax_a.grid(True, axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # PANEL B: A2 Full-Window LOSO Performance & Inhibited-LRP Check
    # ------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, width_ratios=[1.65, 0.95], subplot_spec=gs[0, 1], wspace=0.28)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    loso_sum = loso_j["summary"]
    b4_valf1 = b4["threshold_objective_ablation_loso"]["strategies"]["val_f1"]["f1_target"]
    a2_sum = a2["performance_summary_39sub"]

    tgt_means = [
        float(loso_sum["roc_auc"]["mean"]),
        float(loso_sum["pr_auc"]["mean"]),
        float(loso_sum["balanced_accuracy"]["mean"]),
        float(b4_valf1["mean"]),
    ]
    tgt_stds = [
        float(loso_sum["roc_auc"]["std"]),
        float(loso_sum["pr_auc"]["std"]),
        float(loso_sum["balanced_accuracy"]["std"]),
        float(b4_valf1["std"]),
    ]
    dist_means = [
        float(a2_sum["roc_auc"]["mean"]),
        float(a2_sum["pr_auc"]["mean"]),
        float(a2_sum["balanced_accuracy"]["mean"]),
        float(a2_sum["f1_distractor_at_val_f1_thr"]["mean"]),
    ]
    dist_stds = [
        float(a2_sum["roc_auc"]["std"]),
        float(a2_sum["pr_auc"]["std"]),
        float(a2_sum["balanced_accuracy"]["std"]),
        float(a2_sum["f1_distractor_at_val_f1_thr"]["std"]),
    ]

    x_b = np.arange(4)
    bw = 0.36
    bars_t = ax_b1.bar(
        x_b - bw / 2,
        tgt_means,
        yerr=tgt_stds,
        width=bw,
        color=OKABE_ITO["orange"],
        alpha=0.88,
        capsize=3,
        label="Target vs Freq (LOSO)",
    )
    bars_d = ax_b1.bar(
        x_b + bw / 2,
        dist_means,
        yerr=dist_stds,
        width=bw,
        color=OKABE_ITO["green"],
        alpha=0.88,
        capsize=3,
        label="Distractor CR vs Freq (A2)",
    )
    for bars in (bars_t, bars_d):
        for bar in bars:
            h = bar.get_height()
            ax_b1.text(
                bar.get_x() + bar.get_width() / 2,
                0.34,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color="white",
                rotation=90,
            )

    ax_b1.set_xticks(x_b)
    ax_b1.set_xticklabels(["ROC-AUC", "PR-AUC", "Balanced\nAcc", "F1\n(val_f1)"], fontsize=8.3)
    ax_b1.set_ylim(0.30, 1.13)
    ax_b1.set_ylabel("Score (Mean ± SD, N = 39)")
    ax_b1.set_title("B1. Full-Window LOSO Decoding", pad=10)
    ax_b1.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.5)
    ax_b1.grid(True, axis="y", alpha=0.25)

    # Panel B2: Inhibited-LRP FA_Dist Subgroup PR-AUC check
    fa_pr = a2["fa_dist_subgroup_sensitivity"]["metrics"]["pr_auc"]
    pr_low = np.array([float(r["pr_auc"]) for r in a2["per_subject"] if bool(r["low_fa_subgroup"])])
    pr_high = np.array([float(r["pr_auc"]) for r in a2["per_subject"] if not bool(r["low_fa_subgroup"])])
    m_low, s_low = float(fa_pr["low_fa_lt10"]["mean"]), float(fa_pr["low_fa_lt10"]["std"])
    m_high, s_high = float(fa_pr["high_fa_ge10"]["mean"]), float(fa_pr["high_fa_ge10"]["std"])
    p_fa = float(fa_pr["mann_whitney_u"]["p_value"])

    ax_b2.bar(
        [0, 1],
        [m_low, m_high],
        yerr=[s_low, s_high],
        width=0.52,
        color=[OKABE_ITO["sky"], OKABE_ITO["purple"]],
        alpha=0.82,
        capsize=3.5,
        zorder=2,
    )
    ax_b2.scatter(
        np.zeros_like(pr_low) + rng_j.uniform(-0.10, 0.10, size=len(pr_low)),
        pr_low,
        s=14,
        color=OKABE_ITO["black"],
        alpha=0.55,
        zorder=3,
    )
    ax_b2.scatter(
        np.ones_like(pr_high) + rng_j.uniform(-0.10, 0.10, size=len(pr_high)),
        pr_high,
        s=14,
        color=OKABE_ITO["black"],
        alpha=0.55,
        zorder=3,
    )
    ax_b2.text(0, 0.34, f"{m_low:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white")
    ax_b2.text(1, 0.34, f"{m_high:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="white")
    _add_sig_bracket(ax_b2, 0, 1, 1.00, 0.03, f"MW {_fmt_p_text(p_fa)}", fontsize=7.4)

    ax_b2.set_xticks([0, 1])
    ax_b2.set_xticklabels(["FA < 10%\n(N = 29)", "FA ≥ 10%\n(N = 10)"], fontsize=8.0)
    ax_b2.set_ylim(0.30, 1.13)
    ax_b2.set_ylabel("A2 PR-AUC")
    ax_b2.set_title("B2. Inhibited-LRP Check", pad=10)
    ax_b2.grid(True, axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # PANEL C: Spatiotemporal Topomap Shift (300–600 ms, Normalized |IG|)
    # ------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 0], wspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    tgt_subs = [str(s) for s in tgt_cache["loso_subjects"].tolist()]
    dist_subs = [str(s) for s in dist_cache["loso_subjects"].tolist()]
    if tgt_subs != dist_subs:
        tpos = {s: i for i, s in enumerate(tgt_subs)}
        tgt_abs = tgt_cache["loso_target_abs_ig_zero"][[tpos[s] for s in dist_subs]].astype(np.float64)
    else:
        tgt_abs = tgt_cache["loso_target_abs_ig_zero"].astype(np.float64)
    dist_abs = dist_cache["loso_dist_abs_ig"].astype(np.float64)

    topo_tgt = tgt_abs[:, :, mask_300_600].mean(axis=(0, 2))
    topo_dist = dist_abs[:, :, mask_300_600].mean(axis=(0, 2))
    topo_tgt_norm = topo_tgt / max(float(np.max(topo_tgt)), 1e-15)
    topo_dist_norm = topo_dist / max(float(np.max(topo_dist)), 1e-15)

    im_c1 = _plot_topomap_clean(topo_tgt_norm, info, ax_c1, cmap="viridis", vlim=(0.25, 1.0), sensors=False)
    im_c2 = _plot_topomap_clean(topo_dist_norm, info, ax_c2, cmap="viridis", vlim=(0.25, 1.0), sensors=False)

    # Highlight 4 distinct ROIs cleanly on both topomaps
    roi_styles = [
        ("P3a Frontal", P3A_FRONTAL_ROI, "^", "#38BDF8", "#0C4A6E", 34),
        ("P300 Parietal", P300_ROI, "o", "#FFFFFF", "#111827", 30),
        ("Left Motor", LEFT_MOTOR_ROI, "s", "#FB7185", "#881337", 32),
        ("EOG ROI", EOG_ROI, "X", "#FACC15", "#111827", 34),
    ]
    for ax_t in (ax_c1, ax_c2):
        for _, ch_list, mk, fc, ec, sz in roi_styles:
            idxs = [ch_to_idx[c] for c in ch_list]
            ax_t.scatter(
                sensor_xy[idxs, 0],
                sensor_xy[idxs, 1],
                marker=mk,
                s=sz,
                facecolor=fc,
                edgecolor=ec,
                linewidths=0.65,
                zorder=5,
            )

    ax_c1.set_title("C1. Target vs Freq\nNormalized |IG| (300–600 ms)", fontsize=9.3, pad=6)
    ax_c2.set_title("C2. Distractor CR vs Freq\nNormalized |IG| (300–600 ms)", fontsize=9.3, pad=6)

    cbar = fig.colorbar(im_c2, ax=[ax_c1, ax_c2], fraction=0.032, pad=0.03, shrink=0.78)
    cbar.set_label("Normalized |IG| Density", fontsize=8.2)

    roi_handles = [
        Line2D([0], [0], marker=mk, color="none", markerfacecolor=fc, markeredgecolor=ec, markersize=6.2, label=lbl)
        for lbl, _, mk, fc, ec, _ in roi_styles
    ]
    ax_c1.legend(
        handles=roi_handles,
        loc="upper center",
        bbox_to_anchor=(1.08, -0.02),
        ncol=4,
        frameon=True,
        framealpha=0.92,
        edgecolor="#E5E7EB",
        fontsize=7.3,
        handletextpad=0.3,
        columnspacing=0.9,
    )

    # ------------------------------------------------------------------
    # PANEL D: Decisive Quantitative XAI Dissociation (N=39, Zero-Baseline)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    xai_z = a2["xai_comparison_zero_baseline"]["metrics"]
    b5_a2 = b5["a2_anterior_shift_vs_eog_control"]["metrics"]

    comp_specs = [
        (
            "Motor Lat.\n(L−R)/(L+R)",
            xai_z["motor_laterality"]["target_vs_freq"],
            xai_z["motor_laterality"]["distractor_vs_freq"],
            xai_z["motor_laterality"]["paired_wilcoxon_dist_vs_target"]["wilcoxon_p"],
        ),
        (
            "P300 /\nLeft Motor",
            xai_z["p300_to_left_motor"]["target_vs_freq"],
            xai_z["p300_to_left_motor"]["distractor_vs_freq"],
            xai_z["p300_to_left_motor"]["paired_wilcoxon_dist_vs_target"]["wilcoxon_p"],
        ),
        (
            "P3a /\nP300",
            xai_z["p3a_to_p300"]["target_vs_freq"],
            xai_z["p3a_to_p300"]["distractor_vs_freq"],
            xai_z["p3a_to_p300"]["paired_wilcoxon_dist_vs_target"]["wilcoxon_p"],
        ),
        (
            "P3a /\nEOG",
            b5_a2["p3a_to_eog_ratio_300_600"]["target_vs_freq"],
            b5_a2["p3a_to_eog_ratio_300_600"]["distractor_vs_freq"],
            b5_a2["p3a_to_eog_ratio_300_600"]["paired_dist_vs_target"]["wilcoxon_p"],
        ),
    ]

    x_d = np.arange(len(comp_specs))
    t_m = [float(s[1]["mean"]) for s in comp_specs]
    t_s = [float(s[1]["ci95"]) if "ci95" in s[1] else 1.96 * float(s[1]["std"]) / np.sqrt(39.0) for s in comp_specs]
    d_m = [float(s[2]["mean"]) for s in comp_specs]
    d_s = [float(s[2]["ci95"]) if "ci95" in s[2] else 1.96 * float(s[2]["std"]) / np.sqrt(39.0) for s in comp_specs]
    p_vals_d = [float(s[3]) for s in comp_specs]

    ax_d.axhline(0.0, color=OKABE_ITO["grey"], ls=":", lw=0.9)
    bt = ax_d.bar(
        x_d - bw / 2,
        t_m,
        yerr=t_s,
        width=bw,
        color=OKABE_ITO["orange"],
        alpha=0.88,
        capsize=3,
        label="Target vs Freq (Mean ± 95% CI)",
    )
    bd = ax_d.bar(
        x_d + bw / 2,
        d_m,
        yerr=d_s,
        width=bw,
        color=OKABE_ITO["green"],
        alpha=0.88,
        capsize=3,
        label="Distractor CR vs Freq (Mean ± 95% CI)",
    )

    for i, (tm, ts, dm, ds, pv) in enumerate(zip(t_m, t_s, d_m, d_s, p_vals_d)):
        y_top_i = max(tm + ts, dm + ds) + 0.04
        _add_sig_bracket(
            ax_d,
            x_d[i] - bw / 2,
            x_d[i] + bw / 2,
            y_top_i,
            0.03,
            f"{_p_to_stars(pv)} ({_fmt_p_text(pv)})",
            fontsize=7.0,
        )
        ax_d.text(x_d[i] - bw / 2, max(tm, 0.02) * 0.45, f"{tm:.2f}", ha="center", va="center", fontsize=7.1, fontweight="bold", color="white" if tm > 0.35 else OKABE_ITO["black"])
        ax_d.text(x_d[i] + bw / 2, max(dm, 0.02) * 0.45 if dm > 0.35 else dm + ds + 0.015, f"{dm:.2f}", ha="center", va="center" if dm > 0.35 else "bottom", fontsize=7.1, fontweight="bold", color="white" if dm > 0.35 else OKABE_ITO["black"])

    p_dist_zero = float(a2["xai_comparison_zero_baseline"]["motor_laterality_decisive_tests"]["dist_all39_vs_zero"]["wilcoxon_p"])
    ax_d.text(
        0.02,
        0.96,
        f"Distractor Motor Lat. vs 0: {_fmt_p_text(p_dist_zero)} (n.s.)",
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F9FAFB", edgecolor="#D1D5DB", alpha=0.95),
    )

    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels([s[0] for s in comp_specs], fontsize=8.3)
    ax_d.set_ylim(-0.08, 1.98)
    ax_d.set_ylabel("Attribution Ratio / Index (300–600 ms)")
    ax_d.set_title("D. Decisive Motor-Free & Anterior-Shift Dissociation (N = 39)", pad=10)
    ax_d.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.4)
    ax_d.grid(True, axis="y", alpha=0.25)

    return _save_figure(fig, out_dir, "fig7_rq3_distractor_control")


# ==============================================================================
# FIGURE 8 — DEFENSE PROOF TOOLKIT & FAITHFULNESS CONTROLS (4-PANEL)
# ==============================================================================
def plot_fig8_defense_proof_toolkit(
    metrics_dir: Path,
    out_dir: Path,
) -> Tuple[Path, Path]:
    setup_publication_style()
    dt_dir = metrics_dir / "defense_toolkit"

    cnv_audit = json.loads((dt_dir / "cnv_baseline_audit.json").read_text(encoding="utf-8"))
    tanner_d = json.loads((dt_dir / "cnv_tanner_disentanglement.json").read_text(encoding="utf-8"))
    cs5_clean_j = json.loads((metrics_dir / "metrics_dl2_cs5_p300_atcnet_clean.json").read_text(encoding="utf-8"))
    b2 = json.loads((dt_dir / "b2_label_permutation.json").read_text(encoding="utf-8"))
    b4 = json.loads((dt_dir / "b4_statistical_proof.json").read_text(encoding="utf-8"))
    b5 = json.loads((dt_dir / "b5_xai_faithfulness.json").read_text(encoding="utf-8"))
    loso_j = json.loads((metrics_dir / "metrics_dl2_loso_p300_atcnet.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(14.4, 10.2), constrained_layout=False)
    gs = gridspec.GridSpec(2, 2, hspace=0.34, wspace=0.24, figure=fig)

    # ------------------------------------------------------------------
    # PANEL A: Negative Controls & CNV Sensitivity (Protocol-Separated)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    c3_strict = cnv_audit["check3_zero_cost_carryover_control"]["summary"]["strict_history_matched_prev_frequent"]
    post_only_5f = tanner_d["test3_post_stim_only_baseline_none_cs5"]["five_fold_summary"]
    b3_atc = cnv_audit["check4_b3_baseline_only_negative_control"]["p300_atcnet_post_scaling_zeroed"]["summary"]
    b3_causal = tanner_d["test2_tanner_causal_vs_zerophase_3x2"]["branches"]["0.5hz_causal"]["prev_frequent_only"]["groupkfold5_logreg_prestim"]
    b2_cs5 = b2["cs5_all_5folds"]["summary"]
    chance_pr = float(b2["random_pr_baseline"])

    conds_a = [
        ("Main\nLOSO", loso_j["summary"]["roc_auc"], loso_j["summary"]["pr_auc"]),
        ("Carryover-\nClean LOSO", c3_strict["roc_auc"], c3_strict["pr_auc"]),
        ("CS5\nBaselined", cs5_clean_j["summary"]["roc_auc"], cs5_clean_j["summary"]["pr_auc"]),
        ("CS5 No-Base\n[Post-Only]", post_only_5f["roc_auc"], post_only_5f["pr_auc"]),
        ("B3 Baselined\n[-200,0)", b3_atc["roc_auc"], b3_atc["pr_auc"]),
        ("B3 Causal\n0.5Hz (N=10)", b3_causal["roc_auc"], b3_causal["pr_auc"]),
        ("B2 Label\nPerm CS5", b2_cs5["roc_auc"], b2_cs5["pr_auc"]),
    ]

    x_a = np.array([0.0, 1.0, 2.35, 3.35, 4.35, 5.35, 6.35], dtype=np.float64)
    bw_a = 0.36
    roc_m = [float(c[1]["mean"]) for c in conds_a]
    roc_s = [float(c[1]["std"]) for c in conds_a]
    pr_m = [float(c[2]["mean"]) for c in conds_a]
    pr_s = [float(c[2]["std"]) for c in conds_a]

    ax_a.axvline(1.675, color=OKABE_ITO["grey"], ls="--", lw=1.0, alpha=0.7)
    ax_a.axhline(0.50, color=OKABE_ITO["blue"], ls="--", lw=0.95, alpha=0.72, label="Chance ROC-AUC (0.500)")
    ax_a.axhline(chance_pr, color=OKABE_ITO["orange"], ls=":", lw=1.1, alpha=0.85, label=f"Chance PR-AUC ({chance_pr:.3f})")

    b_roc = ax_a.bar(x_a - bw_a / 2, roc_m, yerr=roc_s, width=bw_a, color=OKABE_ITO["blue"], alpha=0.86, capsize=2.6, label="ROC-AUC (Mean ± SD)")
    b_pr = ax_a.bar(x_a + bw_a / 2, pr_m, yerr=pr_s, width=bw_a, color=OKABE_ITO["orange"], alpha=0.86, capsize=2.6, label="PR-AUC (Mean ± SD)")

    for bar, err in zip(list(b_roc) + list(b_pr), roc_s + pr_s):
        h = bar.get_height()
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            h + err + 0.018 if h < 0.7 else h * 0.50,
            f"{h:.3f}",
            ha="center",
            va="bottom" if h < 0.7 else "center",
            fontsize=6.7,
            fontweight="bold",
            color=OKABE_ITO["black"] if h < 0.7 else "white",
            rotation=90,
        )

    ax_a.text(0.50, 1.155, "LOSO (39 folds)", ha="center", va="top", fontsize=7.9, fontweight="bold", color=OKABE_ITO["black"])
    ax_a.text(4.35, 1.155, "CS5 (5 folds, 39 subs)", ha="center", va="top", fontsize=7.9, fontweight="bold", color=OKABE_ITO["black"])

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels([c[0] for c in conds_a], fontsize=7.1)
    ax_a.set_xlim(-0.55, 6.90)
    ax_a.set_ylim(0.0, 1.20)
    ax_a.set_ylabel("Score")
    ax_a.set_title("A. Negative Controls & CNV/Carryover Sensitivity", pad=10)
    ax_a.legend(loc="upper right", bbox_to_anchor=(0.995, 0.92), frameon=True, framealpha=0.93, edgecolor="none", fontsize=6.9, ncol=1)
    ax_a.grid(True, axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # PANEL B: Threshold Objective & Calibration Shift Decomposition (N=39)
    # ------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    thr_ab = b4["threshold_objective_ablation_loso"]
    per_sub = thr_ab["per_subject"]
    f1_bacc = np.array([float(r["val_bacc_f1"]) for r in per_sub])
    f1_vf1 = np.array([float(r["val_f1_f1"]) for r in per_sub])
    f1_ora = np.array([float(r["oracle_f1_upper_bound_f1"]) for r in per_sub])

    cols_b = [OKABE_ITO["grey"], OKABE_ITO["blue"], OKABE_ITO["green"]]
    bp_b = ax_b.boxplot(
        [f1_bacc, f1_vf1, f1_ora],
        positions=[0, 1, 2],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", lw=1.8),
    )
    for patch, col in zip(bp_b["boxes"], cols_b):
        patch.set_facecolor(col)
        patch.set_alpha(0.76)

    rng_b = np.random.default_rng(7)
    jit_b = rng_b.uniform(-0.06, 0.06, size=len(f1_bacc))
    for i in range(len(f1_bacc)):
        ax_b.plot([0 + jit_b[i], 1 + jit_b[i], 2 + jit_b[i]], [f1_bacc[i], f1_vf1[i], f1_ora[i]], color=OKABE_ITO["grey"], alpha=0.22, lw=0.75, zorder=1)
    for x_p, arr, col in zip([0, 1, 2], [f1_bacc, f1_vf1, f1_ora], cols_b):
        ax_b.scatter(x_p + jit_b, arr, s=17, color=col, edgecolors="white", linewidths=0.4, alpha=0.88, zorder=3)
        ax_b.text(x_p + 0.24, float(np.mean(arr)), f"μ={np.mean(arr):.4f}", va="center", ha="left", fontsize=7.9, fontweight="bold", color=OKABE_ITO["black"])

    gap = thr_ab["f1_gap_decomposition"]
    p_obj = float(thr_ab["paired_comparisons"]["val_f1_vs_val_bacc"]["f1_target"]["wilcoxon_p"])
    p_cal = float(thr_ab["paired_comparisons"]["oracle_f1_vs_val_f1"]["f1_target"]["wilcoxon_p"])
    _add_sig_bracket(ax_b, 0, 1, 1.01, 0.015, f"+{gap['objective_gap_val_f1_minus_val_bacc']:.4f} ({gap['objective_share_pct']:.1f}%)\n{_fmt_p_text(p_obj)}", fontsize=7.3)
    _add_sig_bracket(ax_b, 1, 2, 1.075, 0.015, f"+{gap['calibration_shift_gap_oracle_minus_val_f1']:.4f} ({gap['calibration_shift_share_pct']:.1f}%)\n{_fmt_p_text(p_cal)}", fontsize=7.3)

    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["Val-bAcc\n(Default)", "Val-F1\n(Zero-Leakage)", "Oracle-F1\n(Upper Bound)"])
    ax_b.set_xlim(-0.45, 2.62)
    ax_b.set_ylim(0.35, 1.155)
    ax_b.set_ylabel("Test F1-Target (39 LOSO Subjects)")
    ax_b.set_title("B. F1 Gap Decomposition: Objective vs Calibration Shift", pad=10)
    ax_b.grid(True, axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # PANEL C: Deletion Faithfulness Curve + Adebayo Inset (N=10)
    # ------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    dc = b5["deletion_faithfulness_curve"]
    ks = [0, 1, 5, 10, 20, 30]
    k0_m = float(dc["k0_clean"]["roc_auc"]["mean"])
    k0_s = float(dc["k0_clean"]["roc_auc"]["std"])

    top_m = [k0_m] + [float(dc["k_pct_results"][str(k)]["top_ig"]["roc_auc"]["mean"]) for k in ks[1:]]
    top_s = [k0_s] + [float(dc["k_pct_results"][str(k)]["top_ig"]["roc_auc"]["std"]) for k in ks[1:]]
    rnd_m = [k0_m] + [float(dc["k_pct_results"][str(k)]["random"]["roc_auc"]["mean"]) for k in ks[1:]]
    rnd_s = [k0_s] + [float(dc["k_pct_results"][str(k)]["random"]["roc_auc"]["std"]) for k in ks[1:]]
    bot_m = [k0_m] + [float(dc["k_pct_results"][str(k)]["bottom_ig"]["roc_auc"]["mean"]) for k in ks[1:]]

    ax_c.fill_between(ks, np.array(top_m) - np.array(top_s), np.array(top_m) + np.array(top_s), color=OKABE_ITO["orange"], alpha=0.18)
    ax_c.plot(ks, top_m, marker="o", lw=2.2, color=OKABE_ITO["orange"], label="Top-k% |IG| Masked (Mean ± SD)")
    ax_c.fill_between(ks, np.array(rnd_m) - np.array(rnd_s), np.array(rnd_m) + np.array(rnd_s), color=OKABE_ITO["blue"], alpha=0.14)
    ax_c.plot(ks, rnd_m, marker="s", lw=1.9, ls="--", color=OKABE_ITO["blue"], label="Random-k% Masked (3 seeds)")
    ax_c.plot(ks, bot_m, marker="^", lw=1.8, ls=":", color=OKABE_ITO["green"], label="Bottom-k% |IG| Masked")

    for k, tm in zip(ks[1:], top_m[1:]):
        if k >= 20:
            ax_c.annotate(f"{tm:.3f}", xy=(k, tm), xytext=(k, tm + 0.025), ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=OKABE_ITO["orange"])
        else:
            ax_c.annotate(f"{tm:.3f}", xy=(k, tm), xytext=(k, tm - 0.025), ha="center", va="top", fontsize=7.3, fontweight="bold", color=OKABE_ITO["orange"])
    ax_c.text(15.5, 1.005, "All k ≥ 1%: Top vs Rand p = 0.0020", fontsize=7.6, color=OKABE_ITO["black"], ha="center")

    ade = b5["adebayo_model_randomization"]
    rho_m = float(ade["spearman_rho_trained_vs_random"]["mean"])
    pb_tr = float(ade["p300_to_base_ratio"]["trained"]["mean"])
    pb_rn = float(ade["p300_to_base_ratio"]["randomized"]["mean"])
    pb_p = float(ade["p300_to_base_ratio"]["paired_wilcoxon"]["wilcoxon_p"])
    ml_tr = float(ade["motor_laterality"]["trained"]["mean"])
    ml_rn = float(ade["motor_laterality"]["randomized"]["mean"])
    ade_txt = (
        f"Adebayo Randomization (N = 10):\n"
        f"• Map Spearman ρ = {rho_m:.3f}\n"
        f"• P300/Base: {pb_tr:.2f}× → {pb_rn:.2f}× (p={pb_p:.4f})\n"
        f"• Motor Lat: {ml_tr:+.3f} → {ml_rn:+.3f}"
    )
    ax_c.text(
        0.03,
        0.04,
        ade_txt,
        transform=ax_c.transAxes,
        va="bottom",
        ha="left",
        fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#F9FAFB", edgecolor="#D1D5DB", alpha=0.96),
    )

    ax_c.set_xticks(ks)
    ax_c.set_xlim(-1.0, 31.5)
    ax_c.set_ylim(0.46, 1.04)
    ax_c.set_xlabel("Masked Spatiotemporal Features k (%)")
    ax_c.set_ylabel("Test ROC-AUC (N = 10 LOSO Folds)")
    ax_c.set_title("C. Deletion Faithfulness Curve & Adebayo Check", pad=10)
    ax_c.legend(loc="lower right", bbox_to_anchor=(0.99, 0.03), frameon=True, framealpha=0.94, edgecolor="#E5E7EB", fontsize=7.4)
    ax_c.grid(True, alpha=0.25)

    # ------------------------------------------------------------------
    # PANEL D: Bandstop vs 100%-Variance-Preserving Phase Scrambling (N=39)
    # ------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    freq_d = b5["frequency_1f_variance_and_phase_scrambling"]
    band_keys = ["sub_delta", "delta", "theta", "alpha", "beta", "gamma"]
    band_lbls = ["Sub-Delta\n(<1 Hz)", "Delta\n(1–4 Hz)", "Theta\n(4–8 Hz)", "Alpha\n(8–13 Hz)", "Beta\n(13–30 Hz)", "Gamma\n(30–40 Hz)"]

    bs_m = [float(freq_d[b]["bandstop_from_layer4"]["delta_roc_auc"]) for b in band_keys]
    bs_s = [float(freq_d[b]["bandstop_from_layer4"]["delta_roc_std"]) for b in band_keys]
    ps_m = [float(freq_d[b]["phase_scrambling_3seeds"]["delta_roc_vs_clean"]["mean_diff"]) for b in band_keys]
    ps_s = [float(freq_d[b]["phase_scrambling_3seeds"]["delta_roc_vs_clean"]["std_diff"]) for b in band_keys]
    var_rem = [float(freq_d[b]["bandstop_variance_removed_pct"]["mean"]) for b in band_keys]

    x_f = np.arange(len(band_keys))
    bw_f = 0.36
    ax_d.axhline(0.0, color=OKABE_ITO["black"], lw=0.9)
    ax_d.bar(x_f - bw_f / 2, bs_m, yerr=bs_s, width=bw_f, color=OKABE_ITO["blue"], alpha=0.86, capsize=2.8, label="Bandstop Filter (ΔROC-AUC)")
    ax_d.bar(x_f + bw_f / 2, ps_m, yerr=ps_s, width=bw_f, color=OKABE_ITO["purple"], alpha=0.86, capsize=2.8, label="FFT Phase Scramble (100% Var Kept)")

    for i, (bm, bs, pm, ps, vr) in enumerate(zip(bs_m, bs_s, ps_m, ps_s, var_rem)):
        ax_d.text(x_f[i], 0.011, f"Var: {vr:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=OKABE_ITO["black"])
        if abs(bm) > 0.02 or abs(pm) > 0.02:
            ax_d.text(x_f[i] - bw_f / 2, bm - bs - 0.010, f"{bm:+.3f}", ha="center", va="top", fontsize=6.8, color=OKABE_ITO["blue"], fontweight="bold")
            ax_d.text(x_f[i] + bw_f / 2 + 0.04, pm - ps - 0.010, f"{pm:+.3f}", ha="center", va="top", fontsize=6.8, color=OKABE_ITO["purple"], fontweight="bold")

    ax_d.set_xticks(x_f)
    ax_d.set_xticklabels(band_lbls, fontsize=7.8)
    ax_d.set_ylim(-0.275, 0.040)
    ax_d.set_ylabel("ΔROC-AUC vs Clean Baseline (N = 39)")
    ax_d.set_title("D. 1/f Variance & Phase-Scrambling Control (N = 39)", pad=10)
    ax_d.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="none", fontsize=7.5)
    ax_d.grid(True, axis="y", alpha=0.25)

    return _save_figure(fig, out_dir, "fig8_defense_proof_toolkit")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate paper figures fig7 and fig8 (300 DPI PNG + PDF).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/dl2"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/figures/paper"))
    parser.add_argument("--only-fig8", action="store_true", help="Regenerate only fig8 without touching fig7.")
    args = parser.parse_args(argv)

    if not args.only_fig8:
        p7_png, p7_pdf = plot_fig7_rq3_distractor_control(args.metrics_dir, args.data_dir, args.out_dir)
        print(f"[Fig 7] Saved {p7_png} & {p7_pdf}")
    p8_png, p8_pdf = plot_fig8_defense_proof_toolkit(args.metrics_dir, args.out_dir)
    print(f"[Fig 8] Saved {p8_png} & {p8_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

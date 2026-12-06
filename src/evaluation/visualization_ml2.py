"""Bộ hàm trực quan hóa chuẩn bài báo khoa học (300 DPI PNG + Vector PDF, bảng màu Okabe-Ito) cho ML Nhánh 2."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.features.erp_time_features import (
    BIN_EDGES_S,
    CHANNEL_PRESETS,
    ERPFeatureExtractor,
    load_data_geometry,
)

# Bảng màu Okabe-Ito thân thiện với người mù màu (đồng bộ với src/evaluation/visualization.py)
OKABE_ITO: Dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#E69F00",
    "black": "#1F2937",
    "grey": "#6B7280",
    "red": "#B91C1C",
}


def setup_publication_style() -> None:
    """Thiết lập cấu hình Matplotlib chuẩn bài báo (DejaVu Sans, 300 DPI, vector font 42)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.titlesize": 12.0,
            "figure.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    """Lưu đồng thời PNG (300 DPI) và Vector PDF rồi đóng figure."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, pdf_path


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Thiếu file JSON đầu vào: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _plot_grouped_metric_panel(
    ax: plt.Axes,
    rows_by_model: Dict[str, Dict[str, Any]],
    *,
    title: str,
    show_ylabel: bool = True,
    show_legend: bool = True,
) -> None:
    """Vẽ panel so sánh SVM / KNN / GaussianNB trên 3 chỉ số (ROC-AUC, Balanced Acc, PR-AUC)."""
    models = [("svm", "SVM"), ("knn", "KNN"), ("gnb", "GaussianNB")]
    metrics = [
        ("roc_auc", "ROC-AUC", OKABE_ITO["blue"]),
        ("bal_acc", "Balanced Acc", OKABE_ITO["green"]),
        ("pr_auc", "PR-AUC", OKABE_ITO["orange"]),
    ]

    x = np.arange(len(models), dtype=np.float64)
    width = 0.25
    offsets = (-width, 0.0, width)

    for (m_key, m_label, color), offset in zip(metrics, offsets):
        means = np.array(
            [float(rows_by_model[mk][f"{m_key}_mean"]) for mk, _ in models],
            dtype=np.float64,
        )
        stds = np.array(
            [float(rows_by_model[mk][f"{m_key}_std"]) for mk, _ in models],
            dtype=np.float64,
        )
        upper_err = np.minimum(stds, np.maximum(0.0, 1.0 - means))
        lower_err = np.minimum(stds, np.maximum(0.0, means))

        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            color=color,
            alpha=0.90,
            edgecolor=OKABE_ITO["black"],
            linewidth=0.6,
            label=m_label,
            zorder=3,
        )
        ax.errorbar(
            x + offset,
            means,
            yerr=[lower_err, upper_err],
            fmt="none",
            ecolor=OKABE_ITO["black"],
            elinewidth=1.0,
            capsize=3.0,
            zorder=4,
        )

        for xi, mean_val, up_val, bar in zip(x + offset, means, upper_err, bars):
            y_text = min(mean_val + up_val + 0.015, 1.035)
            ax.text(
                xi,
                y_text,
                f"{mean_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=OKABE_ITO["black"],
                zorder=5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in models], fontweight="bold")
    ax.set_ylim(0.25, 1.12)
    ax.set_yticks(np.linspace(0.3, 1.0, 8))
    if show_ylabel:
        ax.set_ylabel("Score (Mean ± SD, 39 Subjects)")
    ax.set_title(title, pad=10)
    ax.grid(axis="y", zorder=0)
    if show_legend:
        ax.legend(
            loc="lower left",
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="#D1D5DB",
        )


def plot_ml2_model_and_ablation(
    metrics_dir: Path,
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Hình 1 ML2: So sánh SVM / KNN / GNB (Within & LOSO) + Ablation 126 → 224 → 352 chiều."""
    setup_publication_style()
    comp_rows = _load_json(metrics_dir / "ml2_comparison_summary.json")
    ab_rows = _load_json(metrics_dir / "ml2_ablation_summary.json")

    within_map = {
        r["model"]: r
        for r in comp_rows
        if r.get("protocol") == "within" and r.get("feature_set") == "erp_full_binned"
    }
    loso_map = {
        r["model"]: r
        for r in comp_rows
        if r.get("protocol") == "loso" and r.get("feature_set") == "erp_full_binned"
    }
    for m_key in ("svm", "knn", "gnb"):
        if m_key not in within_map or m_key not in loso_map:
            raise ValueError(
                f"ml2_comparison_summary.json thiếu model '{m_key}' ở within/loso."
            )

    ab_lookup = {(r["protocol"], r["feature_set"]): r for r in ab_rows}
    fsets = [
        ("erp_peaks_only", "Peaks Only\n(126d)"),
        ("erp_windows_and_peaks", "Windows + Peaks\n(224d)"),
        ("erp_full_binned", "Full Binned\n(352d)"),
    ]
    for proto in ("within", "loso"):
        for fset, _ in fsets:
            if (proto, fset) not in ab_lookup:
                raise ValueError(
                    f"ml2_ablation_summary.json thiếu cặp ({proto}, {fset})."
                )

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0))
    plt.subplots_adjust(wspace=0.26, top=0.84)

    _plot_grouped_metric_panel(
        axes[0],
        within_map,
        title="(a) Within-Subject 5-Fold (195 Folds)",
        show_ylabel=True,
        show_legend=True,
    )
    _plot_grouped_metric_panel(
        axes[1],
        loso_map,
        title="(b) Cross-Subject LOSO (39 Folds)",
        show_ylabel=False,
        show_legend=False,
    )

    # Panel (c): Ablation 126 -> 224 -> 352 chiều trên SVM
    ax_ab = axes[2]
    x_ab = np.arange(len(fsets), dtype=np.float64)
    proto_specs = [
        (
            "within",
            "Within-Subject SVM",
            OKABE_ITO["blue"],
            "o",
            "-",
            (0, 10),
        ),
        (
            "loso",
            "Cross-Subject LOSO SVM",
            OKABE_ITO["orange"],
            "s",
            "--",
            (0, -15),
        ),
    ]

    for proto, label, color, marker, ls, text_offset in proto_specs:
        means = np.array(
            [float(ab_lookup[(proto, fset)]["roc_auc_mean"]) for fset, _ in fsets],
            dtype=np.float64,
        )
        stds = np.array(
            [float(ab_lookup[(proto, fset)]["roc_auc_std"]) for fset, _ in fsets],
            dtype=np.float64,
        )
        ax_ab.errorbar(
            x_ab,
            means,
            yerr=stds,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.1,
            markersize=7.0,
            capsize=4.0,
            elinewidth=1.1,
            label=label,
            zorder=4,
        )
        for idx_pt, (xi, yi) in enumerate(zip(x_ab, means)):
            # Điều chỉnh nhẹ điểm đầu để không chạm text ở biên
            dx = 6 if idx_pt == 0 else (-6 if idx_pt == len(x_ab) - 1 else 0)
            va = "bottom" if text_offset[1] > 0 else "top"
            ax_ab.annotate(
                f"{yi:.4f}",
                xy=(xi, yi),
                xytext=(dx, text_offset[1]),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=7.8,
                fontweight="bold",
                color=color,
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.85,
                },
                zorder=5,
            )

    delta_w = float(ab_lookup[("within", "erp_full_binned")]["roc_auc_mean"]) - float(
        ab_lookup[("within", "erp_peaks_only")]["roc_auc_mean"]
    )
    delta_l = float(ab_lookup[("loso", "erp_full_binned")]["roc_auc_mean"]) - float(
        ab_lookup[("loso", "erp_peaks_only")]["roc_auc_mean"]
    )
    ax_ab.text(
        0.97,
        0.05,
        f"Gain vs Peaks-Only:\nWithin: {delta_w:+.4f} ROC-AUC\nLOSO:   {delta_l:+.4f} ROC-AUC",
        transform=ax_ab.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        color=OKABE_ITO["black"],
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#F9FAFB",
            "edgecolor": "#D1D5DB",
            "alpha": 0.95,
        },
        zorder=6,
    )

    ax_ab.set_xticks(x_ab)
    ax_ab.set_xticklabels([lbl for _, lbl in fsets], fontweight="bold")
    ax_ab.set_xlim(-0.28, 2.28)
    ax_ab.set_ylim(0.70, 1.04)
    ax_ab.set_ylabel("ROC-AUC (Mean ± SD)")
    ax_ab.set_title("(c) SVM ERP Feature Ablation (126 → 352d)", pad=10)
    ax_ab.grid(True, zorder=0)
    ax_ab.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="#D1D5DB",
    )

    fig.suptitle(
        "ML2 ERP Classification Benchmark & Feature-Representation Ablation (39 Subjects, 20,886 Epochs)",
        y=0.98,
    )
    return _save_figure(fig, figures_dir, "ml2_fig1_model_and_ablation")


def _humanize_feature_name(raw_name: str) -> str:
    """Chuyển tên đặc trưng kỹ thuật thành nhãn ngắn gọn dễ đọc cho biểu đồ."""
    if "__" not in raw_name:
        return raw_name
    ch, feat = raw_name.split("__", 1)
    mapping = {
        "P300_late_mean_uv": "P300 late mean (450–600 ms)",
        "P300_early_mean_uv": "P300 early mean (300–450 ms)",
        "Late_SW_mean_uv": "Late SW mean (600–800 ms)",
        "auc_P300_uv_s": "P300 signed AUC (300–600 ms)",
        "P300_peak_amp_uv": "P300 manual peak amp",
        "P300_peak_lat_ms": "P300 manual peak latency",
    }
    return f"{ch} · {mapping.get(feat, feat)}"


def _feature_family_color(raw_name: str) -> str:
    if "P300_late_mean" in raw_name:
        return OKABE_ITO["blue"]
    if "auc_P300" in raw_name:
        return OKABE_ITO["green"]
    if "Late_SW" in raw_name:
        return OKABE_ITO["sky"]
    return OKABE_ITO["orange"]


def _extract_pz_target_latencies(
    data_dir: Path,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Trích xuất nhanh độ trễ đỉnh P300 tại kênh Pz & RT cho toàn bộ Target trials (N=2,850)."""
    x_path = data_dir / "X_clean.npy"
    y_path = data_dir / "y.npy"
    meta_path = data_dir / "metadata.csv"
    if not (x_path.exists() and y_path.exists() and meta_path.exists()):
        return None

    X_clean = np.load(x_path, mmap_mode="r")
    y = np.load(y_path)
    meta_df = pd.read_csv(meta_path)
    if "rt_ms" not in meta_df.columns:
        return None

    tgt_mask = y == 1
    if int(tgt_mask.sum()) == 0:
        return None

    channel_names, times = load_data_geometry(data_dir)
    extractor = ERPFeatureExtractor(
        channel_names=channel_names,
        times=times,
        channel_preset="core_14",
        feature_set="erp_peaks_only",
    )
    feat_names = extractor.get_feature_names()
    pz_lat_col = feat_names.index("Pz__P300_peak_lat_ms")

    X_tgt = np.asarray(X_clean[tgt_mask], dtype=np.float32)
    X_feat_tgt = extractor.transform_chunked(X_tgt, chunk_size=1024)
    tgt_lats = X_feat_tgt[:, pz_lat_col]
    tgt_rts = meta_df.loc[tgt_mask, "rt_ms"].to_numpy(dtype=np.float64)

    valid = np.isfinite(tgt_lats) & np.isfinite(tgt_rts)
    return tgt_lats[valid], tgt_rts[valid]


def plot_ml2_erp_diagnostics_and_jitter(
    metrics_dir: Path,
    data_dir: Path,
    figures_dir: Path,
    *,
    skip_raw_scatter: bool = False,
) -> Tuple[Path, Path]:
    """Hình 2 ML2: Top Cohen's d đơn biến & Tương quan Latency Jitter P300 với RT hành vi."""
    setup_publication_style()
    stats_path = metrics_dir / "erp_feature_stats.csv"
    if not stats_path.exists():
        raise FileNotFoundError(f"Thiếu file thống kê đặc trưng: {stats_path}")
    stats_df = pd.read_csv(stats_path)
    diag = _load_json(metrics_dir / "erp_feature_diagnostics.json")
    pz_diag = diag["pz_latency_jitter_diagnostics"]

    # Panel (a): Top 10 features + các mốc Pz peak/early tiêu biểu để đối chiếu bắt đỉnh thủ công
    top_df = stats_df.sort_values("abs_cohens_d", ascending=False).head(10).copy()
    top_names = set(top_df["feature"].astype(str).tolist())
    ref_candidates = [
        "Pz__P300_peak_amp_uv",
        "Pz__P300_early_mean_uv",
        "Pz__P300_peak_lat_ms",
    ]
    ref_df = stats_df[
        stats_df["feature"].isin([f for f in ref_candidates if f not in top_names])
    ].sort_values("abs_cohens_d", ascending=False)

    combined_df = pd.concat([top_df, ref_df], ignore_index=True)
    # Đảo ngược để feature mạnh nhất nằm trên cùng
    plot_df = combined_df.iloc[::-1].reset_index(drop=True)
    n_ref = len(ref_df)

    fig, (ax_bar, ax_jit) = plt.subplots(
        1, 2, figsize=(15.4, 5.8), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    plt.subplots_adjust(wspace=0.28, top=0.86)

    y_pos = np.arange(len(plot_df), dtype=np.float64)
    d_vals = plot_df["cohens_d"].to_numpy(dtype=np.float64)
    auc_vals = plot_df["roc_auc_abs"].to_numpy(dtype=np.float64)
    raw_names = plot_df["feature"].astype(str).tolist()
    colors = [_feature_family_color(n) for n in raw_names]

    ax_bar.barh(
        y_pos,
        np.abs(d_vals),
        height=0.68,
        color=colors,
        alpha=0.90,
        edgecolor=OKABE_ITO["black"],
        linewidth=0.55,
        zorder=3,
    )
    for yi, dv, av in zip(y_pos, d_vals, auc_vals):
        ax_bar.text(
            abs(dv) + 0.025,
            yi,
            f"d={dv:+.2f} (AUC {av:.3f})",
            va="center",
            ha="left",
            fontsize=7.8,
            fontweight="bold",
            color=OKABE_ITO["black"],
        )

    if n_ref > 0:
        sep_y = n_ref - 0.5
        ax_bar.axhline(sep_y, color=OKABE_ITO["grey"], linestyle=":", linewidth=1.2, zorder=2)
        ax_bar.text(
            1.79,
            sep_y - 0.14,
            "↓ Pz peak / early refs",
            ha="right",
            va="top",
            fontsize=7.6,
            style="italic",
            color=OKABE_ITO["grey"],
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.92,
            },
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([_humanize_feature_name(n) for n in raw_names], fontsize=8.1)
    ax_bar.set_xlim(0.0, 1.82)
    ax_bar.set_xlabel("|Cohen's d| (Target vs Frequent, N = 20,886 Epochs)")
    ax_bar.set_title("(a) Window Mean vs. Manual Peak Discriminative Power", pad=10)
    ax_bar.grid(axis="x", zorder=0)

    legend_handles = [
        Patch(facecolor=OKABE_ITO["blue"], edgecolor=OKABE_ITO["black"], label="P300 late mean (450–600 ms)"),
        Patch(facecolor=OKABE_ITO["green"], edgecolor=OKABE_ITO["black"], label="P300 signed AUC"),
        Patch(facecolor=OKABE_ITO["sky"], edgecolor=OKABE_ITO["black"], label="Late SW mean (600–800 ms)"),
        Patch(facecolor=OKABE_ITO["orange"], edgecolor=OKABE_ITO["black"], label="Pz peak / early refs"),
    ]
    ax_bar.legend(
        handles=legend_handles,
        loc="lower right",
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#D1D5DB",
    )

    # Panel (b): Single-trial Pz P300 latency jitter vs RT
    corr_info = pz_diag["corr_target_p300_lat_vs_rt_ms"]
    sp_r = float(corr_info["spearman_r"])
    sp_p = float(corr_info["spearman_p"])
    pe_r = float(corr_info["pearson_r"])
    pe_p = float(corr_info["pearson_p"])
    tgt_lat_stat = pz_diag["single_trial_target_p300_lat"]
    freq_lat_stat = pz_diag["single_trial_freq_p300_lat"]
    rt_stat = pz_diag["target_rt_ms"]
    ga_peak_ms = float(pz_diag["grand_average_diff_peak_lat_ms"])
    med_rt_ms = float(rt_stat["median_ms"])

    scatter_pair = None if skip_raw_scatter else _extract_pz_target_latencies(data_dir)
    if scatter_pair is not None:
        tgt_lats, tgt_rts = scatter_pair
        # Tô nền nhẹ dải cửa sổ P300
        ax_jit.axvspan(300.0, 600.0, color=OKABE_ITO["sky"], alpha=0.07, zorder=0)

        # Thêm jitter cực nhỏ theo trục X (+/- 1.5 ms) chỉ để tránh các cột bước 4 ms chồng khít lên nhau
        rng = np.random.default_rng(42)
        lats_vis = tgt_lats + rng.uniform(-1.5, 1.5, size=tgt_lats.shape)
        ax_jit.scatter(
            lats_vis,
            tgt_rts,
            s=14,
            alpha=0.24,
            color=OKABE_ITO["blue"],
            edgecolors="none",
            label=f"Target trials (n={len(tgt_lats):,})",
            zorder=2,
        )

        # Đường hồi quy OLS tuyến tính
        slope, intercept = np.polyfit(tgt_lats, tgt_rts, deg=1)
        x_line = np.array([float(np.min(tgt_lats)), float(np.max(tgt_lats))], dtype=np.float64)
        y_line = slope * x_line + intercept
        ax_jit.plot(
            x_line,
            y_line,
            color=OKABE_ITO["orange"],
            linewidth=2.2,
            label=f"OLS trend (slope={slope:+.2f})",
            zorder=4,
        )

        ax_jit.axvline(
            ga_peak_ms,
            color=OKABE_ITO["red"],
            linestyle="--",
            linewidth=1.5,
            label=f"Grand-Avg Pz peak ({ga_peak_ms:.0f} ms)",
            zorder=3,
        )
        ax_jit.axhline(
            med_rt_ms,
            color=OKABE_ITO["green"],
            linestyle=":",
            linewidth=1.6,
            label=f"Median RT ({med_rt_ms:.0f} ms)",
            zorder=3,
        )

        ax_jit.set_xlim(285.0, 615.0)
        y_hi = max(float(np.max(tgt_rts)) + 90.0, 1250.0)
        ax_jit.set_ylim(180.0, y_hi)
        ax_jit.set_xlabel("Single-Trial P300 Peak Latency at Pz (ms)")
        ax_jit.set_ylabel("Behavioral Reaction Time RT (ms)")
        ax_jit.set_title("(b) Single-Trial P300 Latency Jitter vs. Reaction Time", pad=10)
        ax_jit.grid(True, zorder=0)

        ax_jit.text(
            0.03,
            0.97,
            (
                f"N = {int(tgt_lat_stat['n']):,} Target Hit trials\n"
                f"Spearman r = {sp_r:+.4f} (p = {sp_p:.2e})\n"
                f"Pearson  r = {pe_r:+.4f} (p = {pe_p:.2e})\n"
                f"P300 lat: {tgt_lat_stat['mean_ms']:.1f} ± {tgt_lat_stat['std_ms']:.1f} ms\n"
                f"RT: {rt_stat['mean_ms']:.1f} ± {rt_stat['std_ms']:.1f} ms"
            ),
            transform=ax_jit.transAxes,
            ha="left",
            va="top",
            fontsize=7.8,
            color=OKABE_ITO["black"],
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": "#D1D5DB",
                "alpha": 0.94,
            },
            zorder=6,
        )
        ax_jit.legend(
            loc="upper right",
            fontsize=7.4,
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            edgecolor="#D1D5DB",
        )
    else:
        # Fallback khi không nạp X_clean.npy (ví dụ chạy test với --skip-raw-scatter)
        items = [
            ("Frequent Pseudo-Peak\n(n=18,036)", freq_lat_stat, OKABE_ITO["grey"]),
            ("Target P300 Peak\n(n=2,850)", tgt_lat_stat, OKABE_ITO["blue"]),
            ("Target Behavioral RT\n(n=2,850)", rt_stat, OKABE_ITO["orange"]),
        ]
        y_idx = np.arange(len(items), dtype=np.float64)
        for yi, (_, st, col) in enumerate(items):
            ax_jit.plot(
                [float(st["q25_ms"]), float(st["q75_ms"])],
                [yi, yi],
                color=col,
                linewidth=8.0,
                alpha=0.35,
                solid_capstyle="round",
                zorder=2,
            )
            ax_jit.errorbar(
                float(st["mean_ms"]),
                yi,
                xerr=float(st["std_ms"]),
                fmt="o",
                color=col,
                ecolor=OKABE_ITO["black"],
                elinewidth=1.4,
                capsize=4.5,
                markersize=7.0,
                zorder=4,
            )
            ax_jit.text(
                float(st["mean_ms"]),
                yi + 0.19,
                f"{st['mean_ms']:.1f} ± {st['std_ms']:.1f} ms (med {st['median_ms']:.0f})",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=OKABE_ITO["black"],
            )

        ax_jit.axvline(
            ga_peak_ms,
            color=OKABE_ITO["red"],
            linestyle="--",
            linewidth=1.5,
            label=f"Grand-Avg Diff Peak ({ga_peak_ms:.0f} ms)",
            zorder=3,
        )
        ax_jit.set_yticks(y_idx)
        ax_jit.set_yticklabels([lbl for lbl, _, _ in items], fontweight="bold")
        ax_jit.set_ylim(-0.6, 2.75)
        ax_jit.set_xlim(250.0, 720.0)
        ax_jit.set_xlabel("Time Post-Stimulus (ms)")
        ax_jit.set_title("(b) Latency Dispersion & Correlation Summary (Pz)", pad=10)
        ax_jit.grid(axis="x", zorder=0)
        ax_jit.text(
            0.97,
            0.06,
            (
                f"Target P300 Peak vs. RT:\n"
                f"Spearman r = {sp_r:+.4f} (p = {sp_p:.2e})\n"
                f"Pearson  r = {pe_r:+.4f} (p = {pe_p:.2e})"
            ),
            transform=ax_jit.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            color=OKABE_ITO["black"],
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": "#D1D5DB",
                "alpha": 0.94,
            },
            zorder=6,
        )
        ax_jit.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    fig.suptitle(
        "ERP Time-Domain Diagnostics: Why Window Integration Outperforms Single-Trial Peak Picking",
        y=0.98,
    )
    return _save_figure(fig, figures_dir, "ml2_fig2_erp_diagnostics_and_jitter")


def _summarize_handover_csv(
    csv_path: Path, *, is_within: bool
) -> Optional[Tuple[float, float, int]]:
    """Đọc file *_per_fold.csv chuẩn Mục 3.5 và tính (mean, std, n_units) ROC-AUC."""
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    if df.empty or "roc_auc" not in df.columns:
        return None
    if is_within:
        grouped = df.groupby("subject_id", sort=False)["roc_auc"].mean()
        vals = grouped.to_numpy(dtype=np.float64)
    else:
        vals = df["roc_auc"].to_numpy(dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None
    ddof = 1 if vals.size > 1 else 0
    return float(np.mean(vals)), float(np.std(vals, ddof=ddof)), int(vals.size)


def _load_dl2_cpu_latency(
    dl2_metrics_dir: Path, ml2_latency_payload: Dict[str, Any]
) -> Optional[Dict[str, float]]:
    dl2_path = dl2_metrics_dir / "inference_latency.json"
    if dl2_path.exists():
        dl2_payload = _load_json(dl2_path)
        for entry in dl2_payload.get("benchmarks", []):
            if str(entry.get("device", "")).lower() == "cpu":
                return {
                    "mean_ms": float(entry["mean_ms"]),
                    "std_ms": float(entry["std_ms"]),
                }
    ref = ml2_latency_payload.get("dl2_cpu_reference")
    if isinstance(ref, dict) and "mean_ms" in ref and "std_ms" in ref:
        return {"mean_ms": float(ref["mean_ms"]), "std_ms": float(ref["std_ms"])}
    return None


def _match_ml2_latency(
    benchmarks: Sequence[Dict[str, Any]],
    model_kind: str,
    protocol_fit: str,
) -> Dict[str, Any]:
    for item in benchmarks:
        if item.get("model_kind") == model_kind and item.get("protocol_fit") == protocol_fit:
            return item
    raise ValueError(
        f"inference_latency_ml2.json thiếu bản ghi ({model_kind}, {protocol_fit})."
    )


def plot_ml2_latency_and_cross_branch(
    metrics_dir: Path,
    handover_dir: Path,
    dl2_metrics_dir: Path,
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Hình 3 ML2: Độ trễ CPU vs ROC-AUC & Đối chiếu liên nhánh (ML2 vs ML3 vs DL2)."""
    setup_publication_style()
    comp_rows = _load_json(metrics_dir / "ml2_comparison_summary.json")
    lat_payload = _load_json(metrics_dir / "inference_latency_ml2.json")
    benchmarks = lat_payload["benchmarks"]
    dl2_cpu = _load_dl2_cpu_latency(dl2_metrics_dir, lat_payload)

    comp_lookup = {
        (r["model"], r["protocol"]): r
        for r in comp_rows
        if r.get("feature_set") == "erp_full_binned"
    }

    # Tổng hợp chỉ số liên nhánh từ results/handover_standard/{ML2,Ml3,DL2}
    ml3_within = _summarize_handover_csv(
        handover_dir / "ml3" / "xgboost_within_per_fold.csv", is_within=True
    )
    ml3_loso = _summarize_handover_csv(
        handover_dir / "ml3" / "xgboost_loso_per_fold.csv", is_within=False
    )
    dl2_within = _summarize_handover_csv(
        handover_dir / "dl2" / "p300_atcnet_within_per_fold.csv", is_within=True
    )
    dl2_loso = _summarize_handover_csv(
        handover_dir / "dl2" / "p300_atcnet_loso_per_fold.csv", is_within=False
    )

    fig, (ax_lat, ax_cmp) = plt.subplots(
        1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.06, 1.15]}
    )
    plt.subplots_adjust(wspace=0.25, top=0.84)

    # ── Panel (a): CPU Single-Trial E2E Latency vs ROC-AUC ────────────────────
    ax_lat.axvspan(0.0, 1.0, color=OKABE_ITO["green"], alpha=0.07, zorder=0)
    ax_lat.text(
        0.50,
        0.793,
        "< 1 ms\nReal-time Zone",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
        color=OKABE_ITO["green"],
        zorder=2,
    )

    # Định nghĩa các điểm thực đo + offset nhãn thủ công để không chồng chéo
    point_specs = [
        {
            "label": "ML2 SVM-Lin (W)",
            "lat": _match_ml2_latency(benchmarks, "svm_linear", "within"),
            "roc": float(comp_lookup[("svm", "within")]["roc_auc_mean"]),
            "color": OKABE_ITO["blue"],
            "marker": "o",
            "offset": (22, 13),
        },
        {
            "label": "ML2 SVM-Lin (L)",
            "lat": _match_ml2_latency(benchmarks, "svm_linear", "loso"),
            "roc": float(comp_lookup[("svm", "loso")]["roc_auc_mean"]),
            "color": OKABE_ITO["blue"],
            "marker": "s",
            "offset": (12, -26),
        },
        {
            "label": "ML2 SVM-RBF (W)",
            "lat": _match_ml2_latency(benchmarks, "svm_rbf", "within"),
            "roc": float(comp_lookup[("svm", "within")]["roc_auc_mean"]),
            "color": OKABE_ITO["sky"],
            "marker": "o",
            "offset": (38, -8),
        },
        {
            "label": "ML2 SVM-RBF (L)",
            "lat": _match_ml2_latency(benchmarks, "svm_rbf", "loso"),
            "roc": float(comp_lookup[("svm", "loso")]["roc_auc_mean"]),
            "color": OKABE_ITO["sky"],
            "marker": "s",
            "offset": (16, -15),
        },
        {
            "label": "ML2 GNB (W)",
            "lat": _match_ml2_latency(benchmarks, "gnb", "within"),
            "roc": float(comp_lookup[("gnb", "within")]["roc_auc_mean"]),
            "color": OKABE_ITO["purple"],
            "marker": "o",
            "offset": (16, 10),
        },
        {
            "label": "ML2 GNB (L)",
            "lat": _match_ml2_latency(benchmarks, "gnb", "loso"),
            "roc": float(comp_lookup[("gnb", "loso")]["roc_auc_mean"]),
            "color": OKABE_ITO["purple"],
            "marker": "s",
            "offset": (16, -4),
        },
        {
            "label": "ML2 KNN (W)",
            "lat": _match_ml2_latency(benchmarks, "knn", "within"),
            "roc": float(comp_lookup[("knn", "within")]["roc_auc_mean"]),
            "color": OKABE_ITO["yellow"],
            "marker": "o",
            "offset": (-10, -24),
        },
        {
            "label": "ML2 KNN (L)",
            "lat": _match_ml2_latency(benchmarks, "knn", "loso"),
            "roc": float(comp_lookup[("knn", "loso")]["roc_auc_mean"]),
            "color": OKABE_ITO["yellow"],
            "marker": "s",
            "offset": (-16, -24),
        },
    ]

    for spec in point_specs:
        x_val = float(spec["lat"]["mean_ms"])
        x_sd = float(spec["lat"]["std_ms"])
        y_val = float(spec["roc"])
        ax_lat.errorbar(
            x_val,
            y_val,
            xerr=x_sd,
            fmt=spec["marker"],
            color=spec["color"],
            ecolor=spec["color"],
            markeredgecolor=OKABE_ITO["black"],
            markeredgewidth=0.7,
            markersize=8.0,
            elinewidth=1.1,
            capsize=3.0,
            zorder=5,
        )
        ax_lat.annotate(
            f"{spec['label']}\n({x_val:.2f} ms, {y_val:.3f})",
            xy=(x_val, y_val),
            xytext=spec["offset"],
            textcoords="offset points",
            fontsize=7.1,
            color=OKABE_ITO["black"],
            ha="left" if spec["offset"][0] >= 0 else "right",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": "#9CA3AF",
                "lw": 0.8,
                "shrinkA": 2,
                "shrinkB": 4,
            },
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "#E5E7EB",
                "alpha": 0.90,
            },
            zorder=6,
        )

    # Điểm DL2 P300-ATCNet CPU (nếu có)
    if dl2_cpu is not None:
        dl2_x = dl2_cpu["mean_ms"]
        dl2_sd = dl2_cpu["std_ms"]
        dl2_pts = []
        if dl2_within is not None:
            dl2_pts.append(("DL2 ATCNet (W)", dl2_within[0], "o", (40, -14), "left"))
        if dl2_loso is not None:
            dl2_pts.append(("DL2 ATCNet (L)", dl2_loso[0], "s", (-20, 18), "right"))
        for lbl, y_dl2, mk, ofs, ha_align in dl2_pts:
            ax_lat.errorbar(
                dl2_x,
                y_dl2,
                xerr=dl2_sd,
                fmt=mk,
                color=OKABE_ITO["orange"],
                ecolor=OKABE_ITO["orange"],
                markeredgecolor=OKABE_ITO["black"],
                markeredgewidth=0.8,
                markersize=8.5,
                elinewidth=1.2,
                capsize=3.0,
                zorder=6,
            )
            ax_lat.annotate(
                f"{lbl}\n({dl2_x:.2f} ms, {y_dl2:.3f})",
                xy=(dl2_x, y_dl2),
                xytext=ofs,
                textcoords="offset points",
                fontsize=7.2,
                fontweight="bold",
                color=OKABE_ITO["orange"],
                ha=ha_align,
                va="center",
                arrowprops={
                    "arrowstyle": "-",
                    "color": OKABE_ITO["orange"],
                    "lw": 0.8,
                    "shrinkA": 2,
                    "shrinkB": 4,
                },
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "#FED7AA",
                    "alpha": 0.94,
                },
                zorder=7,
            )

    # Tham chiếu ML3 XGBoost dưới dạng đường ngang ROC-AUC (không bịa CPU latency)
    ml3_legend: List[Line2D] = []
    if ml3_loso is not None:
        ax_lat.axhline(
            ml3_loso[0],
            color=OKABE_ITO["green"],
            linestyle="--",
            linewidth=1.4,
            zorder=2,
        )
        ml3_legend.append(
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["green"],
                linestyle="--",
                lw=1.4,
                label=f"ML3 XGB LOSO={ml3_loso[0]:.3f} (lat N/A)",
            )
        )
    if ml3_within is not None:
        ax_lat.axhline(
            ml3_within[0],
            color=OKABE_ITO["green"],
            linestyle=":",
            linewidth=1.4,
            zorder=2,
        )
        ml3_legend.append(
            Line2D(
                [0],
                [0],
                color=OKABE_ITO["green"],
                linestyle=":",
                lw=1.4,
                label=f"ML3 XGB Within={ml3_within[0]:.3f} (lat N/A)",
            )
        )

    ax_lat.set_xlim(0.0, 5.55)
    ax_lat.set_ylim(0.785, 1.032)
    ax_lat.set_xlabel("End-to-End CPU Inference Latency (ms/epoch, batch_size = 1)")
    ax_lat.set_ylabel("ROC-AUC")
    ax_lat.set_title("(a) CPU Single-Trial Speed–Accuracy Trade-off", pad=10)
    ax_lat.grid(True, zorder=0)

    proto_legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#9CA3AF", markeredgecolor=OKABE_ITO["black"], markersize=7.5, label="W = Within-Subject"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#9CA3AF", markeredgecolor=OKABE_ITO["black"], markersize=7.5, label="L = Cross-Subject LOSO"),
        *ml3_legend,
    ]
    ax_lat.legend(
        handles=proto_legend,
        loc="lower right",
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#D1D5DB",
    )

    # ── Panel (b): Cross-Branch Benchmark qua 4 Protocol Settings ─────────────
    protocols_cfg = [
        ("Within\n(39 subs)", "within", True),
        ("LOSO\n(39 subs)", "loso", False),
        ("CS5 Clean\n(5 folds)", "cs5_clean", False),
        ("CS5 No-ICA\n(5 folds)", "cs5_no_ica", False),
    ]
    branches_cfg = [
        ("ML2 ERP-SVM", "ML2", "ml2_erp_svm", OKABE_ITO["blue"]),
        ("ML3 XGBoost", "Ml3", "xgboost", OKABE_ITO["green"]),
        ("DL2 P300-ATCNet", "DL2", "p300_atcnet", OKABE_ITO["orange"]),
    ]

    x_grp = np.arange(len(protocols_cfg), dtype=np.float64)
    bar_w = 0.25
    bar_offsets = (-bar_w, 0.0, bar_w)

    for (b_label, sub_dir, file_prefix, color), ofs in zip(branches_cfg, bar_offsets):
        for p_idx, (_, p_suffix, is_within) in enumerate(protocols_cfg):
            csv_path = handover_dir / sub_dir / f"{file_prefix}_{p_suffix}_per_fold.csv"
            stats_res = _summarize_handover_csv(csv_path, is_within=is_within)
            xp = x_grp[p_idx] + ofs
            if stats_res is None:
                ax_cmp.text(
                    xp,
                    0.828,
                    "N/A",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    color=OKABE_ITO["grey"],
                    style="italic",
                )
                continue

            mean_v, sd_v, _ = stats_res
            up_v = min(sd_v, max(0.0, 1.0 - mean_v))
            lo_v = min(sd_v, max(0.0, mean_v))
            ax_cmp.bar(
                xp,
                mean_v,
                width=bar_w * 0.90,
                color=color,
                alpha=0.90,
                edgecolor=OKABE_ITO["black"],
                linewidth=0.6,
                label=b_label if p_idx == 0 else None,
                zorder=3,
            )
            ax_cmp.errorbar(
                xp,
                mean_v,
                yerr=[[lo_v], [up_v]],
                fmt="none",
                ecolor=OKABE_ITO["black"],
                elinewidth=1.0,
                capsize=2.8,
                zorder=4,
            )
            ax_cmp.text(
                xp,
                min(mean_v + up_v + 0.004, 1.018),
                f"{mean_v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=OKABE_ITO["black"],
                zorder=5,
            )

    ax_cmp.set_xticks(x_grp)
    ax_cmp.set_xticklabels([lbl for lbl, _, _ in protocols_cfg], fontweight="bold")
    ax_cmp.set_ylim(0.82, 1.058)
    ax_cmp.set_ylabel("ROC-AUC (Mean ± SD)")
    ax_cmp.set_title("(b) Cross-Branch Benchmark: ML2 vs. ML3 vs. DL2", pad=10)
    ax_cmp.grid(axis="y", zorder=0)
    ax_cmp.legend(
        loc="upper center",
        ncol=3,
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#D1D5DB",
        fontsize=7.8,
        columnspacing=1.1,
        handletextpad=0.5,
    )

    fig.suptitle(
        "ML2 Deployment Efficiency & Cross-Branch Comparison (Real-Time CPU Speed vs. Capacity)",
        y=0.98,
    )
    return _save_figure(fig, figures_dir, "ml2_fig3_latency_and_cross_branch")


def _compute_p300_late_topomap_diff(
    data_dir: Path,
    *,
    data_variant: str,
    times: np.ndarray,
    win: Tuple[float, float] = (0.45, 0.60),
    chunk_size: int = 2048,
) -> np.ndarray:
    """Tính hiệu điện thế trung bình (Target − Frequent, µV) trên 127 kênh trong [450, 600] ms."""
    if data_variant == "clean":
        x_path = data_dir / "X_clean.npy"
        y_path = data_dir / "y.npy"
    else:
        x_path = data_dir / "X_no_ica_no_reject.npy"
        y_path = data_dir / "y_no_ica_no_reject.npy"

    X_arr = np.load(x_path, mmap_mode="r")
    y_arr = np.load(y_path)
    win_mask = (times >= win[0] - 1e-9) & (times <= win[1] + 1e-9)

    n_samples, n_ch, _ = X_arr.shape
    tgt_sum = np.zeros(n_ch, dtype=np.float64)
    freq_sum = np.zeros(n_ch, dtype=np.float64)
    n_tgt = 0
    n_freq = 0

    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        chunk_win_uv = np.asarray(X_arr[start:end, :, win_mask], dtype=np.float64) * 1e6
        chunk_mean = np.mean(chunk_win_uv, axis=2)  # (B, 127)
        y_chunk = y_arr[start:end]
        tgt_m = y_chunk == 1
        freq_m = y_chunk == 0
        if np.any(tgt_m):
            tgt_sum += np.sum(chunk_mean[tgt_m], axis=0)
            n_tgt += int(np.sum(tgt_m))
        if np.any(freq_m):
            freq_sum += np.sum(chunk_mean[freq_m], axis=0)
            n_freq += int(np.sum(freq_m))

    return (tgt_sum / max(n_tgt, 1)) - (freq_sum / max(n_freq, 1))


def _fit_linear_svm_binned_weights(
    data_dir: Path,
    *,
    data_variant: str,
    channel_order: Sequence[str],
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Huấn luyện LinearSVC (C=0.01) để trích xuất bản đồ trọng số nội tại (8 kênh × 16 lát 50 ms)."""
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import LinearSVC

    from src.models.ml2_erp import extract_features_for_ml2

    X_feat, y, _, feat_names = extract_features_for_ml2(
        data_dir,
        feature_set="erp_full_binned",
        channel_preset="core_14",
        data_variant=data_variant,
        chunk_size=2048,
    )
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X_feat)
    clf = LinearSVC(
        C=0.01,
        class_weight="balanced",
        dual="auto",
        tol=1e-3,
        max_iter=5000,
        random_state=seed,
    )
    clf.fit(X_sc, y)
    weights = np.asarray(clf.coef_[0], dtype=np.float64)

    n_bins = len(BIN_EDGES_S)
    w_grid = np.zeros((len(channel_order), n_bins), dtype=np.float64)
    name_to_idx = {name: i for i, name in enumerate(feat_names)}
    for ch_i, ch_name in enumerate(channel_order):
        for bin_i, (t0_s, t1_s) in enumerate(BIN_EDGES_S):
            t0_ms = int(round(t0_s * 1000))
            t1_ms = int(round(t1_s * 1000))
            fname = f"{ch_name}__bin_{t0_ms:03d}_{t1_ms:03d}ms_mean_uv"
            w_grid[ch_i, bin_i] = weights[name_to_idx[fname]]

    abs_total = float(np.sum(np.abs(w_grid))) + 1e-12
    fz_idx = list(channel_order).index("Fz")
    p300_mid_idx = [list(channel_order).index(c) for c in ("CP1", "CPz", "CP2", "Pz")]
    post_idx = [list(channel_order).index(c) for c in ("POz", "Oz")]
    stats_dict = {
        "fz_share_pct": 100.0 * float(np.sum(np.abs(w_grid[fz_idx, :]))) / abs_total,
        "p300_midline_share_pct": 100.0 * float(np.sum(np.abs(w_grid[p300_mid_idx, :]))) / abs_total,
        "posterior_share_pct": 100.0 * float(np.sum(np.abs(w_grid[post_idx, :]))) / abs_total,
        "max_abs_w": float(np.max(np.abs(w_grid))),
    }
    return w_grid, stats_dict


def plot_ml2_ica_shortcut_and_svm_weights(
    data_dir: Path,
    figures_dir: Path,
) -> Tuple[Path, Path]:
    """Hình 4 ML2: Topomap P300_late (Clean vs No-ICA) & Bản đồ trọng số nội tại LinearSVC (352d)."""
    import mne
    from mne.channels.layout import _find_topomap_coords

    setup_publication_style()
    channel_names, times = load_data_geometry(data_dir)
    info = mne.create_info(ch_names=channel_names, sfreq=250.0, ch_types="eeg")
    montage = mne.channels.make_standard_montage("colin27_1005")
    info.set_montage(montage, on_missing="raise", verbose=False)

    topo_clean = _compute_p300_late_topomap_diff(data_dir, data_variant="clean", times=times)
    topo_no_ica = _compute_p300_late_topomap_diff(data_dir, data_variant="no_ica", times=times)

    # Thứ tự từ trán (anterior) xuống chẩm (posterior) giúp đọc bản đồ trực quan nhất
    row_channels = ("Fz", "Cz", "CP1", "CPz", "CP2", "Pz", "POz", "Oz")
    w_clean, stat_clean = _fit_linear_svm_binned_weights(
        data_dir, data_variant="clean", channel_order=row_channels
    )
    w_no_ica, stat_no_ica = _fit_linear_svm_binned_weights(
        data_dir, data_variant="no_ica", channel_order=row_channels
    )

    core14_set = set(CHANNEL_PRESETS["core_14"])
    core14_mask = np.array([ch in core14_set for ch in channel_names], dtype=bool)
    sphere = (0.0, 0.0, 0.0, 0.095)
    motor_coords = _find_topomap_coords(info, picks=["C3", "C4"], sphere=sphere)
    key_coords = _find_topomap_coords(info, picks=["Fz", "Pz"], sphere=sphere)
    pz_idx = channel_names.index("Pz")
    fz_idx = channel_names.index("Fz")
    fp1_idx = channel_names.index("Fp1")

    fig = plt.figure(figsize=(15.4, 9.2))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.05, 1.0],
        hspace=0.34,
        wspace=0.22,
        top=0.89,
        bottom=0.07,
        left=0.06,
        right=0.92,
    )

    # ── Hàng 1: Scalp Topomap Target − Frequent (450–600 ms) ──────────────────
    topo_specs = [
        (
            gs[0, 0],
            topo_clean,
            (-8.5, 8.5),
            f"(a1) Clean (ICA) ERP Topomap (450–600 ms)\n"
            f"Pz={topo_clean[pz_idx]:+.2f} µV  |  Fz={topo_clean[fz_idx]:+.2f} µV  |  Fp1={topo_clean[fp1_idx]:+.2f} µV",
        ),
        (
            gs[0, 1],
            topo_no_ica,
            (-45.0, 45.0),
            f"(a2) No-ICA Control ERP Topomap (450–600 ms)\n"
            f"Pz={topo_no_ica[pz_idx]:+.2f} µV  |  Fz={topo_no_ica[fz_idx]:+.2f} µV  |  Fp1={topo_no_ica[fp1_idx]:+.2f} µV",
        ),
    ]
    mask_params = {
        "marker": "o",
        "linestyle": "none",
        "markerfacecolor": "white",
        "markeredgecolor": OKABE_ITO["black"],
        "markeredgewidth": 0.85,
        "markersize": 5.0,
    }

    for panel_idx, (cell, vals, vlim, title) in enumerate(topo_specs):
        ax_t = fig.add_subplot(cell)
        im, _ = mne.viz.plot_topomap(
            vals,
            info,
            axes=ax_t,
            cmap="RdBu_r",
            vlim=vlim,
            sensors=False,
            contours=6,
            outlines="head",
            extrapolate="head",
            sphere=sphere,
            mask=core14_mask,
            mask_params=mask_params,
            show=False,
        )
        ax_t.scatter(
            motor_coords[:, 0],
            motor_coords[:, 1],
            marker="X",
            s=72,
            c=OKABE_ITO["red"],
            edgecolors="white",
            linewidths=0.8,
            zorder=8,
        )
        for lbl, xy, dy in (("Fz", key_coords[0], 0.011), ("Pz", key_coords[1], -0.014)):
            ax_t.text(
                xy[0],
                xy[1] + dy,
                lbl,
                ha="center",
                va="center",
                fontsize=8.0,
                fontweight="bold",
                color=OKABE_ITO["black"],
                bbox={
                    "boxstyle": "round,pad=0.14",
                    "facecolor": "white",
                    "edgecolor": "#D1D5DB",
                    "alpha": 0.88,
                },
                zorder=9,
            )

        cb = fig.colorbar(im, ax=ax_t, fraction=0.046, pad=0.03)
        cb.set_label("Target − Freq (µV)", fontsize=8.4)
        ax_t.set_title(title, pad=10, fontsize=9.8)

        if panel_idx == 0:
            topo_handles = [
                Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=OKABE_ITO["black"], markersize=6.8, label="ML2 core_14 (Selected)"),
                Line2D([0], [0], marker="X", color="w", markerfacecolor=OKABE_ITO["red"], markeredgecolor="white", markersize=7.8, label="C3, C4 (Motor Excluded)"),
            ]
            ax_t.legend(
                handles=topo_handles,
                loc="lower left",
                bbox_to_anchor=(-0.18, -0.06),
                fontsize=7.7,
                frameon=True,
                facecolor="white",
                framealpha=0.94,
                edgecolor="#D1D5DB",
            )

    # ── Hàng 2: Intrinsic LinearSVC Spatiotemporal Weights ────────────────────
    vmax_w = max(stat_clean["max_abs_w"], stat_no_ica["max_abs_w"], 1e-4)
    vmax_w = float(math.ceil(vmax_w * 20.0) / 20.0)

    ax_w1 = fig.add_subplot(gs[1, 0])
    ax_w2 = fig.add_subplot(gs[1, 1])

    weight_specs = [
        (
            ax_w1,
            w_clean,
            f"(b1) ML2 LinearSVC Weights — Clean (ICA)\n"
            f"|w| Share: P300 Mid = {stat_clean['p300_midline_share_pct']:.1f}% | POz+Oz = {stat_clean['posterior_share_pct']:.1f}% | Fz = {stat_clean['fz_share_pct']:.1f}%",
            True,
        ),
        (
            ax_w2,
            w_no_ica,
            f"(b2) ML2 LinearSVC Weights — No-ICA Control\n"
            f"|w| Share: P300 Mid = {stat_no_ica['p300_midline_share_pct']:.1f}% | POz+Oz = {stat_no_ica['posterior_share_pct']:.1f}% | Fz = {stat_no_ica['fz_share_pct']:.1f}%",
            False,
        ),
    ]

    im_w = None
    for ax_w, w_mat, title, show_ylabel in weight_specs:
        im_w = ax_w.imshow(
            w_mat,
            aspect="auto",
            cmap="RdBu_r",
            vmin=-vmax_w,
            vmax=vmax_w,
            interpolation="nearest",
        )
        # Biên cửa sổ P300 [300, 600] ms nằm ở ranh bin index 6 (300ms) và 12 (600ms)
        ax_w.axvline(5.5, color=OKABE_ITO["black"], linestyle="--", linewidth=1.3, zorder=4)
        ax_w.axvline(11.5, color=OKABE_ITO["black"], linestyle="--", linewidth=1.3, zorder=4)
        ax_w.text(
            8.5,
            -0.65,
            "P300 [300–600 ms]",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=OKABE_ITO["black"],
        )

        # Gán mốc thời gian 0, 100, ..., 800 ms tại ranh giới lát 50 ms
        tick_pos = np.arange(-0.5, 16.0, 2.0)
        tick_lbl = [f"{int(ms)}" for ms in range(0, 801, 100)]
        ax_w.set_xticks(tick_pos)
        ax_w.set_xticklabels(tick_lbl)
        ax_w.set_xlabel("Time Post-Stimulus (50 ms Bins, ms)")
        ax_w.set_yticks(np.arange(len(row_channels)))
        if show_ylabel:
            ax_w.set_yticklabels(row_channels, fontweight="bold")
            ax_w.set_ylabel("Midline Core Channels")
        else:
            ax_w.set_yticklabels([])
        ax_w.set_title(title, pad=18, fontsize=9.8)

    # Colorbar chung bên phải cho hàng heatmap trọng số
    cax_w = fig.add_axes([0.935, 0.08, 0.015, 0.36])
    cbar_w = fig.colorbar(im_w, cax=cax_w)
    cbar_w.set_label("Standardized LinearSVC Weight w\n(+Target / −Frequent)", fontsize=8.4)

    fig.suptitle(
        "ML2 Intrinsic Explainability & ICA Impact: Scalp Topomaps vs. LinearSVC Binned Weights",
        y=0.97,
    )
    return _save_figure(fig, figures_dir, "ml2_fig4_ica_shortcut_and_svm_weights")


def generate_all_ml2_figures(
    *,
    data_dir: Path = Path("data/processed"),
    metrics_dir: Path = Path("results/metrics/ml2"),
    dl2_metrics_dir: Path = Path("results/metrics/dl2"),
    handover_dir: Path = Path("results/handover_standard"),
    figures_dir: Path = Path("results/figures/paper"),
    skip_raw_scatter: bool = False,
) -> Dict[str, Tuple[Path, Path]]:
    """Sinh trọn bộ biểu đồ chuẩn bài báo (300 DPI PNG + PDF) riêng cho nhánh ML2."""
    outputs = {
        "fig1_model_and_ablation": plot_ml2_model_and_ablation(
            metrics_dir=metrics_dir,
            figures_dir=figures_dir,
        ),
        "fig2_erp_diagnostics_and_jitter": plot_ml2_erp_diagnostics_and_jitter(
            metrics_dir=metrics_dir,
            data_dir=data_dir,
            figures_dir=figures_dir,
            skip_raw_scatter=skip_raw_scatter,
        ),
        "fig3_latency_and_cross_branch": plot_ml2_latency_and_cross_branch(
            metrics_dir=metrics_dir,
            handover_dir=handover_dir,
            dl2_metrics_dir=dl2_metrics_dir,
            figures_dir=figures_dir,
        ),
    }
    if (
        not skip_raw_scatter
        and (data_dir / "X_clean.npy").exists()
        and (data_dir / "X_no_ica_no_reject.npy").exists()
    ):
        outputs["fig4_ica_shortcut_and_svm_weights"] = plot_ml2_ica_shortcut_and_svm_weights(
            data_dir=data_dir,
            figures_dir=figures_dir,
        )
    return outputs

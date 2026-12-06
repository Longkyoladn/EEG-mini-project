"""Unit tests cho pipeline vẽ bộ 3 biểu đồ chuẩn bài báo (300 DPI) của ML Nhánh 2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.visualization_ml2 import generate_all_ml2_figures


def test_generate_all_ml2_figures_from_repo_metrics(tmp_path: Path) -> None:
    """Chạy trực tiếp trên số liệu ML2 thực tế với --skip-raw-scatter để xác thực đủ 6 file."""
    metrics_dir = _PROJECT_ROOT / "results/metrics/ml2"
    handover_dir = _PROJECT_ROOT / "results/handover_standard"
    dl2_dir = _PROJECT_ROOT / "results/metrics/dl2"
    if not (metrics_dir / "ml2_comparison_summary.json").exists():
        pytest.skip("Thiếu results/metrics/ml2/")

    outputs = generate_all_ml2_figures(
        data_dir=_PROJECT_ROOT / "data/processed",
        metrics_dir=metrics_dir,
        dl2_metrics_dir=dl2_dir,
        handover_dir=handover_dir,
        figures_dir=tmp_path,
        skip_raw_scatter=True,
    )
    assert set(outputs.keys()) == {
        "fig1_model_and_ablation",
        "fig2_erp_diagnostics_and_jitter",
        "fig3_latency_and_cross_branch",
    }
    for png_path, pdf_path in outputs.values():
        assert png_path.exists() and png_path.stat().st_size > 5_000
        assert pdf_path.exists() and pdf_path.stat().st_size > 5_000


def test_generate_ml2_figures_synthetic_fallback_without_raw_or_teammates(
    tmp_path: Path,
) -> None:
    """Đảm bảo pipeline chạy mượt kể cả khi thiếu data/processed, DL2 hoặc ML3."""
    metrics_dir = tmp_path / "metrics_ml2"
    handover_dir = tmp_path / "handover"
    figures_dir = tmp_path / "figures"
    metrics_dir.mkdir(parents=True)
    (handover_dir / "ml2").mkdir(parents=True)

    comp = []
    for proto in ("within", "loso"):
        for m_name, base in (("svm", 0.94), ("knn", 0.88), ("gnb", 0.84)):
            comp.append(
                {
                    "exp_name": f"ml2_erp_{m_name}_{proto}",
                    "model": m_name,
                    "protocol": proto,
                    "feature_set": "erp_full_binned",
                    "n_features": 352,
                    "n_folds": 39,
                    "roc_auc_mean": base,
                    "roc_auc_std": 0.05,
                    "pr_auc_mean": base - 0.15,
                    "pr_auc_std": 0.08,
                    "bal_acc_mean": base - 0.07,
                    "bal_acc_std": 0.06,
                }
            )
    (metrics_dir / "ml2_comparison_summary.json").write_text(
        json.dumps(comp), encoding="utf-8"
    )

    ab = []
    for proto in ("within", "loso"):
        for fset, nf, score in (
            ("erp_peaks_only", 126, 0.85),
            ("erp_windows_and_peaks", 224, 0.92),
            ("erp_full_binned", 352, 0.94),
        ):
            ab.append(
                {
                    "model": "svm",
                    "protocol": proto,
                    "feature_set": fset,
                    "n_features": nf,
                    "roc_auc_mean": score,
                    "roc_auc_std": 0.05,
                }
            )
    (metrics_dir / "ml2_ablation_summary.json").write_text(
        json.dumps(ab), encoding="utf-8"
    )

    stats_rows = [
        {
            "feature": "P1__P300_late_mean_uv",
            "cohens_d": 1.25,
            "abs_cohens_d": 1.25,
            "roc_auc_abs": 0.80,
        },
        {
            "feature": "Pz__P300_late_mean_uv",
            "cohens_d": 1.21,
            "abs_cohens_d": 1.21,
            "roc_auc_abs": 0.79,
        },
        {
            "feature": "Pz__auc_P300_uv_s",
            "cohens_d": 1.02,
            "abs_cohens_d": 1.02,
            "roc_auc_abs": 0.76,
        },
        {
            "feature": "CPz__Late_SW_mean_uv",
            "cohens_d": 0.89,
            "abs_cohens_d": 0.89,
            "roc_auc_abs": 0.73,
        },
        {
            "feature": "Pz__P300_peak_amp_uv",
            "cohens_d": 0.66,
            "abs_cohens_d": 0.66,
            "roc_auc_abs": 0.69,
        },
        {
            "feature": "Pz__P300_early_mean_uv",
            "cohens_d": 0.65,
            "abs_cohens_d": 0.65,
            "roc_auc_abs": 0.67,
        },
        {
            "feature": "Pz__P300_peak_lat_ms",
            "cohens_d": 0.36,
            "abs_cohens_d": 0.36,
            "roc_auc_abs": 0.61,
        },
    ]
    pd.DataFrame(stats_rows).to_csv(metrics_dir / "erp_feature_stats.csv", index=False)

    diag = {
        "pz_latency_jitter_diagnostics": {
            "grand_average_diff_peak_lat_ms": 488.0,
            "single_trial_target_p300_lat": {
                "n": 100,
                "mean_ms": 463.8,
                "std_ms": 86.9,
                "median_ms": 464.0,
                "q25_ms": 396.0,
                "q75_ms": 536.0,
            },
            "single_trial_freq_p300_lat": {
                "n": 600,
                "mean_ms": 429.2,
                "std_ms": 98.0,
                "median_ms": 412.0,
                "q25_ms": 340.0,
                "q75_ms": 520.0,
            },
            "target_rt_ms": {
                "n": 100,
                "mean_ms": 540.6,
                "std_ms": 119.9,
                "median_ms": 525.0,
                "q25_ms": 458.0,
                "q75_ms": 600.0,
            },
            "corr_target_p300_lat_vs_rt_ms": {
                "spearman_r": 0.2363,
                "spearman_p": 1.82e-37,
                "pearson_r": 0.1783,
                "pearson_p": 8.55e-22,
            },
        }
    }
    (metrics_dir / "erp_feature_diagnostics.json").write_text(
        json.dumps(diag), encoding="utf-8"
    )

    lat = {
        "benchmarks": [
            {"model_kind": mk, "protocol_fit": pf, "mean_ms": val, "std_ms": 0.1}
            for mk, pf, val in (
                ("svm_linear", "within", 0.71),
                ("svm_linear", "loso", 0.83),
                ("svm_rbf", "within", 0.92),
                ("svm_rbf", "loso", 2.64),
                ("gnb", "within", 0.89),
                ("gnb", "loso", 0.94),
                ("knn", "within", 4.80),
                ("knn", "loso", 2.57),
            )
        ]
    }
    (metrics_dir / "inference_latency_ml2.json").write_text(
        json.dumps(lat), encoding="utf-8"
    )

    pd.DataFrame(
        [{"subject_id": "sub-01", "fold": 0, "roc_auc": 0.94}]
    ).to_csv(handover_dir / "ml2" / "ml2_erp_svm_within_per_fold.csv", index=False)

    outputs = generate_all_ml2_figures(
        data_dir=tmp_path / "missing_data",
        metrics_dir=metrics_dir,
        dl2_metrics_dir=tmp_path / "missing_dl2",
        handover_dir=handover_dir,
        figures_dir=figures_dir,
        skip_raw_scatter=False,
    )
    for png_path, pdf_path in outputs.values():
        assert png_path.exists() and png_path.stat().st_size > 5_000
        assert pdf_path.exists() and pdf_path.stat().st_size > 5_000


def test_ml2_paper_figures_exist_including_fig4() -> None:
    """Xác thực toàn bộ 4 cặp hình ML2 (PNG 300 DPI + PDF) trong results/figures/paper/."""
    paper_dir = _PROJECT_ROOT / "results/figures/paper"
    for stem in (
        "ml2_fig1_model_and_ablation",
        "ml2_fig2_erp_diagnostics_and_jitter",
        "ml2_fig3_latency_and_cross_branch",
        "ml2_fig4_ica_shortcut_and_svm_weights",
    ):
        png_path = paper_dir / f"{stem}.png"
        pdf_path = paper_dir / f"{stem}.pdf"
        assert png_path.exists() and png_path.stat().st_size > 10_000, f"Thiếu hoặc rỗng: {png_path}"
        assert pdf_path.exists() and pdf_path.stat().st_size > 10_000, f"Thiếu hoặc rỗng: {pdf_path}"

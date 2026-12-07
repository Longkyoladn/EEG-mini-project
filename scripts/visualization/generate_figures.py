"""CLI xuất trọn bộ biểu đồ chuẩn bài báo (300 DPI PNG + Vector PDF).

Ví dụ:
    python scripts/visualization/generate_figures.py
    python scripts/visualization/generate_figures.py --only fig3 fig3b
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.visualization import generate_all_paper_figures


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Xuất trọn bộ biểu đồ chuẩn bài báo (300 DPI) vào results/figures/paper/."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/processed"),
        help="Thư mục dữ liệu đã tiền xử lý (mặc định: data/processed).",
    )
    parser.add_argument(
        "--metrics-dir",
        type=Path,
        default=Path("results/metrics/dl2"),
        help="Thư mục chứa xai_loso_cache.npz, xai_rq3_summary.json & handover CSV.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures/paper"),
        help="Thư mục xuất biểu đồ (mặc định: results/figures/paper).",
    )
    parser.add_argument(
        "--handover-dir",
        type=Path,
        default=Path("results/handover_standard"),
        help="Thư mục gốc chứa các file bàn giao 5 mô hình (mặc định: results/handover_standard).",
    )
    parser.add_argument(
        "--external-results-dir",
        type=Path,
        default=None,
        help="Thư mục tùy chọn ghi đè *_per_fold.csv & *_preds.npz cho Fig 3 & Fig 3b.",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=["fig1", "fig2", "fig3", "fig3b", "fig4", "fig5", "fig6"],
        help="Chỉ xuất các biểu đồ được chọn (ví dụ: --only fig3 fig3b).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    generate_all_paper_figures(
        data_dir=args.data_dir,
        metrics_dir=args.metrics_dir,
        figures_dir=args.figures_dir,
        external_results_dir=args.external_results_dir,
        handover_dir=args.handover_dir,
        only=args.only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

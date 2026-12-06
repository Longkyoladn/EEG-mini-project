"""CLI xuất trọn bộ 3 biểu đồ chuẩn bài báo (300 DPI PNG + Vector PDF, bảng màu Okabe-Ito) riêng cho ML Nhánh 2.

Ví dụ:
    python scripts/evaluation/plot_ml2_figures.py
    python scripts/evaluation/plot_ml2_figures.py --skip-raw-scatter
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.visualization_ml2 import generate_all_ml2_figures


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Xuất 3 biểu đồ chuẩn bài báo (300 DPI PNG + PDF) cho ML Nhánh 2."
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
        default=Path("results/metrics/ml2"),
        help="Thư mục log metrics ML2 (mặc định: results/metrics/ml2).",
    )
    parser.add_argument(
        "--dl2-metrics-dir",
        type=Path,
        default=Path("results/metrics/dl2"),
        help="Thư mục metrics DL2 để đọc độ trễ CPU chuẩn (mặc định: results/metrics/dl2).",
    )
    parser.add_argument(
        "--handover-dir",
        type=Path,
        default=Path("results/handover_standard"),
        help="Thư mục handover chứa ML2/Ml3/DL2 (mặc định: results/handover_standard).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures/paper"),
        help="Thư mục xuất biểu đồ (mặc định: results/figures/paper).",
    )
    parser.add_argument(
        "--skip-raw-scatter",
        action="store_true",
        help="Không đọc X_clean.npy ở Fig 2(b), vẽ tóm tắt mean±SD/IQR từ JSON chẩn đoán.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    outputs = generate_all_ml2_figures(
        data_dir=args.data_dir,
        metrics_dir=args.metrics_dir,
        dl2_metrics_dir=args.dl2_metrics_dir,
        handover_dir=args.handover_dir,
        figures_dir=args.figures_dir,
        skip_raw_scatter=args.skip_raw_scatter,
    )
    print("\n=== ĐÃ XUẤT BỘ BIỂU ĐỒ ML2 (300 DPI PNG + VECTOR PDF, OKABE-ITO) ===")
    for key, (png_path, pdf_path) in outputs.items():
        png_kb = png_path.stat().st_size / 1024.0
        pdf_kb = pdf_path.stat().st_size / 1024.0
        print(f"  - {key}:")
        print(f"      PNG: {png_path} ({png_kb:.1f} KB)")
        print(f"      PDF: {pdf_path} ({pdf_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

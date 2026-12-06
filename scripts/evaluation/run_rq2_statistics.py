"""RQ2: do the two final DL models outperform the three traditional ML models?"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import scipy

from src.evaluation.statistics_rq2 import (
    MODEL_STEMS,
    SENSITIVITY_EXCLUSIONS,
    RQ2Config,
    build_paired_subject_table,
    load_model_frames,
    test_paired_models,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run paired RQ2 statistical tests.")
    parser.add_argument(
        "--handover-dir",
        type=Path,
        default=Path("results/handover_standard"),
        help=(
            "Root handover directory containing branch subfolders "
            "(e.g. results/handover_standard/DL2, results/handover_standard/Ml3)."
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/statistics/rq2"),
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--sensitivity", action="store_true",
        help="Also test 37/31-subject evaluation subsets; does not retrain models.",
    )
    return parser


def build_report(
    omnibus: pd.DataFrame,
    pairwise: pd.DataFrame,
    summary: pd.DataFrame,
    alpha: float,
) -> str:
    lines = [
        "# RQ2 — Deep Learning có tốt hơn Machine Learning truyền thống?",
        "",
        "Mô hình: " + "; ".join(f"{k}: {v}" for k, v in MODEL_STEMS.items()) + ".",
        "",
        "Đơn vị ghép cặp là subject. Within lấy trung bình 5 folds/subject; "
        "LOSO lấy một điểm/subject. Không xem 195 folds Within là 195 mẫu độc lập.",
        f"Friedman và Wilcoxon signed-rank hai phía; alpha={alpha:g}. "
        "Holm-Bonferroni áp dụng cho 10 cặp, riêng mỗi protocol × metric × cohort. "
        "Kết luận post-hoc yêu cầu cả Friedman và p_Holm < alpha.",
        "Wilcoxon: xấp xỉ chuẩn có xử lý ties, bỏ chênh lệch bằng 0; "
        "làm tròn chênh lệch đến 12 chữ số thập phân trước khi xếp hạng.",
        "",
        "Sensitivity chỉ lọc subject đánh giá từ kết quả đã có, không huấn luyện lại:",
        "- drop37: loại " + ", ".join(SENSITIVITY_EXCLUSIONS["drop37"]) + ".",
        "- hit31: loại " + ", ".join(SENSITIVITY_EXCLUSIONS["hit31"]) + ".",
    ]
    for row in omnibus.itertuples(index=False):
        mask = (
            (pairwise["cohort"] == row.cohort)
            & (pairwise["protocol"] == row.protocol)
            & (pairwise["metric"] == row.metric)
        )
        pairs = pairwise[mask]
        scores = summary[
            (summary["cohort"] == row.cohort)
            & (summary["protocol"] == row.protocol)
            & (summary["metric"] == row.metric)
        ]
        lines += [
            "", f"## {row.cohort} / {row.protocol} / {row.metric} (N={row.n_subjects})",
            "", f"Friedman χ²={row.statistic:.4f}, p={row.p_value:.6g}; "
            f"Kendall W={row.kendall_w:.4f}.",
            "", "| Mô hình | Mean ± SD | Mean rank (1 = tốt nhất) |",
            "|---|---:|---:|",
        ]
        for score in scores.itertuples(index=False):
            lines.append(
                f"| {score.model} | {score.mean:.4f} ± {score.std:.4f} "
                f"| {score.mean_rank:.3f} |"
            )
        lines += [
            "", "| Cặp (A − B) | Chênh lệch mean | p raw | p Holm | Post-hoc |",
            "|---|---:|---:|---:|---|",
        ]
        wins, losses = [], []
        for pair in pairs.itertuples(index=False):
            lines.append(
                f"| {pair.model_a} − {pair.model_b} | {pair.mean_diff_a_minus_b:+.4f} "
                f"| {pair.p_raw:.6g} | {pair.p_holm:.6g} "
                f"| {'Có khác biệt' if pair.posthoc_reject else 'Chưa đủ bằng chứng'} |"
            )
            if not pair.is_dl_vs_ml or not pair.posthoc_reject:
                continue
            dl_is_a = pair.model_a.startswith("DL")
            dl = pair.model_a if dl_is_a else pair.model_b
            ml = pair.model_b if dl_is_a else pair.model_a
            direction = 1 if dl_is_a else -1
            # Only call a win if mean and signed-rank direction agree.
            if (
                direction * pair.mean_diff_a_minus_b > 0
                and direction * pair.rank_biserial_a_minus_b > 0
            ):
                wins.append(f"{dl} > {ml}")
            elif (
                direction * pair.mean_diff_a_minus_b < 0
                and direction * pair.rank_biserial_a_minus_b < 0
            ):
                losses.append(f"{dl} < {ml}")
        lines += ["", "**Trả lời RQ2 cho tổ hợp này:**"]
        if wins:
            lines.append("- DL tốt hơn ở các cặp: " + "; ".join(wins) + ".")
        if losses:
            lines.append("- DL kém hơn ở các cặp: " + "; ".join(losses) + ".")
        if len(wins) == 6:
            lines.append("- Cả hai DL tốt hơn cả ba ML trong tổ hợp này.")
        elif not wins and not losses:
            lines.append("- Chưa đủ bằng chứng kết luận DL tốt hơn ML; không đồng nghĩa tương đương.")
        else:
            lines.append("- Không kết luận chung rằng mọi DL đều tốt hơn mọi ML.")
    lines += [
        "", "## Giới hạn diễn giải",
        "Kết luận chỉ áp dụng cho 5 mô hình, dataset và giao thức đang xét; "
        "không chứng minh ưu thế phổ quát của một họ mô hình. "
        "Không gộp Within và LOSO, không chọn mô hình theo kết quả kiểm định. "
        "Không hiệu chỉnh chéo giữa metrics/protocols/cohorts; sensitivity là phân tích bổ sung. "
        "Wilcoxon giả định phân phối chênh lệch ghép cặp đối xứng quanh vị trí trung tâm. "
        "Các tập huấn luyện LOSO chồng lấp nên các score có thể phụ thuộc; "
        "p-value cần được diễn giải với giới hạn này.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        config = RQ2Config(alpha=args.alpha)
        frames, sources = load_model_frames(args.handover_dir, config)
        cohorts = {"full39": ()}
        if args.sensitivity:
            cohorts.update(SENSITIVITY_EXCLUSIONS)
        omnibus_rows, pairwise_tables, summaries = [], [], []
        paired_tables = {}
        for protocol in config.protocols:
            for metric in config.metrics:
                full = build_paired_subject_table(frames[protocol], metric)
                for cohort, exclusions in cohorts.items():
                    if not set(exclusions).issubset(full.index):
                        raise ValueError(f"{cohort}: excluded subjects absent from full cohort")
                    paired = full.drop(index=list(exclusions))
                    expected_n = 39 - len(exclusions)
                    if len(paired) != expected_n:
                        raise ValueError(f"{cohort}: expected {expected_n} paired subjects")
                    metadata = {"cohort": cohort, "protocol": protocol, "metric": metric}
                    omnibus, pairwise, summary = test_paired_models(paired, config.alpha)
                    omnibus_rows.append({**metadata, **omnibus})
                    pairwise_tables.append(pairwise.assign(**metadata))
                    summaries.append(summary.reset_index().assign(**metadata))
                    paired_tables[f"{cohort}_{protocol}_{metric}.csv"] = paired
        omnibus = pd.DataFrame(omnibus_rows)
        pairwise = pd.concat(pairwise_tables, ignore_index=True)
        summary = pd.concat(summaries, ignore_index=True)
        report = build_report(omnibus, pairwise, summary, config.alpha)
        # Validate/compute everything before creating any outputs.
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        paired_dir = output / "paired_scores"
        paired_dir.mkdir(exist_ok=True)
        for filename, table in paired_tables.items():
            table.to_csv(paired_dir / filename)
        omnibus.to_csv(output / "friedman.csv", index=False)
        pairwise.to_csv(output / "wilcoxon_holm.csv", index=False)
        summary.to_csv(output / "model_summary.csv", index=False)
        (output / "RQ2_REPORT.md").write_text(report, encoding="utf-8")
        manifest = {
            "question": "Does Deep Learning outperform traditional Machine Learning in single-trial classification?",
            "models": MODEL_STEMS, "sources": sources, "alpha": config.alpha,
            "cohort_exclusions": cohorts,
            "holm_family": "10 pairs per protocol/metric/cohort",
            "wilcoxon": {"alternative": "two-sided", "method": "approx", "difference_decimals": 12},
            "versions": {"pandas": pd.__version__, "scipy": scipy.__version__},
        }
        (output / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
        )
    except (ValueError, OSError) as exc:
        print(f"RQ2 ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"RQ2 complete: {len(omnibus)} Friedman tests, {len(pairwise)} Wilcoxon pairs.")
    print(f"Report: {output / 'RQ2_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

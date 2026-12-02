"""Adapter xuất các file bàn giao chuẩn Schema Mục 3.5 cho ML Nhánh 2 (ml2_erp_svm).

Xuất mặc định vào ``results/handover_standard/ML2/`` (đồng bộ với ``DL2/`` và ``Ml3/``):
- Bắt buộc: ``within`` (CSV + NPZ), ``loso`` (CSV + NPZ)
- Tự động bổ sung nếu đã chạy CS5 (hoặc bắt buộc khi truyền ``--include-cs5``):
  - ``cs5_clean`` (CSV 5 folds + NPZ 20,886 mẫu)
  - ``cs5_no_ica`` (CSV 5 folds — đồng bộ 100% quy ước của DL2)

Chạy độc lập, không train lại mô hình:
    python scripts/evaluation/export_ml2_handover.py
    python scripts/evaluation/export_ml2_handover.py --include-cs5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.metrics import compute_binary_metrics

EXPECTED_TRIAL_UID_SHA256 = (
    "7c5ce364eec45fc9c7d2ac3a2fc5d5723fd961b5953d9653cf403acda19eb524"
)

PER_FOLD_COLUMNS: List[str] = [
    "subject_id",
    "fold",
    "bal_acc",
    "roc_auc",
    "pr_auc",
    "f1_target",
    "sensitivity",
    "specificity",
]

METRIC_COLS: List[str] = [
    "bal_acc",
    "roc_auc",
    "pr_auc",
    "f1_target",
    "sensitivity",
    "specificity",
]

# (output_prefix, source_metrics_json, expected_rows, verify_clean_sha)
PER_FOLD_SPECS: List[Tuple[str, str, int, bool]] = [
    ("ml2_erp_svm_within", "metrics_ml2_erp_svm_within.json", 195, True),
    ("ml2_erp_svm_loso", "metrics_ml2_erp_svm_loso.json", 39, True),
]

OPTIONAL_CS5_PER_FOLD_SPECS: List[Tuple[str, str, int, bool]] = [
    ("ml2_erp_svm_cs5_clean", "metrics_ml2_erp_svm_cs5_clean.json", 5, True),
    ("ml2_erp_svm_cs5_no_ica", "metrics_ml2_erp_svm_cs5_no_ica.json", 5, False),
]

# (output_prefix, source_predictions_csv)
PREDS_SPECS: List[Tuple[str, str]] = [
    ("ml2_erp_svm_within", "predictions_ml2_erp_svm_within.csv"),
    ("ml2_erp_svm_loso", "predictions_ml2_erp_svm_loso.csv"),
]

# Đồng bộ DL2: cs5_clean xuất cả CSV + NPZ (20,886 mẫu khớp metadata.csv);
# cs5_no_ica chỉ xuất CSV 5 folds (22,477 mẫu khác kích thước metadata.csv chuẩn).
OPTIONAL_CS5_PREDS_SPECS: List[Tuple[str, str]] = [
    ("ml2_erp_svm_cs5_clean", "predictions_ml2_erp_svm_cs5_clean.csv"),
]


def _compute_trial_uid_sha256(trial_uids: Sequence[str]) -> str:
    payload = "\n".join(trial_uids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _select_active_per_fold_specs(
    metrics_dir: Path, *, require_cs5: bool = False
) -> List[Tuple[str, str, int, bool]]:
    specs = list(PER_FOLD_SPECS)
    for spec in OPTIONAL_CS5_PER_FOLD_SPECS:
        src_path = metrics_dir / spec[1]
        if require_cs5 or src_path.exists():
            specs.append(spec)
    return specs


def _select_active_preds_specs(
    metrics_dir: Path, *, require_cs5: bool = False
) -> List[Tuple[str, str]]:
    specs = list(PREDS_SPECS)
    for spec in OPTIONAL_CS5_PREDS_SPECS:
        src_path = metrics_dir / spec[1]
        if require_cs5 or src_path.exists():
            specs.append(spec)
    return specs


def export_per_fold_csvs(
    metrics_dir: Path,
    handover_dir: Path,
    *,
    require_cs5: bool = False,
    expected_clean_sha: Optional[str] = EXPECTED_TRIAL_UID_SHA256,
) -> List[Path]:
    """Xuất các file `ml2_erp_svm_{setting}_per_fold.csv` chuẩn 8 cột."""
    handover_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Path] = []
    active_specs = _select_active_per_fold_specs(metrics_dir, require_cs5=require_cs5)

    for prefix, src_name, expected_rows, verify_clean_sha in active_specs:
        src_path = metrics_dir / src_name
        if not src_path.exists():
            raise FileNotFoundError(f"Thiếu file metrics nguồn: {src_path}")

        payload = json.loads(src_path.read_text(encoding="utf-8"))
        if (
            verify_clean_sha
            and expected_clean_sha is not None
            and str(payload.get("trial_uid_sha256")) != expected_clean_sha
        ):
            raise ValueError(
                f"{src_name}: trial_uid_sha256 không khớp chuẩn nhóm "
                f"({payload.get('trial_uid_sha256')} != {expected_clean_sha})"
            )

        per_fold = payload.get("per_fold", [])
        if len(per_fold) != expected_rows:
            raise ValueError(
                f"{src_name}: kỳ vọng {expected_rows} dòng trong per_fold, nhận {len(per_fold)}"
            )

        rows: List[Dict[str, Any]] = []
        for item in per_fold:
            rows.append(
                {
                    "subject_id": str(item["subject_id"]),
                    "fold": int(item["fold"]),
                    "bal_acc": float(item["balanced_accuracy"]),
                    "roc_auc": float(item["roc_auc"]),
                    "pr_auc": float(item["pr_auc"]),
                    "f1_target": float(item["f1_target"]),
                    "sensitivity": float(item["sensitivity"]),
                    "specificity": float(item["specificity"]),
                }
            )

        df = pd.DataFrame(rows, columns=PER_FOLD_COLUMNS)
        if df.isna().any().any():
            raise ValueError(f"{prefix}_per_fold.csv chứa giá trị NaN")

        for col in METRIC_COLS:
            vals = df[col].to_numpy(dtype=np.float64)
            if not np.isfinite(vals).all():
                raise ValueError(f"{prefix}_per_fold.csv cột {col} chứa NaN/Inf")
            if not ((vals >= 0.0) & (vals <= 1.0)).all():
                raise ValueError(
                    f"{prefix}_per_fold.csv cột {col} có giá trị ngoài [0, 1]: "
                    f"[{vals.min()}, {vals.max()}]"
                )

        out_path = handover_dir / f"{prefix}_per_fold.csv"
        df.to_csv(out_path, index=False)
        exported.append(out_path)
        print(
            f"[Export CSV] {out_path} ({len(df)} rows) <- {src_name} | "
            f"mean bal_acc={df['bal_acc'].mean():.4f}, roc_auc={df['roc_auc'].mean():.4f}"
        )

    return exported


def export_preds_npzs(
    data_dir: Path,
    metrics_dir: Path,
    handover_dir: Path,
    *,
    require_cs5: bool = False,
    expected_clean_sha: Optional[str] = EXPECTED_TRIAL_UID_SHA256,
) -> List[Path]:
    """Xuất các file `ml2_erp_svm_{setting}_preds.npz` căn chỉnh 1-1 với metadata.csv."""
    meta_path = data_dir / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"Thiếu metadata.csv: {meta_path}")

    meta_df = pd.read_csv(meta_path)
    n_samples = len(meta_df)
    meta_uids = np.asarray(meta_df["trial_uid"].astype(str).tolist(), dtype=str)
    meta_subs = np.asarray(meta_df["subject_id"].astype(str).tolist(), dtype=str)
    meta_labels = meta_df["label"].to_numpy(dtype=np.int64)
    global_trial_idx = np.arange(n_samples, dtype=np.int64)

    if not meta_df["trial_uid"].is_unique:
        raise ValueError("metadata.csv có trial_uid trùng lặp")
    actual_sha = _compute_trial_uid_sha256(meta_uids.tolist())
    if expected_clean_sha is not None and actual_sha != expected_clean_sha:
        raise ValueError(
            f"metadata.csv SHA-256 không khớp ({actual_sha} != {expected_clean_sha})"
        )

    handover_dir.mkdir(parents=True, exist_ok=True)
    exported: List[Path] = []
    active_specs = _select_active_preds_specs(metrics_dir, require_cs5=require_cs5)

    for prefix, src_name in active_specs:
        src_path = metrics_dir / src_name
        if not src_path.exists():
            raise FileNotFoundError(f"Thiếu file predictions nguồn: {src_path}")

        pred_df = pd.read_csv(src_path)
        if len(pred_df) != n_samples:
            raise ValueError(
                f"{src_name}: kỳ vọng {n_samples} dòng, nhận {len(pred_df)}"
            )
        if not pred_df["trial_uid"].is_unique:
            raise ValueError(f"{src_name}: chứa trial_uid trùng lặp")

        pred_df = pred_df.copy()
        pred_df["trial_uid"] = pred_df["trial_uid"].astype(str)
        pred_df["subject_id"] = pred_df["subject_id"].astype(str)

        aligned = (
            meta_df[["trial_uid"]]
            .assign(trial_uid=meta_df["trial_uid"].astype(str))
            .merge(pred_df, on="trial_uid", how="left", validate="one_to_one")
        )
        if aligned[["fold", "y_true", "y_prob", "y_pred", "subject_id"]].isna().any().any():
            raise ValueError(f"{src_name}: thiếu trial_uid khi khớp với metadata.csv")

        subject_id = np.asarray(aligned["subject_id"].astype(str).tolist(), dtype=str)
        fold = aligned["fold"].to_numpy(dtype=np.int64)
        trial_uid = np.asarray(aligned["trial_uid"].astype(str).tolist(), dtype=str)
        y_true = aligned["y_true"].to_numpy(dtype=np.int64)
        y_prob = aligned["y_prob"].to_numpy(dtype=np.float64)
        y_pred = aligned["y_pred"].to_numpy(dtype=np.int64)

        if not np.array_equal(trial_uid, meta_uids):
            raise ValueError(f"{prefix}: trial_uid sau căn chỉnh không khớp metadata.csv")
        if not np.array_equal(subject_id, meta_subs):
            raise ValueError(f"{prefix}: subject_id không khớp metadata.csv")
        if not np.array_equal(y_true, meta_labels):
            raise ValueError(f"{prefix}: y_true không khớp 100% nhãn trong metadata.csv")
        if not np.isfinite(y_prob).all():
            raise ValueError(f"{prefix}: y_prob chứa NaN/Inf")
        if not ((y_prob >= 0.0) & (y_prob <= 1.0)).all():
            raise ValueError(f"{prefix}: y_prob nằm ngoài [0, 1]")
        if not set(np.unique(y_pred).tolist()).issubset({0, 1}):
            raise ValueError(f"{prefix}: y_pred chứa giá trị ngoài {{0, 1}}")

        out_path = handover_dir / f"{prefix}_preds.npz"
        np.savez_compressed(
            out_path,
            subject_id=subject_id,
            fold=fold,
            trial_idx=global_trial_idx,
            trial_uid=trial_uid,
            y_true=y_true,
            y_prob=y_prob,
            y_pred=y_pred,
        )
        exported.append(out_path)
        size_kb = out_path.stat().st_size / 1024.0
        print(
            f"[Export NPZ] {out_path} ({size_kb:.1f} KB, n={n_samples}) <- {src_name}"
        )

    return exported


def verify_csv_npz_consistency(handover_dir: Path) -> None:
    """Đối chiếu lại metrics tính từ file .npz phải khớp 1-1 với file _per_fold.csv."""
    prefixes_to_check = [prefix for prefix, _ in PREDS_SPECS]
    for prefix, _ in OPTIONAL_CS5_PREDS_SPECS:
        if (handover_dir / f"{prefix}_preds.npz").exists():
            prefixes_to_check.append(prefix)

    for prefix in prefixes_to_check:
        csv_df = pd.read_csv(handover_dir / f"{prefix}_per_fold.csv")
        with np.load(handover_dir / f"{prefix}_preds.npz", allow_pickle=False) as z:
            sub_arr = z["subject_id"].astype(str)
            fold_arr = z["fold"]
            y_true = z["y_true"]
            y_prob = z["y_prob"]
            y_pred = z["y_pred"]

        for _, row in csv_df.iterrows():
            sub = str(row["subject_id"])
            fld = int(row["fold"])
            if "," in sub:
                sub_set = {s.strip() for s in sub.split(",") if s.strip()}
                fold_mask = fold_arr == fld
                actual_subs = set(np.unique(sub_arr[fold_mask]).tolist())
                if actual_subs != sub_set:
                    raise ValueError(
                        f"{prefix} fold={fld}: danh sách subject trong .npz ({sorted(actual_subs)}) "
                        f"không khớp CSV ({sorted(sub_set)})"
                    )
                mask = fold_mask & np.isin(sub_arr, list(sub_set))
            else:
                mask = (sub_arr == sub) & (fold_arr == fld)
            if not mask.any():
                raise ValueError(f"{prefix}: không tìm thấy mẫu cho ({sub}, fold={fld}) trong .npz")

            # Tính theo đúng y_pred đã khóa ngưỡng và kiểm tra roc_auc/pr_auc/bal_acc
            yt = y_true[mask]
            yp = y_prob[mask]
            yhat = y_pred[mask]
            tp = int(np.sum((yhat == 1) & (yt == 1)))
            fn = int(np.sum((yhat == 0) & (yt == 1)))
            fp = int(np.sum((yhat == 1) & (yt == 0)))
            tn = int(np.sum((yhat == 0) & (yt == 0)))
            sens = tp / (tp + fn)
            spec = tn / (tn + fp)
            bacc = 0.5 * (sens + spec)
            m = compute_binary_metrics(yt, yp, threshold=0.5)

            if abs(bacc - float(row["bal_acc"])) > 1e-10:
                raise ValueError(f"{prefix} ({sub}, {fld}): lệch bal_acc {bacc} != {row['bal_acc']}")
            if abs(m["roc_auc"] - float(row["roc_auc"])) > 1e-10:
                raise ValueError(f"{prefix} ({sub}, {fld}): lệch roc_auc {m['roc_auc']} != {row['roc_auc']}")
            if abs(m["pr_auc"] - float(row["pr_auc"])) > 1e-10:
                raise ValueError(f"{prefix} ({sub}, {fld}): lệch pr_auc {m['pr_auc']} != {row['pr_auc']}")

        print(f"[Verify Sync] {prefix}: 100% khớp giữa _per_fold.csv và _preds.npz")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Xuất các file bàn giao chuẩn Đề cương Mục 3.5 cho ML Nhánh 2 (ml2_erp_svm)."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("results/metrics/ml2"))
    parser.add_argument(
        "--handover-dir", type=Path, default=Path("results/handover_standard/ML2")
    )
    parser.add_argument(
        "--include-cs5",
        action="store_true",
        help="Bắt buộc xuất thêm cs5_clean (CSV + NPZ) và cs5_no_ica (CSV); báo lỗi nếu thiếu file nguồn.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    export_per_fold_csvs(
        args.metrics_dir, args.handover_dir, require_cs5=args.include_cs5
    )
    export_preds_npzs(
        args.data_dir, args.metrics_dir, args.handover_dir, require_cs5=args.include_cs5
    )
    verify_csv_npz_consistency(args.handover_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Subject-level paired comparisons of the five final RQ2 models."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from scipy import stats


MODEL_STEMS = {
    "ML1": "ml1_xdawn_lda",
    "ML2": "ml2_erp_svm",
    "ML3": "xgboost",
    "DL1": "ms_cnn_bigru",
    "DL2": "p300_atcnet",
}

# Cohort definitions documented in reports/experiments/STEP5_FULL_RESULTS.md.
SENSITIVITY_EXCLUSIONS = {
    "drop37": ("sub-07", "sub-10"),
    "hit31": (
        "sub-01", "sub-07", "sub-08", "sub-09",
        "sub-10", "sub-25", "sub-29", "sub-30",
    ),
}


@dataclass(frozen=True)
class RQ2Config:
    metrics: tuple[str, ...] = ("roc_auc", "bal_acc")
    protocols: tuple[str, ...] = ("within", "loso")
    alpha: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")


def aggregate_subject_scores(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Return exactly one score per subject, averaging Within folds if present."""

    required = {"subject_id", metric}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if frame[["subject_id", metric]].isna().any().any():
        raise ValueError("subject scores contain missing values")
    return frame.groupby("subject_id", sort=True)[metric].mean()


def build_paired_subject_table(
    model_frames: Mapping[str, pd.DataFrame],
    metric: str,
) -> pd.DataFrame:
    """Inner-align model scores so every retained row is a valid paired subject."""

    if len(model_frames) < 2:
        raise ValueError("paired statistics require at least two models")
    columns = {
        model_name: aggregate_subject_scores(frame, metric)
        for model_name, frame in model_frames.items()
    }
    paired = pd.concat(columns, axis=1, join="inner").sort_index()
    paired.index.name = "subject_id"
    if paired.empty:
        raise ValueError("models have no subjects in common")
    if paired.isna().any().any():
        raise ValueError("paired table unexpectedly contains missing values")
    return paired


def load_model_frames(
    handover_dir: Path,
    config: RQ2Config,
) -> tuple[dict[str, dict[str, pd.DataFrame]], list[dict[str, str]]]:
    """Load only the final Within/LOSO files; never silently drop subjects."""

    if not handover_dir.is_dir():
        raise ValueError(f"handover directory does not exist: {handover_dir}")
    candidates = list(handover_dir.rglob("*_per_fold.csv"))
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    sources: list[dict[str, str]] = []
    reference_subjects = None
    for protocol in config.protocols:
        frames[protocol] = {}
        reference_keys = None
        for model, stem in MODEL_STEMS.items():
            filename = f"{stem}_{protocol}_per_fold.csv"
            matches = [p for p in candidates if p.name.lower() == filename]
            if len(matches) != 1:
                raise ValueError(
                    f"{model}/{protocol}: expected exactly one {filename}, "
                    f"found {len(matches)}"
                )
            path = matches[0]
            frame = pd.read_csv(path)
            required = {"subject_id", "fold", *config.metrics}
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"{path}: missing columns {sorted(missing)}")
            if frame[list(required)].isna().any().any():
                raise ValueError(f"{path}: missing subject, fold or metric values")
            if not frame["subject_id"].map(
                lambda value: isinstance(value, str)
                and value.startswith("sub-") and value == value.strip()
            ).all():
                raise ValueError(f"{path}: invalid subject IDs")
            numeric = frame[list(config.metrics)].apply(pd.to_numeric, errors="raise")
            if (
                not np.isfinite(numeric.to_numpy()).all()
                or not numeric.ge(0).all().all()
                or not numeric.le(1).all().all()
            ):
                raise ValueError(f"{path}: metrics must be finite and in [0, 1]")
            frame[list(config.metrics)] = numeric
            folds = pd.to_numeric(frame["fold"], errors="raise")
            if not np.isfinite(folds).all() or not (folds == np.floor(folds)).all():
                raise ValueError(f"{path}: fold IDs must be finite integers")
            frame["fold"] = folds.astype(int)
            if frame.duplicated(["subject_id", "fold"]).any():
                raise ValueError(f"{path}: duplicate subject/fold rows")
            subjects = set(frame["subject_id"])
            if len(subjects) != 39:
                raise ValueError(f"{path}: expected 39 subjects, found {len(subjects)}")
            if reference_subjects is None:
                reference_subjects = subjects
            elif subjects != reference_subjects:
                raise ValueError(f"{path}: subject IDs differ across models/protocols")
            expected_folds = 5 if protocol == "within" else 1
            if not frame.groupby("subject_id").size().eq(expected_folds).all():
                raise ValueError(
                    f"{path}: expected {expected_folds} row(s) per subject"
                )
            if protocol == "within":
                keys = set(zip(frame["subject_id"], frame["fold"]))
                if reference_keys is None:
                    reference_keys = keys
                elif keys != reference_keys:
                    raise ValueError(f"{path}: Within fold IDs differ across models")
            frames[protocol][model] = frame
            sources.append({"model": model, "protocol": protocol, "path": str(path.resolve())})
    return frames, sources


def holm_adjust(p_values: list[float]) -> np.ndarray:
    """Holm step-down adjusted p-values, in the original comparison order."""

    values = np.asarray(p_values, dtype=float)
    if values.size == 0:
        return values
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("p-values must be finite and in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.minimum(
        1.0, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    )
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def test_paired_models(
    paired: pd.DataFrame,
    alpha: float = 0.05,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Friedman and all two-sided Wilcoxon pairs (one Holm family).

    Post-hoc rejection requires both the omnibus test and Holm to reject.
    Wilcoxon uses the normal approximation (with tie correction), discards
    zero differences and rounds differences to 12 decimals to avoid spurious
    ranks from floating-point subtraction.
    """

    values = paired.to_numpy(dtype=float)
    if values.shape[0] < 3 or values.shape[1] < 3 or not np.isfinite(values).all():
        raise ValueError("Friedman requires >=3 subjects/models with finite scores")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between 0 and 1")
    if np.all(values == values[:, :1]):
        statistic, p_value = 0.0, 1.0
    else:
        result = stats.friedmanchisquare(*values.T)
        statistic, p_value = float(result.statistic), float(result.pvalue)
    omnibus = {
        "n_subjects": len(paired),
        "n_models": len(paired.columns),
        "statistic": statistic,
        "p_value": p_value,
        "kendall_w": statistic / (len(paired) * (len(paired.columns) - 1)),
        "reject": bool(p_value < alpha),
    }
    comparisons = []
    for model_a, model_b in combinations(paired.columns, 2):
        diff = np.round((paired[model_a] - paired[model_b]).to_numpy(), 12)
        nonzero = diff[diff != 0]
        if len(nonzero) == 0:
            w_stat, p_raw, effect = 0.0, 1.0, 0.0
        else:
            result = stats.wilcoxon(
                nonzero, alternative="two-sided", zero_method="wilcox",
                correction=False, method="approx",
            )
            w_stat, p_raw = float(result.statistic), float(result.pvalue)
            ranks = stats.rankdata(np.abs(nonzero))
            effect = float(np.sum(ranks * np.sign(nonzero)) / ranks.sum())
        comparisons.append({
            "model_a": model_a, "model_b": model_b,
            "n_subjects": len(paired), "n_nonzero": len(nonzero),
            "statistic": w_stat, "p_raw": p_raw,
            "mean_diff_a_minus_b": float(diff.mean()),
            "median_diff_a_minus_b": float(np.median(diff)),
            "rank_biserial_a_minus_b": effect,
            "is_dl_vs_ml": model_a.startswith("DL") != model_b.startswith("DL"),
        })
    pairwise = pd.DataFrame(comparisons)
    pairwise["p_holm"] = holm_adjust(pairwise["p_raw"].tolist())
    pairwise["reject_holm"] = pairwise["p_holm"] < alpha
    pairwise["posthoc_reject"] = pairwise["reject_holm"] & omnibus["reject"]
    summary = pd.DataFrame({
        "mean": paired.mean(),
        "std": paired.std(ddof=1),
        "median": paired.median(),
        "mean_rank": stats.rankdata(-values, axis=1).mean(axis=0),
    })
    summary.index.name = "model"
    return omnibus, pairwise, summary

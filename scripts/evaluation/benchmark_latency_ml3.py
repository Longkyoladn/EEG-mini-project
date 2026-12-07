"""Đo chi phí suy luận single-trial (batch_size=1) cho ML3 (XGBoost + combined_w5).

Chạy độc lập, không cần train lại 195/39 folds:
    python scripts/evaluation/benchmark_latency_ml3.py
    python scripts/evaluation/benchmark_latency_ml3.py --model-json path/to/model.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pywt
import xgboost as xgb

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.evaluation.metrics import _sanitize_json_value
from src.features.ml3_feature_store import W5_WINDOW_NAMES, compute_h4_wavelet_features
from src.features.ml3_features import (
    DEFAULT_TIME_WINDOWS,
    TemporalFeatureExtractor,
    WaveletConfig,
    WaveletFeatureExtractor,
)
from src.models.ml3_xgboost import ML3XGBoostConfig, ML3XGBoostModel

EXPECTED_TEMPORAL_DIM = 7112
EXPECTED_WAVELET_W5_DIM = 3175
EXPECTED_COMBINED_W5_DIM = 10287


def _summarize_timings(timings_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(timings_ms, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": mean_ms,
        "std_ms": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "p99_ms": float(np.percentile(arr, 99.0)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "iqr_ms": float(q75 - q25),
        "throughput_epochs_per_sec": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
    }


def _benchmark_callable(
    fn: Callable[[], Any],
    *,
    n_warmup: int,
    n_runs: int,
) -> Dict[str, float]:
    for _ in range(n_warmup):
        _ = fn()

    timings_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = fn()
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0)
    return _summarize_timings(timings_ms)


def _build_combined_w5_extractors(
    *,
    sampling_rate_hz: float = 250.0,
    n_channels: int = 127,
    n_times: int = 251,
) -> Dict[str, Any]:
    """Khởi tạo bộ trích xuất Temporal (7,112) và Wavelet W5 H4 (3,175) = 10,287 features."""
    times_s = np.linspace(-0.2, 0.8, n_times, dtype=np.float64)
    channel_names = [f"Ch{i + 1:03d}" for i in range(n_channels)]
    w5_set = set(W5_WINDOW_NAMES)
    w5_windows = [w for w in DEFAULT_TIME_WINDOWS if w.name in w5_set]

    temporal_ext = TemporalFeatureExtractor(times_s, channel_names, DEFAULT_TIME_WINDOWS)
    wavelet_ext = WaveletFeatureExtractor(times_s, channel_names, w5_windows, WaveletConfig())

    def extract_temporal(epoch: np.ndarray) -> np.ndarray:
        vals, _ = temporal_ext.transform(epoch, sampling_rate_hz=sampling_rate_hz)
        out = np.ascontiguousarray(vals, dtype=np.float32)
        if out.shape != (epoch.shape[0], EXPECTED_TEMPORAL_DIM):
            raise RuntimeError(f"Sai kích thước temporal: {out.shape}")
        return out

    def extract_combined_w5(epoch: np.ndarray) -> np.ndarray:
        t_vals = extract_temporal(epoch)
        wav_raw, wav_names = wavelet_ext.transform(epoch, sampling_rate_hz=sampling_rate_hz)
        h4_vals, _ = compute_h4_wavelet_features(
            wav_raw,
            wav_names,
            windows=W5_WINDOW_NAMES,
            include_gamma=False,
        )
        if h4_vals.shape != (epoch.shape[0], EXPECTED_WAVELET_W5_DIM):
            raise RuntimeError(f"Sai kích thước wavelet_w5_h4: {h4_vals.shape}")
        combined = np.ascontiguousarray(np.concatenate([t_vals, h4_vals], axis=1), dtype=np.float32)
        if combined.shape != (epoch.shape[0], EXPECTED_COMBINED_W5_DIM):
            raise RuntimeError(f"Sai kích thước combined_w5: {combined.shape}")
        return combined

    return {
        "extract_temporal": extract_temporal,
        "extract_combined_w5": extract_combined_w5,
    }


def _inspect_booster_structure(booster: xgb.Booster) -> Dict[str, Any]:
    dumps = booster.get_dump(dump_format="text")
    n_trees = int(booster.num_boosted_rounds())
    nodes_per_tree = [len([ln for ln in d.splitlines() if ln.strip()]) for d in dumps]
    return {
        "n_trees_built": n_trees,
        "total_nodes": int(sum(nodes_per_tree)),
        "mean_nodes_per_tree": float(np.mean(nodes_per_tree)) if nodes_per_tree else 0.0,
        "min_nodes_per_tree": int(min(nodes_per_tree)) if nodes_per_tree else 0,
        "max_nodes_per_tree": int(max(nodes_per_tree)) if nodes_per_tree else 0,
    }


def _fit_representative_xgb(
    n_features: int,
    n_trees: int,
    n_jobs: int,
    seed: int,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any]]:
    """Huấn luyện nhanh bộ cây XGBoost depth=3 trên CPU với tín hiệu giả lập để đo đúng độ phức tạp cây."""
    rng = np.random.default_rng(seed)
    n_samples = 64
    X_syn = rng.standard_normal((n_samples, n_features), dtype=np.float32)
    y_syn = np.zeros(n_samples, dtype=np.int64)
    n_pos = 16
    y_syn[:n_pos] = 1
    rng.shuffle(y_syn)

    # Thêm tín hiệu phân tách rải đều trên 200 cột để các cây chia nhánh depth=3 nhanh chóng
    signal_cols = np.linspace(0, n_features - 1, 200, dtype=int)
    X_syn[np.ix_(y_syn == 1, signal_cols)] += 1.5

    cfg = ML3XGBoostConfig(
        device="cpu",
        tree_method="hist",
        n_estimators=n_trees,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=1.0,
        subsample=0.8,
        colsample_bytree=0.02,
        reg_alpha=0.1,
        reg_lambda=5.0,
        max_bin=16,
        random_state=seed,
        n_jobs=-1,
    )
    clf = xgb.XGBClassifier(
        objective=cfg.objective,
        tree_method=cfg.tree_method,
        device=cfg.device,
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth,
        min_child_weight=cfg.min_child_weight,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_alpha=cfg.reg_alpha,
        reg_lambda=cfg.reg_lambda,
        min_split_loss=cfg.min_split_loss,
        max_bin=cfg.max_bin,
        eval_metric=cfg.eval_metric,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    clf.fit(X_syn, y_syn, verbose=False)
    clf.set_params(device="cpu", n_jobs=n_jobs)
    clf.get_booster().set_param({"device": "cpu", "nthread": n_jobs})
    struct = _inspect_booster_structure(clf.get_booster())
    if struct["n_trees_built"] != n_trees:
        raise RuntimeError(f"Số cây tạo ra ({struct['n_trees_built']}) != yêu cầu ({n_trees})")
    return clf, struct


def run_latency_benchmark(
    output_path: Path = Path("results/metrics/ml3/inference_latency_ml3.json"),
    *,
    model_json: Optional[Path] = None,
    n_trees_within: int = 150,
    n_trees_loso: int = 300,
    n_warmup: int = 50,
    n_runs: int = 500,
    wavelet_warmup: int = 3,
    wavelet_runs: int = 15,
    n_threads: int = 1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Chạy benchmark suy luận single-trial End-to-End trên CPU cho ML3 XGBoost."""
    rng = np.random.default_rng(seed)
    x_epoch = rng.standard_normal((1, 127, 251), dtype=np.float32)

    extractors = _build_combined_w5_extractors(sampling_rate_hz=250.0, n_channels=127, n_times=251)
    extract_temporal = extractors["extract_temporal"]
    extract_combined_w5 = extractors["extract_combined_w5"]

    benchmarks: List[Dict[str, Any]] = []

    if model_json is not None:
        wrapper = ML3XGBoostModel.load_model(
            model_json,
            config=ML3XGBoostConfig(device="cpu", n_jobs=n_threads),
        )
        clf_ckpt = wrapper.estimator_
        clf_ckpt.set_params(device="cpu", n_jobs=n_threads)
        booster_ckpt = clf_ckpt.get_booster()
        booster_ckpt.set_param({"device": "cpu", "nthread": n_threads})
        n_feat_ckpt = int(getattr(clf_ckpt, "n_features_in_", EXPECTED_COMBINED_W5_DIM))
        if n_feat_ckpt == EXPECTED_COMBINED_W5_DIM:
            feat_fn = extract_combined_w5
            fset = "combined_w5"
            w_wu, w_rn = wavelet_warmup, wavelet_runs
        elif n_feat_ckpt == EXPECTED_TEMPORAL_DIM:
            feat_fn = extract_temporal
            fset = "temporal"
            w_wu, w_rn = n_warmup, n_runs
        else:
            raise ValueError(f"Checkpoint có số features không hỗ trợ: {n_feat_ckpt}")

        struct_ckpt = _inspect_booster_structure(booster_ckpt)
        e2e = _benchmark_callable(
            lambda: clf_ckpt.predict_proba(feat_fn(x_epoch)),
            n_warmup=w_wu,
            n_runs=w_rn,
        )
        benchmarks.append(
            {
                "model_name": f"ml3_xgboost_{fset} (checkpoint, {struct_ckpt['n_trees_built']} trees, n_jobs={n_threads})",
                "benchmark_model_source": "checkpoint",
                "checkpoint_path": str(model_json),
                "feature_set": fset,
                "n_features": n_feat_ckpt,
                "device": "cpu",
                "n_threads": n_threads,
                "batch_size": 1,
                "input_shape": [1, 127, 251],
                "n_warmup": w_wu,
                "n_runs": w_rn,
                **struct_ckpt,
                **e2e,
            }
        )
    else:
        print("[Benchmark ML3] Fitting representative 300-tree combined_w5 XGBoost on CPU...", flush=True)
        max_trees = max(n_trees_loso, n_trees_within)
        clf_comb, struct_comb = _fit_representative_xgb(
            EXPECTED_COMBINED_W5_DIM, max_trees, n_threads, seed
        )
        print(
            f"[Benchmark ML3] Built {struct_comb['n_trees_built']} trees "
            f"(mean_nodes={struct_comb['mean_nodes_per_tree']:.1f}); benchmarking 3 End-to-End pipelines...",
            flush=True,
        )

        # 1. combined_w5 LOSO-like (300 trees, 10,287 features)
        e2e_loso = _benchmark_callable(
            lambda: clf_comb.predict_proba(extract_combined_w5(x_epoch), iteration_range=(0, n_trees_loso)),
            n_warmup=wavelet_warmup,
            n_runs=wavelet_runs,
        )
        benchmarks.append(
            {
                "model_name": f"ml3_xgboost_combined_w5 (LOSO-like, {n_trees_loso} trees, depth=3, n_jobs={n_threads})",
                "benchmark_model_source": "synthetic_depth3_proxy",
                "feature_set": "combined_w5",
                "n_features": EXPECTED_COMBINED_W5_DIM,
                "device": "cpu",
                "n_threads": n_threads,
                "batch_size": 1,
                "input_shape": [1, 127, 251],
                "n_warmup": wavelet_warmup,
                "n_runs": wavelet_runs,
                **struct_comb,
                "n_trees_used": n_trees_loso,
                **e2e_loso,
            }
        )

        # 2. combined_w5 Within-like (150 trees, 10,287 features)
        e2e_ws = _benchmark_callable(
            lambda: clf_comb.predict_proba(extract_combined_w5(x_epoch), iteration_range=(0, n_trees_within)),
            n_warmup=wavelet_warmup,
            n_runs=wavelet_runs,
        )
        benchmarks.append(
            {
                "model_name": f"ml3_xgboost_combined_w5 (Within-like, {n_trees_within} trees, depth=3, n_jobs={n_threads})",
                "benchmark_model_source": "synthetic_depth3_proxy",
                "feature_set": "combined_w5",
                "n_features": EXPECTED_COMBINED_W5_DIM,
                "device": "cpu",
                "n_threads": n_threads,
                "batch_size": 1,
                "input_shape": [1, 127, 251],
                "n_warmup": wavelet_warmup,
                "n_runs": wavelet_runs,
                **struct_comb,
                "n_trees_used": n_trees_within,
                **e2e_ws,
            }
        )

        # 3. temporal-only LOSO-like (300 trees, 7,112 features)
        clf_tmp, struct_tmp = _fit_representative_xgb(
            EXPECTED_TEMPORAL_DIM, n_trees_loso, n_threads, seed + 2
        )
        e2e_tmp = _benchmark_callable(
            lambda: clf_tmp.predict_proba(extract_temporal(x_epoch)),
            n_warmup=n_warmup,
            n_runs=n_runs,
        )
        benchmarks.append(
            {
                "model_name": f"ml3_xgboost_temporal_only (LOSO-like, {n_trees_loso} trees, depth=3, n_jobs={n_threads})",
                "benchmark_model_source": "synthetic_depth3_proxy",
                "feature_set": "temporal",
                "n_features": EXPECTED_TEMPORAL_DIM,
                "device": "cpu",
                "n_threads": n_threads,
                "batch_size": 1,
                "input_shape": [1, 127, 251],
                "n_warmup": n_warmup,
                "n_runs": n_runs,
                **struct_tmp,
                **e2e_tmp,
            }
        )

    payload: Dict[str, Any] = _sanitize_json_value(
        {
            "protocol": "single_trial_inference_latency_end_to_end",
            "branch": "ML3",
            "device": "cpu",
            "batch_size": 1,
            "input_shape": [1, 127, 251],
            "xgboost_version": xgb.__version__,
            "pywt_version": pywt.__version__,
            "numpy_version": np.__version__,
            "cpu_name": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
            "benchmarks": benchmarks,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== ML3 CPU Single-Trial End-to-End Latency (batch_size=1, shape=(1, 127, 251)) ===")
    header = (
        f"{'End-to-End Pipeline':<68} | {'Feat':>6} | "
        f"{'Mean ± Std (ms)':>18} | {'Median':>8} | {'p95':>8} | {'ep/s':>8}"
    )
    print(header)
    print("-" * len(header))
    for b in benchmarks:
        m_s = f"{b['mean_ms']:.3f} ± {b['std_ms']:.3f}"
        print(
            f"{b['model_name']:<68} | {b['n_features']:>6,} | {m_s:>18} | "
            f"{b['median_ms']:>8.3f} | {b['p95_ms']:>8.3f} | "
            f"{b['throughput_epochs_per_sec']:>8.1f}"
        )
    print(f"\n[Benchmark ML3] Đã lưu kết quả tại: {output_path}")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Đo CPU single-trial inference latency cho ML3 (XGBoost + combined_w5)."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/metrics/ml3/inference_latency_ml3.json"),
        help="Đường dẫn file JSON kết quả.",
    )
    parser.add_argument(
        "--model-json",
        type=Path,
        default=None,
        help="Tùy chọn nạp checkpoint model.json thật để đo thay vì bộ cây đại diện.",
    )
    parser.add_argument("--n-trees-within", type=int, default=150)
    parser.add_argument("--n-trees-loso", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--wavelet-warmup", type=int, default=3)
    parser.add_argument("--wavelet-runs", type=int, default=15)
    parser.add_argument("--n-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    run_latency_benchmark(
        output_path=args.output,
        model_json=args.model_json,
        n_trees_within=args.n_trees_within,
        n_trees_loso=args.n_trees_loso,
        n_warmup=args.warmup,
        n_runs=args.runs,
        wavelet_warmup=args.wavelet_warmup,
        wavelet_runs=args.wavelet_runs,
        n_threads=args.n_threads,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

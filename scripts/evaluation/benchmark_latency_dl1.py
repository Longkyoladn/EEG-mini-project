"""Đo thời gian suy luận một trial trên CPU hoặc GPU CUDA cho MS-CNN-BiGRU."""

import argparse
import json
import platform
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation.benchmark_latency import benchmark_model_on_device
from src.models.ms_cnn_bigru import MSCNNBiGRU


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "gpu"), default="auto",
                        help="Mặc định tự chọn GPU CUDA nếu có, nếu không thì dùng CPU.")
    parser.add_argument("--output", type=Path, help="Đường dẫn JSON kết quả.")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=500)
    args = parser.parse_args()
    if args.warmup < 0 or args.runs < 2:
        parser.error("Cần ít nhất 2 lượt đo và số lượt warm-up không âm.")

    cuda_available = torch.cuda.is_available()
    if args.device == "auto":
        device = "cuda" if cuda_available else "cpu"
    else:
        device = "cuda" if args.device == "gpu" else args.device
    if device == "cuda" and not cuda_available:
        parser.error("GPU latency requires a CUDA-enabled PyTorch runtime and an available NVIDIA GPU.")
    filename = "inference_latency_gpu.json" if device == "cuda" else "inference_latency.json"
    output = args.output or Path("results/metrics/dl1") / filename
    result = benchmark_model_on_device(
        "MS-CNN-BiGRU", MSCNNBiGRU, device, n_warmup=args.warmup, n_runs=args.runs,
    )
    payload = {
        "protocol": "single_trial_inference_latency",
        "batch_size": result["batch_size"],
        "input_shape": result["input_shape"],
        "n_warmup": args.warmup,
        "n_runs": args.runs,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        "cpu_name": platform.processor() or platform.machine(),
        "torch_num_threads": torch.get_num_threads(),
        "python_version": platform.python_version(),
        "benchmarks": [result],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"MS-CNN-BiGRU {device.upper()}: {result['mean_ms']:.3f} ms/trial (p95 {result['p95_ms']:.3f} ms)")
    print(output)


if __name__ == "__main__":
    main()

"""
Project 2: TensorRT Image Classifier
Benchmarks inference latency: PyTorch vs ONNX Runtime vs TensorRT
Pipeline: PyTorch model → ONNX → TensorRT engine
"""

import torch
import torch.nn as nn
import numpy as np
import time
import os
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH   = "cifar10_cnn_cuda.pt"
ONNX_PATH    = "cifar10_model.onnx"
ENGINE_PATH  = "cifar10_model.trt"
BATCH_SIZE   = 1
INPUT_SHAPE  = (BATCH_SIZE, 3, 32, 32)
NUM_WARMUP   = 50    # warmup runs before timing
NUM_RUNS     = 500   # timed runs for benchmark

# ─────────────────────────────────────────────
# MODEL DEFINITION (must match Project 1)
# ─────────────────────────────────────────────
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1   = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2   = nn.Conv2d(32, 64, 3, padding=1)
        self.pool    = nn.MaxPool2d(2, 2)
        self.fc1     = nn.Linear(64 * 8 * 8, 512)
        self.fc2     = nn.Linear(512, 10)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.fc2(x)


# ─────────────────────────────────────────────
# STEP 1: LOAD PYTORCH MODEL
# ─────────────────────────────────────────────
def load_pytorch_model():
    print("\n[1/4] Loading PyTorch model...")
    device = torch.device("cuda")
    model  = SimpleCNN().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print(f"      Loaded from {MODEL_PATH}")
    return model, device


# ─────────────────────────────────────────────
# STEP 2: EXPORT TO ONNX
# ─────────────────────────────────────────────
def export_to_onnx(model, device):
    print("\n[2/4] Exporting to ONNX...")
    dummy_input = torch.randn(*INPUT_SHAPE).to(device)
    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        export_params=True,
        opset_version=11,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    print(f"      Saved to {ONNX_PATH}")


# ─────────────────────────────────────────────
# STEP 3: BENCHMARK PYTORCH INFERENCE
# ─────────────────────────────────────────────
def benchmark_pytorch(model, device):
    print("\n[3/4] Benchmarking PyTorch inference...")
    dummy_input = torch.randn(*INPUT_SHAPE).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(NUM_WARMUP):
            _ = model(dummy_input)
    torch.cuda.synchronize()

    # Timed runs
    latencies = []
    with torch.no_grad():
        for _ in range(NUM_RUNS):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(dummy_input)
            torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000)

    avg = np.mean(latencies)
    p99 = np.percentile(latencies, 99)
    print(f"      Avg latency : {avg:.3f} ms")
    print(f"      P99 latency : {p99:.3f} ms")
    print(f"      Throughput  : {1000/avg:.1f} inferences/sec")
    return avg, p99, latencies


# ─────────────────────────────────────────────
# STEP 4: BENCHMARK ONNX RUNTIME (GPU)
# ─────────────────────────────────────────────
def benchmark_onnxruntime():
    print("\n[4/4] Benchmarking ONNX Runtime (CUDA)...")
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session   = ort.InferenceSession(ONNX_PATH, providers=providers)
    used_provider = session.get_providers()[0]
    print(f"      Using provider: {used_provider}")

    dummy_input = np.random.randn(*INPUT_SHAPE).astype(np.float32)
    input_name  = session.get_inputs()[0].name

    # Warmup
    for _ in range(NUM_WARMUP):
        session.run(None, {input_name: dummy_input})

    # Timed runs
    latencies = []
    for _ in range(NUM_RUNS):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        latencies.append((time.perf_counter() - t0) * 1000)

    avg = np.mean(latencies)
    p99 = np.percentile(latencies, 99)
    print(f"      Avg latency : {avg:.3f} ms")
    print(f"      P99 latency : {p99:.3f} ms")
    print(f"      Throughput  : {1000/avg:.1f} inferences/sec")
    return avg, p99, latencies


# ─────────────────────────────────────────────
# STEP 5: BENCHMARK TENSORRT (if available)
# ─────────────────────────────────────────────
def benchmark_tensorrt():
    print("\n[5/5] Benchmarking TensorRT...")
    try:
        import onnxruntime as ort
        providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
        opts = ort.SessionOptions()
        trt_options = {
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path":   ".",
            "trt_fp16_enable":         True,
        }
        session = ort.InferenceSession(
            ONNX_PATH,
            providers=[("TensorrtExecutionProvider", trt_options), "CUDAExecutionProvider"],
            sess_options=opts
        )
        used_provider = session.get_providers()[0]
        print(f"      Using provider: {used_provider}")

        dummy_input = np.random.randn(*INPUT_SHAPE).astype(np.float32)
        input_name  = session.get_inputs()[0].name

        # Warmup (TRT builds engine on first runs — takes longer)
        print("      Building TRT engine (first run is slow — this is normal)...")
        for _ in range(NUM_WARMUP):
            session.run(None, {input_name: dummy_input})

        # Timed runs
        latencies = []
        for _ in range(NUM_RUNS):
            t0 = time.perf_counter()
            session.run(None, {input_name: dummy_input})
            latencies.append((time.perf_counter() - t0) * 1000)

        avg = np.mean(latencies)
        p99 = np.percentile(latencies, 99)
        print(f"      Avg latency : {avg:.3f} ms")
        print(f"      P99 latency : {p99:.3f} ms")
        print(f"      Throughput  : {1000/avg:.1f} inferences/sec")
        return avg, p99, latencies

    except Exception as e:
        print(f"      TensorRT provider not available: {e}")
        print("      Falling back to ONNX Runtime CUDA only.")
        return None, None, None


# ─────────────────────────────────────────────
# PLOT RESULTS
# ─────────────────────────────────────────────
def plot_results(pt_avg, pt_p99, pt_lat,
                 ort_avg, ort_p99, ort_lat,
                 trt_avg, trt_p99, trt_lat):

    has_trt = trt_avg is not None

    labels  = ["PyTorch\n(CUDA)", "ONNX Runtime\n(CUDA)"]
    avgs    = [pt_avg, ort_avg]
    p99s    = [pt_p99, ort_p99]
    colors  = ["#4C72B0", "#55A868"]

    if has_trt:
        labels.append("TensorRT\n(FP16)")
        avgs.append(trt_avg)
        p99s.append(trt_p99)
        colors.append("#DD4444")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Inference Benchmark — PyTorch vs ONNX Runtime vs TensorRT",
                 fontsize=13, fontweight="bold")

    # 1. Average latency bar chart
    bars = axes[0].bar(labels, avgs, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
    axes[0].set_title("Average Inference Latency")
    axes[0].set_ylabel("Latency (ms)")
    for bar, v in zip(bars, avgs):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                     f"{v:.3f}ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    if has_trt:
        speedup = pt_avg / trt_avg
        axes[0].text(len(labels)-1, trt_avg * 0.5,
                     f"{speedup:.1f}x\nfaster", ha="center", fontsize=11,
                     fontweight="bold", color="white")
    axes[0].grid(True, axis="y", alpha=0.3)

    # 2. Throughput bar chart
    throughputs = [1000/a for a in avgs]
    bars2 = axes[1].bar(labels, throughputs, color=colors, edgecolor="black", linewidth=0.8, width=0.5)
    axes[1].set_title("Throughput (inferences/sec)")
    axes[1].set_ylabel("Inferences / second")
    for bar, v in zip(bars2, throughputs):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                     f"{v:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)

    # 3. Latency distribution
    axes[2].hist(pt_lat,  bins=50, alpha=0.6, color="#4C72B0", label="PyTorch")
    axes[2].hist(ort_lat, bins=50, alpha=0.6, color="#55A868", label="ONNX RT")
    if has_trt:
        axes[2].hist(trt_lat, bins=50, alpha=0.6, color="#DD4444", label="TensorRT")
    axes[2].set_title("Latency Distribution")
    axes[2].set_xlabel("Latency (ms)")
    axes[2].set_ylabel("Count")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("inference_benchmark.png", dpi=150, bbox_inches="tight")
    print("\n  Chart saved → inference_benchmark.png")
    plt.show()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Project 2: TensorRT Inference Benchmark")
    print("=" * 55)
    print(f"  PyTorch  : {torch.__version__}")
    print(f"  CUDA     : {torch.cuda.is_available()}")
    print(f"  GPU      : {torch.cuda.get_device_name(0)}")

    model, device = load_pytorch_model()
    export_to_onnx(model, device)

    pt_avg,  pt_p99,  pt_lat  = benchmark_pytorch(model, device)
    ort_avg, ort_p99, ort_lat = benchmark_onnxruntime()
    trt_avg, trt_p99, trt_lat = benchmark_tensorrt()

    print("\n" + "=" * 55)
    print("  RESULTS SUMMARY")
    print("=" * 55)
    print(f"  {'Backend':<22} {'Avg (ms)':>10} {'P99 (ms)':>10} {'inf/sec':>10}")
    print(f"  {'-'*52}")
    print(f"  {'PyTorch (CUDA)':<22} {pt_avg:>10.3f} {pt_p99:>10.3f} {1000/pt_avg:>10.1f}")
    print(f"  {'ONNX Runtime (CUDA)':<22} {ort_avg:>10.3f} {ort_p99:>10.3f} {1000/ort_avg:>10.1f}")
    if trt_avg:
        print(f"  {'TensorRT (FP16)':<22} {trt_avg:>10.3f} {trt_p99:>10.3f} {1000/trt_avg:>10.1f}")
        print(f"\n  TensorRT speedup vs PyTorch : {pt_avg/trt_avg:.2f}x")
        print(f"  TensorRT speedup vs ONNX RT : {ort_avg/trt_avg:.2f}x")

    plot_results(pt_avg, pt_p99, pt_lat,
                 ort_avg, ort_p99, ort_lat,
                 trt_avg, trt_p99, trt_lat)

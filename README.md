# Project 2 — TensorRT Image Classifier

Takes the CNN trained in Project 1 and runs it through the ONNX → TensorRT pipeline, benchmarking inference latency across three backends: raw PyTorch, ONNX Runtime (CUDA), and TensorRT (FP16).

## Hardware Used
- GPU: NVIDIA GeForce GTX 1650 (4GB VRAM)
- CUDA: 12.6
- TensorRT via ONNX Runtime TensorRT Execution Provider

## Pipeline

```
PyTorch model (.pt)
        ↓  torch.onnx.export()
ONNX model (.onnx)            ← universal intermediate format
        ↓  TensorRT EP (via onnxruntime-gpu)
TensorRT engine               ← NVIDIA-optimized, FP16
        ↓
Inference benchmark → ms/image
```

## Results

| Backend | Avg Latency | P99 Latency | Throughput |
|---|---|---|---|
| PyTorch (CUDA) | TBD | TBD | TBD |
| ONNX Runtime (CUDA) | TBD | TBD | TBD |
| TensorRT (FP16) | TBD | TBD | TBD |
| **Speedup (TRT vs PyTorch)** | — | — | **TBDx** |

> Results will be filled in after running the benchmark.

## Setup

```bash
pip install onnx onnxruntime-gpu matplotlib numpy
```

> PyTorch must already be installed from Project 1.

## Run

```bash
python benchmark.py
```

**Important:** Run this from the `project-2` folder. The script expects the trained model at `../project-1/cifar10_cnn_cuda.pt`.

This will:
1. Load the trained model from Project 1
2. Export it to ONNX format
3. Benchmark PyTorch CUDA inference (500 runs)
4. Benchmark ONNX Runtime CUDA inference (500 runs)
5. Benchmark TensorRT FP16 inference (500 runs, if available)
6. Save results chart to `inference_benchmark.png`

## Key Concepts Demonstrated

- ONNX as a universal model exchange format
- TensorRT graph optimization and layer fusion
- FP16 (half-precision) inference for faster throughput
- Latency vs throughput trade-offs
- P99 latency measurement for production-realistic benchmarking

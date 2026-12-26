# hopper-gemm-perf-model

Analytical SM90 CTA-residency and ring-pipeline latency model (C++17) for Triton TMA/WGMMA GEMM kernels, validated against Roofline, Wave, and same-precision `cublasGemmEx` on an NVIDIA H200 NVL.

## Quick Start

Requires Python 3.9+ and a C++17 compiler (`c++` or `CXX`). No GPU, CUDA, or third-party packages are needed to reproduce model fitting and validation from the bundled H200 timing medians:

```bash
python3 -BS run.py
```

This compiles `src/model.hpp` and its unit tests, verifies leave-one-family-out fitting on synthetic labels, and refits the 3-fold model on H200 process medians (`results/*.csv`).

## Repository Layout

| Path | Description |
| --- | --- |
| `src/model.hpp` | C++17 CTA placement, SMEM/warp residency, wave scheduling, and Ring/Wave/Roofline estimators |
| `src/main.cpp` | CLI training and prediction binary (3-fold cross-family calibration) |
| `src/evaluate.py` | Leave-one-family-out evaluation, MAPE, and configuration selection scoring |
| `benchmarks/kernel.py` | Triton TMA + WGMMA GEMM kernel (`BM=64`, `BN ∈ {64, 128}`, `num_stages ∈ {2, 3, 4}`) |
| `benchmarks/measure.py` | Dedicated H200 CUDA-Graph timing harness with guard-band and exact integer reference checks |
| `benchmarks/blas.py` | Same-precision `cublasGemmEx` (FP16×FP16 → FP32) baseline wrapper |
| `results/` | Per-process H200 timing medians for development (3 families) and validation (2 new projection families) |
| `docs/protocol.md` | Analytical equations, calibration procedure, and GPU measurement protocol |

## H200 NVL Results

Validation uses Qwen2.5-7B projection dimensions (`N=3584, K=3584` and `N=3584, K=18944`, `M ∈ {512, 1024}`) with synthetic FP16 inputs and FP32 accumulation/output (4 shapes × 3 processes × 6 configs = 72 points). All model parameters were frozen on the 3 development families before measuring validation shapes.

### Latency Prediction (MAPE)

| Evaluation Set | Ring | Roofline | Wave |
| --- | ---: | ---: | ---: |
| Development (3 families, LOO, 108 pts) | **9.24%** | 16.98% | 18.69% |
| Validation (2 new projection families, 72 pts) | **16.31%** | 22.46% | 24.12% |

### Configuration Selection & cuBLAS Baseline

| Metric (Validation, 12 shape × process cells) | Ring | Fixed (`BN=128, stages=4`) |
| --- | ---: | ---: |
| Selected within 5% of fastest config | 6 / 12 | **12 / 12** |
| Median paired time / `cublasGemmEx` | 1.259× | 1.174× (best menu config) |

### Key Takeaways

- **Better MAPE does not guarantee better selection.** Ring improves latency prediction over Roofline/Wave across both projections, yet loses 6/12 selections to the development-set fixed baseline (`128/4`).
- **Root cause of the 6 misses (`M = 512`).** At `M = 512, BN = 128`, 224 CTAs map to at most 2 CTAs per SM across 132 SMs. Both 3-stage (3 slots) and 4-stage (2 slots) fit in 1 wave; the 3-fold median predicted time ties (`29.877 µs` for Q, `136.274 µs` for down), so tie-breaking picks `128/3` while `128/4` is faster on hardware. At `M = 1024`, Ring selects `128/4` in 6/6 cells.
- **Library gap.** Even the fastest configuration among the 6 Triton menu points is 17.4% slower than same-precision `cublasGemmEx` at the paired median (faster only on Q `M = 512` at `0.933×`).

## Scope & Notes

- Only per-process timing medians are checked into `results/`; raw per-iteration traces are omitted.
- The Triton kernel targets exact tile multiples (`M % 64 == 0`, `N % BN == 0`, `K % 64 == 0`) with 4 warps per CTA.
- `benchmarks/measure.py` is included for reference and GPU reproduction (`--dedicated-h200`); `run.py` runs purely on CPU.

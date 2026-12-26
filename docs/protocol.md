# Model Equations and Measurement Protocol

See [README.md](../README.md) for an overview and [src/model.hpp](../src/model.hpp) for the C++17 implementation.

## Analytical Model

The unmasked kernel computes $A \times B^T$ in `64 × BN × 64` tiles with 4 warps per CTA. The CPU model uses H200 NVL nominal constants: 132 SMs, 835.5 TFLOP/s dense FP16 throughput, and 4.8 TB/s HBM bandwidth.

| Estimator | Uncalibrated Time (µs) |
| --- | --- |
| Roofline | $\max(2MNK / 835.5\times 10^6,\; (2K(M+N)+4MN) / 4.8\times 10^6)$ |
| Wave | Replaces average compute time with the busiest SM's serial compute time ($\lceil\text{CTAs}/132\rceil$ blocks at $1/132$ peak). Ignores stage depth. |
| Ring | Partitions the busiest SM's CTAs into waves by residency limit and simulates per-wave TMA/MMA overlap and output store. |

Per-CTA shared memory is `stages * (2 * 64 * (64 + BN) + 8)` bytes, giving an optimistic residency cap of `min(32, 64 / 4, floor(228 * 1024 / shared))`. Within each wave of `b` CTAs with effective per-SM bandwidth `W = rate * 4.8e6 / 132` bytes/µs:

```text
slot       = i mod stages
copy_end   = max(copy_end, free[slot]) + b * 2 * 64 * (64 + BN) / W
ready      = copy_end + lag
begin      = max(previous_finish, ready)
finish     = begin + sync + b * 2 * 64 * BN * 64 * 132 / 835.5e6
free[slot] = finish
wave_end   = last_finish + b * 4 * 64 * BN / W
```

## Calibration and Scoring

1. **Development families** $(N, K) \in \{(1024, 1024), (1536, 4096), (3584, 1536)\}$ are evaluated with leave-one-family-out cross-validation. The smallest $M$ in each family is used for fitting only and excluded from target scoring.
2. Within each 2-family training pair, inner cross-validation selects `rate ∈ {2, 4, 8}`, `lag ∈ {0.06, 0.18, 0.36}` µs, and `sync ∈ {0.01, 0.04}` µs by mean validation MAPE. Each model fits a separate intercept (`0..6` µs in `0.25` µs steps) and median residual-to-raw slope (floored at `0.01`), clamped below by dense compute time.
3. For unseen validation families, each configuration's prediction is the median across the 3 frozen development folds. The fixed baseline (`128/4`) minimizes average relative loss on the 6 development target shapes before reading validation results.
4. Selection regret per shape-process cell is `time(selected) / min(time) - 1` across the 6 Triton configs; ties favor smaller `BN`, then smaller `stages`.

## GPU Benchmark Harness

Implemented in [benchmarks/kernel.py](../benchmarks/kernel.py), [benchmarks/measure.py](../benchmarks/measure.py), [benchmarks/blas.py](../benchmarks/blas.py), and [benchmarks/reference.cpp](../benchmarks/reference.cpp).

- **Environment**: Single NVIDIA H200 NVL (SM90), PyTorch 2.4.0+cu121, Triton 3.0.0, CUDA 12.1, cuBLAS 12.1.3.
- **Correctness**: Integer inputs in `[-2, 2]` allow exact FP32 accumulation (worst partial sum $\le 75{,}776$ for $K \le 18{,}944$) checked against a blocked `int32` reference and 256-byte guard bands. Compiled PTX is checked for `wgmma.mma_async` and `cp.async.bulk.tensor`.
- **Timing**: Both Triton and `cublasGemmEx` (default algorithm, 32 MiB workspace, FP16 inputs, FP32 compute/output, no TF32) run on the same non-default stream inside 12-call CUDA Graphs, warmed up 5× and timed with CUDA events over 9 shuffled rounds.

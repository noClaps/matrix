# Benchmarks

All measurements were recorded on **Apple M2 (`aarch64`, 8 threads)** with `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`).

---

## 1. Head-to-Head Comparison vs. Other Rust Matrix Libraries

Run via the standalone [bench-compare](bench-compare/) crate (kept separate from the root `Cargo.toml` so `matrix` retains **0 dependencies**) comparing `matrix` against:
- `faer 0.24.4` (multi-threaded Rayon + `spindle`, global parallelism `Par::rayon(0)`)
- `ndarray 0.17.2` (`blas` linked to Apple Accelerate / AMX + `matrixmultiply-threading`, pre-allocated `linalg::general_mat_mul`)
- `nalgebra 0.34.2` (inherits `matrixmultiply/threading` via Cargo feature unification in `bench-compare`, pre-allocated `mul_to`)
- `glam 0.30.10` (`fast-math`, NEON on `aarch64`)

### `f32` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 117.1 GF/s (0.04 ms) | 53.3 GF/s (0.08 ms) | **538.3 GF/s (0.01 ms)** | 66.2 GF/s (0.06 ms) |
| `256×256` | 269.1 GF/s (0.12 ms) | 190.5 GF/s (0.18 ms) | **656.9 GF/s (0.05 ms)** | 163.0 GF/s (0.21 ms) |
| `512×512` | 396.8 GF/s (0.68 ms) | 319.8 GF/s (0.84 ms) | **1064.7 GF/s (0.25 ms)** | 266.1 GF/s (1.01 ms) |
| `1024×1024` | 478.4 GF/s (4.49 ms) | 421.9 GF/s (5.09 ms) | **1364.2 GF/s (1.57 ms)** | 330.9 GF/s (6.49 ms) |
| `2048×2048` | 485.4 GF/s (35.39 ms) | 400.2 GF/s (42.93 ms) | **1222.4 GF/s (14.05 ms)** | 333.4 GF/s (51.53 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 108.8 GF/s (0.04 ms) | 61.0 GF/s (0.07 ms) | **323.7 GF/s (0.01 ms)** | 83.6 GF/s (0.05 ms) |
| `256×256` | 235.1 GF/s (0.14 ms) | 139.8 GF/s (0.24 ms) | **340.2 GF/s (0.10 ms)** | 137.4 GF/s (0.24 ms) |
| `512×512` | 239.2 GF/s (1.12 ms) | 202.8 GF/s (1.32 ms) | **344.6 GF/s (0.78 ms)** | 153.4 GF/s (1.75 ms) |
| `1024×1024` | 235.6 GF/s (9.11 ms) | 204.4 GF/s (10.51 ms) | **342.8 GF/s (6.26 ms)** | 158.4 GF/s (13.56 ms) |
| `2048×2048` | 231.0 GF/s (74.38 ms) | 198.8 GF/s (86.40 ms) | **303.8 GF/s (56.55 ms)** | 156.9 GF/s (109.52 ms) |

> **Note:** On Apple Silicon, `ndarray` with `blas` + Apple Accelerate dispatches GEMM to Apple's proprietary **AMX** matrix coprocessor (~1.36 TFLOP/s `f32`, ~345 GFLOP/s `f64`), which exceeds the architectural NEON peak of Apple M2. Among pure-Rust NEON implementations (`matrix`, `faer`, `nalgebra`), `matrix` is fastest at every size.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.3 GF/s (7.86 ms)** | 15.1 GF/s (8.47 ms) | 14.9 GF/s (8.58 ms) |
| `f64` `4×4` | **15.5 GF/s (8.26 ms)** | 14.2 GF/s (9.03 ms) | 14.1 GF/s (9.08 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.469 ms** | 2.618 ms | 9.357 ms |
| Cholesky `512×512` | **0.679 ms** | 0.890 ms | 4.201 ms |
| QR `512×512` | **2.654 ms** | 7.148 ms | 15.027 ms |
| Sym Eigen `256×256` | **2.113 ms** | 3.084 ms | 7.341 ms |
| SVD `256×256` | **4.355 ms** | 6.733 ms | 35.565 ms |
| Kronecker `64² ⊗ 64²` | **1.959 ms** | n/a | 2.009 ms |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.537 ms** | 2.495 ms | 9.389 ms |
| Det `3×3` (1M iters) | **2.061 ms** | 111.114 ms | 2.103 ms |
| Inverse `512×512` | **3.530 ms** | 5.335 ms | 34.295 ms |
| `pow(10)` `256×256` | **0.634 ms** | n/a | 1.375 ms |
| Transpose in-place `1024²` | **1.970 ms** | n/a | 3.240 ms |
| Trace `1024²` (10k iters) | **3.115 ms** | 8.582 ms | 8.550 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.796 ms | **337.23 GFLOP/s** |
| `f32` GEMM `1024×1024` | 5.500 ms | **390.42 GFLOP/s** |
| `f32` GEMM `2048×2048` | 36.807 ms | **466.75 GFLOP/s** |
| `f64` GEMM `128×128` | 0.024 ms | **176.60 GFLOP/s** |
| `f64` GEMM `512×512` | 1.132 ms | **237.04 GFLOP/s** |
| `f64` GEMM `1024×1024` | 9.815 ms | **218.80 GFLOP/s** |
| `f64` GEMM `2048×2048` | 77.999 ms | **220.26 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 1.174 ms | **228.59 GFLOP/s** |
| `i32` GEMM `512×512` | 0.545 ms | **492.20 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.825 ms | **162.70 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.351 ms | **15.33 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.234 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.121 ms | **17.34 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.014 ms | **8.33 GFLOP/s** (~67 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.640 ms | **69.94 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.523 ms | **58.74 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.660 ms | **67.29 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.084 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 4.244 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 1.134 ms | **236.74 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.628 ms | **213.81 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.913 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.533 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.056 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.514 ms | **59.10 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.405 ms | **78.83 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

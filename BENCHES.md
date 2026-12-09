# Benchmarks

All measurements were recorded on **Apple M2 (`aarch64`, 8 threads)** with `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`).

---

## 1. Head-to-Head Comparison vs. Other Rust Matrix Libraries

Run via the standalone [bench-compare](bench-compare/) crate (kept separate from the root `Cargo.toml` so `matrix` retains **0 dependencies**) comparing `matrix` against:
- `faer 0.24.4` (multi-threaded Rayon)
- `ndarray 0.17.2` (`matrixmultiply-threading`)
- `nalgebra 0.34.2` (inherits `matrixmultiply/threading` via Cargo feature unification in `bench-compare`)
- `glam 0.30.10`

### `f32` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (MT) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **102.8 GF/s (0.04 ms)** | 56.7 GF/s (0.07 ms) | 50.3 GF/s (0.08 ms) | 61.6 GF/s (0.07 ms) |
| `256×256` | **240.2 GF/s (0.14 ms)** | 202.5 GF/s (0.17 ms) | 155.9 GF/s (0.22 ms) | 163.0 GF/s (0.21 ms) |
| `512×512` | **397.7 GF/s (0.68 ms)** | 326.6 GF/s (0.82 ms) | 264.7 GF/s (1.01 ms) | 280.2 GF/s (0.96 ms) |
| `1024×1024` | **487.7 GF/s (4.40 ms)** | 405.9 GF/s (5.29 ms) | 350.5 GF/s (6.13 ms) | 341.4 GF/s (6.29 ms) |
| `2048×2048` | **469.4 GF/s (36.60 ms)** | 428.4 GF/s (40.10 ms) | 341.7 GF/s (50.28 ms) | 334.7 GF/s (51.33 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (MT) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **106.9 GF/s (0.04 ms)** | 61.4 GF/s (0.07 ms) | 83.7 GF/s (0.05 ms) | 83.7 GF/s (0.05 ms) |
| `256×256` | **232.6 GF/s (0.14 ms)** | 143.6 GF/s (0.23 ms) | 145.2 GF/s (0.23 ms) | 137.0 GF/s (0.24 ms) |
| `512×512` | **206.4 GF/s (1.30 ms)** | 189.0 GF/s (1.42 ms) | 160.7 GF/s (1.67 ms) | 151.4 GF/s (1.77 ms) |
| `1024×1024` | **230.6 GF/s (9.31 ms)** | 199.5 GF/s (10.76 ms) | 166.2 GF/s (12.92 ms) | 160.3 GF/s (13.40 ms) |
| `2048×2048` | **231.0 GF/s (74.36 ms)** | 196.2 GF/s (87.57 ms) | 155.3 GF/s (110.64 ms) | 158.3 GF/s (108.53 ms) |

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.3 GF/s (7.84 ms)** | 15.1 GF/s (8.45 ms) | 15.1 GF/s (8.50 ms) |
| `f64` `4×4` | **15.6 GF/s (8.22 ms)** | 14.2 GF/s (9.01 ms) | 14.2 GF/s (9.02 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.494 ms** | 2.633 ms | 9.344 ms |
| Cholesky `512×512` | **0.644 ms** | 0.987 ms | 4.197 ms |
| QR `512×512` | **2.661 ms** | 7.327 ms | 14.999 ms |
| Sym Eigen `256×256` | **2.142 ms** | 3.236 ms | 7.311 ms |
| SVD `256×256` | **4.175 ms** | 6.637 ms | 35.212 ms |
| Kronecker `64² ⊗ 64²` | **1.952 ms** | n/a | 1.985 ms |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.508 ms** | 2.472 ms | 9.385 ms |
| Det `3×3` (1M iters) | **2.054 ms** | 117.335 ms | 2.103 ms |
| Inverse `512×512` | **3.231 ms** | 5.495 ms | 34.205 ms |
| `pow(10)` `256×256` | **0.685 ms** | n/a | 1.382 ms |
| Transpose in-place `1024²` | **1.970 ms** | n/a | 3.201 ms |
| Trace `1024²` (10k iters) | **3.102 ms** | 8.541 ms | 8.549 ms |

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

# Benchmarks

All measurements were recorded on **Apple M2 (`aarch64`, 8 threads)** with `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`).

---

## 1. Head-to-Head Comparison vs. Other Rust Matrix Libraries

Run via the standalone [bench-compare](bench-compare/) crate using **Criterion 0.5** (1s warm-up, multi-sample statistical point estimates) comparing `matrix` against:
- `faer 0.24.4` (multi-threaded Rayon + `spindle`, global parallelism `Par::rayon(0)`)
- `ndarray 0.17.2` (`blas` linked to Apple Accelerate / AMX + `matrixmultiply-threading`, pre-allocated `linalg::general_mat_mul`)
- `nalgebra 0.34.2` (inherits `matrixmultiply/threading` via Cargo feature unification in `bench-compare`, pre-allocated `mul_to`)
- `glam 0.30.10` (`fast-math`, NEON on `aarch64`)

### `f32` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **1187.6 GF/s (3.53 µs)** | 82.1 GF/s (51.1 µs) | 1178.5 GF/s (3.56 µs) | 107.0 GF/s (39.2 µs) |
| `256×256` | **1354.9 GF/s (24.8 µs)** | 161.7 GF/s (207.5 µs) | 1221.4 GF/s (27.5 µs) | 232.6 GF/s (144.3 µs) |
| `512×512` | **1197.7 GF/s (224.1 µs)** | 329.3 GF/s (815.1 µs) | 1168.2 GF/s (229.8 µs) | 300.6 GF/s (893.1 µs) |
| `1024×1024` | **1472.1 GF/s (1.46 ms)** | 371.8 GF/s (5.78 ms) | 1111.2 GF/s (1.93 ms) | 320.8 GF/s (6.69 ms) |
| `2048×2048` | **1319.9 GF/s (13.02 ms)** | 390.5 GF/s (43.99 ms) | 1030.5 GF/s (16.67 ms) | 312.6 GF/s (54.97 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **271.8 GF/s (15.4 µs)** | 57.4 GF/s (73.0 µs) | 270.1 GF/s (15.5 µs) | 69.4 GF/s (60.4 µs) |
| `256×256` | **363.1 GF/s (92.4 µs)** | 127.1 GF/s (264.0 µs) | 357.5 GF/s (93.9 µs) | 138.4 GF/s (242.5 µs) |
| `512×512` | **397.8 GF/s (674.9 µs)** | 160.1 GF/s (1.68 ms) | 276.8 GF/s (969.7 µs) | 138.6 GF/s (1.94 ms) |
| `1024×1024` | **379.9 GF/s (5.65 ms)** | 176.9 GF/s (12.14 ms) | 270.0 GF/s (7.95 ms) | 139.7 GF/s (15.37 ms) |
| `2048×2048` | **328.0 GF/s (52.38 ms)** | 167.9 GF/s (102.32 ms) | 285.7 GF/s (60.12 ms) | 136.8 GF/s (125.59 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` with `KC=1024` and `16×32` `f64` micro-kernels with zero-pack strided `B`, L1d-hot `MC=64`, AMX `LDZ`+`EXTRY`+`STY` hardware transpose packing, per-worker hoisted AMX/scratch contexts, 128-byte paired `LDZ`/`STZ`, and M2+ 4×-repeated `VECFP` for `dot` and `vecmat`), beating Apple Accelerate on **all 5 `f32` and all 5 `f64` GEMM sizes** and beating all pure-Rust libraries by 2.0–14.5× across every size. On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (per op — higher GFLOP/s is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **39.8 GF/s (3.21 ns)** | 39.6 GF/s (3.23 ns) | 20.5 GF/s (6.24 ns) |
| `f64` `4×4` | **21.7 GF/s (5.89 ns)** | 17.3 GF/s (7.38 ns) | 17.3 GF/s (7.40 ns) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.724 ms** | 2.352 ms | 9.633 ms |
| Cholesky `512×512` | **0.829 ms** | 1.089 ms | 4.477 ms |
| QR `512×512` | **2.278 ms** | 6.899 ms | 15.267 ms |
| Sym Eigen `256×256` | **2.328 ms** | 3.182 ms | 7.452 ms |
| SVD `256×256` | **4.097 ms** | 6.843 ms | 34.461 ms |
| Kronecker `64² ⊗ 64²` | **3.07–3.41 ms** | n/a | 2.96–3.31 ms |

### `SquareMatrix` Operations (`f64`, lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.716 ms** | 2.712 ms | 9.490 ms |
| Det `3×3` | **1.62 ns** | 110.83 ns | 2.22 ns |
| Inverse `512×512` | **3.372 ms** | 5.788 ms | 34.279 ms |
| `pow(10)` `256×256` | **0.515 ms** | n/a | 1.408 ms |
| Transpose in-place `1024²` | **2.024 ms** | n/a | 3.280 ms |
| Trace `1024²` | **308.57 ns** | 855.62 ns | 855.14 ns |

### `RowVector` & `ColVector` Operations (`f64`, lower is better)

Comparing `matrix::{RowVector, ColVector}` against `faer::{Row, Col}`, `ndarray::Array1` (linked to Apple Accelerate for `dot`/GEMV), and `nalgebra::{RowDVector, DVector}`:

| Operation | `matrix` | `faer` | `ndarray` | `nalgebra` |
|---|---:|---:|---:|---:|
| Dot `Row * Col` (`4096`) | **177.58 ns** | 631.13 ns | 179.00 ns | 3.54 µs |
| Dot `Row * Col` (`1M`) | **80.24 µs** | 215.91 µs | 83.04 µs | 886.98 µs |
| Outer `Col * Row` (`512×512`) | **18.58 µs** | 82.74 µs | 93.51 µs | 38.13 µs |
| MatVec `Matrix * Col` (`1024²`) | **31.27 µs** | 116.63 µs | 29.76–35.75 µs | 152.40 µs |
| VecMat `Row * Matrix` (`1024²`) | **22.46 µs** | 93.23 µs | 26.76 µs | 832.71 µs |
| AXPY `y += αx` (`1M`) | **174.13 µs** | 587.17 µs | 219.39 µs | 219.88 µs |
| L2 Norm (`1M`) | **26.97 µs** | 498.42 µs | 67.58 µs | 111.33 µs |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs)):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `128×128` | 0.019 ms | **226.21 GFLOP/s** |
| `f32` GEMM `256×256` | 0.116 ms | **288.95 GFLOP/s** |
| `f32` GEMM `512×512` | 0.359 ms | **747.82 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.850 ms | **1160.91 GFLOP/s** |
| `f32` GEMM `2048×2048` | 12.908 ms | **1330.96 GFLOP/s** |
| `f64` GEMM `128×128` | 0.012 ms | **353.20 GFLOP/s** |
| `f64` GEMM `256×256` | 0.091 ms | **366.88 GFLOP/s** |
| `f64` GEMM `512×512` | 0.672 ms | **399.51 GFLOP/s** |
| `f64` GEMM `1024×1024` | 5.901 ms | **363.92 GFLOP/s** |
| `f64` GEMM `2048×2048` | 56.424 ms | **304.48 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.678 ms | **395.87 GFLOP/s** |
| `i32` GEMM `512×512` | 0.784 ms | **342.34 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.983 ms | **136.52 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.936 ms | **14.32 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.247 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.063 ms | **33.24 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 1.943 ms | **8.63 GFLOP/s** |
| Recursive Cholesky `512×512` (`f64`) | 0.812 ms | **55.13 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.697 ms | **52.72 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.064 ms | **86.69 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.334 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 3.955 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.676 ms | **397.12 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.402 ms | **334.08 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.922 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.518 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 1.320 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.683 ms | **53.18 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.397 ms | **79.03 GFLOP/s** |
| `RowVector * ColVector` `1,000,000` (`f64`, dot) | 0.060 ms | **33.40 GFLOP/s** |
| `ColVector * RowVector` `512×512` (`f64`, outer) | 0.020 ms | **12.89 GFLOP/s** |
| `Matrix * ColVector` `1024×1024` (`f64`) | 0.033 ms | **63.39 GFLOP/s** |
| `RowVector * Matrix` `1024×1024` (`f64`) | 0.020 ms | **104.64 GFLOP/s** |
| `ColVector::axpy` `1,000,000` (`f64`) | 0.141 ms | **14.20 GFLOP/s** |
| `ColVector::norm_l2` `1,000,000` (`f64`) | 0.021 ms | **96.78 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head Criterion comparison against faer, ndarray, nalgebra, and glam
cargo bench --manifest-path bench-compare/Cargo.toml

# Standalone benchmark suite
cargo run --release --example bench
```

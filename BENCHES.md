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
| `128×128` | **1154.1 GF/s (3.63 µs)** | 71.4 GF/s (0.06 ms) | 1126.2 GF/s (3.72 µs) | 103.1 GF/s (0.04 ms) |
| `256×256` | **1122.7 GF/s (0.03 ms)** | 176.0 GF/s (0.19 ms) | 1076.7 GF/s (0.03 ms) | 219.2 GF/s (0.15 ms) |
| `512×512` | **1199.0 GF/s (0.22 ms)** | 302.2 GF/s (0.89 ms) | 1085.5 GF/s (0.25 ms) | 266.9 GF/s (1.01 ms) |
| `1024×1024` | **1362.6 GF/s (1.58 ms)** | 329.1 GF/s (6.53 ms) | 1003.5 GF/s (2.14 ms) | 271.5 GF/s (7.91 ms) |
| `2048×2048` | **1254.1 GF/s (13.70 ms)** | 327.6 GF/s (52.44 ms) | 950.0 GF/s (18.08 ms) | 278.0 GF/s (61.81 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **258.9 GF/s (0.02 ms)** | 50.3 GF/s (0.08 ms) | 258.2 GF/s (0.02 ms) | 72.1 GF/s (0.06 ms) |
| `256×256` | **270.0 GF/s (0.12 ms)** | 91.8 GF/s (0.37 ms) | 264.4 GF/s (0.13 ms) | 90.9 GF/s (0.37 ms) |
| `512×512` | **333.1 GF/s (0.81 ms)** | 132.0 GF/s (2.03 ms) | 256.2 GF/s (1.05 ms) | 111.5 GF/s (2.41 ms) |
| `1024×1024` | **352.1 GF/s (6.10 ms)** | 153.7 GF/s (13.97 ms) | 256.8 GF/s (8.36 ms) | 117.6 GF/s (18.26 ms) |
| `2048×2048` | **303.0 GF/s (56.69 ms)** | 103.0 GF/s (166.72 ms) | 223.1 GF/s (77.02 ms) | 121.8 GF/s (141.05 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` with `KC=1024` and `16×32` `f64` micro-kernels with zero-pack strided `B`, L1d-hot `MC=64`, AMX `LDZ`+`EXTRY`+`STY` hardware transpose packing for small single-threaded GEMMs, per-worker hoisted AMX/scratch contexts, and 128-byte paired `LDZ`/`STZ`), beating Apple Accelerate on **all 5 `f32` and all 5 `f64` GEMM sizes** and beating all pure-Rust libraries by 2.3–16.2× across every size. On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (per op — higher GFLOP/s is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | 32.4 GF/s (3.95 ns) | **38.8 GF/s (3.30 ns)** | 23.5 GF/s (5.45 ns) |
| `f64` `4×4` | **20.4 GF/s (6.27 ns)** | 17.0 GF/s (7.55 ns) | 17.0 GF/s (7.54 ns) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.763 ms** | 2.717 ms | 9.733 ms |
| Cholesky `512×512` | 1.479 ms | **1.127 ms** | 4.505 ms |
| QR `512×512` | **2.344 ms** | 6.517 ms | 15.695 ms |
| Sym Eigen `256×256` | **2.864 ms** | 3.478 ms | 7.611 ms |
| SVD `256×256` | **4.228 ms** | 7.142 ms | 35.747 ms |
| Kronecker `64² ⊗ 64²` | **2.165 ms** | n/a | 2.166 ms |

### `SquareMatrix` Operations (`f64`, lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.771 ms** | 2.610 ms | 10.201 ms |
| Det `3×3` | **1.67 ns** | 112.82 ns | 2.28 ns |
| Inverse `512×512` | **3.447 ms** | 6.423 ms | 39.428 ms |
| `pow(10)` `256×256` | **0.556 ms** | n/a | 1.577 ms |
| Transpose in-place `1024²` | **2.072 ms** | n/a | 3.497 ms |
| Trace `1024²` | **316.07 ns** | 911.65 ns | 875.67 ns |

### `RowVector` & `ColVector` Operations (`f64`, lower is better)

Comparing `matrix::{RowVector, ColVector}` against `faer::{Row, Col}`, `ndarray::Array1` (linked to Apple Accelerate for `dot`/GEMV), and `nalgebra::{RowDVector, DVector}`:

| Operation | `matrix` | `faer` | `ndarray` | `nalgebra` |
|---|---:|---:|---:|---:|
| Dot `Row * Col` (`4096`) | 610.02 ns | 647.20 ns | **185.64 ns** | 3.79 µs |
| Dot `Row * Col` (`1M`) | 168.41 µs | 228.40 µs | **101.56 µs** | 913.57 µs |
| Outer `Col * Row` (`512×512`) | **29.65 µs** | 83.47 µs | 93.95 µs | 32.28 µs |
| MatVec `Matrix * Col` (`1024²`) | 71.75 µs | 115.96 µs | **29.61 µs** | 164.83 µs |
| VecMat `Row * Matrix` (`1024²`) | 129.08 µs | 91.60 µs | **27.28 µs** | 837.89 µs |
| AXPY `y += αx` (`1M`) | **185.17 µs** | 602.76 µs | 221.02 µs | 222.46 µs |
| L2 Norm (`1M`) | **68.33 µs** | 503.15 µs | 69.97 µs | 112.88 µs |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs)):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `128×128` | 0.007 ms | **617.54 GFLOP/s** |
| `f32` GEMM `256×256` | 0.067 ms | **499.26 GFLOP/s** |
| `f32` GEMM `512×512` | 0.335 ms | **801.40 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.921 ms | **1117.66 GFLOP/s** |
| `f32` GEMM `2048×2048` | 13.972 ms | **1229.58 GFLOP/s** |
| `f64` GEMM `128×128` | 0.013 ms | **327.88 GFLOP/s** |
| `f64` GEMM `512×512` | 0.661 ms | **406.36 GFLOP/s** |
| `f64` GEMM `1024×1024` | 5.980 ms | **359.10 GFLOP/s** |
| `f64` GEMM `2048×2048` | 54.802 ms | **313.49 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.674 ms | **398.32 GFLOP/s** |
| `i32` GEMM `512×512` | 0.654 ms | **410.53 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 1.279 ms | **104.93 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.553 ms | **14.97 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.293 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.157 ms | **13.40 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.475 ms | **6.78 GFLOP/s** |
| Recursive Cholesky `512×512` (`f64`) | 0.785 ms | **56.98 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.700 ms | **52.64 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.318 ms | **77.21 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.180 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 4.189 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.666 ms | **403.26 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.435 ms | **308.22 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.981 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.533 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 1.339 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 2.008 ms | **44.57 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.329 ms | **80.64 GFLOP/s** |
| `RowVector * ColVector` `1,000,000` (`f64`, dot) | 0.126 ms | **15.93 GFLOP/s** |
| `ColVector * RowVector` `512×512` (`f64`, outer) | 0.023 ms | **11.17 GFLOP/s** |
| `Matrix * ColVector` `1024×1024` (`f64`) | 0.044 ms | **47.22 GFLOP/s** |
| `RowVector * Matrix` `1024×1024` (`f64`) | 0.089 ms | **23.48 GFLOP/s** |
| `ColVector::axpy` `1,000,000` (`f64`) | 0.128 ms | **15.58 GFLOP/s** |
| `ColVector::norm_l2` `1,000,000` (`f64`) | 0.043 ms | **46.20 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head Criterion comparison against faer, ndarray, nalgebra, and glam
cargo bench --manifest-path bench-compare/Cargo.toml

# Standalone benchmark suite
cargo run --release --example bench
```

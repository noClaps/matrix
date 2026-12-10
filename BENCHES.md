# Benchmarks

All measurements were recorded on **Apple M2 (`aarch64`, 8 threads)** with `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`).

---

## 1. Head-to-Head Comparison vs. Other Rust Matrix Libraries

Run via the standalone [bench-compare](bench-compare/) crate comparing `matrix` against:
- `faer 0.24.4` (multi-threaded Rayon + `spindle`, global parallelism `Par::rayon(0)`)
- `ndarray 0.17.2` (`blas` linked to Apple Accelerate / AMX + `matrixmultiply-threading`, pre-allocated `linalg::general_mat_mul`)
- `nalgebra 0.34.2` (inherits `matrixmultiply/threading` via Cargo feature unification in `bench-compare`, pre-allocated `mul_to`)
- `glam 0.30.10` (`fast-math`, NEON on `aarch64`)

### `f32` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 853.0 GF/s (0.00 ms) | 89.2 GF/s (0.05 ms) | **940.6 GF/s (0.00 ms)** | 127.7 GF/s (0.03 ms) |
| `256×256` | **1358.0 GF/s (0.02 ms)** | 211.6 GF/s (0.16 ms) | 1179.0 GF/s (0.03 ms) | 201.2 GF/s (0.17 ms) |
| `512×512` | **1393.9 GF/s (0.19 ms)** | 310.8 GF/s (0.86 ms) | 1359.7 GF/s (0.20 ms) | 198.1 GF/s (1.35 ms) |
| `1024×1024` | **1213.1 GF/s (1.77 ms)** | 290.2 GF/s (7.40 ms) | 1117.9 GF/s (1.92 ms) | 170.1 GF/s (12.63 ms) |
| `2048×2048` | 907.6 GF/s (18.93 ms) | 410.9 GF/s (41.81 ms) | **1194.8 GF/s (14.38 ms)** | 319.4 GF/s (53.79 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **352.0 GF/s (0.01 ms)** | 61.2 GF/s (0.07 ms) | 333.3 GF/s (0.01 ms) | 79.3 GF/s (0.05 ms) |
| `256×256` | **370.3 GF/s (0.09 ms)** | 140.3 GF/s (0.24 ms) | 337.5 GF/s (0.10 ms) | 137.3 GF/s (0.24 ms) |
| `512×512` | **405.2 GF/s (0.66 ms)** | 201.3 GF/s (1.33 ms) | 344.3 GF/s (0.78 ms) | 152.0 GF/s (1.77 ms) |
| `1024×1024` | **363.5 GF/s (5.91 ms)** | 204.7 GF/s (10.49 ms) | 336.8 GF/s (6.38 ms) | 153.9 GF/s (13.96 ms) |
| `2048×2048` | **317.2 GF/s (54.17 ms)** | 191.7 GF/s (89.60 ms) | 301.5 GF/s (56.98 ms) | 155.5 GF/s (110.51 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` with `KC=1024` and `16×32` `f64` micro-kernels with zero-pack strided `B`, L1d-hot `MC=64`, AMX `LDZ`+`EXTRY`+`STY` hardware transpose packing for small single-threaded GEMMs, per-worker hoisted AMX/scratch contexts, and 128-byte paired `LDZ`/`STZ`), beating Apple Accelerate across **all 5 `f64` GEMM sizes** (`128²`–`2048²`) and beating all pure-Rust libraries by 1.7–9.6× across every size. On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.2 GF/s (7.92 ms)** | 15.0 GF/s (8.52 ms) | 14.9 GF/s (8.58 ms) |
| `f64` `4×4` | **15.5 GF/s (8.25 ms)** | 14.1 GF/s (9.09 ms) | 14.1 GF/s (9.08 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.689 ms** | 2.544 ms | 9.530 ms |
| Cholesky `512×512` | **0.791 ms** | 0.983 ms | 4.237 ms |
| QR `512×512` | **2.387 ms** | 7.267 ms | 15.304 ms |
| Sym Eigen `256×256` | **2.169 ms** | 3.264 ms | 7.370 ms |
| SVD `256×256` | **3.940 ms** | 6.987 ms | 35.600 ms |
| Kronecker `64² ⊗ 64²` | 2.064 ms | n/a | **1.970 ms** |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.700 ms** | 2.468 ms | 9.760 ms |
| Det `3×3` (1M iters) | **1.413 ms** | 111.967 ms | 2.106 ms |
| Inverse `512×512` | **3.672 ms** | 5.408 ms | 34.210 ms |
| `pow(10)` `256×256` | **0.484 ms** | n/a | 1.379 ms |
| Transpose in-place `1024²` | **1.896 ms** | n/a | 3.236 ms |
| Trace `1024²` (10k iters) | **3.102 ms** | 8.654 ms | 8.623 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs)):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `128×128` | 0.004 ms | **1198.37 GFLOP/s** |
| `f32` GEMM `256×256` | 0.025 ms | **1353.44 GFLOP/s** |
| `f32` GEMM `512×512` | 0.188 ms | **1429.75 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.402 ms | **1532.09 GFLOP/s** |
| `f32` GEMM `2048×2048` | 12.946 ms | **1327.04 GFLOP/s** |
| `f64` GEMM `128×128` | 0.012 ms | **353.20 GFLOP/s** |
| `f64` GEMM `512×512` | 0.661 ms | **406.31 GFLOP/s** |
| `f64` GEMM `1024×1024` | 5.841 ms | **367.65 GFLOP/s** |
| `f64` GEMM `2048×2048` | 53.436 ms | **321.51 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.682 ms | **393.72 GFLOP/s** |
| `i32` GEMM `512×512` | 0.596 ms | **450.14 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.912 ms | **147.19 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.262 ms | **15.49 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.323 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.154 ms | **13.61 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 1.991 ms | **8.43 GFLOP/s** (~67 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.797 ms | **56.11 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.702 ms | **52.58 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.295 ms | **77.99 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.128 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 3.947 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.662 ms | **405.77 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.428 ms | **313.29 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.907 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.530 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 1.324 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.711 ms | **52.31 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.340 ms | **80.38 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head Criterion comparison against faer, ndarray, nalgebra, and glam
cargo bench --manifest-path bench-compare/Cargo.toml

# Standalone benchmark suite
cargo run --release --example bench
```

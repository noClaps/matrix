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

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **1157.0 GF/s (0.00 ms)** | 81.8 GF/s (0.05 ms) | 915.0 GF/s (0.00 ms) | 149.4 GF/s (0.03 ms) |
| `256×256` | **1369.6 GF/s (0.02 ms)** | 227.1 GF/s (0.15 ms) | 1214.6 GF/s (0.03 ms) | 250.6 GF/s (0.13 ms) |
| `512×512` | **1426.0 GF/s (0.19 ms)** | 376.3 GF/s (0.71 ms) | 1376.6 GF/s (0.20 ms) | 306.9 GF/s (0.87 ms) |
| `1024×1024` | **1575.4 GF/s (1.36 ms)** | 429.0 GF/s (5.01 ms) | 1364.0 GF/s (1.57 ms) | 333.5 GF/s (6.44 ms) |
| `2048×2048` | **1240.7 GF/s (13.85 ms)** | 404.4 GF/s (42.48 ms) | 1181.2 GF/s (14.54 ms) | 330.3 GF/s (52.02 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **352.0 GF/s (0.01 ms)** | 57.7 GF/s (0.07 ms) | 282.0 GF/s (0.01 ms) | 83.8 GF/s (0.05 ms) |
| `256×256` | **364.1 GF/s (0.09 ms)** | 140.3 GF/s (0.24 ms) | 335.8 GF/s (0.10 ms) | 146.1 GF/s (0.23 ms) |
| `512×512` | **398.8 GF/s (0.67 ms)** | 198.2 GF/s (1.35 ms) | 345.8 GF/s (0.78 ms) | 152.2 GF/s (1.76 ms) |
| `1024×1024` | **362.4 GF/s (5.93 ms)** | 196.8 GF/s (10.91 ms) | 333.4 GF/s (6.44 ms) | 150.6 GF/s (14.26 ms) |
| `2048×2048` | **320.0 GF/s (53.68 ms)** | 189.1 GF/s (90.84 ms) | 295.5 GF/s (58.14 ms) | 81.2 GF/s (211.64 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` with `KC=1024` and `16×32` `f64` micro-kernels with zero-pack strided `B`, L1d-hot `MC=64`, AMX `LDZ`+`EXTRY`+`STY` hardware transpose packing for small single-threaded GEMMs, per-worker hoisted AMX/scratch contexts, 128-byte paired `LDZ`/`STZ`, and zero external dependencies), beating Apple Accelerate across **all 5 `f32` and all 5 `f64` GEMM sizes** (`128²`–`2048²`) and beating all pure-Rust libraries by 1.7–14.1× across every size. On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **15.4 GF/s (8.31 ms)** | 14.3 GF/s (8.95 ms) | 14.6 GF/s (8.74 ms) |
| `f64` `4×4` | **14.7 GF/s (8.71 ms)** | 13.4 GF/s (9.54 ms) | 13.5 GF/s (9.48 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.757 ms** | 2.979 ms | 10.003 ms |
| Cholesky `512×512` | **0.802 ms** | 1.048 ms | 4.202 ms |
| QR `512×512` | **2.371 ms** | 7.768 ms | 16.179 ms |
| Sym Eigen `256×256` | **2.163 ms** | 3.167 ms | 7.357 ms |
| SVD `256×256` | **3.943 ms** | 6.933 ms | 35.631 ms |
| Kronecker `64² ⊗ 64²` | **1.936 ms** | n/a | 1.980 ms |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.661 ms** | 2.417 ms | 9.461 ms |
| Det `3×3` (1M iters) | **1.321 ms** | 113.011 ms | 2.107 ms |
| Inverse `512×512` | **3.455 ms** | 5.570 ms | 34.102 ms |
| `pow(10)` `256×256` | **0.501 ms** | n/a | 1.374 ms |
| Transpose in-place `1024²` | **1.961 ms** | n/a | 3.235 ms |
| Trace `1024²` (10k iters) | **3.105 ms** | 8.637 ms | 8.618 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `128×128` | 0.004 ms | **1006.79 GFLOP/s** |
| `f32` GEMM `256×256` | 0.029 ms | **1158.69 GFLOP/s** |
| `f32` GEMM `512×512` | 0.189 ms | **1421.54 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.380 ms | **1556.29 GFLOP/s** |
| `f32` GEMM `2048×2048` | 13.556 ms | **1267.33 GFLOP/s** |
| `f64` GEMM `128×128` | 0.014 ms | **292.63 GFLOP/s** |
| `f64` GEMM `512×512` | 0.662 ms | **405.67 GFLOP/s** |
| `f64` GEMM `1024×1024` | 6.171 ms | **348.01 GFLOP/s** |
| `f64` GEMM `2048×2048` | 55.571 ms | **309.15 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.686 ms | **391.07 GFLOP/s** |
| `i32` GEMM `512×512` | 0.557 ms | **482.29 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.993 ms | **135.19 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.394 ms | **15.25 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.243 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.120 ms | **17.45 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.135 ms | **7.86 GFLOP/s** (~64 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.850 ms | **52.62 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.874 ms | **47.74 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.552 ms | **70.13 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.316 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 4.466 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.692 ms | **387.77 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.547 ms | **245.35 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 2.007 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.573 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 1.401 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.754 ms | **51.03 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 4.065 ms | **66.04 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

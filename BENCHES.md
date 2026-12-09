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
| `128×128` | **1006.6 GF/s (0.00 ms)** | 93.4 GF/s (0.04 ms) | 986.9 GF/s (0.00 ms) | 139.4 GF/s (0.03 ms) |
| `256×256` | 1068.0 GF/s (0.03 ms) | 223.1 GF/s (0.15 ms) | **1252.5 GF/s (0.03 ms)** | 247.6 GF/s (0.14 ms) |
| `512×512` | 1179.5 GF/s (0.23 ms) | 392.1 GF/s (0.68 ms) | **1377.8 GF/s (0.19 ms)** | 301.3 GF/s (0.89 ms) |
| `1024×1024` | **1564.1 GF/s (1.37 ms)** | 398.9 GF/s (5.38 ms) | 1358.3 GF/s (1.58 ms) | 343.2 GF/s (6.26 ms) |
| `2048×2048` | **1327.6 GF/s (12.94 ms)** | 429.8 GF/s (39.97 ms) | 1213.3 GF/s (14.16 ms) | 330.5 GF/s (51.97 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **350.8 GF/s (0.01 ms)** | 63.3 GF/s (0.07 ms) | 324.7 GF/s (0.01 ms) | 83.9 GF/s (0.05 ms) |
| `256×256` | **370.9 GF/s (0.09 ms)** | 152.0 GF/s (0.22 ms) | 335.7 GF/s (0.10 ms) | 137.5 GF/s (0.24 ms) |
| `512×512` | **405.7 GF/s (0.66 ms)** | 200.5 GF/s (1.34 ms) | 345.8 GF/s (0.78 ms) | 152.5 GF/s (1.76 ms) |
| `1024×1024` | **365.7 GF/s (5.87 ms)** | 213.3 GF/s (10.07 ms) | 311.0 GF/s (6.91 ms) | 158.5 GF/s (13.55 ms) |
| `2048×2048` | **321.3 GF/s (53.48 ms)** | 202.0 GF/s (85.05 ms) | 304.0 GF/s (56.51 ms) | 156.6 GF/s (109.70 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` with `KC=1024` and `16×32` `f64` micro-kernels with zero-pack strided `B`, AMX `LDZ`+`EXTRY`+`STY` hardware transpose packing for small `kc <= 128`, per-worker hoisted AMX/scratch contexts, 128-byte paired `LDZ`/`STZ`, and zero external dependencies), beating Apple Accelerate across **all 5 `f64` GEMM sizes** (`128²`–`2048²`) and on `f32` `128×128`, `1024×1024`, & `2048×2048` (and beating all pure-Rust libraries by 1.6–10.8× across every size). On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.2 GF/s (7.90 ms)** | 15.1 GF/s (8.47 ms) | 15.0 GF/s (8.55 ms) |
| `f64` `4×4` | **15.5 GF/s (8.25 ms)** | 14.2 GF/s (9.00 ms) | 14.2 GF/s (9.03 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.666 ms** | 2.585 ms | 9.408 ms |
| Cholesky `512×512` | **0.797 ms** | 1.037 ms | 4.193 ms |
| QR `512×512` | **2.216 ms** | 7.097 ms | 15.083 ms |
| Sym Eigen `256×256` | **2.172 ms** | 3.099 ms | 7.307 ms |
| SVD `256×256` | **3.963 ms** | 6.814 ms | 35.186 ms |
| Kronecker `64² ⊗ 64²` | **1.982 ms** | n/a | 1.994 ms |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.781 ms** | 2.563 ms | 9.789 ms |
| Det `3×3` (1M iters) | 2.107 ms | 111.745 ms | **2.103 ms** |
| Inverse `512×512` | **3.251 ms** | 5.449 ms | 34.161 ms |
| `pow(10)` `256×256` | **0.438 ms** | n/a | 1.375 ms |
| Transpose in-place `1024²` | **1.966 ms** | n/a | 3.210 ms |
| Trace `1024²` (10k iters) | **3.099 ms** | 8.575 ms | 8.535 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `128×128` | 0.004 ms | **1016.80 GFLOP/s** |
| `f32` GEMM `512×512` | 0.209 ms | **1285.15 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.435 ms | **1496.55 GFLOP/s** |
| `f32` GEMM `2048×2048` | 13.757 ms | **1248.77 GFLOP/s** |
| `f64` GEMM `128×128` | 0.012 ms | **349.53 GFLOP/s** |
| `f64` GEMM `512×512` | 0.663 ms | **405.06 GFLOP/s** |
| `f64` GEMM `1024×1024` | 6.239 ms | **344.19 GFLOP/s** |
| `f64` GEMM `2048×2048` | 56.715 ms | **302.91 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.695 ms | **386.17 GFLOP/s** |
| `i32` GEMM `512×512` | 0.546 ms | **491.45 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.990 ms | **135.52 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.460 ms | **15.13 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.501 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.137 ms | **15.35 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.036 ms | **8.24 GFLOP/s** (~64 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.727 ms | **61.51 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.855 ms | **48.22 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.805 ms | **63.80 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.271 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 4.057 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.692 ms | **387.75 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.511 ms | **262.55 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 2.068 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.593 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.121 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.838 ms | **48.69 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 4.261 ms | **62.99 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

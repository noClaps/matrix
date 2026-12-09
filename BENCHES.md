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
| `128×128` | 206.7 GF/s (0.02 ms) | 47.0 GF/s (0.09 ms) | **527.1 GF/s (0.01 ms)** | 66.0 GF/s (0.06 ms) |
| `256×256` | **678.4 GF/s (0.05 ms)** | 193.4 GF/s (0.17 ms) | 659.5 GF/s (0.05 ms) | 142.7 GF/s (0.24 ms) |
| `512×512` | **1183.0 GF/s (0.23 ms)** | 309.0 GF/s (0.87 ms) | 983.4 GF/s (0.27 ms) | 251.0 GF/s (1.07 ms) |
| `1024×1024` | 1275.4 GF/s (1.68 ms) | 425.0 GF/s (5.05 ms) | **1339.6 GF/s (1.60 ms)** | 337.4 GF/s (6.36 ms) |
| `2048×2048` | 1171.4 GF/s (14.67 ms) | 433.1 GF/s (39.67 ms) | **1187.0 GF/s (14.47 ms)** | 330.9 GF/s (51.93 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 267.7 GF/s (0.02 ms) | 64.8 GF/s (0.06 ms) | **324.7 GF/s (0.01 ms)** | 83.6 GF/s (0.05 ms) |
| `256×256` | **337.4 GF/s (0.10 ms)** | 139.3 GF/s (0.24 ms) | 336.2 GF/s (0.10 ms) | 137.2 GF/s (0.24 ms) |
| `512×512` | **395.7 GF/s (0.68 ms)** | 203.4 GF/s (1.32 ms) | 345.5 GF/s (0.78 ms) | 152.4 GF/s (1.76 ms) |
| `1024×1024` | **360.4 GF/s (5.96 ms)** | 211.8 GF/s (10.14 ms) | 330.7 GF/s (6.49 ms) | 160.1 GF/s (13.42 ms) |
| `2048×2048` | **308.1 GF/s (55.77 ms)** | 196.1 GF/s (87.62 ms) | 304.6 GF/s (56.40 ms) | 158.2 GF/s (108.58 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` and `16×32` `f64` micro-kernels with zero-pack strided `B`, 128-byte paired `LDZ`/`STZ`, and zero external dependencies), beating Apple Accelerate on `f32` `256×256` & `512×512` and `f64` `256×256`, `512×512`, `1024×1024`, & `2048×2048` (and beating all pure-Rust libraries by 1.6–4.7× across every size). On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.2 GF/s (7.89 ms)** | 15.1 GF/s (8.49 ms) | 15.1 GF/s (8.50 ms) |
| `f64` `4×4` | **15.6 GF/s (8.23 ms)** | 14.2 GF/s (9.01 ms) | 14.2 GF/s (9.03 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.778 ms** | 2.587 ms | 9.441 ms |
| Cholesky `512×512` | **0.824 ms** | 1.003 ms | 4.206 ms |
| QR `512×512` | **2.244 ms** | 6.917 ms | 15.140 ms |
| Sym Eigen `256×256` | **2.172 ms** | 3.145 ms | 7.319 ms |
| SVD `256×256` | **4.064 ms** | 7.301 ms | 35.426 ms |
| Kronecker `64² ⊗ 64²` | 1.951 ms | n/a | **1.950 ms** |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.756 ms** | 2.472 ms | 9.427 ms |
| Det `3×3` (1M iters) | **2.057 ms** | 112.203 ms | 2.103 ms |
| Inverse `512×512` | **3.558 ms** | 5.459 ms | 34.120 ms |
| `pow(10)` `256×256` | **0.504 ms** | n/a | 1.378 ms |
| Transpose in-place `1024²` | **1.883 ms** | n/a | 3.225 ms |
| Trace `1024²` (10k iters) | **3.094 ms** | 8.568 ms | 8.543 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.200 ms | **1344.42 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.893 ms | **1134.43 GFLOP/s** |
| `f32` GEMM `2048×2048` | 15.040 ms | **1142.30 GFLOP/s** |
| `f64` GEMM `128×128` | 0.016 ms | **265.61 GFLOP/s** |
| `f64` GEMM `512×512` | 0.677 ms | **396.38 GFLOP/s** |
| `f64` GEMM `1024×1024` | 6.008 ms | **357.42 GFLOP/s** |
| `f64` GEMM `2048×2048` | 55.203 ms | **311.21 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.679 ms | **395.15 GFLOP/s** |
| `i32` GEMM `512×512` | 0.552 ms | **486.52 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.934 ms | **143.77 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.302 ms | **15.42 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.236 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.148 ms | **14.18 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.084 ms | **8.05 GFLOP/s** (~64 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.836 ms | **53.52 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.803 ms | **49.62 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.219 ms | **80.65 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.160 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 3.965 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.675 ms | **397.51 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.495 ms | **270.94 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.904 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.523 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.057 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.793 ms | **49.90 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.603 ms | **74.49 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

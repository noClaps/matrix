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
| `128×128` | 226.7 GF/s (0.02 ms) | 43.1 GF/s (0.10 ms) | **352.0 GF/s (0.01 ms)** | 61.4 GF/s (0.07 ms) |
| `256×256` | **657.9 GF/s (0.05 ms)** | 197.7 GF/s (0.17 ms) | 656.9 GF/s (0.05 ms) | 142.1 GF/s (0.24 ms) |
| `512×512` | **1158.1 GF/s (0.23 ms)** | 300.2 GF/s (0.89 ms) | 983.6 GF/s (0.27 ms) | 249.9 GF/s (1.07 ms) |
| `1024×1024` | 1283.1 GF/s (1.67 ms) | 398.9 GF/s (5.38 ms) | **1339.2 GF/s (1.60 ms)** | 340.2 GF/s (6.31 ms) |
| `2048×2048` | **1139.3 GF/s (15.08 ms)** | 383.8 GF/s (44.76 ms) | 1087.8 GF/s (15.79 ms) | 291.3 GF/s (58.99 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 268.4 GF/s (0.02 ms) | 51.1 GF/s (0.08 ms) | **324.7 GF/s (0.01 ms)** | 83.1 GF/s (0.05 ms) |
| `256×256` | 306.8 GF/s (0.11 ms) | 138.1 GF/s (0.24 ms) | **335.7 GF/s (0.10 ms)** | 137.1 GF/s (0.24 ms) |
| `512×512` | **401.6 GF/s (0.67 ms)** | 200.0 GF/s (1.34 ms) | 344.0 GF/s (0.78 ms) | 147.4 GF/s (1.82 ms) |
| `1024×1024` | **345.7 GF/s (6.21 ms)** | 195.4 GF/s (10.99 ms) | 324.6 GF/s (6.62 ms) | 146.4 GF/s (14.67 ms) |
| `2048×2048` | **303.0 GF/s (56.70 ms)** | 190.4 GF/s (90.22 ms) | 290.9 GF/s (59.05 ms) | 157.0 GF/s (109.44 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` and `16×32` `f64` micro-kernels with zero-pack strided `B`, 128-byte paired `LDZ`/`STZ`, and zero external dependencies), beating Apple Accelerate on `f32` `256×256`, `512×512`, & `2048×2048` and `f64` `512×512`, `1024×1024`, & `2048×2048` (and beating all pure-Rust libraries by 1.6–5.3× across every size). On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.3 GF/s (7.88 ms)** | 15.1 GF/s (8.50 ms) | 15.0 GF/s (8.54 ms) |
| `f64` `4×4` | **15.5 GF/s (8.25 ms)** | 14.2 GF/s (9.03 ms) | 14.1 GF/s (9.06 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.832 ms** | 2.566 ms | 9.501 ms |
| Cholesky `512×512` | **0.832 ms** | 1.046 ms | 4.214 ms |
| QR `512×512` | **2.343 ms** | 6.915 ms | 15.050 ms |
| Sym Eigen `256×256` | **2.127 ms** | 3.101 ms | 7.361 ms |
| SVD `256×256` | **3.963 ms** | 5.955 ms | 35.428 ms |
| Kronecker `64² ⊗ 64²` | 2.005 ms | n/a | **1.966 ms** |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.795 ms** | 2.534 ms | 9.375 ms |
| Det `3×3` (1M iters) | **2.055 ms** | 110.920 ms | 2.104 ms |
| Inverse `512×512` | **3.629 ms** | 5.501 ms | 34.054 ms |
| `pow(10)` `256×256` | **0.502 ms** | n/a | 1.377 ms |
| Transpose in-place `1024²` | **1.965 ms** | n/a | 3.226 ms |
| Trace `1024²` (10k iters) | **3.105 ms** | 8.533 ms | 8.543 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.320 ms | **838.86 GFLOP/s** |
| `f32` GEMM `1024×1024` | 2.054 ms | **1045.32 GFLOP/s** |
| `f32` GEMM `2048×2048` | 15.233 ms | **1127.78 GFLOP/s** |
| `f64` GEMM `128×128` | 0.016 ms | **267.00 GFLOP/s** |
| `f64` GEMM `512×512` | 0.672 ms | **399.68 GFLOP/s** |
| `f64` GEMM `1024×1024` | 6.242 ms | **344.03 GFLOP/s** |
| `f64` GEMM `2048×2048` | 56.262 ms | **305.35 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.682 ms | **393.77 GFLOP/s** |
| `i32` GEMM `512×512` | 0.548 ms | **490.03 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.840 ms | **159.83 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.459 ms | **15.13 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.232 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.154 ms | **13.64 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 1.980 ms | **8.48 GFLOP/s** (~68 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.823 ms | **54.34 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.822 ms | **49.12 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.274 ms | **78.71 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.115 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 4.009 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.670 ms | **400.50 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.511 ms | **262.46 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.912 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.547 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.054 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.792 ms | **49.94 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.504 ms | **76.60 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

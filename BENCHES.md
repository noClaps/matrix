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
| `128×128` | 223.7 GF/s (0.02 ms) | 37.0 GF/s (0.11 ms) | **399.5 GF/s (0.01 ms)** | 56.6 GF/s (0.07 ms) |
| `256×256` | **766.2 GF/s (0.04 ms)** | 177.4 GF/s (0.19 ms) | 750.5 GF/s (0.04 ms) | 162.4 GF/s (0.21 ms) |
| `512×512` | **1157.0 GF/s (0.23 ms)** | 328.5 GF/s (0.82 ms) | 1062.9 GF/s (0.25 ms) | 266.6 GF/s (1.01 ms) |
| `1024×1024` | 1266.3 GF/s (1.70 ms) | 433.7 GF/s (4.95 ms) | **1356.8 GF/s (1.58 ms)** | 342.3 GF/s (6.27 ms) |
| `2048×2048` | 1183.1 GF/s (14.52 ms) | 423.5 GF/s (40.56 ms) | **1232.2 GF/s (13.94 ms)** | 332.4 GF/s (51.68 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 288.4 GF/s (0.01 ms) | 55.9 GF/s (0.07 ms) | **321.6 GF/s (0.01 ms)** | 82.6 GF/s (0.05 ms) |
| `256×256` | 361.9 GF/s (0.09 ms) | 143.5 GF/s (0.23 ms) | **370.8 GF/s (0.09 ms)** | 136.4 GF/s (0.25 ms) |
| `512×512` | **403.4 GF/s (0.67 ms)** | 200.1 GF/s (1.34 ms) | 344.4 GF/s (0.78 ms) | 152.5 GF/s (1.76 ms) |
| `1024×1024` | **351.0 GF/s (6.12 ms)** | 199.6 GF/s (10.76 ms) | 343.6 GF/s (6.25 ms) | 161.1 GF/s (13.33 ms) |
| `2048×2048` | **319.8 GF/s (53.72 ms)** | 201.9 GF/s (85.08 ms) | 307.6 GF/s (55.85 ms) | 159.8 GF/s (107.49 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` and `16×32` `f64` micro-kernels with zero-pack strided `B`, 128-byte paired `LDZ`/`STZ`, and zero external dependencies), beating Apple Accelerate on `f32` `256×256` & `512×512` and `f64` `512×512`, `1024×1024`, & `2048×2048` (and beating all pure-Rust libraries by 1.6–4.4× across every size). On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.3 GF/s (7.85 ms)** | 15.1 GF/s (8.48 ms) | 15.1 GF/s (8.50 ms) |
| `f64` `4×4` | **15.6 GF/s (8.19 ms)** | 14.2 GF/s (9.03 ms) | 14.2 GF/s (9.04 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.742 ms** | 2.501 ms | 9.435 ms |
| Cholesky `512×512` | **0.757 ms** | 0.989 ms | 4.208 ms |
| QR `512×512` | **2.155 ms** | 7.080 ms | 14.985 ms |
| Sym Eigen `256×256` | **2.128 ms** | 3.031 ms | 7.294 ms |
| SVD `256×256` | **3.878 ms** | 6.934 ms | 34.880 ms |
| Kronecker `64² ⊗ 64²` | 1.959 ms | n/a | **1.907 ms** |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.716 ms** | 2.393 ms | 9.515 ms |
| Det `3×3` (1M iters) | **2.064 ms** | 112.034 ms | 2.103 ms |
| Inverse `512×512` | **3.627 ms** | 5.501 ms | 34.072 ms |
| `pow(10)` `256×256` | **0.483 ms** | n/a | 1.378 ms |
| Transpose in-place `1024²` | **1.884 ms** | n/a | 3.192 ms |
| Trace `1024²` (10k iters) | **3.104 ms** | 8.560 ms | 8.559 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.348 ms | **770.54 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.968 ms | **1090.95 GFLOP/s** |
| `f32` GEMM `2048×2048` | 15.499 ms | **1108.46 GFLOP/s** |
| `f64` GEMM `128×128` | 0.015 ms | **286.79 GFLOP/s** |
| `f64` GEMM `512×512` | 0.671 ms | **399.90 GFLOP/s** |
| `f64` GEMM `1024×1024` | 6.240 ms | **344.16 GFLOP/s** |
| `f64` GEMM `2048×2048` | 55.506 ms | **309.51 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.684 ms | **392.28 GFLOP/s** |
| `i32` GEMM `512×512` | 0.630 ms | **426.00 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.830 ms | **161.72 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.527 ms | **15.01 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.400 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.142 ms | **14.75 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.132 ms | **7.87 GFLOP/s** (~63 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.775 ms | **57.76 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.754 ms | **51.02 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.151 ms | **83.21 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.177 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 3.902 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.663 ms | **404.70 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.496 ms | **270.83 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.990 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.554 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.065 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.700 ms | **52.64 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.383 ms | **79.36 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

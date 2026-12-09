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
| `128×128` | 226.7 GF/s (0.02 ms) | 44.9 GF/s (0.09 ms) | **508.4 GF/s (0.01 ms)** | 69.7 GF/s (0.06 ms) |
| `256×256` | 537.2 GF/s (0.06 ms) | 161.0 GF/s (0.21 ms) | **654.2 GF/s (0.05 ms)** | 142.0 GF/s (0.24 ms) |
| `512×512` | **1186.0 GF/s (0.23 ms)** | 297.3 GF/s (0.90 ms) | 1064.5 GF/s (0.25 ms) | 265.7 GF/s (1.01 ms) |
| `1024×1024` | 1208.5 GF/s (1.78 ms) | 380.9 GF/s (5.64 ms) | **1315.6 GF/s (1.63 ms)** | 282.0 GF/s (7.61 ms) |
| `2048×2048` | 1088.7 GF/s (15.78 ms) | 414.5 GF/s (41.44 ms) | **1210.6 GF/s (14.19 ms)** | 331.3 GF/s (51.85 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 264.9 GF/s (0.02 ms) | 53.4 GF/s (0.08 ms) | **325.8 GF/s (0.01 ms)** | 83.9 GF/s (0.05 ms) |
| `256×256` | 308.1 GF/s (0.11 ms) | 138.4 GF/s (0.24 ms) | **337.1 GF/s (0.10 ms)** | 136.9 GF/s (0.25 ms) |
| `512×512` | **392.9 GF/s (0.68 ms)** | 201.8 GF/s (1.33 ms) | 345.3 GF/s (0.78 ms) | 152.8 GF/s (1.76 ms) |
| `1024×1024` | **359.1 GF/s (5.98 ms)** | 211.2 GF/s (10.17 ms) | 337.6 GF/s (6.36 ms) | 158.7 GF/s (13.53 ms) |
| `2048×2048` | **315.9 GF/s (54.38 ms)** | 191.9 GF/s (89.51 ms) | 307.7 GF/s (55.83 ms) | 156.1 GF/s (110.04 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` and `16×32` `f64` micro-kernels with zero-pack strided `B`, 128-byte paired `LDZ`/`STZ`, and zero external dependencies), beating Apple Accelerate on `f32` `512×512` and `f64` `512×512`, `1024×1024`, & `2048×2048` (and beating all pure-Rust libraries by 1.6–5.0× across every size). On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.2 GF/s (7.90 ms)** | 15.0 GF/s (8.52 ms) | 14.9 GF/s (8.58 ms) |
| `f64` `4×4` | **15.4 GF/s (8.29 ms)** | 14.2 GF/s (9.02 ms) | 14.1 GF/s (9.06 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.797 ms** | 2.550 ms | 9.418 ms |
| Cholesky `512×512` | **0.840 ms** | 1.106 ms | 4.202 ms |
| QR `512×512` | **2.283 ms** | 6.963 ms | 15.144 ms |
| Sym Eigen `256×256` | **2.204 ms** | 3.146 ms | 7.297 ms |
| SVD `256×256` | **3.975 ms** | 7.201 ms | 35.324 ms |
| Kronecker `64² ⊗ 64²` | 1.988 ms | n/a | **1.986 ms** |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.802 ms** | 2.395 ms | 9.368 ms |
| Det `3×3` (1M iters) | **2.056 ms** | 110.862 ms | 2.103 ms |
| Inverse `512×512` | **3.489 ms** | 5.587 ms | 34.373 ms |
| `pow(10)` `256×256` | **0.495 ms** | n/a | 1.374 ms |
| Transpose in-place `1024²` | **1.970 ms** | n/a | 3.232 ms |
| Trace `1024²` (10k iters) | **3.116 ms** | 8.664 ms | 8.550 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.229 ms | **1174.35 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.934 ms | **1110.60 GFLOP/s** |
| `f32` GEMM `2048×2048` | 15.547 ms | **1105.01 GFLOP/s** |
| `f64` GEMM `128×128` | 0.016 ms | **267.00 GFLOP/s** |
| `f64` GEMM `512×512` | 0.773 ms | **347.04 GFLOP/s** |
| `f64` GEMM `1024×1024` | 6.378 ms | **336.70 GFLOP/s** |
| `f64` GEMM `2048×2048` | 58.191 ms | **295.23 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.678 ms | **395.92 GFLOP/s** |
| `i32` GEMM `512×512` | 0.546 ms | **491.68 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.834 ms | **160.92 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.385 ms | **15.26 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.249 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.129 ms | **16.27 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.042 ms | **8.22 GFLOP/s** (~66 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.834 ms | **53.64 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.837 ms | **48.71 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.262 ms | **79.11 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.477 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 3.951 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.653 ms | **410.98 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.496 ms | **270.33 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.917 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.531 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.063 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.851 ms | **48.34 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.543 ms | **75.76 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

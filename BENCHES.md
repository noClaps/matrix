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
| `128×128` | 313.6 GF/s (0.01 ms) | 49.5 GF/s (0.08 ms) | **578.5 GF/s (0.01 ms)** | 62.6 GF/s (0.07 ms) |
| `256×256` | **663.9 GF/s (0.05 ms)** | 147.7 GF/s (0.23 ms) | 658.5 GF/s (0.05 ms) | 144.9 GF/s (0.23 ms) |
| `512×512` | **1190.4 GF/s (0.23 ms)** | 288.4 GF/s (0.93 ms) | 1061.9 GF/s (0.25 ms) | 265.1 GF/s (1.01 ms) |
| `1024×1024` | 1175.8 GF/s (1.83 ms) | 416.4 GF/s (5.16 ms) | **1358.2 GF/s (1.58 ms)** | 342.1 GF/s (6.28 ms) |
| `2048×2048` | **1168.9 GF/s (14.70 ms)** | 410.2 GF/s (41.89 ms) | 1160.1 GF/s (14.81 ms) | 330.7 GF/s (51.94 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX, 0 deps) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 266.3 GF/s (0.02 ms) | 59.8 GF/s (0.07 ms) | **326.8 GF/s (0.01 ms)** | 83.4 GF/s (0.05 ms) |
| `256×256` | 313.2 GF/s (0.11 ms) | 140.6 GF/s (0.24 ms) | **338.9 GF/s (0.10 ms)** | 137.4 GF/s (0.24 ms) |
| `512×512` | **399.3 GF/s (0.67 ms)** | 199.1 GF/s (1.35 ms) | 345.3 GF/s (0.78 ms) | 152.9 GF/s (1.76 ms) |
| `1024×1024` | **359.9 GF/s (5.97 ms)** | 203.4 GF/s (10.56 ms) | 321.8 GF/s (6.67 ms) | 159.1 GF/s (13.50 ms) |
| `2048×2048` | **306.4 GF/s (56.07 ms)** | 179.1 GF/s (95.95 ms) | 290.8 GF/s (59.07 ms) | 157.0 GF/s (109.42 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` and `16×32` `f64` micro-kernels with zero-pack strided `B`, 128-byte paired `LDZ`/`STZ`, and zero external dependencies), beating Apple Accelerate on `f32` `256×256`, `512×512`, & `2048×2048` and `f64` `512×512`, `1024×1024`, & `2048×2048` (and beating all pure-Rust libraries by 1.7–6.3× across every size). On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.1 GF/s (7.95 ms)** | 15.0 GF/s (8.52 ms) | 15.0 GF/s (8.56 ms) |
| `f64` `4×4` | **15.6 GF/s (8.22 ms)** | 14.2 GF/s (9.02 ms) | 14.1 GF/s (9.09 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.864 ms** | 2.508 ms | 9.556 ms |
| Cholesky `512×512` | **0.823 ms** | 0.984 ms | 4.196 ms |
| QR `512×512` | **2.242 ms** | 6.708 ms | 15.099 ms |
| Sym Eigen `256×256` | **2.158 ms** | 3.133 ms | 7.354 ms |
| SVD `256×256` | **3.989 ms** | 6.800 ms | 35.177 ms |
| Kronecker `64² ⊗ 64²` | 2.140 ms | n/a | **1.946 ms** |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.763 ms** | 2.416 ms | 9.394 ms |
| Det `3×3` (1M iters) | **2.054 ms** | 110.854 ms | 2.103 ms |
| Inverse `512×512` | **3.856 ms** | 5.265 ms | 34.418 ms |
| `pow(10)` `256×256` | **0.506 ms** | n/a | 1.381 ms |
| Transpose in-place `1024²` | **1.969 ms** | n/a | 3.239 ms |
| Trace `1024²` (10k iters) | **3.104 ms** | 8.537 ms | 8.654 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.194 ms | **1383.10 GFLOP/s** |
| `f32` GEMM `1024×1024` | 1.613 ms | **1331.09 GFLOP/s** |
| `f32` GEMM `2048×2048` | 16.001 ms | **1073.67 GFLOP/s** |
| `f64` GEMM `128×128` | 0.016 ms | **265.61 GFLOP/s** |
| `f64` GEMM `512×512` | 0.676 ms | **397.34 GFLOP/s** |
| `f64` GEMM `1024×1024` | 5.868 ms | **365.98 GFLOP/s** |
| `f64` GEMM `2048×2048` | 54.869 ms | **313.11 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 0.684 ms | **392.33 GFLOP/s** |
| `i32` GEMM `512×512` | 0.544 ms | **493.30 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.899 ms | **149.35 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.285 ms | **15.45 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.225 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.160 ms | **13.09 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 2.019 ms | **8.31 GFLOP/s** (~66 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.834 ms | **53.63 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.776 ms | **50.39 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.310 ms | **77.46 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.170 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 3.958 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 0.670 ms | **400.55 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.501 ms | **267.74 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.917 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.530 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.055 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.883 ms | **47.51 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 3.883 ms | **69.12 GFLOP/s** |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench
```

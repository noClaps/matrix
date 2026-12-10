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
| `128×128` | **1020.4 GF/s (4.11 µs)** | 63.3 GF/s (0.07 ms) | 874.3 GF/s (4.80 µs) | 103.4 GF/s (0.04 ms) |
| `256×256` | 1059.0 GF/s (0.03 ms) | 180.4 GF/s (0.19 ms) | **1073.1 GF/s (0.03 ms)** | 188.4 GF/s (0.18 ms) |
| `512×512` | **1177.3 GF/s (0.23 ms)** | 294.3 GF/s (0.91 ms) | 1088.3 GF/s (0.25 ms) | 260.8 GF/s (1.03 ms) |
| `1024×1024` | **1373.5 GF/s (1.56 ms)** | 354.3 GF/s (6.06 ms) | 1041.9 GF/s (2.06 ms) | 297.9 GF/s (7.21 ms) |
| `2048×2048` | **1281.1 GF/s (13.41 ms)** | 343.1 GF/s (50.08 ms) | 999.6 GF/s (17.19 ms) | 285.8 GF/s (60.11 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (AMX) | `faer` (MT) | `ndarray` (Accelerate) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **263.9 GF/s (0.02 ms)** | 48.7 GF/s (0.09 ms) | 254.9 GF/s (0.02 ms) | 72.9 GF/s (0.06 ms) |
| `256×256` | 271.4 GF/s (0.12 ms) | 101.4 GF/s (0.33 ms) | **274.4 GF/s (0.12 ms)** | 119.6 GF/s (0.28 ms) |
| `512×512` | **378.0 GF/s (0.71 ms)** | 153.8 GF/s (1.75 ms) | 266.9 GF/s (1.01 ms) | 130.7 GF/s (2.05 ms) |
| `1024×1024` | **355.6 GF/s (6.04 ms)** | 156.8 GF/s (13.70 ms) | 265.5 GF/s (8.09 ms) | 131.0 GF/s (16.40 ms) |
| `2048×2048` | **318.8 GF/s (53.89 ms)** | 140.8 GF/s (122.00 ms) | 256.3 GF/s (67.04 ms) | 130.2 GF/s (131.93 ms) |

> **Note:** On `aarch64-apple-darwin`, `matrix` uses inline Apple Silicon AMX (`32×32` `f32` with `KC=1024` and `16×32` `f64` micro-kernels with zero-pack strided `B`, L1d-hot `MC=64`, AMX `LDZ`+`EXTRY`+`STY` hardware transpose packing for small single-threaded GEMMs, per-worker hoisted AMX/scratch contexts, and 128-byte paired `LDZ`/`STZ`), beating Apple Accelerate on **4 of 5 `f32` and 4 of 5 `f64` GEMM sizes** (within ~1% on `256²`) and beating all pure-Rust libraries by 2.2–16.1× across every size. On non-macOS `aarch64` and `x86_64`, `matrix` falls back to its NEON and AVX2+FMA micro-kernels.

### Fixed-Size `4×4` Matmul (per op — higher GFLOP/s is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | 32.2 GF/s (3.97 ns) | **39.0 GF/s (3.28 ns)** | 20.6 GF/s (6.23 ns) |
| `f64` `4×4` | **20.4 GF/s (6.29 ns)** | 17.1 GF/s (7.47 ns) | 18.0 GF/s (7.10 ns) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.836 ms** | 2.719 ms | 9.817 ms |
| Cholesky `512×512` | **0.882 ms** | 1.105 ms | 4.445 ms |
| QR `512×512` | **2.376 ms** | 7.165 ms | 15.340 ms |
| Sym Eigen `256×256` | **2.217 ms** | 3.231 ms | 7.509 ms |
| SVD `256×256` | **4.166 ms** | 7.025 ms | 34.793 ms |
| Kronecker `64² ⊗ 64²` | 2.156 ms | n/a | **2.133 ms** |

### `SquareMatrix` Operations (`f64`, lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.824 ms** | 2.785 ms | 9.782 ms |
| Det `3×3` | **1.65 ns** | 131.58 ns | 2.42 ns |
| Inverse `512×512` | **3.769 ms** | 5.696 ms | 35.851 ms |
| `pow(10)` `256×256` | **0.575 ms** | n/a | 1.619 ms |
| Transpose in-place `1024²` | **2.050 ms** | n/a | 3.338 ms |
| Trace `1024²` | **314.47 ns** | 868.17 ns | 870.26 ns |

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

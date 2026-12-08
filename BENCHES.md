# Benchmarks

All measurements were recorded on **Apple M2 (`aarch64`, 8 threads)** with `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`).

---

## 1. Head-to-Head Comparison vs. Other Rust Matrix Libraries

Run via the standalone [bench-compare](bench-compare/) crate (kept separate from the root `Cargo.toml` so `matrix` retains **0 dependencies**) comparing `matrix` against:
- `faer 0.24.4` (multi-threaded Rayon)
- `ndarray 0.17.2` (`matrixmultiply-threading`)
- `nalgebra 0.34.2` (inherits `matrixmultiply/threading` via Cargo feature unification in `bench-compare`)
- `glam 0.30.10`

### `f32` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (MT) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **227.8 GF/s (0.02 ms)** | 91.8 GF/s (0.05 ms) | 114.8 GF/s (0.04 ms) | 119.4 GF/s (0.04 ms) |
| `256×256` | **331.9 GF/s (0.10 ms)** | 219.7 GF/s (0.15 ms) | 247.9 GF/s (0.14 ms) | 234.4 GF/s (0.14 ms) |
| `512×512` | **474.9 GF/s (0.57 ms)** | 349.2 GF/s (0.77 ms) | 328.8 GF/s (0.82 ms) | 299.4 GF/s (0.90 ms) |
| `1024×1024` | **485.9 GF/s (4.42 ms)** | 405.7 GF/s (5.29 ms) | 353.6 GF/s (6.07 ms) | 343.0 GF/s (6.26 ms) |
| `2048×2048` | **469.4 GF/s (36.60 ms)** | 422.0 GF/s (40.72 ms) | 335.6 GF/s (51.19 ms) | 330.0 GF/s (52.07 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (MT) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **110.7 GF/s (0.04 ms)** | 65.2 GF/s (0.06 ms) | 82.1 GF/s (0.05 ms) | 82.5 GF/s (0.05 ms) |
| `256×256` | **174.2 GF/s (0.19 ms)** | 130.4 GF/s (0.26 ms) | 145.1 GF/s (0.23 ms) | 137.0 GF/s (0.24 ms) |
| `512×512` | **231.7 GF/s (1.16 ms)** | 178.4 GF/s (1.50 ms) | 161.4 GF/s (1.66 ms) | 154.2 GF/s (1.74 ms) |
| `1024×1024` | **225.6 GF/s (9.52 ms)** | 196.7 GF/s (10.91 ms) | 163.1 GF/s (13.17 ms) | 159.7 GF/s (13.44 ms) |
| `2048×2048` | **221.4 GF/s (77.61 ms)** | 203.6 GF/s (84.39 ms) | 152.0 GF/s (113.00 ms) | 157.6 GF/s (109.00 ms) |

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.2 GF/s (7.89 ms)** | 15.0 GF/s (8.51 ms) | 14.9 GF/s (8.56 ms) |
| `f64` `4×4` | **15.5 GF/s (8.27 ms)** | 14.1 GF/s (9.09 ms) | 14.1 GF/s (9.09 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.527 ms** | 2.570 ms | 9.410 ms |
| Cholesky `512×512` | **0.647 ms** | 1.021 ms | 4.228 ms |
| QR `512×512` | **2.675 ms** | 7.170 ms | 15.175 ms |
| Sym Eigen `256×256` | **2.106 ms** | 3.253 ms | 7.336 ms |
| SVD `256×256` | **4.227 ms** | 6.862 ms | 35.101 ms |
| Kronecker `64² ⊗ 64²` | 1.954 ms | n/a | **1.949 ms** |

### `SquareMatrix` Operations (`f64`, ms — lower is better)

| Operation | `matrix::SquareMatrix` | `faer` | `nalgebra` |
|---|---:|---:|---:|
| Det `512×512` | **1.530 ms** | 2.487 ms | 9.444 ms |
| Det `3×3` (1M iters) | **2.054 ms** | 111.766 ms | 2.103 ms |
| Inverse `512×512` | 21.599 ms | **5.572 ms** | 34.155 ms |
| `pow(10)` `256×256` | **0.631 ms** | n/a | 1.374 ms |
| Transpose in-place `1024²` | **1.881 ms** | n/a | 3.228 ms |
| Trace `1024²` (10k iters) | 8.772 ms | **8.539 ms** | 8.578 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.599 ms | **447.98 GFLOP/s** |
| `f32` GEMM `1024×1024` | 4.382 ms | **490.07 GFLOP/s** |
| `f32` GEMM `2048×2048` | 36.434 ms | **471.53 GFLOP/s** |
| `f64` GEMM `128×128` | 0.024 ms | **176.92 GFLOP/s** |
| `f64` GEMM `512×512` | 1.139 ms | **235.76 GFLOP/s** |
| `f64` GEMM `1024×1024` | 9.307 ms | **230.74 GFLOP/s** |
| `f64` GEMM `2048×2048` | 77.220 ms | **222.48 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 1.151 ms | **233.24 GFLOP/s** |
| `i32` GEMM `512×512` | 0.545 ms | **492.62 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.911 ms | **147.31 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.226 ms | **15.56 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.218 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.152 ms | **13.83 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 1.949 ms | **8.61 GFLOP/s** (~69 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.645 ms | **69.36 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.541 ms | **58.06 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.860 ms | **62.57 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.092 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 4.152 ms | — |
| `SquareMatrix` `f64` GEMM `512×512` | 1.154 ms | **232.58 GFLOP/s** |
| `SquareMatrix::pow(10)` `256×256` (`f64`, 4 GEMMs) | 0.631 ms | **212.59 GFLOP/s** |
| `SquareMatrix::transpose_in_place` `1024×1024` (`f64`) | 1.972 ms | — |
| `SquareMatrix::is_symmetric` `1024×1024` (`f64`) | 0.533 ms | — |
| `SquareMatrix::det` `3×3` × 1,000,000 (`f64`, closed-form) | 2.054 ms | — |
| `SquareMatrix::det` `512×512` (`f64`, LU) | 1.518 ms | **58.94 GFLOP/s** |
| `SquareMatrix::inverse` `512×512` (`f64`, LU) | 21.501 ms | **12.48 GFLOP/s** |

---

## 3. Safe vs. `unsafe` Empirical Ablation

Run with `cargo run --release --example unsafe_ablation` ([examples/unsafe_ablation.rs](examples/unsafe_ablation.rs)). Every `unsafe` optimization was benchmarked against a best-effort safe Rust implementation and kept **only** when it delivered a verified speedup:

| Optimization Candidate | Best Safe Rust | `unsafe` Implementation | Speedup | Decision |
|---|---|---|---|---|
| GEMM `f32` micro-kernel (`512³`, 1T) | 50.24 GFLOP/s | **73.84 GFLOP/s** | **+47%** | **Kept** (NEON / AVX2+FMA) |
| GEMM `f64` micro-kernel (`512³`, 1T) | 15.68 GFLOP/s | **46.84 GFLOP/s** | **2.99×** | **Kept** (NEON / AVX2+FMA) |
| GEMM `i32` micro-kernel (`512³`, 1T) | 64.45 GFLOP/s | **98.22 GFLOP/s** | **+52%** | **Kept** (NEON / AVX2) |
| GEMM packing (`pack_a` / `pack_b`) | 73.84 (`f32`) / 46.84 (`f64`) | **94.11 (`f32`) / 50.64 (`f64`)** | **+27% / +8%** | **Kept** (NEON transpose + upfront bounds) |
| `dot_f32` (4M elements) | 13.87 GFLOP/s | **15.97 GFLOP/s** | **+15%** | **Kept** (NEON / AVX2+FMA) |
| Reusable `ThreadPool` vs `std::thread::scope` | 45.0 (`128²`) / 159.8 (`256²`) / 340.0 (`512²`) / 403.2 (`1024²`) | **160.8 (`128²`) / 244.2 (`256²`) / 382.8 (`512²`)** / 399.0 (`1024²`) | **3.57× / 1.53× / +13%** / 0.99× | **Kept** (lock-free pool + disjoint writes) |
| 64-byte `AlignedBuf<T>` vs `Vec<T>` | **88.02 GFLOP/s** | 88.00 GFLOP/s | 1.00× | **Dropped** — 100% safe `Vec<T>` |
| Elementwise `add` / `sub` / `mul` / `scale` | **5.93 GFLOP/s** | 5.78 GFLOP/s | 0.97× | **Dropped** — 100% safe iterators |
| Blocked `transpose` (`1024²` `f64`) | **3.023 ms** | 3.358 ms | 0.90× | **Dropped** — 100% safe blocked loops |

---

## Reproducing Locally

```bash
# Head-to-head comparison against faer, ndarray, nalgebra, and glam
cargo run --release --manifest-path bench-compare/Cargo.toml

# Zero-dependency standalone benchmark suite
cargo run --release --example bench

# Safe vs. unsafe ablation benchmark
cargo run --release --example unsafe_ablation
```

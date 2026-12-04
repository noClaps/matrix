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
| `128×128` | **260.8 GF/s (0.02 ms)** | 88.8 GF/s (0.05 ms) | 157.0 GF/s (0.03 ms) | 151.6 GF/s (0.03 ms) |
| `256×256` | **459.4 GF/s (0.07 ms)** | 197.7 GF/s (0.17 ms) | 301.5 GF/s (0.11 ms) | 246.9 GF/s (0.14 ms) |
| `512×512` | **493.4 GF/s (0.54 ms)** | 391.3 GF/s (0.69 ms) | 328.1 GF/s (0.82 ms) | 303.7 GF/s (0.88 ms) |
| `1024×1024` | **493.6 GF/s (4.35 ms)** | 351.0 GF/s (6.12 ms) | 351.8 GF/s (6.10 ms) | 340.2 GF/s (6.31 ms) |
| `2048×2048` | **476.4 GF/s (36.06 ms)** | 436.2 GF/s (39.38 ms) | 336.5 GF/s (51.05 ms) | 331.0 GF/s (51.90 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (MT) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **186.1 GF/s (0.02 ms)** | 57.8 GF/s (0.07 ms) | 83.3 GF/s (0.05 ms) | 83.4 GF/s (0.05 ms) |
| `256×256` | **236.1 GF/s (0.14 ms)** | 148.7 GF/s (0.23 ms) | 145.4 GF/s (0.23 ms) | 137.4 GF/s (0.24 ms) |
| `512×512` | **240.0 GF/s (1.12 ms)** | 203.9 GF/s (1.32 ms) | 161.1 GF/s (1.67 ms) | 152.6 GF/s (1.76 ms) |
| `1024×1024` | **231.2 GF/s (9.29 ms)** | 204.5 GF/s (10.50 ms) | 161.8 GF/s (13.27 ms) | 155.6 GF/s (13.80 ms) |
| `2048×2048` | **224.8 GF/s (76.41 ms)** | 193.2 GF/s (88.94 ms) | 151.9 GF/s (113.09 ms) | 156.5 GF/s (109.77 ms) |

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.6 GF/s (7.70 ms)** | 15.1 GF/s (8.46 ms) | 14.9 GF/s (8.57 ms) |
| `f64` `4×4` | **15.7 GF/s (8.16 ms)** | 14.2 GF/s (9.04 ms) | 14.1 GF/s (9.06 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.415 ms** | 2.552 ms | 9.431 ms |
| Cholesky `512×512` | **0.667 ms** | 1.005 ms | 4.208 ms |
| QR `512×512` | **2.571 ms** | 7.225 ms | 15.002 ms |
| Sym Eigen `256×256` | **1.994 ms** | 3.066 ms | 7.340 ms |
| SVD `256×256` | **4.134 ms** | 6.576 ms | 35.247 ms |
| Kronecker `64² ⊗ 64²` | **1.909 ms** | n/a | 1.934 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.536 ms | **501.01 GFLOP/s** |
| `f32` GEMM `1024×1024` | 4.367 ms | **491.79 GFLOP/s** |
| `f32` GEMM `2048×2048` | 36.169 ms | **474.99 GFLOP/s** |
| `f64` GEMM `128×128` | 0.022 ms | **193.59 GFLOP/s** |
| `f64` GEMM `512×512` | 1.121 ms | **239.57 GFLOP/s** |
| `f64` GEMM `1024×1024` | 9.339 ms | **229.96 GFLOP/s** |
| `f64` GEMM `2048×2048` | 75.947 ms | **226.21 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 1.137 ms | **235.99 GFLOP/s** |
| `i32` GEMM `512×512` | 0.539 ms | **498.10 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 0.929 ms | **144.49 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.16 ms | **15.69 GFLOP/s** |
| `f64` Transpose `1024×1024` | 0.278 ms | — |
| `f64` Dot `1024×1024` (1M elems) | 0.146 ms | **14.39 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 1.918 ms | **8.75 GFLOP/s** (~70 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.662 ms | **67.63 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.432 ms | **62.48 GFLOP/s** |
| Recursive Compact WY QR `512×512` (`f64`) | 2.587 ms | **69.16 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 1.998 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 4.236 ms | — |

---

## 3. Safe vs. `unsafe` Empirical Ablation

Run with `cargo run --release --example unsafe_ablation` ([examples/unsafe_ablation.rs](examples/unsafe_ablation.rs)). Every `unsafe` optimization was benchmarked against a best-effort safe Rust implementation and kept **only** when it delivered a verified speedup:

| Optimization Candidate | Best Safe Rust | `unsafe` Implementation | Speedup | Decision |
|---|---|---|---|---|
| GEMM `f32` micro-kernel (`512³`, 1T) | 55.80 GFLOP/s | **76.31 GFLOP/s** | **+37%** | **Kept** (NEON / AVX2+FMA) |
| GEMM `f64` micro-kernel (`512³`, 1T) | 15.84 GFLOP/s | **44.41 GFLOP/s** | **2.80×** | **Kept** (NEON / AVX2+FMA) |
| GEMM `i32` micro-kernel (`512³`, 1T) | 63.65 GFLOP/s | **98.81 GFLOP/s** | **+55%** | **Kept** (NEON / AVX2) |
| GEMM packing (`pack_a` / `pack_b`) | 76.31 (`f32`) / 44.41 (`f64`) | **93.80 (`f32`) / 49.55 (`f64`)** | **+23% / +12%** | **Kept** (NEON transpose + upfront bounds) |
| `dot_f32` (4M elements) | 13.44 GFLOP/s | **16.39 GFLOP/s** | **+22%** | **Kept** (NEON / AVX2+FMA) |
| Reusable `ThreadPool` vs `std::thread::scope` | 44.3 (`128²`) / 161.6 (`256²`) / 408.5 (`1024²`) | **160.8 (`128²`) / 246.9 (`256²`) / 445.6 (`1024²`)** | **3.63× / 1.53× / +9%** | **Kept** (lock-free pool + disjoint writes) |
| 64-byte `AlignedBuf<T>` vs `Vec<T>` | **89.61 GFLOP/s** | 89.60 GFLOP/s | 1.00× | **Dropped** — 100% safe `Vec<T>` |
| Elementwise `add` / `sub` / `mul` / `scale` | **6.09 GFLOP/s** | 6.12 GFLOP/s | 1.00× | **Dropped** — 100% safe iterators |
| Blocked `transpose` (`1024²` `f64`) | **3.052 ms** | 3.309 ms | 0.92× | **Dropped** — 100% safe blocked loops |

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

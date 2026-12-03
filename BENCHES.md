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
| `128×128` | **190.3 GF/s (0.02 ms)** | 81.4 GF/s (0.05 ms) | 140.2 GF/s (0.03 ms) | 150.2 GF/s (0.03 ms) |
| `256×256` | **451.7 GF/s (0.07 ms)** | 203.4 GF/s (0.17 ms) | 267.8 GF/s (0.13 ms) | 248.1 GF/s (0.14 ms) |
| `512×512` | **480.9 GF/s (0.56 ms)** | 392.9 GF/s (0.68 ms) | 328.1 GF/s (0.82 ms) | 301.8 GF/s (0.89 ms) |
| `1024×1024` | **464.2 GF/s (4.63 ms)** | 405.7 GF/s (5.29 ms) | 351.9 GF/s (6.10 ms) | 344.2 GF/s (6.24 ms) |
| `2048×2048` | **434.6 GF/s (39.53 ms)** | 413.2 GF/s (41.58 ms) | 333.2 GF/s (51.56 ms) | 329.0 GF/s (52.21 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (MT) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | **168.1 GF/s (0.02 ms)** | 57.5 GF/s (0.07 ms) | 83.7 GF/s (0.05 ms) | 84.0 GF/s (0.05 ms) |
| `256×256` | **231.6 GF/s (0.14 ms)** | 148.1 GF/s (0.23 ms) | 145.6 GF/s (0.23 ms) | 137.0 GF/s (0.24 ms) |
| `512×512` | **245.4 GF/s (1.09 ms)** | 199.9 GF/s (1.34 ms) | 160.1 GF/s (1.68 ms) | 153.2 GF/s (1.75 ms) |
| `1024×1024` | **228.5 GF/s (9.40 ms)** | 203.0 GF/s (10.58 ms) | 165.2 GF/s (13.00 ms) | 161.1 GF/s (13.33 ms) |
| `2048×2048` | **219.0 GF/s (78.44 ms)** | 196.5 GF/s (87.44 ms) | 152.1 GF/s (112.98 ms) | 155.4 GF/s (110.54 ms) |

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | **16.8 GF/s (7.64 ms)** | 15.1 GF/s (8.45 ms) | 15.1 GF/s (8.50 ms) |
| `f64` `4×4` | **15.7 GF/s (8.14 ms)** | 14.2 GF/s (9.02 ms) | 14.2 GF/s (9.01 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | **1.503 ms** | 2.611 ms | 9.360 ms |
| Cholesky `512×512` | **0.726 ms** | 1.011 ms | 4.200 ms |
| QR `512×512` | **3.196 ms** | 7.127 ms | 15.044 ms |
| Sym Eigen `256×256` | **2.572 ms** | 3.111 ms | 7.340 ms |
| SVD `256×256` | **5.335 ms** | 6.733 ms | 35.193 ms |
| Kronecker `64² ⊗ 64²` | **1.926 ms** | n/a | 1.950 ms |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.854 ms | **314.25 GFLOP/s** |
| `f32` GEMM `1024×1024` | 4.809 ms | **446.56 GFLOP/s** |
| `f32` GEMM `2048×2048` | 38.434 ms | **446.99 GFLOP/s** |
| `f64` GEMM `128×128` | 0.025 ms | **171.20 GFLOP/s** |
| `f64` GEMM `512×512` | 1.102 ms | **243.59 GFLOP/s** |
| `f64` GEMM `1024×1024` | 9.678 ms | **221.89 GFLOP/s** |
| `f64` GEMM `2048×2048` | 80.143 ms | **214.36 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 1.110 ms | **241.93 GFLOP/s** |
| `i32` GEMM `512×512` | 0.564 ms | **476.37 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 1.861 ms | **72.10 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 8.332 ms | **15.36 GFLOP/s** |
| `f64` Transpose `1024×1024` | 1.073 ms | — |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 1.918 ms | **8.75 GFLOP/s** (~70 GB/s) |
| Recursive Cholesky `512×512` (`f64`) | 0.724 ms | **61.78 GFLOP/s** |
| Recursive LU `512×512` (`f64`) | 1.490 ms | **60.06 GFLOP/s** |
| Blocked WY QR `512×512` (`f64`) | 3.250 ms | **55.06 GFLOP/s** |
| Blocked Symmetric Eigen `256×256` (`f64`) | 2.554 ms | — |
| Blocked SVD (Golub-Kahan) `256×256` (`f64`) | 5.301 ms | — |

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

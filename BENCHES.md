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
| `128×128` | 47.0 GF/s (0.09 ms) | 56.1 GF/s (0.07 ms) | 49.9 GF/s (0.08 ms) | **72.0 GF/s (0.06 ms)** |
| `256×256` | 161.3 GF/s (0.21 ms) | **211.6 GF/s (0.16 ms)** | 155.7 GF/s (0.22 ms) | 162.9 GF/s (0.21 ms) |
| `512×512` | **342.7 GF/s (0.78 ms)** | 319.6 GF/s (0.84 ms) | 280.0 GF/s (0.96 ms) | 280.9 GF/s (0.96 ms) |
| `1024×1024` | 424.7 GF/s (5.06 ms) | **448.9 GF/s (4.78 ms)** | 351.2 GF/s (6.11 ms) | 340.8 GF/s (6.30 ms) |
| `2048×2048` | **455.8 GF/s (37.69 ms)** | 426.2 GF/s (40.31 ms) | 334.7 GF/s (51.33 ms) | 327.3 GF/s (52.49 ms) |

### `f64` GEMM (GFLOP/s — higher is better)

| Size | `matrix` (0 deps) | `faer` (MT) | `ndarray` (MT) | `nalgebra` |
|---|---:|---:|---:|---:|
| `128×128` | 69.7 GF/s (0.06 ms) | 60.2 GF/s (0.07 ms) | 83.7 GF/s (0.05 ms) | **83.9 GF/s (0.05 ms)** |
| `256×256` | 140.6 GF/s (0.24 ms) | 141.3 GF/s (0.24 ms) | **145.7 GF/s (0.23 ms)** | 137.4 GF/s (0.24 ms) |
| `512×512` | **209.1 GF/s (1.28 ms)** | 200.8 GF/s (1.34 ms) | 160.8 GF/s (1.67 ms) | 153.6 GF/s (1.75 ms) |
| `1024×1024` | **219.3 GF/s (9.79 ms)** | 199.7 GF/s (10.75 ms) | 161.4 GF/s (13.31 ms) | 159.4 GF/s (13.47 ms) |
| `2048×2048` | **199.3 GF/s (86.19 ms)** | 193.1 GF/s (88.98 ms) | 155.4 GF/s (110.55 ms) | 160.3 GF/s (107.20 ms) |

### Fixed-Size `4×4` Matmul (1,000,000 iterations — higher is better)

| Type | `matrix::SMatrix` | `glam` | `nalgebra::Matrix4` |
|---|---:|---:|---:|
| `f32` `4×4` | 14.3 GF/s (8.93 ms) | **15.1 GF/s (8.50 ms)** | 15.0 GF/s (8.51 ms) |
| `f64` `4×4` | **14.2 GF/s (9.00 ms)** | **14.2 GF/s (9.00 ms)** | 14.2 GF/s (9.04 ms) |

### Linear Algebra Decompositions & Kronecker (`f64`, ms — lower is better)

| Operation | `matrix` (0 deps) | `faer` | `nalgebra` |
|---|---:|---:|---:|
| LU `512×512` | 6.960 ms | **2.569 ms** | 9.434 ms |
| Cholesky `512×512` | 3.744 ms | **1.012 ms** | 4.206 ms |
| QR `512×512` | 17.990 ms | **6.986 ms** | 15.095 ms |
| Sym Eigen `256×256` | 43.670 ms | **3.077 ms** | 7.313 ms |
| SVD `256×256` | 85.377 ms | **6.729 ms** | 35.234 ms |
| Kronecker `64² ⊗ 64²` | 3.229 ms | n/a | **1.960 ms** |

---

## 2. Standalone `matrix` Benchmark Suite

Run with `cargo run --release --example bench` ([examples/bench.rs](examples/bench.rs), zero dependencies):

| Operation | Latency | Throughput |
|---|---:|---:|
| `f32` GEMM `512×512` | 0.911 ms | **294.63 GFLOP/s** |
| `f32` GEMM `1024×1024` | 5.468 ms | **392.75 GFLOP/s** |
| `f32` GEMM `2048×2048` | 39.959 ms | **429.94 GFLOP/s** |
| `f64` GEMM `128×128` | 0.033 ms | **127.10 GFLOP/s** |
| `f64` GEMM `512×512` | 1.315 ms | **204.15 GFLOP/s** |
| `f64` GEMM `1024×1024` | 10.125 ms | **212.10 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) | 1.323 ms | **202.87 GFLOP/s** |
| `i32` GEMM `512×512` | 0.649 ms | **413.56 GFLOP/s** |
| `Complex<f64>` GEMM `256×256` | 2.255 ms | **59.51 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000 | 9.039 ms | **14.16 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²` | 3.327 ms | **5.04 GFLOP/s** (~40 GB/s) |
| Blocked Cholesky `512×512` (`f64`) | 3.750 ms | **11.93 GFLOP/s** |
| Blocked LU `512×512` (`f64`) | 6.926 ms | **12.92 GFLOP/s** |
| Householder QR `512×512` (`f64`) | 18.113 ms | **9.88 GFLOP/s** |
| Symmetric Eigen `256×256` (`f64`) | 34.499 ms | — |
| SVD (Golub-Kahan) `256×256` (`f64`) | 62.630 ms | — |

---

## 3. Safe vs. `unsafe` Empirical Ablation

Run with `cargo run --release --example unsafe_ablation` ([examples/unsafe_ablation.rs](examples/unsafe_ablation.rs)). Every `unsafe` optimization was benchmarked against a best-effort safe Rust implementation and kept **only** when it delivered a verified speedup:

| Optimization Candidate | Best Safe Rust | `unsafe` Implementation | Speedup | Decision |
|---|---|---|---|---|
| GEMM `f32` micro-kernel (`512³`, 1T) | 51.18 GFLOP/s | **74.40 GFLOP/s** | **+45%** | **Kept** (NEON / AVX2+FMA) |
| GEMM `f64` micro-kernel (`512³`, 1T) | 16.09 GFLOP/s | **48.35 GFLOP/s** | **3.00×** | **Kept** (NEON / AVX2+FMA) |
| GEMM `i32` micro-kernel (`512³`, 1T) | 65.87 GFLOP/s | **101.48 GFLOP/s** | **+54%** | **Kept** (NEON / AVX2) |
| GEMM packing (`pack_a` / `pack_b`) | 74.40 (`f32`) / 48.35 (`f64`) | **93.53 (`f32`) / 51.52 (`f64`)** | **+26% / +7%** | **Kept** (upfront bounds assertions) |
| `dot_f32` (4M elements) | 13.81 GFLOP/s | **16.45 GFLOP/s** | **+19%** | **Kept** (NEON / AVX2+FMA) |
| Reusable `ThreadPool` vs `std::thread::scope` | 44.5 (`128²`) / 163.7 (`256²`) / 393.7 (`1024²`) | **159.0 (`128²`) / 248.4 (`256²`) / 440.5 (`1024²`)** | **3.57× / 1.52× / +12%** | **Kept** (scoped pool + disjoint writes) |
| 64-byte `AlignedBuf<T>` vs `Vec<T>` | **90.27 GFLOP/s** | 89.63 GFLOP/s | 0.99× | **Dropped** — 100% safe `Vec<T>` |
| Elementwise `add` / `sub` / `mul` / `scale` | **6.08 GFLOP/s** | 5.99 GFLOP/s | 0.98× | **Dropped** — 100% safe iterators |
| Blocked `transpose` (`1024²` `f64`) | **2.963 ms** | 3.311 ms | 0.89× | **Dropped** — 100% safe blocked loops |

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

# matrix

A fast, **zero-dependency** generic matrix and linear algebra library in Rust.

`matrix` pairs generic algebraic abstractions (`Scalar`, `Ring`, `Field`, `Float`, `Complex<T>`, and custom user rings) with a cache-blocked, multi-threaded BLIS-style SIMD GEMM engine (`aarch64` NEON and runtime-dispatched `x86_64` AVX2+FMA) and a full suite of numerical linear algebra decompositions.

## Features

- **Dynamic `Matrix<T>`**: Contiguous row-major dense matrices backed by safe `Vec<T>`.
- **Zero-Copy Strided Views (`MatrixView` / `MatrixViewMut`)**: `O(1)` transpose (`.t()`) and submatrix slicing (`.slice()`) consumed directly by GEMM and Kronecker operations with no intermediate copies.
- **Stack-Allocated `SMatrix<T, R, C>`**: Const-generic fixed-size matrices with zero heap allocation, safe view interop, closed-form 2×2 and 3×3 determinants/inverses, and 3D `cross`.
- **Generic Over Arbitrary Rings & Fields**:
  - Works with `f32`, `f64`, integers (`i8..i128`, `u8..u128`), built-in `Complex<T>`, and custom user-defined rings.
  - Zero-cost static trait dispatch sends `f32`, `f64`, and `i32` straight to SIMD micro-kernels.
- **BLIS-Style Parallel GEMM**:
  - `C = alpha * A * B + beta * C` over arbitrary strided views.
  - Register-blocked SIMD micro-kernels (`8×12` `f32`, `8×6` `f64`, `8×8` `i32` on NEON; `6×16` `f32`, `6×8` `f64` on AVX2+FMA).
  - Zero-allocation `thread_local!` packing scratch buffers and single-barrier dynamic tile stealing via a built-in zero-dependency `ThreadPool`.
- **Linear Algebra Decompositions & Solvers**:
  - **LU (`Lu`)**: Blocked partial-pivoted `PA = LU` with Level-3 GEMM trailing updates (`det`, `solve`, `inverse`; supports `f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
  - **Cholesky (`Cholesky`)**: Blocked `A = L L^T` for symmetric positive definite matrices (`solve`, `det`, `inverse`).
  - **QR (`Qr`)**: Householder `A = Q R` with thin/full `Q` and `R`, `apply_qt`, and linear least squares.
  - **Symmetric Eigen (`SymmetricEigen`)**: `A = V D V^T` via Householder tridiagonalization (`TRED2`) + implicit Wilkinson-shift QR (`TQL2`).
  - **SVD (`Svd`)**: Golub-Kahan-Reinsch thin SVD `A = U Σ V^T` for arbitrary `m × n` matrices, plus `rank`, `cond`, and Moore-Penrose `pinv`.
- **Tensor Ergonomics**: Kronecker product (`kron`), NumPy-style 2D broadcasting (`broadcast_add/sub/mul/div/zip`), axis reductions (`sum_axis`, `mean_axis`, `min_axis`, `max_axis`, `argmax_axis`), `reshape`, `vstack`, and `hstack`.

## Quick Start

```rust
use matrix::{Axis, Matrix, SMatrix, gemm_views, matmul_views};

fn main() -> matrix::Result<()> {
    // Dynamic matrices & high-performance GEMM
    let a = Matrix::from_rows(&[
        &[4.0f64, 2.0],
        &[2.0, 3.0],
    ])?;
    let b = Matrix::from_col_vec(vec![8.0, 7.0]);

    // Linear solvers & decompositions
    let x = a.solve(&b)?;                  // Blocked LU
    let chol = a.cholesky()?;              // Blocked Cholesky (SPD)
    let x_spd = chol.solve(&b)?;
    let eig = a.symmetric_eigen()?;        // A = V D V^T
    let svd = a.svd()?;                    // A = U Σ V^T

    // Zero-copy transpose view multiplication: A^T * A
    let ata = matmul_views(a.t(), a.as_view())?;

    // In-place GEMM: out = 2.0 * A * A + 1.0 * out
    let mut out = Matrix::eye(2);
    gemm_views(2.0, a.as_view(), a.as_view(), 1.0, out.as_view_mut())?;

    // Kronecker product, broadcasting, and axis reductions
    let k = a.kron(&Matrix::eye(2));
    let bias = Matrix::from_row_vec(vec![1.0, -1.0]);
    let shifted = a.broadcast_add(&bias)?;
    let col_sums = shifted.sum_axis(Axis::Rows);

    // Stack-allocated fixed-size matrix
    let s = SMatrix::from_array([[4.0f64, 7.0], [2.0, 6.0]]);
    let s_inv = s.try_inverse2()?;

    let _ = (x, x_spd, eig, svd, ata, k, col_sums, s_inv);
    Ok(())
}
```

## Benchmarks

Measured on **Apple M2 (`aarch64`, 8 threads)** with `cargo run --release --example bench` (zero external dependencies):

| Operation                                    |   Latency |                  Throughput |
| -------------------------------------------- | --------: | --------------------------: |
| `f32` GEMM `512×512`                         |  0.911 ms |          **294.63 GFLOP/s** |
| `f32` GEMM `1024×1024`                       |  5.468 ms |          **392.75 GFLOP/s** |
| `f32` GEMM `2048×2048`                       | 39.959 ms |          **429.94 GFLOP/s** |
| `f64` GEMM `128×128`                         |  0.033 ms |          **127.10 GFLOP/s** |
| `f64` GEMM `512×512`                         |  1.315 ms |          **204.15 GFLOP/s** |
| `f64` GEMM `1024×1024`                       | 10.125 ms |          **212.10 GFLOP/s** |
| `f64` GEMM `A.t() * B` `512×512` (zero-copy) |  1.323 ms |          **202.87 GFLOP/s** |
| `i32` GEMM `512×512`                         |  0.649 ms |          **413.56 GFLOP/s** |
| `Complex<f64>` GEMM `256×256`                |  2.770 ms |           **48.46 GFLOP/s** |
| `SMatrix<f64, 4, 4>` × 1,000,000             |  9.039 ms |           **14.16 GFLOP/s** |
| `f64` Kronecker `(64×64) ⊗ (64×64) → 4096²`  |  3.327 ms | **5.04 GFLOP/s** (~40 GB/s) |
| Blocked Cholesky `512×512` (`f64`)           |  3.750 ms |           **11.93 GFLOP/s** |
| Blocked LU `512×512` (`f64`)                 |  6.926 ms |           **12.92 GFLOP/s** |
| Householder QR `512×512` (`f64`)             | 18.113 ms |            **9.88 GFLOP/s** |
| Symmetric Eigen `256×256` (`f64`)            | 34.499 ms |                           — |
| SVD (Golub-Kahan) `256×256` (`f64`)          | 62.630 ms |                           — |

## Safety Philosophy (`unsafe` Ablation)

Every `unsafe` block in this crate is empirically justified via head-to-head benchmarks against best-effort safe Rust (`examples/unsafe_ablation.rs`):

- **Kept `unsafe` (proven speedup)**:
  - SIMD GEMM micro-kernels (`+45%` for `f32`, `3.0×` for `f64`, `+54%` for `i32`).
  - Bounds-asserted-upfront GEMM panel packing (`+26%` for `f32`).
  - SIMD `dot` product (`+19%` for `f32`).
  - Reusable scoped `ThreadPool` with dynamic tile stealing (`3.57×` at `128²`, `+12%` at `1024²` over `std::thread::scope`).
- **100% safe Rust (matched or beat `unsafe`)**:
  - Matrix storage uses standard `Vec<T>` (faster than custom 64-byte `std::alloc` buffers).
  - Elementwise operations (`add`, `sub`, `mul`, `scale`, `axpy`) use safe iterators/slices.
  - Cache-blocked `transpose` uses safe blocked loops.

## Development Commands

```bash
# Run unit, integration, and doc tests
cargo test
cargo test --release

# Run the GFLOP/s benchmark suite
cargo run --release --example bench

# Run the safe vs. unsafe empirical ablation benchmark
cargo run --release --example unsafe_ablation

# Build and open API documentation locally
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --open
```

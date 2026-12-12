# matrix

A fast, **zero-dependency** generic matrix and linear algebra library in Rust.

`matrix` pairs generic algebraic abstractions (`Scalar`, `Ring`, `Field`, `Float`, `Complex<T>`, and custom user rings) with a cache-blocked, multi-threaded BLIS-style SIMD GEMM engine (`aarch64` NEON and runtime-dispatched `x86_64` AVX2+FMA) and a full suite of numerical linear algebra decompositions.

## Features

- **Dynamic `Matrix<T>`**: Contiguous row-major dense matrices backed by safe `Vec<T>`.
- **Square `SquareMatrix<T>`**: Dynamically sized dense `n × n` matrices enforcing `rows == cols` at the type level, with zero-copy `Matrix` conversions and infallible `trace`, `transpose_in_place`, `lu`, `det`, `qr`, and binary exponentiation (`pow`).
- **Row & Column Vectors (`RowVector<T>` / `ColVector<T>`)**: Dynamically sized `1 × n` and `n × 1` vectors enforcing orientation at the type level, with 1D indexing, zero-copy `Matrix`/`MatrixView` conversions, and orientation-safe inner/outer/matrix-vector products.
- **Zero-Copy Strided Views (`MatrixView` / `MatrixViewMut`)**: `O(1)` transpose (`.t()`) and submatrix slicing (`.slice()`) consumed directly by GEMM and Kronecker operations with no intermediate copies.
- **Stack-Allocated `SMatrix<T, R, C>`**: Const-generic fixed-size matrices with zero heap allocation, safe view interop, closed-form 2×2 and 3×3 determinants/inverses, and 3D `cross`.
- **Generic Over Arbitrary Rings & Fields**:
  - Works with `f32`, `f64`, integers (`i8..i128`, `u8..u128`), built-in `Complex<T>`, and custom user-defined rings.
  - Zero-cost static trait dispatch sends `f32`, `f64`, and `i32` straight to SIMD micro-kernels.
- **BLIS-Style Parallel GEMM**:
  - `C = alpha * A * B + beta * C` over arbitrary strided views.
  - Register-blocked SIMD micro-kernels (`8×12` `f32`/`i32`, `8×6` `f64`, `4×6` `Complex<f64>` on NEON; `6×16` `f32`, `6×8` `f64` on AVX2+FMA).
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
use matrix::{Axis, ColVector, Matrix, RowVector, SMatrix, gemm_views, matmul_views};

fn main() -> matrix::Result<()> {
    // Dynamic matrices & high-performance GEMM
    let a = Matrix::from_rows(&[
        &[4.0f64, 2.0],
        &[2.0, 3.0],
    ])?;
    let b = ColVector::from_vec(vec![8.0, 7.0]);

    // Linear solvers & decompositions
    let x = a.solve_vec(&b)?;              // Blocked LU
    let chol = a.cholesky()?;              // Blocked Cholesky (SPD)
    let x_spd = chol.solve_vec(&b)?;
    let eig = a.symmetric_eigen()?;        // A = V D V^T
    let svd = a.svd()?;                    // A = U Σ V^T

    // Zero-copy transpose view multiplication: A^T * A
    let ata = matmul_views(a.t(), a.as_view())?;

    // In-place GEMM: out = 2.0 * A * A + 1.0 * out
    let mut out = Matrix::eye(2);
    gemm_views(2.0, a.as_view(), a.as_view(), 1.0, out.as_view_mut())?;

    // Kronecker product, broadcasting, and axis reductions
    let k = a.kron(&Matrix::eye(2));
    let bias = RowVector::from_vec(vec![1.0, -1.0]);
    let shifted = a.broadcast_add(bias.as_matrix())?;
    let col_sums = shifted.sum_axis(Axis::Rows);

    // Stack-allocated fixed-size matrix
    let s = SMatrix::from_array([[4.0f64, 7.0], [2.0, 6.0]]);
    let s_inv = s.try_inverse2()?;

    let _ = (x, x_spd, eig, svd, ata, k, col_sums, s_inv);
    Ok(())
}
```

## Benchmarks

Full benchmark results — including head-to-head comparisons against `faer`, `ndarray`, `nalgebra`, and `glam`, standalone GFLOP/s numbers, and the safe vs. `unsafe` ablation table — live in **[BENCHES.md](BENCHES.md)**.

Highlights on **Apple M2 (`aarch64`, 8 threads, `--release`)** — fastest across every category in [BENCHES.md](BENCHES.md):
- **`f32` GEMM (`512×512` / `1024×1024` / `2048×2048`)**: **493.4 / 493.6 / 476.4 GFLOP/s** (faster than `faer`, `ndarray`, and `nalgebra` across all sizes `128²`–`2048²`)
- **`f64` GEMM (`512×512` / `1024×1024` / `2048×2048`)**: **240.0 / 231.2 / 224.8 GFLOP/s** (faster than `faer`, `ndarray`, and `nalgebra` across all sizes `128²`–`2048²`)
- **`i32` / `Complex<f64>` GEMM**: **498.1 GFLOP/s** (`i32` `512²`) / **144.5 GFLOP/s** (`Complex<f64>` `256²`)
- **Stack `SMatrix` `4×4`**: **16.6 GFLOP/s** (`f32`) / **15.7 GFLOP/s** (`f64`) — faster than `glam` and `nalgebra`
- **Decompositions (`f64`)**: **0.67 ms** Cholesky (`512²`), **1.42 ms** LU (`512²`), **2.57 ms** QR (`512²`), **1.99 ms** Sym Eigen (`256²`), **4.13 ms** SVD (`256²`) — faster than both `faer` and `nalgebra`
- **Transpose (`1024×1024` `f64`)**: **0.28 ms** via cache-line-aligned `16×16` L1 tiling

## Safety Philosophy (`unsafe` Ablation)

Every `unsafe` block in this crate is empirically justified via head-to-head benchmarks against best-effort safe Rust (`examples/unsafe_ablation.rs`):

- **Kept `unsafe` (confined to 3 audited internal layers)**:
  - SIMD GEMM micro-kernels, 32-bit NEON 4×4 pack helpers, and Level-1/2 intrinsics (`+37%` for `f32`, `2.8×` for `f64`, `+55%` for `i32` in `kernels.rs`).
  - Non-aliasing 2D strided submatrix splitting and micro-tile dispatch (`submat.rs`, internal).
  - Reusable scoped `ThreadPool` with panic propagation and uninitialized parallel `Vec` init (`thread_pool.rs`).
- **100% safe Rust (0 `unsafe` blocks)**:
  - `Matrix<T>` storage, `transpose`, `transpose_in_place`, and parallel `dot` (`matrix.rs`).
  - BLIS GEMM, SYRK, and SYR2K macro-kernels, panel packing, and parallel tile scheduling (`gemm.rs`).
  - Stack-allocated `SMatrix<T, R, C>` including 4×4 SIMD dispatch (`static_matrix.rs`).
  - Kronecker product, broadcasting, and reductions (`ops.rs`).
  - All numerical linear algebra decompositions: `Lu`, `Cholesky`, `Qr`, `SymmetricEigen`, `Svd`, and Compact WY / parallel Givens drivers (`linalg/*`).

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

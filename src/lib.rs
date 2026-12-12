#![warn(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

//! High-performance, zero-dependency generic matrix and linear algebra library in Rust.
//!
//! `matrix` combines generic algebraic abstractions with cache-blocked, multi-threaded
//! SIMD compute kernels while keeping **zero external runtime dependencies**.
//!
//! # Key Features
//!
//! - **Dynamic [`Matrix<T>`]**: Contiguous row-major dense matrices backed by safe `Vec<T>`.
//! - **Square [`SquareMatrix<T>`]**: Dynamically sized dense `n × n` matrices enforcing `rows == cols`
//!   at the type level, with infallible [`SquareMatrix::trace`], [`SquareMatrix::transpose_in_place`],
//!   [`SquareMatrix::lu`], [`SquareMatrix::det`], [`SquareMatrix::qr`], and [`SquareMatrix::pow`].
//! - **Row & Column Vectors ([`RowVector<T>`], [`ColVector<T>`])**: Dynamically sized `1 × n` and
//!   `n × 1` vector types enforcing orientation at the type level, with 1D indexing, zero-copy
//!   [`Matrix<T>`] and [`MatrixView`] interop, and orientation-safe inner/outer/matrix-vector products.
//! - **Zero-Copy Strided Views ([`MatrixView`], [`MatrixViewMut`])**: `O(1)` transpose
//!   ([`Matrix::t`]) and submatrix slicing ([`Matrix::slice`]) directly consumable by GEMM
//!   and Kronecker operations without copying.
//! - **Stack-Allocated [`SMatrix<T, R, C>`]**: Compile-time fixed-size matrices with zero
//!   heap allocation, safe view interop, and closed-form 2×2 / 3×3 determinants and inverses.
//! - **Generic Algebraic Traits**: [`Scalar`], [`Ring`], [`SignedRing`], [`Field`],
//!   [`PivotNorm`], and [`Float`], plus built-in [`Complex<T>`]. Works with arbitrary
//!   user-defined rings while statically dispatching `f32`, `f64`, and `i32` to SIMD kernels.
//! - **BLIS-Style Parallel GEMM ([`gemm`])**: Cache-blocked `C = alpha * A * B + beta * C`
//!   with NEON (`aarch64`) and runtime-dispatched AVX2+FMA (`x86_64`) micro-kernels,
//!   reusable thread-local packing buffers, and dynamic tile stealing via [`ThreadPool`].
//! - **Linear Algebra Decompositions ([`linalg`])**:
//!   - Blocked partial-pivoted [`Lu`] (`PA = LU`, determinant, linear solve, inverse — works for reals and [`Complex`])
//!   - Blocked [`Cholesky`] (`A = L L^T` for symmetric positive definite matrices)
//!   - Householder [`Qr`] (`A = Q R` and linear least-squares solver)
//!   - [`SymmetricEigen`] (`A = V D V^T` via Householder tridiagonalization + implicit Wilkinson-shift QR)
//!   - Golub-Kahan-Reinsch [`Svd`] (`A = U Σ V^T`, numerical rank, condition number, and Moore-Penrose pseudoinverse)
//! - **Tensor Ergonomics ([`ops`])**: Kronecker product ([`Matrix::kron`]), NumPy-style 2D
//!   broadcasting, axis reductions ([`Axis`]), reshaping, and [`Matrix::vstack`] / [`Matrix::hstack`].
//!
//! # Quick Start
//!
//! ## Dynamic Matrices, Views, and GEMM
//!
//! ```
//! use matrix::{Matrix, gemm_views, matmul_views};
//!
//! let a = Matrix::from_rows(&[
//!     &[1.0f64, 2.0, 3.0],
//!     &[4.0, 5.0, 6.0],
//! ])?;
//! let b = Matrix::from_rows(&[
//!     &[7.0f64, 8.0],
//!     &[9.0, 10.0],
//!     &[11.0, 12.0],
//! ])?;
//!
//! // High-performance matrix multiplication
//! let c = a.matmul(&b)?;
//! assert_eq!(c[(0, 0)], 58.0);
//! assert_eq!(c[(1, 1)], 154.0);
//!
//! // Zero-copy transpose view multiplication: A^T * A
//! let ata = matmul_views(a.t(), a.as_view())?;
//! assert_eq!(ata.shape(), (3, 3));
//!
//! // In-place general matrix multiply: out = 2.0 * A * B + 1.0 * out
//! let mut out = Matrix::ones(2, 2);
//! gemm_views(2.0, a.as_view(), b.as_view(), 1.0, out.as_view_mut())?;
//! assert_eq!(out[(0, 0)], 117.0);
//! # Ok::<(), matrix::MatrixError>(())
//! ```
//!
//! ## Linear Solvers and Decompositions
//!
//! ```
//! use matrix::{ColVector, Matrix};
//!
//! let a = Matrix::from_rows(&[
//!     &[4.0f64, 2.0],
//!     &[2.0, 3.0],
//! ])?;
//! let rhs = ColVector::from_vec(vec![8.0, 7.0]);
//!
//! // Solve A x = rhs via LU or Cholesky (since A is SPD)
//! let x_lu = a.solve_vec(&rhs)?;
//! let x_chol = a.cholesky()?.solve_vec(&rhs)?;
//! assert!((x_lu[0] - 1.25).abs() < 1e-12);
//! assert!((x_chol[1] - 1.5).abs() < 1e-12);
//!
//! // Symmetric eigendecomposition & SVD
//! let eig = a.symmetric_eigen()?;
//! assert!(eig.eigenvalues[0] > 0.0);
//! let svd = a.svd()?;
//! assert_eq!(svd.rank(None), 2);
//! # Ok::<(), matrix::MatrixError>(())
//! ```
//!
//! ## Stack-Allocated Fixed-Size Matrices
//!
//! ```
//! use matrix::SMatrix;
//!
//! let m = SMatrix::from_array([
//!     [4.0f64, 7.0],
//!     [2.0, 6.0],
//! ]);
//! assert!((m.det2() - 10.0).abs() < 1e-12);
//! let inv = m.try_inverse2()?;
//! let id = m * inv;
//! assert!((id[(0, 0)] - 1.0).abs() < 1e-12);
//! assert!(id[(0, 1)].abs() < 1e-12);
//! # Ok::<(), matrix::MatrixError>(())
//! ```
//!
//! ## Kronecker Product, Broadcasting, and Reductions
//!
//! ```
//! use matrix::{Axis, Matrix, RowVector};
//!
//! let a = Matrix::from_rows(&[&[1.0f64, 2.0], &[3.0, 4.0]])?;
//! let b = Matrix::eye(2);
//! let k = a.kron(&b);
//! assert_eq!(k.shape(), (4, 4));
//!
//! let bias = RowVector::from_vec(vec![10.0, 20.0]);
//! let shifted = a.broadcast_add(bias.as_matrix())?;
//! assert_eq!(shifted.sum_axis(Axis::Rows).as_slice(), &[24.0, 46.0]);
//! # Ok::<(), matrix::MatrixError>(())
//! ```
//!
//! # Safety & Performance Philosophy
//!
//! Every `unsafe` block in this crate is isolated and justified by empirical A/B ablation
//! benchmarks (`examples/unsafe_ablation.rs`). Matrix storage (`Vec<T>`), stack matrices
//! ([`SMatrix`]), elementwise ops, cache-blocked transposes, GEMM/SYRK/SYR2K macro-kernels
//! and panel packing ([`gemm`]), and **all** numerical linear algebra algorithms ([`linalg`])
//! are implemented in **100% safe Rust**. `unsafe` is confined exclusively to four audited
//! internal layers:
//!
//! 1. Architecture-specific SIMD micro-kernels, 32-bit NEON 4×4 pack helpers, and Level-1/2
//!    primitives ([`kernels`]).
//! 2. Inline Apple Silicon AMX micro-kernels and 32-bit NEON panel packing (`amx`, internal,
//!    `aarch64-apple-darwin` only).
//! 3. Non-aliasing 2D strided submatrix splitting and micro-tile dispatch (`submat`, internal).
//! 4. Scoped reusable thread-pool dispatch and uninitialized parallel `Vec` initialization
//!    ([`thread_pool`], used by [`ops::kronecker_views`]).

#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub(crate) mod amx;
pub mod complex;
pub mod error;
pub mod gemm;
pub mod kernels;
pub mod linalg;
mod macros;
pub mod matrix;
pub mod ops;
pub mod square_matrix;
pub mod static_matrix;
pub(crate) mod submat;
pub mod thread_pool;
pub mod traits;
pub mod vector;
pub mod view;

pub use complex::*;
pub use error::{MatrixError, Result};
pub use gemm::{gemm_views, matmul_views};
pub use linalg::{Cholesky, Lu, Qr, Svd, SymmetricEigen};
#[doc(hidden)]
pub use macros::__macro_support;
pub use matrix::Matrix;
pub use ops::{Axis, broadcast_shape, kronecker_views};
pub use square_matrix::SquareMatrix;
pub use static_matrix::SMatrix;
pub use thread_pool::{ThreadPool, global_pool};
pub use traits::{Field, Float, PivotNorm, Ring, Scalar, SignedRing};
pub use vector::{ColVector, RowVector};
pub use view::{MatrixView, MatrixViewMut};

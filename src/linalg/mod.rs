//! Numerical linear algebra decompositions and solvers.
//!
//! | Decomposition | Factorization | Matrix Requirements | Highlights |
//! |---|---|---|---|
//! | [`Lu`] | `P A = L U` | Square (`PivotNorm`: `f32`, `f64`, `Complex`) | Blocked Level-3 GEMM updates, `det`, `solve`, `inverse` |
//! | [`Cholesky`] | `A = L L^T` | Symmetric positive definite (`Float`) | Blocked Level-3 GEMM updates, `solve`, `det`, `inverse` |
//! | [`Qr`] | `A = Q R` | Tall or square `m >= n` (`Float`) | Householder reflectors, `apply_qt`, least squares |
//! | [`SymmetricEigen`] | `A = V D V^T` | Real symmetric (`Float`) | Householder `TRED2` + implicit Wilkinson-shift `TQL2` |
//! | [`Svd`] | `A = U Σ V^T` | Arbitrary `m × n` (`Float`) | Golub-Kahan-Reinsch bidiagonal QR, `rank`, `cond`, `pinv` |

/// Blocked Cholesky decomposition (`A = L L^T`) for symmetric positive definite matrices.
pub mod cholesky;
/// Symmetric eigendecomposition (`A = V D V^T`) via Householder tridiagonalization and implicit QR.
pub mod eigen;
/// Blocked partial-pivoted LU decomposition (`P A = L U`) over any [`crate::PivotNorm`] field.
pub mod lu;
/// Householder QR decomposition (`A = Q R`) and linear least-squares solver.
pub mod qr;
/// Golub-Kahan-Reinsch thin Singular Value Decomposition (`A = U Σ V^T`) and pseudoinverse.
pub mod svd;

pub use cholesky::Cholesky;
pub use eigen::SymmetricEigen;
pub use lu::Lu;
pub use qr::Qr;
pub use svd::Svd;

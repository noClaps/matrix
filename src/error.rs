//! Error types and [`Result`] alias for matrix and linear algebra operations.

use std::fmt;

/// Errors returned by fallible matrix and linear algebra operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatrixError {
    /// Dimensions did not match what the operation required.
    DimensionMismatch {
        /// The expected `(rows, cols)` shape.
        expected: (usize, usize),
        /// The actual `(rows, cols)` shape provided.
        actual: (usize, usize),
    },
    /// Flat buffer length did not match `rows * cols` or required minimum length.
    InvalidLength {
        /// Expected element count.
        expected: usize,
        /// Actual element count provided.
        actual: usize,
    },
    /// Operation requires a square (`n × n`) matrix.
    NotSquare {
        /// Number of rows.
        rows: usize,
        /// Number of columns.
        cols: usize,
    },
    /// Element index or slice range lies outside matrix bounds.
    OutOfBounds {
        /// Out-of-bounds `(row, col)` coordinate or range endpoint.
        index: (usize, usize),
        /// Matrix `(rows, cols)` shape.
        shape: (usize, usize),
    },
    /// Two shapes cannot be broadcast together under 2D NumPy broadcasting rules.
    BroadcastIncompatible {
        /// Left-hand side `(rows, cols)` shape.
        lhs: (usize, usize),
        /// Right-hand side `(rows, cols)` shape.
        rhs: (usize, usize),
    },
    /// Matrix is singular (or numerically rank-deficient) for the requested operation.
    SingularMatrix,
    /// Matrix is not symmetric positive definite (required for [`crate::Cholesky`]).
    NotPositiveDefinite,
    /// Iterative numerical algorithm did not converge within the iteration budget.
    ConvergenceFailure,
    /// Operation requires at least as many rows as columns (`m >= n`).
    Underdetermined {
        /// Number of rows `m`.
        rows: usize,
        /// Number of columns `n`.
        cols: usize,
    },
    /// Invalid axis, empty reduction, or arithmetic overflow in dimensions/strides.
    InvalidArgument(&'static str),
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MatrixError::DimensionMismatch { expected, actual } => write!(
                f,
                "dimension mismatch: expected {}x{}, got {}x{}",
                expected.0, expected.1, actual.0, actual.1
            ),
            MatrixError::InvalidLength { expected, actual } => write!(
                f,
                "invalid buffer length: expected {}, got {}",
                expected, actual
            ),
            MatrixError::NotSquare { rows, cols } => {
                write!(f, "expected square matrix, got {}x{}", rows, cols)
            }
            MatrixError::OutOfBounds { index, shape } => write!(
                f,
                "index ({}, {}) out of bounds for {}x{} matrix",
                index.0, index.1, shape.0, shape.1
            ),
            MatrixError::BroadcastIncompatible { lhs, rhs } => write!(
                f,
                "shapes {}x{} and {}x{} are not broadcast-compatible",
                lhs.0, lhs.1, rhs.0, rhs.1
            ),
            MatrixError::SingularMatrix => write!(f, "matrix is singular"),
            MatrixError::NotPositiveDefinite => {
                write!(f, "matrix is not symmetric positive definite")
            }
            MatrixError::ConvergenceFailure => {
                write!(f, "iterative algorithm failed to converge")
            }
            MatrixError::Underdetermined { rows, cols } => write!(
                f,
                "expected rows >= cols, got {}x{}",
                rows, cols
            ),
            MatrixError::InvalidArgument(msg) => write!(f, "invalid argument: {}", msg),
        }
    }
}

impl std::error::Error for MatrixError {}

/// Convenience result alias for matrix operations.
pub type Result<T> = std::result::Result<T, MatrixError>;

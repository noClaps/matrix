//! Dynamically sized, row-major dense [`SquareMatrix<T>`] container that enforces `rows == cols`.
//!
//! [`SquareMatrix<T>`] wraps [`Matrix<T>`] with a type-level square invariant (`n × n`),
//! eliminating [`MatrixError::NotSquare`] from square-only operations such as [`SquareMatrix::trace`],
//! [`SquareMatrix::transpose_in_place`], [`SquareMatrix::lu`], [`SquareMatrix::det`],
//! [`SquareMatrix::qr`], and [`SquareMatrix::pow`], while delegating compute kernels directly
//! to the same zero-copy BLIS GEMM and linear algebra engines with zero overhead.
//!
//! # Example
//!
//! ```
//! use matrix::SquareMatrix;
//!
//! let a = SquareMatrix::from_rows(&[
//!     &[4.0f64, 2.0],
//!     &[2.0, 3.0],
//! ])?;
//!
//! assert_eq!(a.dim(), 2);
//! assert!((a.trace() - 7.0).abs() < 1e-12);
//! assert!((a.det() - 8.0).abs() < 1e-12);
//!
//! let a3 = a.pow(3);
//! let expected = &(&a * &a) * &a;
//! assert!((&a3 - &expected).norm_max() < 1e-12);
//!
//! let inv = a.inverse()?;
//! let id = a.matmul(&inv)?;
//! assert!((&id - &SquareMatrix::eye(2)).norm_max() < 1e-12);
//! # Ok::<(), matrix::MatrixError>(())
//! ```

use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Range, Sub, SubAssign,
};

use crate::error::{MatrixError, Result};
use crate::linalg::{Cholesky, Lu, Qr, Svd, SymmetricEigen};
use crate::matrix::Matrix;
use crate::static_matrix::SMatrix;
use crate::traits::{Field, Float, PivotNorm, Ring, Scalar, SignedRing};
use crate::view::{MatrixView, MatrixViewMut};

/// Dynamically sized, row-major dense square (`n × n`) matrix.
///
/// Enforces the invariant `rows == cols` at construction time and preserves it across all
/// operations. Conversions to and from [`Matrix<T>`] ([`Self::into_matrix`],
/// [`Self::try_from_matrix`], [`Self::as_matrix`]) are zero-copy.
#[derive(Clone, PartialEq)]
pub struct SquareMatrix<T> {
    inner: Matrix<T>,
}

impl<T> SquareMatrix<T> {
    #[inline]
    pub(crate) fn from_matrix_unchecked(inner: Matrix<T>) -> Self {
        debug_assert!(inner.is_square());
        Self { inner }
    }

    /// Converts a dynamic [`Matrix<T>`] into a [`SquareMatrix<T>`] without copying data.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `matrix.rows() != matrix.cols()`.
    #[inline]
    pub fn try_from_matrix(matrix: Matrix<T>) -> Result<Self> {
        if !matrix.is_square() {
            return Err(MatrixError::NotSquare {
                rows: matrix.rows(),
                cols: matrix.cols(),
            });
        }
        Ok(Self { inner: matrix })
    }

    /// Creates an `n × n` square matrix from a flat row-major `Vec<T>`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if `n * n` overflows `usize`, or
    /// [`MatrixError::InvalidLength`] if `data.len() != n * n`.
    #[inline]
    pub fn from_vec(n: usize, data: Vec<T>) -> Result<Self> {
        Ok(Self {
            inner: Matrix::from_vec(n, n, data)?,
        })
    }

    /// Returns the side dimension `n` of this `n × n` matrix.
    #[inline]
    #[must_use]
    pub fn dim(&self) -> usize {
        self.inner.rows()
    }

    /// Returns the number of rows `n`.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        self.inner.rows()
    }

    /// Returns the number of columns `n`.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.inner.cols()
    }

    /// Returns the `(n, n)` dimensions of the matrix.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    /// Returns the total number of elements (`n * n`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// Returns `true` if `dim() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns a contiguous row-major slice of all `n * n` elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.inner.as_slice()
    }

    /// Returns a mutable contiguous row-major slice of all `n * n` elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.inner.as_mut_slice()
    }

    /// Borrows the underlying [`Matrix<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn as_matrix(&self) -> &Matrix<T> {
        &self.inner
    }

    /// Consumes the square matrix and returns the underlying [`Matrix<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn into_matrix(self) -> Matrix<T> {
        self.inner
    }

    /// Consumes the square matrix and returns its backing row-major `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.inner.into_vec()
    }

    /// Returns row `r` as a contiguous slice of length `n`.
    ///
    /// # Panics
    /// Panics if `r >= self.dim()`.
    #[inline]
    #[must_use]
    pub fn row(&self, r: usize) -> &[T] {
        self.inner.row(r)
    }

    /// Returns row `r` as a mutable contiguous slice of length `n`.
    ///
    /// # Panics
    /// Panics if `r >= self.dim()`.
    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [T] {
        self.inner.row_mut(r)
    }

    /// Returns a reference to element `(r, c)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Option<&T> {
        self.inner.get(r, c)
    }

    /// Returns a mutable reference to element `(r, c)`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, r: usize, c: usize) -> Option<&mut T> {
        self.inner.get_mut(r, c)
    }

    /// Returns a zero-copy read-only [`MatrixView`] of the entire matrix.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> MatrixView<'_, T> {
        self.inner.as_view()
    }

    /// Returns a zero-copy mutable [`MatrixViewMut`] of the entire matrix.
    #[inline]
    pub fn as_view_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.inner.as_view_mut()
    }

    /// Zero-copy transpose view.
    #[inline]
    #[must_use]
    pub fn t(&self) -> MatrixView<'_, T> {
        self.inner.t()
    }

    /// Zero-copy mutable transpose view.
    #[inline]
    pub fn t_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.inner.t_mut()
    }

    /// Zero-copy submatrix slice view.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `rows` or `cols` exceeds `0..self.dim()`.
    #[inline]
    pub fn slice(&self, rows: Range<usize>, cols: Range<usize>) -> Result<MatrixView<'_, T>> {
        self.inner.slice(rows, cols)
    }

    /// Zero-copy mutable submatrix slice view.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `rows` or `cols` exceeds `0..self.dim()`.
    #[inline]
    pub fn slice_mut(
        &mut self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixViewMut<'_, T>> {
        self.inner.slice_mut(rows, cols)
    }

    /// Swaps two rows in place.
    ///
    /// # Panics
    /// Panics if `r1 >= self.dim()` or `r2 >= self.dim()`.
    #[inline]
    pub fn swap_rows(&mut self, r1: usize, r2: usize) {
        self.inner.swap_rows(r1, r2);
    }

    /// Swaps two columns in place.
    ///
    /// # Panics
    /// Panics if `c1 >= self.dim()` or `c2 >= self.dim()`.
    pub fn swap_cols(&mut self, c1: usize, c2: usize) {
        let n = self.dim();
        assert!(c1 < n && c2 < n);
        if c1 == c2 {
            return;
        }
        let data = self.inner.as_mut_slice();
        for r in 0..n {
            data.swap(r * n + c1, r * n + c2);
        }
    }
}

impl<T: Scalar> SquareMatrix<T> {
    /// Creates an `n × n` matrix initialized to `T::default()`.
    #[inline]
    #[must_use]
    pub fn zeros_shape(n: usize) -> Self {
        Self {
            inner: Matrix::zeros_shape(n, n),
        }
    }

    /// Creates an `n × n` matrix filled with `value`.
    #[inline]
    #[must_use]
    pub fn full(n: usize, value: T) -> Self {
        Self {
            inner: Matrix::full(n, n, value),
        }
    }

    /// Creates an `n × n` square matrix from a row-major slice.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if `n * n` overflows `usize`, or
    /// [`MatrixError::InvalidLength`] if `slice.len() != n * n`.
    #[inline]
    pub fn from_slice(n: usize, slice: &[T]) -> Result<Self> {
        Ok(Self {
            inner: Matrix::from_slice(n, n, slice)?,
        })
    }

    /// Creates a square matrix from a slice of equal-length row slices.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidLength`] if rows have inconsistent lengths, or
    /// [`MatrixError::NotSquare`] if the number of rows does not equal the row length.
    pub fn from_rows(rows_data: &[&[T]]) -> Result<Self> {
        let rows = rows_data.len();
        if rows == 0 {
            return Ok(Self::zeros_shape(0));
        }
        let cols = rows_data[0].len();
        for row in rows_data {
            if row.len() != cols {
                return Err(MatrixError::InvalidLength {
                    expected: cols,
                    actual: row.len(),
                });
            }
        }
        if rows != cols {
            return Err(MatrixError::NotSquare { rows, cols });
        }
        let mut data = Vec::with_capacity(rows * cols);
        for row in rows_data {
            data.extend_from_slice(row);
        }
        Ok(Self {
            inner: Matrix::from_vec_unchecked(rows, cols, data),
        })
    }

    /// Creates an `n × n` matrix by calling `f(row, col)` for every entry.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize, usize) -> T>(n: usize, f: F) -> Self {
        Self {
            inner: Matrix::from_fn(n, n, f),
        }
    }

    /// Converts a square stack-allocated [`SMatrix<T, N, N>`] into a [`SquareMatrix<T>`].
    #[inline]
    #[must_use]
    pub fn from_smatrix<const N: usize>(m: &SMatrix<T, N, N>) -> Self {
        Self {
            inner: m.to_matrix(),
        }
    }

    /// Attempts to convert this [`SquareMatrix<T>`] into a stack-allocated [`SMatrix<T, N, N>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != N`.
    #[inline]
    pub fn try_to_smatrix<const N: usize>(&self) -> Result<SMatrix<T, N, N>> {
        SMatrix::try_from_matrix(&self.inner)
    }

    /// Cache-blocked owned transpose, returning a new [`SquareMatrix<T>`].
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> Self {
        Self::from_matrix_unchecked(self.inner.transpose())
    }

    /// Transposes the square matrix in place with zero heap allocation using cache-blocked swaps.
    ///
    /// Unlike [`Matrix::transpose_in_place`], this method is infallible because `SquareMatrix`
    /// enforces `rows == cols`.
    #[inline]
    pub fn transpose_in_place(&mut self) {
        const BLOCK: usize = 32;
        let n = self.dim();
        let data = self.inner.as_mut_slice();
        let mut i0 = 0;
        while i0 < n {
            let i_end = (i0 + BLOCK).min(n);
            for i in i0..i_end {
                for j in (i + 1)..i_end {
                    data.swap(i * n + j, j * n + i);
                }
            }
            let mut j0 = i0 + BLOCK;
            while j0 < n {
                let j_end = (j0 + BLOCK).min(n);
                for i in i0..i_end {
                    for j in j0..j_end {
                        data.swap(i * n + j, j * n + i);
                    }
                }
                j0 += BLOCK;
            }
            i0 += BLOCK;
        }
    }

    /// Extracts the main diagonal as a `Vec<T>` of length `n`.
    #[inline]
    #[must_use]
    pub fn diag(&self) -> Vec<T> {
        self.inner.diag()
    }

    /// Returns `true` if `self[(r, c)] == self[(c, r)]` for all `r, c`.
    #[must_use]
    pub fn is_symmetric(&self) -> bool {
        let n = self.dim();
        let data = self.as_slice();
        for r in 0..n {
            for c in (r + 1)..n {
                if data[r * n + c] != data[c * n + r] {
                    return false;
                }
            }
        }
        true
    }

    /// Applies `f` to every element, returning a new [`SquareMatrix<U>`].
    #[inline]
    #[must_use]
    pub fn map<U: Scalar, F: FnMut(T) -> U>(&self, f: F) -> SquareMatrix<U> {
        SquareMatrix::from_matrix_unchecked(self.inner.map(f))
    }

    /// Applies `f` to every element in place.
    #[inline]
    pub fn map_in_place<F: FnMut(T) -> T>(&mut self, f: F) {
        self.inner.map_in_place(f);
    }

    /// Elementwise binary map over two equal-dimension square matrices.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != other.dim()`.
    #[inline]
    pub fn zip_with<U: Scalar, V: Scalar, F: FnMut(T, U) -> V>(
        &self,
        other: &SquareMatrix<U>,
        f: F,
    ) -> Result<SquareMatrix<V>> {
        Ok(SquareMatrix::from_matrix_unchecked(
            self.inner.zip_with(&other.inner, f)?,
        ))
    }

    /// Fills all entries with `val`.
    #[inline]
    pub fn fill(&mut self, val: T) {
        self.inner.fill(val);
    }
}

impl<T: Ring> SquareMatrix<T> {
    /// Creates an `n × n` zero matrix.
    #[inline]
    #[must_use]
    pub fn zeros(n: usize) -> Self {
        Self {
            inner: Matrix::zeros(n, n),
        }
    }

    /// Creates an `n × n` matrix of ones.
    #[inline]
    #[must_use]
    pub fn ones(n: usize) -> Self {
        Self {
            inner: Matrix::ones(n, n),
        }
    }

    /// Creates an `n × n` identity matrix.
    #[inline]
    #[must_use]
    pub fn eye(n: usize) -> Self {
        Self {
            inner: Matrix::eye(n),
        }
    }

    /// Creates an `n × n` diagonal matrix from the given diagonal entries.
    #[inline]
    #[must_use]
    pub fn from_diag(diag: &[T]) -> Self {
        Self {
            inner: Matrix::from_diag(diag),
        }
    }

    /// Returns `true` if every off-diagonal entry is zero.
    #[inline]
    #[must_use]
    pub fn is_diagonal(&self) -> bool {
        self.inner.is_diagonal()
    }

    /// Returns `true` if every entry strictly below the main diagonal is zero.
    #[must_use]
    pub fn is_upper_triangular(&self) -> bool {
        let n = self.dim();
        for r in 1..n {
            if !self.row(r)[..r].iter().all(Ring::is_zero) {
                return false;
            }
        }
        true
    }

    /// Returns `true` if every entry strictly above the main diagonal is zero.
    #[must_use]
    pub fn is_lower_triangular(&self) -> bool {
        let n = self.dim();
        for r in 0..n {
            if !self.row(r)[r + 1..].iter().all(Ring::is_zero) {
                return false;
            }
        }
        true
    }

    /// Returns the trace (sum of main diagonal entries).
    ///
    /// Unlike [`Matrix::trace`], this method is infallible because `SquareMatrix`
    /// enforces `rows == cols`.
    #[inline]
    #[must_use]
    pub fn trace(&self) -> T {
        let n = self.dim();
        if n == 0 {
            return T::zero();
        }
        let data = self.as_slice();
        let stride = n + 1;
        let mut s0 = T::zero();
        let mut s1 = T::zero();
        let mut s2 = T::zero();
        let mut s3 = T::zero();
        let mut s4 = T::zero();
        let mut s5 = T::zero();
        let mut s6 = T::zero();
        let mut s7 = T::zero();
        let chunks8 = data.chunks_exact(8 * stride);
        let rem8 = chunks8.remainder();
        for c in chunks8 {
            s0 += c[0];
            s1 += c[stride];
            s2 += c[2 * stride];
            s3 += c[3 * stride];
            s4 += c[4 * stride];
            s5 += c[5 * stride];
            s6 += c[6 * stride];
            s7 += c[7 * stride];
        }
        let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        let chunks1 = rem8.chunks_exact(stride);
        let rem1 = chunks1.remainder();
        for c in chunks1 {
            sum += c[0];
        }
        if let Some(&last) = rem1.first() {
            sum += last;
        }
        sum
    }

    /// Fallible elementwise addition.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != rhs.dim()`.
    #[inline]
    pub fn try_add(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.try_add(&rhs.inner)?))
    }

    /// Fallible elementwise subtraction.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != rhs.dim()`.
    #[inline]
    pub fn try_sub(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.try_sub(&rhs.inner)?))
    }

    /// Hadamard (elementwise) product.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != rhs.dim()`.
    #[inline]
    pub fn hadamard(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(
            self.inner.hadamard(&rhs.inner)?,
        ))
    }

    /// Scalar multiplication `alpha * self`.
    #[inline]
    #[must_use]
    pub fn scale(&self, alpha: T) -> Self {
        Self::from_matrix_unchecked(self.inner.scale(alpha))
    }

    /// In-place scalar multiplication `self *= alpha`.
    #[inline]
    pub fn scale_in_place(&mut self, alpha: T) {
        self.inner.scale_in_place(alpha);
    }

    /// In-place AXPY: `self += alpha * x`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != x.dim()`.
    #[inline]
    pub fn axpy(&mut self, alpha: T, x: &Self) -> Result<()> {
        self.inner.axpy(alpha, &x.inner)
    }

    /// Inner (Frobenius / dot) product of two equal-dimension square matrices.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != rhs.dim()`.
    #[inline]
    pub fn dot(&self, rhs: &Self) -> Result<T> {
        self.inner.dot(&rhs.inner)
    }

    /// High-performance matrix multiplication `self * rhs`, returning a [`SquareMatrix<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != rhs.dim()`.
    #[inline]
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.matmul(&rhs.inner)?))
    }

    /// Matrix-vector product `self * rhs` (`(n × n) * (n × 1) -> ColVector(n)`).
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != rhs.len()`.
    #[inline]
    pub fn mul_col(&self, rhs: &crate::ColVector<T>) -> Result<crate::ColVector<T>> {
        self.inner.mul_col(rhs)
    }

    /// High-performance matrix multiplication writing directly into pre-allocated `out`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self`, `rhs`, and `out` do not all share
    /// the same dimension.
    #[inline]
    pub fn matmul_into(&self, rhs: &Self, out: &mut Self) -> Result<()> {
        self.inner.matmul_into(&rhs.inner, &mut out.inner)
    }

    /// General matrix multiplication `self = alpha * a * b + beta * self`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `a`, `b`, and `self` dimensions are
    /// incompatible.
    #[inline]
    pub fn gemm_in_place(
        &mut self,
        alpha: T,
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        beta: T,
    ) -> Result<()> {
        self.inner.gemm_in_place(alpha, a, b, beta)
    }

    /// Raises `self` to the integer power `exp` via binary exponentiation (`O(log exp)` matmuls).
    ///
    /// Returns the identity matrix [`SquareMatrix::eye`] when `exp == 0`.
    #[must_use]
    pub fn pow(&self, mut exp: u32) -> Self {
        let n = self.dim();
        if exp == 0 {
            return Self::eye(n);
        }
        if exp == 1 {
            return self.clone();
        }
        let mut base = self.clone();
        let mut result = Self::zeros(n);
        let mut scratch = Self::zeros(n);
        let mut has_result = false;
        while exp > 0 {
            if exp & 1 == 1 {
                if has_result {
                    let _ = result.matmul_into(&base, &mut scratch);
                    std::mem::swap(&mut result, &mut scratch);
                } else {
                    result.as_mut_slice().copy_from_slice(base.as_slice());
                    has_result = true;
                }
            }
            exp >>= 1;
            if exp > 0 {
                let _ = base.matmul_into(&base, &mut scratch);
                std::mem::swap(&mut base, &mut scratch);
            }
        }
        result
    }

    /// Kronecker product `self ⊗ rhs` of size `(m * n) × (m * n)`, returning a [`SquareMatrix<T>`].
    #[inline]
    #[must_use]
    pub fn kron(&self, rhs: &Self) -> Self {
        Self::from_matrix_unchecked(self.inner.kron(&rhs.inner))
    }

    /// Sum of all entries.
    #[inline]
    #[must_use]
    pub fn sum(&self) -> T {
        self.inner.sum()
    }
}

impl<T: Field> SquareMatrix<T> {
    /// Elementwise division.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.dim() != rhs.dim()`.
    #[inline]
    pub fn elementwise_div(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(
            self.inner.elementwise_div(&rhs.inner)?,
        ))
    }
}

impl<T: PivotNorm> SquareMatrix<T> {
    /// Computes the LU decomposition with partial pivoting (`P * A = L * U`).
    ///
    /// Unlike [`Matrix::lu`], this method is infallible because `SquareMatrix` enforces
    /// `rows == cols`.
    #[inline]
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn lu(&self) -> Lu<T> {
        Lu::decompose(&self.inner).expect("SquareMatrix is always square")
    }

    #[cold]
    #[inline(never)]
    fn det_lu(&self) -> T {
        self.lu().det()
    }

    /// Computes the determinant (closed-form for `n <= 3`, LU decomposition otherwise).
    ///
    /// Unlike [`Matrix::det`], this method is infallible because `SquareMatrix` enforces
    /// `rows == cols`.
    #[inline]
    #[must_use]
    pub fn det(&self) -> T {
        let d = self.as_slice();
        match self.dim() {
            0 => T::one(),
            1 => d[0],
            2 => {
                if let [a0, a1, a2, a3, ..] = *d {
                    a0.mul_add(a3, -(a1 * a2))
                } else {
                    T::zero()
                }
            }
            3 => {
                if let [a0, a1, a2, a3, a4, a5, a6, a7, a8, ..] = *d {
                    let c0 = a4.mul_add(a8, -(a5 * a7));
                    let c1 = a3.mul_add(a8, -(a5 * a6));
                    let c2 = a3.mul_add(a7, -(a4 * a6));
                    a2.mul_add(c2, a0.mul_add(c0, -(a1 * c1)))
                } else {
                    T::zero()
                }
            }
            _ => self.det_lu(),
        }
    }

    /// Solves the linear system `self * X = b` via LU decomposition.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.rows() != self.dim()`, or
    /// [`MatrixError::SingularMatrix`] if `self` is singular.
    #[inline]
    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        self.lu().solve(b)
    }

    /// Solves the linear system `self * X = b` for a square right-hand side `b`,
    /// returning a [`SquareMatrix<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.dim() != self.dim()`, or
    /// [`MatrixError::SingularMatrix`] if `self` is singular.
    #[inline]
    pub fn solve_square(&self, b: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.lu().solve(&b.inner)?))
    }

    /// Solves the linear system `self * x = b` for a column vector `b`, returning a
    /// [`crate::ColVector<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.len() != self.dim()`, or
    /// [`MatrixError::SingularMatrix`] if `self` is singular.
    #[inline]
    pub fn solve_vec(&self, b: &crate::ColVector<T>) -> Result<crate::ColVector<T>> {
        self.lu().solve_vec(b)
    }

    /// Computes the matrix inverse `self^{-1}`, returning a [`SquareMatrix<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::SingularMatrix`] if `self` is singular.
    #[inline]
    pub fn inverse(&self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.lu().inverse()?))
    }
}

impl<T: Float> SquareMatrix<T> {
    /// Frobenius (L2) norm `sqrt(sum_ij a_ij^2)`.
    #[inline]
    #[must_use]
    pub fn norm_fro(&self) -> T {
        self.inner.norm_fro()
    }

    /// Alias for Frobenius / Euclidean L2 norm.
    #[inline]
    #[must_use]
    pub fn norm_l2(&self) -> T {
        self.inner.norm_l2()
    }

    /// Entrywise L1 norm `sum_ij |a_ij|`.
    #[inline]
    #[must_use]
    pub fn norm_l1(&self) -> T {
        self.inner.norm_l1()
    }

    /// Induced infinity norm (maximum absolute row sum) `max_i sum_j |a_ij|`.
    #[inline]
    #[must_use]
    pub fn norm_inf(&self) -> T {
        self.inner.norm_inf()
    }

    /// Maximum absolute entry `max_ij |a_ij|`.
    #[inline]
    #[must_use]
    pub fn norm_max(&self) -> T {
        self.inner.norm_max()
    }

    /// Mean of all entries.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the matrix is empty (`dim() == 0`).
    #[inline]
    pub fn mean(&self) -> Result<T> {
        self.inner.mean()
    }

    /// Returns `true` if `|self[(r, c)] - self[(c, r)]| <= tol` for all `r, c`.
    #[must_use]
    pub fn is_symmetric_approx(&self, tol: T) -> bool {
        let n = self.dim();
        let data = self.as_slice();
        for r in 0..n {
            for c in (r + 1)..n {
                if (data[r * n + c] - data[c * n + r]).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    /// Computes the Cholesky decomposition `A = L * L^T` for a symmetric positive definite matrix.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotPositiveDefinite`] if `self` is not symmetric positive definite.
    #[inline]
    pub fn cholesky(&self) -> Result<Cholesky<T>> {
        Cholesky::decompose(&self.inner)
    }

    /// Computes the Householder QR decomposition `A = Q * R`.
    ///
    /// Unlike [`Matrix::qr`], this method is infallible because `rows == cols` satisfies `m >= n`.
    #[inline]
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn qr(&self) -> Qr<T> {
        Qr::decompose(&self.inner).expect("SquareMatrix satisfies rows >= cols")
    }

    /// Computes the symmetric eigendecomposition `A = V * D * V^T` (reads lower triangle).
    ///
    /// # Errors
    /// Returns [`MatrixError::ConvergenceFailure`] if implicit QR fails to converge.
    #[inline]
    pub fn symmetric_eigen(&self) -> Result<SymmetricEigen<T>> {
        SymmetricEigen::decompose(&self.inner)
    }

    /// Computes the thin Singular Value Decomposition `A = U * Σ * V^T`.
    ///
    /// # Errors
    /// Returns [`MatrixError::ConvergenceFailure`] if bidiagonal QR fails to converge.
    #[inline]
    pub fn svd(&self) -> Result<Svd<T>> {
        Svd::decompose(&self.inner)
    }

    /// Computes the Moore-Penrose pseudoinverse `A^+` via SVD, returning a [`SquareMatrix<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::ConvergenceFailure`] if the underlying SVD does not converge.
    #[inline]
    pub fn pinv(&self, tol: Option<T>) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.pinv(tol)?))
    }
}

// ============================================================================
// Conversions
// ============================================================================

impl<T> AsRef<Matrix<T>> for SquareMatrix<T> {
    #[inline]
    fn as_ref(&self) -> &Matrix<T> {
        &self.inner
    }
}

impl<T> From<SquareMatrix<T>> for Matrix<T> {
    #[inline]
    fn from(m: SquareMatrix<T>) -> Self {
        m.inner
    }
}

impl<T> TryFrom<Matrix<T>> for SquareMatrix<T> {
    type Error = MatrixError;

    #[inline]
    fn try_from(matrix: Matrix<T>) -> Result<Self> {
        Self::try_from_matrix(matrix)
    }
}

impl<T: Scalar, const N: usize> From<SMatrix<T, N, N>> for SquareMatrix<T> {
    #[inline]
    fn from(m: SMatrix<T, N, N>) -> Self {
        Self::from_smatrix(&m)
    }
}

impl<T: Scalar, const N: usize> TryFrom<&SquareMatrix<T>> for SMatrix<T, N, N> {
    type Error = MatrixError;

    #[inline]
    fn try_from(m: &SquareMatrix<T>) -> Result<Self> {
        m.try_to_smatrix()
    }
}

// ============================================================================
// Indexing & Operator Overloading
// ============================================================================

impl<T> Index<(usize, usize)> for SquareMatrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, idx: (usize, usize)) -> &Self::Output {
        &self.inner[idx]
    }
}

impl<T> IndexMut<(usize, usize)> for SquareMatrix<T> {
    #[inline]
    fn index_mut(&mut self, idx: (usize, usize)) -> &mut Self::Output {
        &mut self.inner[idx]
    }
}

impl<T: Ring> Add<&SquareMatrix<T>> for &SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn add(self, rhs: &SquareMatrix<T>) -> SquareMatrix<T> {
        self.try_add(rhs)
            .expect("SquareMatrix::add dimension mismatch")
    }
}

impl<T: Ring> Add<SquareMatrix<T>> for SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn add(mut self, rhs: SquareMatrix<T>) -> SquareMatrix<T> {
        self += &rhs;
        self
    }
}

impl<T: Ring> AddAssign<&SquareMatrix<T>> for SquareMatrix<T> {
    fn add_assign(&mut self, rhs: &SquareMatrix<T>) {
        self.inner += &rhs.inner;
    }
}

impl<T: Ring> Sub<&SquareMatrix<T>> for &SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn sub(self, rhs: &SquareMatrix<T>) -> SquareMatrix<T> {
        self.try_sub(rhs)
            .expect("SquareMatrix::sub dimension mismatch")
    }
}

impl<T: Ring> Sub<SquareMatrix<T>> for SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn sub(mut self, rhs: SquareMatrix<T>) -> SquareMatrix<T> {
        self -= &rhs;
        self
    }
}

impl<T: Ring> SubAssign<&SquareMatrix<T>> for SquareMatrix<T> {
    fn sub_assign(&mut self, rhs: &SquareMatrix<T>) {
        self.inner -= &rhs.inner;
    }
}

impl<T: Ring> Mul<&SquareMatrix<T>> for &SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn mul(self, rhs: &SquareMatrix<T>) -> SquareMatrix<T> {
        self.matmul(rhs)
            .expect("SquareMatrix::mul dimension mismatch")
    }
}

impl<T: Ring> Mul<SquareMatrix<T>> for SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn mul(self, rhs: SquareMatrix<T>) -> SquareMatrix<T> {
        self.matmul(&rhs)
            .expect("SquareMatrix::mul dimension mismatch")
    }
}

impl<T: Ring> Mul<T> for &SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn mul(self, scalar: T) -> SquareMatrix<T> {
        self.scale(scalar)
    }
}

impl<T: Ring> Mul<T> for SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn mul(mut self, scalar: T) -> SquareMatrix<T> {
        self.scale_in_place(scalar);
        self
    }
}

impl<T: Ring> MulAssign<T> for SquareMatrix<T> {
    fn mul_assign(&mut self, scalar: T) {
        self.scale_in_place(scalar);
    }
}

macro_rules! impl_left_scalar_mul_square_matrix {
    ($($t:ty),* $(,)?) => {
        $(
            impl Mul<SquareMatrix<$t>> for $t {
                type Output = SquareMatrix<$t>;
                #[inline]
                fn mul(self, mut rhs: SquareMatrix<$t>) -> SquareMatrix<$t> {
                    rhs.scale_in_place(self);
                    rhs
                }
            }

            impl Mul<&SquareMatrix<$t>> for $t {
                type Output = SquareMatrix<$t>;
                #[inline]
                fn mul(self, rhs: &SquareMatrix<$t>) -> SquareMatrix<$t> {
                    rhs.scale(self)
                }
            }
        )*
    };
}

impl_left_scalar_mul_square_matrix!(
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    f32,
    f64,
    crate::complex::Complex<i8>,
    crate::complex::Complex<i16>,
    crate::complex::Complex<i32>,
    crate::complex::Complex<i64>,
    crate::complex::Complex<i128>,
    crate::complex::Complex<isize>,
    crate::complex::Complex<u8>,
    crate::complex::Complex<u16>,
    crate::complex::Complex<u32>,
    crate::complex::Complex<u64>,
    crate::complex::Complex<u128>,
    crate::complex::Complex<usize>,
    crate::complex::Complex<f32>,
    crate::complex::Complex<f64>,
);

impl<T: Field> Div<T> for &SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn div(self, scalar: T) -> SquareMatrix<T> {
        self.scale(scalar.inv())
    }
}

impl<T: Field> Div<T> for SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn div(mut self, scalar: T) -> SquareMatrix<T> {
        self.scale_in_place(scalar.inv());
        self
    }
}

impl<T: Field> DivAssign<T> for SquareMatrix<T> {
    fn div_assign(&mut self, scalar: T) {
        self.scale_in_place(scalar.inv());
    }
}

impl<T: SignedRing> Neg for &SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn neg(self) -> SquareMatrix<T> {
        self.map(|x| -x)
    }
}

impl<T: SignedRing> Neg for SquareMatrix<T> {
    type Output = SquareMatrix<T>;
    fn neg(mut self) -> SquareMatrix<T> {
        self.map_in_place(|x| -x);
        self
    }
}

impl<T: fmt::Debug> fmt::Debug for SquareMatrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = self.dim();
        writeln!(f, "SquareMatrix({n}x{n}) [")?;
        for r in 0..n {
            write!(f, "  [")?;
            for c in 0..n {
                if c > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{:?}", self[(r, c)])?;
            }
            writeln!(f, "]")?;
        }
        write!(f, "]")
    }
}

impl<T: fmt::Display> fmt::Display for SquareMatrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

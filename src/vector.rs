//! Dynamically sized dense [`RowVector<T>`] (`1 × n`) and [`ColVector<T>`] (`n × 1`) types.
//!
//! Both types wrap [`Matrix<T>`] with a type-level orientation invariant (`rows == 1` for
//! [`RowVector<T>`], `cols == 1` for [`ColVector<T>`]) and provide zero-copy conversions to and
//! from [`Matrix<T>`] and [`MatrixView`], 1D indexing (`v[i]`), and orientation-safe algebraic
//! products:
//!
//! - [`RowVector<T>`] `*` [`ColVector<T>`] → scalar `T` (inner product)
//! - [`ColVector<T>`] `*` [`RowVector<T>`] → [`Matrix<T>`] (outer product)
//! - [`Matrix<T>`] `*` [`ColVector<T>`] → [`ColVector<T>`] (matrix-vector product)
//! - [`SquareMatrix<T>`] `*` [`ColVector<T>`] → [`ColVector<T>`]
//! - [`RowVector<T>`] `*` [`Matrix<T>`] → [`RowVector<T>`] (vector-matrix product)
//! - [`RowVector<T>`] `*` [`SquareMatrix<T>`] → [`RowVector<T>`]
//!
//! # Example
//!
//! ```
//! use matrix::{ColVector, Matrix, RowVector};
//!
//! let row = RowVector::from_vec(vec![1.0f64, 2.0, 3.0]);
//! let col = ColVector::from_vec(vec![4.0f64, 5.0, 6.0]);
//!
//! // Inner product: (1×3) * (3×1) -> scalar
//! let inner: f64 = &row * &col;
//! assert_eq!(inner, 32.0);
//!
//! // Outer product: (3×1) * (1×3) -> 3×3 Matrix
//! let outer: Matrix<f64> = &col * &row;
//! assert_eq!(outer.shape(), (3, 3));
//! assert_eq!(outer[(1, 2)], 15.0);
//!
//! // Matrix-vector product: (2×3) * (3×1) -> ColVector(2)
//! let a = Matrix::from_rows(&[&[1.0, 0.0, 2.0], &[0.0, 3.0, -1.0]])?;
//! let y: ColVector<f64> = &a * &col;
//! assert_eq!(y.as_slice(), &[16.0, 9.0]);
//! # Ok::<(), matrix::MatrixError>(())
//! ```

use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Range, Sub, SubAssign,
};

use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::square_matrix::SquareMatrix;
use crate::static_matrix::SMatrix;
use crate::traits::{Field, Float, Ring, Scalar, SignedRing};
use crate::view::{MatrixView, MatrixViewMut};

/// Dynamically sized dense row vector (`1 × n`).
///
/// Enforces the invariant `rows == 1` at construction time and preserves it across all
/// operations. Conversions to and from [`Matrix<T>`] ([`Self::into_matrix`],
/// [`Self::try_from_matrix`], [`Self::as_matrix`]) and [`ColVector<T>`] ([`Self::into_col`])
/// are zero-copy.
#[derive(Clone, PartialEq)]
pub struct RowVector<T> {
    inner: Matrix<T>,
}

/// Dynamically sized dense column vector (`n × 1`).
///
/// Enforces the invariant `cols == 1` at construction time and preserves it across all
/// operations. Conversions to and from [`Matrix<T>`] ([`Self::into_matrix`],
/// [`Self::try_from_matrix`], [`Self::as_matrix`]) and [`RowVector<T>`] ([`Self::into_row`])
/// are zero-copy.
#[derive(Clone, PartialEq)]
pub struct ColVector<T> {
    inner: Matrix<T>,
}

// ============================================================================
// RowVector<T>
// ============================================================================

impl<T> RowVector<T> {
    #[inline]
    pub(crate) fn from_matrix_unchecked(inner: Matrix<T>) -> Self {
        debug_assert_eq!(inner.rows(), 1);
        Self { inner }
    }

    /// Creates a row vector (`1 × data.len()`) from a `Vec<T>` without copying.
    #[inline]
    #[must_use]
    pub fn from_vec(data: Vec<T>) -> Self {
        let len = data.len();
        Self {
            inner: Matrix::from_vec_unchecked(1, len, data),
        }
    }

    /// Converts a dynamic [`Matrix<T>`] into a [`RowVector<T>`] without copying data.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `matrix.rows() != 1`.
    #[inline]
    pub fn try_from_matrix(matrix: Matrix<T>) -> Result<Self> {
        if matrix.rows() != 1 {
            return Err(MatrixError::DimensionMismatch {
                expected: (1, matrix.cols()),
                actual: matrix.shape(),
            });
        }
        Ok(Self { inner: matrix })
    }

    /// Returns the number of elements `n` in this `1 × n` row vector.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.cols()
    }

    /// Returns the number of rows (always `1`).
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        1
    }

    /// Returns the number of columns `n`.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.inner.cols()
    }

    /// Returns the `(1, n)` dimensions of the row vector.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns a contiguous slice of all `n` elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.inner.as_slice()
    }

    /// Returns a mutable contiguous slice of all `n` elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.inner.as_mut_slice()
    }

    /// Borrows the underlying `1 × n` [`Matrix<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn as_matrix(&self) -> &Matrix<T> {
        &self.inner
    }

    /// Consumes the row vector and returns the underlying `1 × n` [`Matrix<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn into_matrix(self) -> Matrix<T> {
        self.inner
    }

    /// Consumes the row vector and returns its backing `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.inner.into_vec()
    }

    /// Consumes this row vector and reinterprets it as a [`ColVector<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn into_col(self) -> ColVector<T> {
        ColVector::from_vec(self.inner.into_vec())
    }

    /// Returns a reference to element `idx`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&T> {
        self.inner.as_slice().get(idx)
    }

    /// Returns a mutable reference to element `idx`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        self.inner.as_mut_slice().get_mut(idx)
    }

    /// Returns an iterator over the elements.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.inner.as_slice().iter()
    }

    /// Returns a mutable iterator over the elements.
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.inner.as_mut_slice().iter_mut()
    }

    /// Returns a zero-copy read-only [`MatrixView`] of shape `(1, n)`.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> MatrixView<'_, T> {
        self.inner.as_view()
    }

    /// Returns a zero-copy mutable [`MatrixViewMut`] of shape `(1, n)`.
    #[inline]
    pub fn as_view_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.inner.as_view_mut()
    }

    /// Zero-copy transpose view of shape `(n, 1)`.
    #[inline]
    #[must_use]
    pub fn t(&self) -> MatrixView<'_, T> {
        self.inner.t()
    }

    /// Zero-copy mutable transpose view of shape `(n, 1)`.
    #[inline]
    pub fn t_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.inner.t_mut()
    }

    /// Zero-copy subvector slice view of shape `(1, range.len())`.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `range` exceeds `0..self.len()`.
    #[inline]
    pub fn slice(&self, range: Range<usize>) -> Result<MatrixView<'_, T>> {
        self.inner.slice(0..1, range)
    }

    /// Zero-copy mutable subvector slice view of shape `(1, range.len())`.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `range` exceeds `0..self.len()`.
    #[inline]
    pub fn slice_mut(&mut self, range: Range<usize>) -> Result<MatrixViewMut<'_, T>> {
        self.inner.slice_mut(0..1, range)
    }

    /// Swaps elements `i` and `j` in place.
    ///
    /// # Panics
    /// Panics if `i >= self.len()` or `j >= self.len()`.
    #[inline]
    pub fn swap(&mut self, i: usize, j: usize) {
        self.inner.as_mut_slice().swap(i, j);
    }
}

impl<T: Scalar> RowVector<T> {
    /// Creates a row vector of length `len` initialized to `T::default()`.
    #[inline]
    #[must_use]
    pub fn zeros_shape(len: usize) -> Self {
        Self {
            inner: Matrix::zeros_shape(1, len),
        }
    }

    /// Creates a row vector of length `len` filled with `value`.
    #[inline]
    #[must_use]
    pub fn full(len: usize, value: T) -> Self {
        Self {
            inner: Matrix::full(1, len, value),
        }
    }

    /// Creates a row vector by copying elements from `slice`.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[T]) -> Self {
        Self::from_vec(slice.to_vec())
    }

    /// Creates a row vector of length `len` by calling `f(i)` for each index `0..len`.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize) -> T>(len: usize, mut f: F) -> Self {
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            data.push(f(i));
        }
        Self::from_vec(data)
    }

    /// Converts a stack-allocated row [`SMatrix<T, 1, N>`] into a [`RowVector<T>`].
    #[inline]
    #[must_use]
    pub fn from_smatrix<const N: usize>(m: &SMatrix<T, 1, N>) -> Self {
        Self::from_matrix_unchecked(m.to_matrix())
    }

    /// Attempts to convert this [`RowVector<T>`] into a stack-allocated [`SMatrix<T, 1, N>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != N`.
    #[inline]
    pub fn try_to_smatrix<const N: usize>(&self) -> Result<SMatrix<T, 1, N>> {
        SMatrix::try_from_matrix(&self.inner)
    }

    /// Owned transpose, returning a [`ColVector<T>`] with the same elements.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> ColVector<T> {
        ColVector::from_slice(self.as_slice())
    }

    /// Applies `f` to every element, returning a new [`RowVector<U>`].
    #[inline]
    #[must_use]
    pub fn map<U: Scalar, F: FnMut(T) -> U>(&self, f: F) -> RowVector<U> {
        RowVector::from_matrix_unchecked(self.inner.map(f))
    }

    /// Applies `f` to every element in place.
    #[inline]
    pub fn map_in_place<F: FnMut(T) -> T>(&mut self, f: F) {
        self.inner.map_in_place(f);
    }

    /// Elementwise binary map over two equal-length row vectors.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != other.len()`.
    #[inline]
    pub fn zip_with<U: Scalar, V: Scalar, F: FnMut(T, U) -> V>(
        &self,
        other: &RowVector<U>,
        f: F,
    ) -> Result<RowVector<V>> {
        Ok(RowVector::from_matrix_unchecked(
            self.inner.zip_with(&other.inner, f)?,
        ))
    }

    /// Fills all entries with `val`.
    #[inline]
    pub fn fill(&mut self, val: T) {
        self.inner.fill(val);
    }
}

impl<T: Ring> RowVector<T> {
    /// Creates a row vector of length `len` filled with zeros.
    #[inline]
    #[must_use]
    pub fn zeros(len: usize) -> Self {
        Self {
            inner: Matrix::zeros(1, len),
        }
    }

    /// Creates a row vector of length `len` filled with ones.
    #[inline]
    #[must_use]
    pub fn ones(len: usize) -> Self {
        Self {
            inner: Matrix::ones(1, len),
        }
    }

    /// Fallible elementwise addition.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn try_add(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.try_add(&rhs.inner)?))
    }

    /// Fallible elementwise subtraction.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn try_sub(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.try_sub(&rhs.inner)?))
    }

    /// Hadamard (elementwise) product.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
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
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != x.len()`.
    #[inline]
    pub fn axpy(&mut self, alpha: T, x: &Self) -> Result<()> {
        self.inner.axpy(alpha, &x.inner)
    }

    /// Dot (inner) product of two equal-length row vectors.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn dot(&self, rhs: &Self) -> Result<T> {
        self.inner.dot(&rhs.inner)
    }

    /// Inner product `self * rhs` (`(1 × n) * (n × 1) -> T`).
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn mul_col(&self, rhs: &ColVector<T>) -> Result<T> {
        if self.len() != rhs.len() {
            return Err(MatrixError::DimensionMismatch {
                expected: (self.len(), 1),
                actual: rhs.shape(),
            });
        }
        Ok(crate::matrix::dot_slices(self.as_slice(), rhs.as_slice()))
    }

    /// Vector-matrix product `self * rhs` (`(1 × m) * (m × n) -> RowVector(n)`).
    ///
    /// Uses a dedicated column-chunked 4-row fused SIMD AXPY kernel (parallelized across
    /// output column slabs for large matrices).
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.rows()`.
    pub fn mul_matrix(&self, rhs: &Matrix<T>) -> Result<Self> {
        let (rows, cols) = rhs.shape();
        if self.len() != rows {
            return Err(MatrixError::DimensionMismatch {
                expected: (self.len(), cols),
                actual: rhs.shape(),
            });
        }
        if rows == 0 || cols == 0 {
            return Ok(Self::zeros(cols));
        }

        let vec = self.as_slice();
        let mat = rhs.as_slice();
        let mut out = vec![T::zero(); cols];

        let pool = crate::thread_pool::global_pool();
        if !T::vecmat_single_threaded_fast(rows, cols)
            && rows * cols >= 65_536
            && rows >= 32
            && cols <= 4096
            && pool.num_threads() > 1
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            let n_workers = pool.num_threads().min(rows / 16).max(1);
            let rows_per_slab = (rows / (n_workers * 8)).clamp(16, 64).div_ceil(8) * 8;
            let n_slabs = rows.div_ceil(rows_per_slab);
            let next_slab = AtomicUsize::new(0);
            T::with_gemm_b_scratch(n_workers * cols, |partials| {
                pool.parallel_for_chunks_mut(partials, cols, |_wid, dst| {
                    let mut had_any = false;
                    loop {
                        let s = next_slab.fetch_add(1, Ordering::Relaxed);
                        if s >= n_slabs {
                            break;
                        }
                        let r_start = s * rows_per_slab;
                        let r_end = (r_start + rows_per_slab).min(rows);
                        T::vecmat_row_slab(
                            &vec[r_start..r_end],
                            &mat[r_start * cols..r_end * cols],
                            cols,
                            dst,
                            had_any,
                        );
                        had_any = true;
                    }
                    if !had_any {
                        dst.fill(T::zero());
                    }
                });
                let mut slabs = partials.chunks_exact(cols);
                if let Some(first) = slabs.next() {
                    out.copy_from_slice(first);
                    for slab in slabs {
                        let (oc, orem) = out.as_chunks_mut::<8>();
                        let (sc, srem) = slab.as_chunks::<8>();
                        for (o, s) in oc.iter_mut().zip(sc) {
                            for i in 0..8 {
                                o[i] += s[i];
                            }
                        }
                        for (o, &s) in orem.iter_mut().zip(srem) {
                            *o += s;
                        }
                    }
                }
            });
        } else {
            T::vecmat_row_slab(vec, mat, cols, &mut out, false);
        }

        Ok(Self::from_vec(out))
    }

    /// Vector-matrix product `self * rhs` with a [`SquareMatrix<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.dim()`.
    #[inline]
    pub fn mul_square(&self, rhs: &SquareMatrix<T>) -> Result<Self> {
        self.mul_matrix(rhs.as_matrix())
    }

    /// Kronecker product `self ⊗ rhs` of length `self.len() * rhs.len()`.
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

impl<T: Field> RowVector<T> {
    /// Elementwise division.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn elementwise_div(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(
            self.inner.elementwise_div(&rhs.inner)?,
        ))
    }
}

impl<T: Float> RowVector<T> {
    /// Euclidean L2 norm `sqrt(sum_i v_i^2)`.
    #[inline]
    #[must_use]
    pub fn norm_l2(&self) -> T {
        self.inner.norm_l2()
    }

    /// L1 norm `sum_i |v_i|`.
    #[inline]
    #[must_use]
    pub fn norm_l1(&self) -> T {
        self.inner.norm_l1()
    }

    /// L∞ (maximum absolute element) norm `max_i |v_i|`.
    #[inline]
    #[must_use]
    pub fn norm_inf(&self) -> T {
        self.inner.norm_max()
    }

    /// Maximum absolute element `max_i |v_i|`.
    #[inline]
    #[must_use]
    pub fn norm_max(&self) -> T {
        self.inner.norm_max()
    }

    /// Arithmetic mean of all entries.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the vector is empty.
    #[inline]
    pub fn mean(&self) -> Result<T> {
        self.inner.mean()
    }

    /// Returns a unit-length copy `self / self.norm_l2()`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if `self.norm_l2()` is zero.
    #[inline]
    pub fn normalize(&self) -> Result<Self> {
        let n = self.norm_l2();
        if n == T::zero() {
            return Err(MatrixError::InvalidArgument("cannot normalize zero vector"));
        }
        Ok(self.scale(n.inv()))
    }
}

// ============================================================================
// ColVector<T>
// ============================================================================

impl<T> ColVector<T> {
    #[inline]
    pub(crate) fn from_matrix_unchecked(inner: Matrix<T>) -> Self {
        debug_assert_eq!(inner.cols(), 1);
        Self { inner }
    }

    /// Creates a column vector (`data.len() × 1`) from a `Vec<T>` without copying.
    #[inline]
    #[must_use]
    pub fn from_vec(data: Vec<T>) -> Self {
        let len = data.len();
        Self {
            inner: Matrix::from_vec_unchecked(len, 1, data),
        }
    }

    /// Converts a dynamic [`Matrix<T>`] into a [`ColVector<T>`] without copying data.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `matrix.cols() != 1`.
    #[inline]
    pub fn try_from_matrix(matrix: Matrix<T>) -> Result<Self> {
        if matrix.cols() != 1 {
            return Err(MatrixError::DimensionMismatch {
                expected: (matrix.rows(), 1),
                actual: matrix.shape(),
            });
        }
        Ok(Self { inner: matrix })
    }

    /// Returns the number of elements `n` in this `n × 1` column vector.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.inner.rows()
    }

    /// Returns the number of rows `n`.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        self.inner.rows()
    }

    /// Returns the number of columns (always `1`).
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        1
    }

    /// Returns the `(n, 1)` dimensions of the column vector.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.inner.shape()
    }

    /// Returns `true` if `len() == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns a contiguous slice of all `n` elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.inner.as_slice()
    }

    /// Returns a mutable contiguous slice of all `n` elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.inner.as_mut_slice()
    }

    /// Borrows the underlying `n × 1` [`Matrix<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn as_matrix(&self) -> &Matrix<T> {
        &self.inner
    }

    /// Consumes the column vector and returns the underlying `n × 1` [`Matrix<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn into_matrix(self) -> Matrix<T> {
        self.inner
    }

    /// Consumes the column vector and returns its backing `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.inner.into_vec()
    }

    /// Consumes this column vector and reinterprets it as a [`RowVector<T>`] without copying.
    #[inline]
    #[must_use]
    pub fn into_row(self) -> RowVector<T> {
        RowVector::from_vec(self.inner.into_vec())
    }

    /// Returns a reference to element `idx`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<&T> {
        self.inner.as_slice().get(idx)
    }

    /// Returns a mutable reference to element `idx`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        self.inner.as_mut_slice().get_mut(idx)
    }

    /// Returns an iterator over the elements.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.inner.as_slice().iter()
    }

    /// Returns a mutable iterator over the elements.
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.inner.as_mut_slice().iter_mut()
    }

    /// Returns a zero-copy read-only [`MatrixView`] of shape `(n, 1)`.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> MatrixView<'_, T> {
        self.inner.as_view()
    }

    /// Returns a zero-copy mutable [`MatrixViewMut`] of shape `(n, 1)`.
    #[inline]
    pub fn as_view_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.inner.as_view_mut()
    }

    /// Zero-copy transpose view of shape `(1, n)`.
    #[inline]
    #[must_use]
    pub fn t(&self) -> MatrixView<'_, T> {
        self.inner.t()
    }

    /// Zero-copy mutable transpose view of shape `(1, n)`.
    #[inline]
    pub fn t_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.inner.t_mut()
    }

    /// Zero-copy subvector slice view of shape `(range.len(), 1)`.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `range` exceeds `0..self.len()`.
    #[inline]
    pub fn slice(&self, range: Range<usize>) -> Result<MatrixView<'_, T>> {
        self.inner.slice(range, 0..1)
    }

    /// Zero-copy mutable subvector slice view of shape `(range.len(), 1)`.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `range` exceeds `0..self.len()`.
    #[inline]
    pub fn slice_mut(&mut self, range: Range<usize>) -> Result<MatrixViewMut<'_, T>> {
        self.inner.slice_mut(range, 0..1)
    }

    /// Swaps elements `i` and `j` in place.
    ///
    /// # Panics
    /// Panics if `i >= self.len()` or `j >= self.len()`.
    #[inline]
    pub fn swap(&mut self, i: usize, j: usize) {
        self.inner.as_mut_slice().swap(i, j);
    }
}

impl<T: Scalar> ColVector<T> {
    /// Creates a column vector of length `len` initialized to `T::default()`.
    #[inline]
    #[must_use]
    pub fn zeros_shape(len: usize) -> Self {
        Self {
            inner: Matrix::zeros_shape(len, 1),
        }
    }

    /// Creates a column vector of length `len` filled with `value`.
    #[inline]
    #[must_use]
    pub fn full(len: usize, value: T) -> Self {
        Self {
            inner: Matrix::full(len, 1, value),
        }
    }

    /// Creates a column vector by copying elements from `slice`.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[T]) -> Self {
        Self::from_vec(slice.to_vec())
    }

    /// Creates a column vector of length `len` by calling `f(i)` for each index `0..len`.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize) -> T>(len: usize, mut f: F) -> Self {
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            data.push(f(i));
        }
        Self::from_vec(data)
    }

    /// Converts a stack-allocated column [`SMatrix<T, N, 1>`] into a [`ColVector<T>`].
    #[inline]
    #[must_use]
    pub fn from_smatrix<const N: usize>(m: &SMatrix<T, N, 1>) -> Self {
        Self::from_matrix_unchecked(m.to_matrix())
    }

    /// Attempts to convert this [`ColVector<T>`] into a stack-allocated [`SMatrix<T, N, 1>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != N`.
    #[inline]
    pub fn try_to_smatrix<const N: usize>(&self) -> Result<SMatrix<T, N, 1>> {
        SMatrix::try_from_matrix(&self.inner)
    }

    /// Owned transpose, returning a [`RowVector<T>`] with the same elements.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> RowVector<T> {
        RowVector::from_slice(self.as_slice())
    }

    /// Applies `f` to every element, returning a new [`ColVector<U>`].
    #[inline]
    #[must_use]
    pub fn map<U: Scalar, F: FnMut(T) -> U>(&self, f: F) -> ColVector<U> {
        ColVector::from_matrix_unchecked(self.inner.map(f))
    }

    /// Applies `f` to every element in place.
    #[inline]
    pub fn map_in_place<F: FnMut(T) -> T>(&mut self, f: F) {
        self.inner.map_in_place(f);
    }

    /// Elementwise binary map over two equal-length column vectors.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != other.len()`.
    #[inline]
    pub fn zip_with<U: Scalar, V: Scalar, F: FnMut(T, U) -> V>(
        &self,
        other: &ColVector<U>,
        f: F,
    ) -> Result<ColVector<V>> {
        Ok(ColVector::from_matrix_unchecked(
            self.inner.zip_with(&other.inner, f)?,
        ))
    }

    /// Fills all entries with `val`.
    #[inline]
    pub fn fill(&mut self, val: T) {
        self.inner.fill(val);
    }
}

impl<T: Ring> ColVector<T> {
    /// Creates a column vector of length `len` filled with zeros.
    #[inline]
    #[must_use]
    pub fn zeros(len: usize) -> Self {
        Self {
            inner: Matrix::zeros(len, 1),
        }
    }

    /// Creates a column vector of length `len` filled with ones.
    #[inline]
    #[must_use]
    pub fn ones(len: usize) -> Self {
        Self {
            inner: Matrix::ones(len, 1),
        }
    }

    /// Fallible elementwise addition.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn try_add(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.try_add(&rhs.inner)?))
    }

    /// Fallible elementwise subtraction.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn try_sub(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(self.inner.try_sub(&rhs.inner)?))
    }

    /// Hadamard (elementwise) product.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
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
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != x.len()`.
    #[inline]
    pub fn axpy(&mut self, alpha: T, x: &Self) -> Result<()> {
        self.inner.axpy(alpha, &x.inner)
    }

    /// Dot (inner) product of two equal-length column vectors.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn dot(&self, rhs: &Self) -> Result<T> {
        self.inner.dot(&rhs.inner)
    }

    /// Outer product `self * rhs` (`(m × 1) * (1 × n) -> Matrix(m × n)`).
    #[inline]
    #[must_use]
    pub fn outer(&self, rhs: &RowVector<T>) -> Matrix<T> {
        Matrix::outer(self.as_slice(), rhs.as_slice())
    }

    /// Kronecker product `self ⊗ rhs` of length `self.len() * rhs.len()`.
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

impl<T: Field> ColVector<T> {
    /// Elementwise division.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.len() != rhs.len()`.
    #[inline]
    pub fn elementwise_div(&self, rhs: &Self) -> Result<Self> {
        Ok(Self::from_matrix_unchecked(
            self.inner.elementwise_div(&rhs.inner)?,
        ))
    }
}

impl<T: Float> ColVector<T> {
    /// Euclidean L2 norm `sqrt(sum_i v_i^2)`.
    #[inline]
    #[must_use]
    pub fn norm_l2(&self) -> T {
        self.inner.norm_l2()
    }

    /// L1 norm `sum_i |v_i|`.
    #[inline]
    #[must_use]
    pub fn norm_l1(&self) -> T {
        self.inner.norm_l1()
    }

    /// L∞ (maximum absolute element) norm `max_i |v_i|`.
    #[inline]
    #[must_use]
    pub fn norm_inf(&self) -> T {
        self.inner.norm_max()
    }

    /// Maximum absolute element `max_i |v_i|`.
    #[inline]
    #[must_use]
    pub fn norm_max(&self) -> T {
        self.inner.norm_max()
    }

    /// Arithmetic mean of all entries.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the vector is empty.
    #[inline]
    pub fn mean(&self) -> Result<T> {
        self.inner.mean()
    }

    /// Returns a unit-length copy `self / self.norm_l2()`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if `self.norm_l2()` is zero.
    #[inline]
    pub fn normalize(&self) -> Result<Self> {
        let n = self.norm_l2();
        if n == T::zero() {
            return Err(MatrixError::InvalidArgument("cannot normalize zero vector"));
        }
        Ok(self.scale(n.inv()))
    }
}

// ============================================================================
// Conversions & Iterators
// ============================================================================

macro_rules! impl_vector_common_traits {
    ($vec_ty:ident) => {
        impl<T> AsRef<Matrix<T>> for $vec_ty<T> {
            #[inline]
            fn as_ref(&self) -> &Matrix<T> {
                &self.inner
            }
        }

        impl<T> AsRef<[T]> for $vec_ty<T> {
            #[inline]
            fn as_ref(&self) -> &[T] {
                self.as_slice()
            }
        }

        impl<T> AsMut<[T]> for $vec_ty<T> {
            #[inline]
            fn as_mut(&mut self) -> &mut [T] {
                self.as_mut_slice()
            }
        }

        impl<T> From<Vec<T>> for $vec_ty<T> {
            #[inline]
            fn from(data: Vec<T>) -> Self {
                Self::from_vec(data)
            }
        }

        impl<T> From<$vec_ty<T>> for Vec<T> {
            #[inline]
            fn from(v: $vec_ty<T>) -> Self {
                v.into_vec()
            }
        }

        impl<T> From<$vec_ty<T>> for Matrix<T> {
            #[inline]
            fn from(v: $vec_ty<T>) -> Self {
                v.inner
            }
        }

        impl<T> TryFrom<Matrix<T>> for $vec_ty<T> {
            type Error = MatrixError;

            #[inline]
            fn try_from(matrix: Matrix<T>) -> Result<Self> {
                Self::try_from_matrix(matrix)
            }
        }

        impl<T> FromIterator<T> for $vec_ty<T> {
            #[inline]
            fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
                Self::from_vec(iter.into_iter().collect())
            }
        }

        impl<T> IntoIterator for $vec_ty<T> {
            type Item = T;
            type IntoIter = std::vec::IntoIter<T>;

            #[inline]
            fn into_iter(self) -> Self::IntoIter {
                self.into_vec().into_iter()
            }
        }

        impl<'a, T> IntoIterator for &'a $vec_ty<T> {
            type Item = &'a T;
            type IntoIter = std::slice::Iter<'a, T>;

            #[inline]
            fn into_iter(self) -> Self::IntoIter {
                self.iter()
            }
        }

        impl<'a, T> IntoIterator for &'a mut $vec_ty<T> {
            type Item = &'a mut T;
            type IntoIter = std::slice::IterMut<'a, T>;

            #[inline]
            fn into_iter(self) -> Self::IntoIter {
                self.iter_mut()
            }
        }

        impl<T> Index<usize> for $vec_ty<T> {
            type Output = T;

            #[inline]
            fn index(&self, idx: usize) -> &Self::Output {
                &self.as_slice()[idx]
            }
        }

        impl<T> IndexMut<usize> for $vec_ty<T> {
            #[inline]
            fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
                &mut self.as_mut_slice()[idx]
            }
        }

        impl<T: Ring> Add<&$vec_ty<T>> for &$vec_ty<T> {
            type Output = $vec_ty<T>;

            fn add(self, rhs: &$vec_ty<T>) -> $vec_ty<T> {
                self.try_add(rhs)
                    .expect(concat!(stringify!($vec_ty), "::add dimension mismatch"))
            }
        }

        impl<T: Ring> Add<$vec_ty<T>> for $vec_ty<T> {
            type Output = $vec_ty<T>;

            fn add(mut self, rhs: $vec_ty<T>) -> $vec_ty<T> {
                self += &rhs;
                self
            }
        }

        impl<T: Ring> AddAssign<&$vec_ty<T>> for $vec_ty<T> {
            fn add_assign(&mut self, rhs: &$vec_ty<T>) {
                self.inner += &rhs.inner;
            }
        }

        impl<T: Ring> Sub<&$vec_ty<T>> for &$vec_ty<T> {
            type Output = $vec_ty<T>;

            fn sub(self, rhs: &$vec_ty<T>) -> $vec_ty<T> {
                self.try_sub(rhs)
                    .expect(concat!(stringify!($vec_ty), "::sub dimension mismatch"))
            }
        }

        impl<T: Ring> Sub<$vec_ty<T>> for $vec_ty<T> {
            type Output = $vec_ty<T>;

            fn sub(mut self, rhs: $vec_ty<T>) -> $vec_ty<T> {
                self -= &rhs;
                self
            }
        }

        impl<T: Ring> SubAssign<&$vec_ty<T>> for $vec_ty<T> {
            fn sub_assign(&mut self, rhs: &$vec_ty<T>) {
                self.inner -= &rhs.inner;
            }
        }

        impl<T: Ring> Mul<T> for &$vec_ty<T> {
            type Output = $vec_ty<T>;

            fn mul(self, scalar: T) -> $vec_ty<T> {
                self.scale(scalar)
            }
        }

        impl<T: Ring> Mul<T> for $vec_ty<T> {
            type Output = $vec_ty<T>;

            fn mul(mut self, scalar: T) -> $vec_ty<T> {
                self.scale_in_place(scalar);
                self
            }
        }

        impl<T: Ring> MulAssign<T> for $vec_ty<T> {
            fn mul_assign(&mut self, scalar: T) {
                self.scale_in_place(scalar);
            }
        }

        impl<T: Field> Div<T> for &$vec_ty<T> {
            type Output = $vec_ty<T>;

            fn div(self, scalar: T) -> $vec_ty<T> {
                self.scale(scalar.inv())
            }
        }

        impl<T: Field> Div<T> for $vec_ty<T> {
            type Output = $vec_ty<T>;

            fn div(mut self, scalar: T) -> $vec_ty<T> {
                self.scale_in_place(scalar.inv());
                self
            }
        }

        impl<T: Field> DivAssign<T> for $vec_ty<T> {
            fn div_assign(&mut self, scalar: T) {
                self.scale_in_place(scalar.inv());
            }
        }

        impl<T: SignedRing> Neg for &$vec_ty<T> {
            type Output = $vec_ty<T>;

            fn neg(self) -> $vec_ty<T> {
                self.map(|x| -x)
            }
        }

        impl<T: SignedRing> Neg for $vec_ty<T> {
            type Output = $vec_ty<T>;

            fn neg(mut self) -> $vec_ty<T> {
                self.map_in_place(|x| -x);
                self
            }
        }

        impl<T: fmt::Debug> fmt::Debug for $vec_ty<T> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "{}({}) {:?}",
                    stringify!($vec_ty),
                    self.len(),
                    self.as_slice()
                )
            }
        }

        impl<T: fmt::Display> fmt::Display for $vec_ty<T> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.inner, f)
            }
        }
    };
}

impl_vector_common_traits!(RowVector);
impl_vector_common_traits!(ColVector);

impl<T: Scalar, const N: usize> From<SMatrix<T, 1, N>> for RowVector<T> {
    #[inline]
    fn from(m: SMatrix<T, 1, N>) -> Self {
        Self::from_smatrix(&m)
    }
}

impl<T: Scalar, const N: usize> TryFrom<&RowVector<T>> for SMatrix<T, 1, N> {
    type Error = MatrixError;

    #[inline]
    fn try_from(v: &RowVector<T>) -> Result<Self> {
        v.try_to_smatrix()
    }
}

impl<T: Scalar, const N: usize> From<SMatrix<T, N, 1>> for ColVector<T> {
    #[inline]
    fn from(m: SMatrix<T, N, 1>) -> Self {
        Self::from_smatrix(&m)
    }
}

impl<T: Scalar, const N: usize> TryFrom<&ColVector<T>> for SMatrix<T, N, 1> {
    type Error = MatrixError;

    #[inline]
    fn try_from(v: &ColVector<T>) -> Result<Self> {
        v.try_to_smatrix()
    }
}

// ============================================================================
// Left Scalar Multiplication
// ============================================================================

macro_rules! impl_left_scalar_mul_vector {
    ($vec_ty:ident; $($t:ty),* $(,)?) => {
        $(
            impl Mul<$vec_ty<$t>> for $t {
                type Output = $vec_ty<$t>;

                #[inline]
                fn mul(self, mut rhs: $vec_ty<$t>) -> $vec_ty<$t> {
                    rhs.scale_in_place(self);
                    rhs
                }
            }

            impl Mul<&$vec_ty<$t>> for $t {
                type Output = $vec_ty<$t>;

                #[inline]
                fn mul(self, rhs: &$vec_ty<$t>) -> $vec_ty<$t> {
                    rhs.scale(self)
                }
            }
        )*
    };
}

impl_left_scalar_mul_vector!(
    RowVector;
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

impl_left_scalar_mul_vector!(
    ColVector;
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

// ============================================================================
// Cross-Type Algebraic Multiplication
// ============================================================================

/// Inner product: `RowVector * ColVector -> T`.
impl<T: Ring> Mul<&ColVector<T>> for &RowVector<T> {
    type Output = T;

    fn mul(self, rhs: &ColVector<T>) -> T {
        self.mul_col(rhs)
            .expect("RowVector::mul(ColVector) dimension mismatch")
    }
}

/// Inner product: `RowVector * ColVector -> T`.
impl<T: Ring> Mul<ColVector<T>> for RowVector<T> {
    type Output = T;

    fn mul(self, rhs: ColVector<T>) -> T {
        self.mul_col(&rhs)
            .expect("RowVector::mul(ColVector) dimension mismatch")
    }
}

/// Outer product: `ColVector * RowVector -> Matrix`.
impl<T: Ring> Mul<&RowVector<T>> for &ColVector<T> {
    type Output = Matrix<T>;

    fn mul(self, rhs: &RowVector<T>) -> Matrix<T> {
        self.outer(rhs)
    }
}

/// Outer product: `ColVector * RowVector -> Matrix`.
impl<T: Ring> Mul<RowVector<T>> for ColVector<T> {
    type Output = Matrix<T>;

    fn mul(self, rhs: RowVector<T>) -> Matrix<T> {
        self.outer(&rhs)
    }
}

/// Vector-matrix product: `RowVector * Matrix -> RowVector`.
impl<T: Ring> Mul<&Matrix<T>> for &RowVector<T> {
    type Output = RowVector<T>;

    fn mul(self, rhs: &Matrix<T>) -> RowVector<T> {
        self.mul_matrix(rhs)
            .expect("RowVector::mul(Matrix) dimension mismatch")
    }
}

/// Vector-matrix product: `RowVector * Matrix -> RowVector`.
impl<T: Ring> Mul<Matrix<T>> for RowVector<T> {
    type Output = RowVector<T>;

    fn mul(self, rhs: Matrix<T>) -> RowVector<T> {
        self.mul_matrix(&rhs)
            .expect("RowVector::mul(Matrix) dimension mismatch")
    }
}

/// Vector-matrix product: `RowVector * SquareMatrix -> RowVector`.
impl<T: Ring> Mul<&SquareMatrix<T>> for &RowVector<T> {
    type Output = RowVector<T>;

    fn mul(self, rhs: &SquareMatrix<T>) -> RowVector<T> {
        self.mul_square(rhs)
            .expect("RowVector::mul(SquareMatrix) dimension mismatch")
    }
}

/// Vector-matrix product: `RowVector * SquareMatrix -> RowVector`.
impl<T: Ring> Mul<SquareMatrix<T>> for RowVector<T> {
    type Output = RowVector<T>;

    fn mul(self, rhs: SquareMatrix<T>) -> RowVector<T> {
        self.mul_square(&rhs)
            .expect("RowVector::mul(SquareMatrix) dimension mismatch")
    }
}

/// Matrix-vector product: `Matrix * ColVector -> ColVector`.
impl<T: Ring> Mul<&ColVector<T>> for &Matrix<T> {
    type Output = ColVector<T>;

    fn mul(self, rhs: &ColVector<T>) -> ColVector<T> {
        self.mul_col(rhs)
            .expect("Matrix::mul(ColVector) dimension mismatch")
    }
}

/// Matrix-vector product: `Matrix * ColVector -> ColVector`.
impl<T: Ring> Mul<ColVector<T>> for Matrix<T> {
    type Output = ColVector<T>;

    fn mul(self, rhs: ColVector<T>) -> ColVector<T> {
        self.mul_col(&rhs)
            .expect("Matrix::mul(ColVector) dimension mismatch")
    }
}

/// Matrix-vector product: `SquareMatrix * ColVector -> ColVector`.
impl<T: Ring> Mul<&ColVector<T>> for &SquareMatrix<T> {
    type Output = ColVector<T>;

    fn mul(self, rhs: &ColVector<T>) -> ColVector<T> {
        self.mul_col(rhs)
            .expect("SquareMatrix::mul(ColVector) dimension mismatch")
    }
}

/// Matrix-vector product: `SquareMatrix * ColVector -> ColVector`.
impl<T: Ring> Mul<ColVector<T>> for SquareMatrix<T> {
    type Output = ColVector<T>;

    fn mul(self, rhs: ColVector<T>) -> ColVector<T> {
        self.mul_col(&rhs)
            .expect("SquareMatrix::mul(ColVector) dimension mismatch")
    }
}

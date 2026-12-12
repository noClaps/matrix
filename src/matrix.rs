//! Dynamically sized, row-major dense [`Matrix<T>`] container and core operations.

use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Range, Sub, SubAssign,
};

use crate::error::{MatrixError, Result};
use crate::traits::{Field, Float, Ring, Scalar, SignedRing};
use crate::view::{MatrixView, MatrixViewMut};

/// Dynamically sized, row-major dense matrix backed by a standard contiguous `Vec<T>`.
///
/// Empirical benchmarks confirmed that standard `Vec<T>` matches or beats custom
/// 64-byte aligned heap buffers on modern CPUs, so storage is 100% safe Rust.
#[derive(Clone, PartialEq)]
pub struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T> Matrix<T> {
    #[inline]
    pub(crate) fn from_vec_unchecked(rows: usize, cols: usize, data: Vec<T>) -> Self {
        debug_assert_eq!(rows * cols, data.len());
        Self { rows, cols, data }
    }

    /// Creates a matrix from a flat row-major `Vec<T>`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] on dimension overflow or
    /// [`MatrixError::InvalidLength`] if `data.len() != rows * cols`.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or(MatrixError::InvalidArgument("matrix dimensions overflow"))?;
        if data.len() != expected {
            return Err(MatrixError::InvalidLength {
                expected,
                actual: data.len(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns the number of rows `m`.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns `n`.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the `(rows, cols)` dimensions of the matrix.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Returns the total number of elements (`rows * cols`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if `rows == 0 || cols == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns `true` if `rows == cols`.
    #[inline]
    #[must_use]
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Returns `true` if `rows == 1`.
    #[inline]
    #[must_use]
    pub fn is_row_vector(&self) -> bool {
        self.rows == 1
    }

    /// Returns `true` if `cols == 1`.
    #[inline]
    #[must_use]
    pub fn is_col_vector(&self) -> bool {
        self.cols == 1
    }

    /// Consumes this matrix and converts it into a [`crate::SquareMatrix<T>`] without copying.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `self.rows() != self.cols()`.
    #[inline]
    pub fn into_square(self) -> Result<crate::SquareMatrix<T>> {
        crate::SquareMatrix::try_from_matrix(self)
    }

    /// Consumes this matrix and converts it into a [`crate::RowVector<T>`] without copying.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.rows() != 1`.
    #[inline]
    pub fn into_row_vector(self) -> Result<crate::RowVector<T>> {
        crate::RowVector::try_from_matrix(self)
    }

    /// Consumes this matrix and converts it into a [`crate::ColVector<T>`] without copying.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.cols() != 1`.
    #[inline]
    pub fn into_col_vector(self) -> Result<crate::ColVector<T>> {
        crate::ColVector::try_from_matrix(self)
    }

    /// Returns a contiguous row-major slice of all matrix elements.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Returns a mutable contiguous row-major slice of all matrix elements.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Consumes the matrix and returns its backing row-major `Vec<T>`.
    #[inline]
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// Returns row `r` as a contiguous slice of length `cols`.
    ///
    /// # Panics
    /// Panics if `r >= self.rows()`.
    #[inline]
    #[must_use]
    pub fn row(&self, r: usize) -> &[T] {
        assert!(
            r < self.rows,
            "row {r} out of bounds for {} rows",
            self.rows
        );
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Returns row `r` as a mutable contiguous slice of length `cols`.
    ///
    /// # Panics
    /// Panics if `r >= self.rows()`.
    #[inline]
    pub fn row_mut(&mut self, r: usize) -> &mut [T] {
        assert!(
            r < self.rows,
            "row {r} out of bounds for {} rows",
            self.rows
        );
        let cols = self.cols;
        &mut self.data[r * cols..(r + 1) * cols]
    }

    /// Returns a reference to element `(r, c)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Option<&T> {
        if r < self.rows && c < self.cols {
            Some(&self.data[r * self.cols + c])
        } else {
            None
        }
    }

    /// Returns a mutable reference to element `(r, c)`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, r: usize, c: usize) -> Option<&mut T> {
        if r < self.rows && c < self.cols {
            let cols = self.cols;
            Some(&mut self.data[r * cols + c])
        } else {
            None
        }
    }

    /// Returns a zero-copy read-only view of the entire matrix.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> MatrixView<'_, T> {
        MatrixView {
            data: &self.data,
            offset: 0,
            rows: self.rows,
            cols: self.cols,
            row_stride: self.cols,
            col_stride: 1,
        }
    }

    /// Returns a zero-copy mutable view of the entire matrix.
    #[inline]
    pub fn as_view_mut(&mut self) -> MatrixViewMut<'_, T> {
        MatrixViewMut {
            data: &mut self.data,
            offset: 0,
            rows: self.rows,
            cols: self.cols,
            row_stride: self.cols,
            col_stride: 1,
        }
    }

    /// Zero-copy transpose view.
    #[inline]
    #[must_use]
    pub fn t(&self) -> MatrixView<'_, T> {
        self.as_view().t()
    }

    /// Zero-copy mutable transpose view.
    #[inline]
    pub fn t_mut(&mut self) -> MatrixViewMut<'_, T> {
        self.as_view_mut().t_mut()
    }

    /// Zero-copy submatrix slice view.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `rows` or `cols` exceeds the matrix bounds.
    #[inline]
    pub fn slice(&self, rows: Range<usize>, cols: Range<usize>) -> Result<MatrixView<'_, T>> {
        self.as_view().slice(rows, cols)
    }

    /// Zero-copy mutable submatrix slice view.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `rows` or `cols` exceeds the matrix bounds.
    #[inline]
    pub fn slice_mut(
        &mut self,
        rows: Range<usize>,
        cols: Range<usize>,
    ) -> Result<MatrixViewMut<'_, T>> {
        self.as_view_mut().slice_mut(rows, cols)
    }

    /// Reshapes the matrix in-place without copying data.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] on overflow or [`MatrixError::InvalidLength`]
    /// if `rows * cols != self.len()`.
    pub fn reshape(&mut self, rows: usize, cols: usize) -> Result<()> {
        let new_len = rows
            .checked_mul(cols)
            .ok_or(MatrixError::InvalidArgument("reshape dimensions overflow"))?;
        if new_len != self.data.len() {
            return Err(MatrixError::InvalidLength {
                expected: self.data.len(),
                actual: new_len,
            });
        }
        self.rows = rows;
        self.cols = cols;
        Ok(())
    }

    /// Consumes the matrix and returns it reshaped without copying data.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] on overflow or [`MatrixError::InvalidLength`]
    /// if `rows * cols != self.len()`.
    pub fn into_shape(mut self, rows: usize, cols: usize) -> Result<Self> {
        self.reshape(rows, cols)?;
        Ok(self)
    }

    /// Swaps two rows in place.
    ///
    /// # Panics
    /// Panics if `r1 >= self.rows()` or `r2 >= self.rows()`.
    pub fn swap_rows(&mut self, r1: usize, r2: usize) {
        assert!(r1 < self.rows && r2 < self.rows);
        if r1 == r2 || self.cols == 0 {
            return;
        }
        let (lo, hi) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        let cols = self.cols;
        let (left, right) = self.data.split_at_mut(hi * cols);
        left[lo * cols..(lo + 1) * cols].swap_with_slice(&mut right[..cols]);
    }
}

impl<T: Scalar> Matrix<T> {
    /// Creates a matrix initialized to `T::default()`.
    #[must_use]
    pub fn zeros_shape(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::default(); rows * cols],
        }
    }

    /// Creates a matrix filled with `value`.
    #[must_use]
    pub fn full(rows: usize, cols: usize, value: T) -> Self {
        Self {
            rows,
            cols,
            data: vec![value; rows * cols],
        }
    }

    /// Creates a matrix from a row-major slice.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidLength`] if `slice.len() != rows * cols`.
    pub fn from_slice(rows: usize, cols: usize, slice: &[T]) -> Result<Self> {
        Self::from_vec(rows, cols, slice.to_vec())
    }

    /// Creates a matrix from a slice of equal-length row slices.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidLength`] if rows have inconsistent lengths.
    pub fn from_rows(rows_data: &[&[T]]) -> Result<Self> {
        let rows = rows_data.len();
        if rows == 0 {
            return Ok(Self::zeros_shape(0, 0));
        }
        let cols = rows_data[0].len();
        let mut data = Vec::with_capacity(rows * cols);
        for row in rows_data {
            if row.len() != cols {
                return Err(MatrixError::InvalidLength {
                    expected: cols,
                    actual: row.len(),
                });
            }
            data.extend_from_slice(row);
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a matrix by calling `f(row, col)` for every entry.
    #[must_use]
    pub fn from_fn<F: FnMut(usize, usize) -> T>(rows: usize, cols: usize, mut f: F) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Self { rows, cols, data }
    }

    /// Cache-blocked owned transpose.
    ///
    /// Uses parallel `16×16` L1-buffered cache-line tiling partitioned by output row blocks
    /// so every thread writes a disjoint contiguous slab of `out` in 100% safe Rust (avoiding
    /// both power-of-2 L1d set conflicts and cross-thread cache-line false sharing).
    #[must_use]
    pub fn transpose(&self) -> Self {
        const TILE: usize = 16;
        let rows = self.rows;
        let cols = self.cols;
        let total = rows * cols;
        if total == 0 {
            return Self {
                rows: cols,
                cols: rows,
                data: Vec::new(),
            };
        }

        let mut out = vec![T::default(); total];
        let src = self.data.as_slice();

        let transpose_col_blocks = |jb_start: usize, jb_end: usize, out_chunk: &mut [T]| {
            // Padded `16 × 17` L1 stack tile: full 128-byte cache-line contiguous writes to `out`
            // with zero power-of-2 L1d set-associativity conflicts.
            let mut tile = [[T::default(); TILE + 1]; TILE];
            for jb in jb_start..jb_end {
                let j0 = jb * TILE;
                let j_cnt = (cols - j0).min(TILE);
                let dst_start = (jb - jb_start) * TILE * rows;
                let dst_block = &mut out_chunk[dst_start..dst_start + j_cnt * rows];
                let mut i0 = 0;
                while i0 < rows {
                    let i_cnt = (rows - i0).min(TILE);
                    if i_cnt == TILE && j_cnt == TILE {
                        for r in 0..TILE {
                            let srow = &src[(i0 + r) * cols + j0..(i0 + r) * cols + j0 + TILE];
                            for (dst_row, &val) in tile.iter_mut().zip(srow) {
                                dst_row[r] = val;
                            }
                        }
                        for (c, src_row) in tile.iter().enumerate() {
                            let dst_off = c * rows + i0;
                            dst_block[dst_off..dst_off + TILE].copy_from_slice(&src_row[..TILE]);
                        }
                    } else {
                        for r in 0..i_cnt {
                            let srow = &src[(i0 + r) * cols + j0..(i0 + r) * cols + j0 + j_cnt];
                            for (dst_row, &val) in tile.iter_mut().zip(srow) {
                                dst_row[r] = val;
                            }
                        }
                        for (c, src_row) in tile.iter().enumerate().take(j_cnt) {
                            let dst_off = c * rows + i0;
                            dst_block[dst_off..dst_off + i_cnt].copy_from_slice(&src_row[..i_cnt]);
                        }
                    }
                    i0 += TILE;
                }
            }
        };

        let col_blocks = cols.div_ceil(TILE);
        let pool = crate::thread_pool::global_pool();
        if total >= 65_536 && col_blocks >= 4 && pool.num_threads() > 1 {
            let num_tasks = (pool.num_threads() * 4).min(col_blocks);
            let blocks_per_task = col_blocks.div_ceil(num_tasks);
            let chunk_elems = blocks_per_task * TILE * rows;
            pool.parallel_for_chunks_mut(&mut out, chunk_elems, |tid, out_chunk| {
                let b0 = tid * blocks_per_task;
                let b1 = (b0 + blocks_per_task).min(col_blocks);
                transpose_col_blocks(b0, b1, out_chunk);
            });
        } else {
            transpose_col_blocks(0, col_blocks, &mut out);
        }

        Self {
            rows: cols,
            cols: rows,
            data: out,
        }
    }

    /// Transposes a square matrix in place with zero heap allocation using cache-blocked swaps.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `self.rows() != self.cols()`.
    pub fn transpose_in_place(&mut self) -> Result<()> {
        const BLOCK: usize = 32;
        if !self.is_square() {
            return Err(MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            });
        }
        let n = self.rows;
        let mut i0 = 0;
        while i0 < n {
            let i_end = (i0 + BLOCK).min(n);
            // Diagonal tile: swap upper and lower triangles
            for i in i0..i_end {
                for j in (i + 1)..i_end {
                    self.data.swap(i * n + j, j * n + i);
                }
            }
            // Off-diagonal tile pairs: swap tile (i0..i_end, j0..j_end) with (j0..j_end, i0..i_end)
            let mut j0 = i0 + BLOCK;
            while j0 < n {
                let j_end = (j0 + BLOCK).min(n);
                for i in i0..i_end {
                    for j in j0..j_end {
                        self.data.swap(i * n + j, j * n + i);
                    }
                }
                j0 += BLOCK;
            }
            i0 += BLOCK;
        }
        Ok(())
    }

    /// Extracts the main diagonal as a `Vec<T>`.
    #[must_use]
    pub fn diag(&self) -> Vec<T> {
        let n = self.rows.min(self.cols);
        (0..n).map(|i| self.data[i * self.cols + i]).collect()
    }

    /// Applies `f` to every element, returning a new matrix.
    #[must_use]
    pub fn map<U: Scalar, F: FnMut(T) -> U>(&self, mut f: F) -> Matrix<U> {
        let data: Vec<U> = self.data.iter().map(|&x| f(x)).collect();
        Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    /// Applies `f` to every element in place.
    pub fn map_in_place<F: FnMut(T) -> T>(&mut self, mut f: F) {
        for x in &mut self.data {
            *x = f(*x);
        }
    }

    /// Elementwise binary map over two equal-shape matrices.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.shape() != other.shape()`.
    pub fn zip_with<U: Scalar, V: Scalar, F: FnMut(T, U) -> V>(
        &self,
        other: &Matrix<U>,
        mut f: F,
    ) -> Result<Matrix<V>> {
        if self.shape() != other.shape() {
            return Err(MatrixError::DimensionMismatch {
                expected: self.shape(),
                actual: other.shape(),
            });
        }
        let data: Vec<V> = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(&a, &b)| f(a, b))
            .collect();
        Ok(Matrix {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// Fills all entries with `val`.
    #[inline]
    pub fn fill(&mut self, val: T) {
        self.data.fill(val);
    }
}

impl<T: Ring> Matrix<T> {
    /// Creates a `rows × cols` zero matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::zero(); rows * cols],
        }
    }

    /// Creates a `rows × cols` matrix of ones.
    #[must_use]
    pub fn ones(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![T::one(); rows * cols],
        }
    }

    /// Creates an `n × n` identity matrix.
    #[must_use]
    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = T::one();
        }
        m
    }

    /// Creates a diagonal matrix from the given diagonal entries.
    #[must_use]
    pub fn from_diag(diag: &[T]) -> Self {
        let n = diag.len();
        let mut m = Self::zeros(n, n);
        for (i, &v) in diag.iter().enumerate() {
            m.data[i * n + i] = v;
        }
        m
    }

    /// Returns `true` if `self` is square and every off-diagonal entry is zero.
    ///
    /// Probes four off-diagonal corner entries first so non-diagonal dense and triangular
    /// matrices reject in O(1) time.
    #[inline]
    #[must_use]
    pub fn is_diagonal(&self) -> bool {
        if !self.is_square() {
            return false;
        }
        let n = self.rows;
        if n <= 1 {
            return true;
        }
        let data = &self.data;
        // O(1) rejection for dense, upper-triangular, lower-triangular, and anti-diagonal matrices
        if !data[1].is_zero()
            || !data[n].is_zero()
            || !data[n - 1].is_zero()
            || !data[(n - 1) * n].is_zero()
        {
            return false;
        }
        for r in 0..n {
            let row = &data[r * n..(r + 1) * n];
            if !row[..r].iter().all(Ring::is_zero) || !row[r + 1..].iter().all(Ring::is_zero) {
                return false;
            }
        }
        true
    }

    /// Trace (sum of diagonal entries) of a square matrix.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `self.rows() != self.cols()`.
    pub fn trace(&self) -> Result<T> {
        if !self.is_square() {
            return Err(MatrixError::NotSquare {
                rows: self.rows,
                cols: self.cols,
            });
        }
        let n = self.rows;
        if n == 0 {
            return Ok(T::zero());
        }
        let stride = n + 1;
        let mut s0 = T::zero();
        let mut s1 = T::zero();
        let mut s2 = T::zero();
        let mut s3 = T::zero();
        let mut s4 = T::zero();
        let mut s5 = T::zero();
        let mut s6 = T::zero();
        let mut s7 = T::zero();
        let chunks8 = self.data.chunks_exact(8 * stride);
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
        Ok(sum)
    }

    /// Fallible elementwise addition.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.shape() != rhs.shape()`.
    pub fn try_add(&self, rhs: &Self) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(MatrixError::DimensionMismatch {
                expected: self.shape(),
                actual: rhs.shape(),
            });
        }
        let mut out = vec![T::zero(); self.data.len()];
        T::add_contiguous(&self.data, &rhs.data, &mut out);
        Ok(Self::from_vec_unchecked(self.rows, self.cols, out))
    }

    /// Fallible elementwise subtraction.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.shape() != rhs.shape()`.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(MatrixError::DimensionMismatch {
                expected: self.shape(),
                actual: rhs.shape(),
            });
        }
        let mut out = vec![T::zero(); self.data.len()];
        T::sub_contiguous(&self.data, &rhs.data, &mut out);
        Ok(Self::from_vec_unchecked(self.rows, self.cols, out))
    }

    /// Hadamard (elementwise) product.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.shape() != rhs.shape()`.
    pub fn hadamard(&self, rhs: &Self) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(MatrixError::DimensionMismatch {
                expected: self.shape(),
                actual: rhs.shape(),
            });
        }
        let mut out = vec![T::zero(); self.data.len()];
        T::mul_contiguous(&self.data, &rhs.data, &mut out);
        Ok(Self::from_vec_unchecked(self.rows, self.cols, out))
    }

    /// Scalar multiplication `alpha * self`.
    #[must_use]
    pub fn scale(&self, alpha: T) -> Self {
        let mut out = vec![T::zero(); self.data.len()];
        T::scale_contiguous(alpha, &self.data, &mut out);
        Self::from_vec_unchecked(self.rows, self.cols, out)
    }

    /// In-place scalar multiplication `self *= alpha`.
    pub fn scale_in_place(&mut self, alpha: T) {
        for x in &mut self.data {
            *x *= alpha;
        }
    }

    /// In-place AXPY: `self += alpha * x`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.shape() != x.shape()`.
    pub fn axpy(&mut self, alpha: T, x: &Self) -> Result<()> {
        if self.shape() != x.shape() {
            return Err(MatrixError::DimensionMismatch {
                expected: self.shape(),
                actual: x.shape(),
            });
        }
        let len = self.data.len();
        let pool = crate::thread_pool::global_pool();
        if len >= 131_072 && pool.num_threads() > 1 {
            let n_chunks = pool.num_threads().min(8);
            let chunk = len.div_ceil(n_chunks);
            let src = x.data.as_slice();
            pool.parallel_for_chunks_mut(&mut self.data, chunk, |tid, y_chunk| {
                let start = tid * chunk;
                T::axpy_contiguous(alpha, &src[start..start + y_chunk.len()], y_chunk);
            });
        } else {
            T::axpy_contiguous(alpha, &x.data, &mut self.data);
        }
        Ok(())
    }

    /// Inner (Frobenius / dot) product of two equal-shape matrices.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.shape() != rhs.shape()`.
    pub fn dot(&self, rhs: &Self) -> Result<T> {
        if self.shape() != rhs.shape() {
            return Err(MatrixError::DimensionMismatch {
                expected: self.shape(),
                actual: rhs.shape(),
            });
        }
        Ok(dot_slices(&self.data, &rhs.data))
    }

    /// Outer product `u * v^T` from two 1D slices, returning an `u.len() × v.len()` matrix.
    #[must_use]
    pub fn outer(u: &[T], v: &[T]) -> Self {
        let m = u.len();
        let n = v.len();
        let total = m * n;
        if total == 0 {
            return Self {
                rows: m,
                cols: n,
                data: Vec::new(),
            };
        }
        let pool = crate::thread_pool::global_pool();
        let data = if total >= 65_536 && m >= 4 && pool.num_threads() > 1 {
            let max_t = pool.num_threads();
            let rows_per_task = m.div_ceil(max_t * 2).max(1);
            let chunk_elems = rows_per_task * n;
            pool.parallel_init_vec_capped(max_t, total, chunk_elems, |tid, writer| {
                let r_start = tid * rows_per_task;
                let r_end = (r_start + rows_per_task).min(m);
                for &ui in &u[r_start..r_end] {
                    writer.write_mapped(v, |vj| ui * vj);
                }
            })
        } else {
            let mut data = Vec::with_capacity(total);
            for &ui in u {
                data.extend(v.iter().map(|&vj| ui * vj));
            }
            data
        };
        Self {
            rows: m,
            cols: n,
            data,
        }
    }

    /// High-performance matrix multiplication `self * rhs`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.cols() != rhs.rows()`.
    #[inline]
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        crate::gemm::matmul_views(self.as_view(), rhs.as_view())
    }

    /// Matrix-vector product `self * rhs` (`(m × n) * (n × 1) -> ColVector(m)`).
    ///
    /// Uses a dedicated row-wise 4-row fused SIMD dot-product kernel (parallelized across
    /// output row slabs for large matrices) rather than general matrix-matrix packing.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.cols() != rhs.len()`.
    pub fn mul_col(&self, rhs: &crate::ColVector<T>) -> Result<crate::ColVector<T>> {
        let (rows, cols) = self.shape();
        if cols != rhs.len() {
            return Err(MatrixError::DimensionMismatch {
                expected: (cols, 1),
                actual: rhs.shape(),
            });
        }
        if rows == 0 || cols == 0 {
            return Ok(crate::ColVector::zeros(rows));
        }

        let mat = self.data.as_slice();
        let vec = rhs.as_slice();
        let mut out = vec![T::zero(); rows];

        let compute_rows = |r_start: usize, dst: &mut [T]| {
            let count = dst.len();
            T::matvec_row_slab(
                &mat[r_start * cols..(r_start + count) * cols],
                cols,
                vec,
                dst,
            );
        };

        let pool = crate::thread_pool::global_pool();
        if rows * cols >= 65_536 && rows >= 16 && pool.num_threads() > 1 {
            // Dynamic 32-row slabs across all threads (32 tasks for 1024 rows) to minimize
            // lock overhead while letting fast P-cores steal more slabs than E-cores.
            let target_chunks = (pool.num_threads() * 4).min(rows / 8).clamp(1, 32);
            let chunk_rows = rows.div_ceil(target_chunks).div_ceil(8) * 8;
            pool.parallel_for_chunks_mut(&mut out, chunk_rows, |tid, dst| {
                compute_rows(tid * chunk_rows, dst);
            });
        } else {
            compute_rows(0, &mut out);
        }

        Ok(crate::ColVector::from_vec(out))
    }

    /// High-performance matrix multiplication writing directly into pre-allocated `out`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if inner or output dimensions do not match.
    #[inline]
    pub fn matmul_into(&self, rhs: &Self, out: &mut Self) -> Result<()> {
        crate::gemm::gemm_views(
            T::one(),
            self.as_view(),
            rhs.as_view(),
            T::zero(),
            out.as_view_mut(),
        )
    }

    /// General matrix multiplication `self = alpha * a * b + beta * self`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `a`, `b`, and `self` dimensions are incompatible.
    #[inline]
    pub fn gemm_in_place(
        &mut self,
        alpha: T,
        a: MatrixView<'_, T>,
        b: MatrixView<'_, T>,
        beta: T,
    ) -> Result<()> {
        crate::gemm::gemm_views(alpha, a, b, beta, self.as_view_mut())
    }

    /// Kronecker product `self ⊗ rhs` of size `(m*p) × (n*q)`.
    #[inline]
    #[must_use]
    pub fn kron(&self, rhs: &Self) -> Self {
        crate::ops::kronecker_views(self.as_view(), rhs.as_view())
    }

    /// Sum of all entries.
    #[must_use]
    pub fn sum(&self) -> T {
        let mut s0 = T::zero();
        let mut s1 = T::zero();
        let mut s2 = T::zero();
        let mut s3 = T::zero();
        let (chunks, rem) = self.data.as_chunks::<4>();
        for c in chunks {
            s0 += c[0];
            s1 += c[1];
            s2 += c[2];
            s3 += c[3];
        }
        let mut total = (s0 + s1) + (s2 + s3);
        for &x in rem {
            total += x;
        }
        total
    }
}

impl<T: Field> Matrix<T> {
    /// Elementwise division.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.shape() != rhs.shape()`.
    pub fn elementwise_div(&self, rhs: &Self) -> Result<Self> {
        if self.shape() != rhs.shape() {
            return Err(MatrixError::DimensionMismatch {
                expected: self.shape(),
                actual: rhs.shape(),
            });
        }
        let data: Vec<T> = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a / b)
            .collect();
        Ok(Self::from_vec_unchecked(self.rows, self.cols, data))
    }
}

impl<T: Float> Matrix<T> {
    /// Frobenius (L2) norm `sqrt(sum_ij a_ij^2)`.
    #[must_use]
    pub fn norm_fro(&self) -> T {
        sum_sq_slice(&self.data).sqrt()
    }

    /// Alias for Frobenius / Euclidean L2 norm.
    #[inline]
    #[must_use]
    pub fn norm_l2(&self) -> T {
        self.norm_fro()
    }

    /// Entrywise L1 norm `sum_ij |a_ij|`.
    #[must_use]
    pub fn norm_l1(&self) -> T {
        self.data.iter().fold(T::zero(), |acc, &x| acc + x.abs())
    }

    /// Induced infinity norm (maximum absolute row sum) `max_i sum_j |a_ij|`.
    #[must_use]
    pub fn norm_inf(&self) -> T {
        let mut best = T::zero();
        for r in 0..self.rows {
            let row_sum = self.row(r).iter().fold(T::zero(), |acc, &x| acc + x.abs());
            if row_sum > best {
                best = row_sum;
            }
        }
        best
    }

    /// Maximum absolute entry `max_ij |a_ij|`.
    #[must_use]
    pub fn norm_max(&self) -> T {
        self.data
            .iter()
            .fold(T::zero(), |acc, &x| acc.max_val(x.abs()))
    }

    /// Mean of all entries.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the matrix is empty.
    pub fn mean(&self) -> Result<T> {
        if self.is_empty() {
            return Err(MatrixError::InvalidArgument("mean of empty matrix"));
        }
        Ok(self.sum() / T::from_usize(self.len()))
    }
}

/// Parallel SIMD sum-of-squares of a contiguous slice (avoids AMX contention on L2-resident vectors).
#[inline]
pub(crate) fn sum_sq_slice<T: Ring>(a: &[T]) -> T {
    if a.len() < 131_072 {
        return T::sum_sq_contiguous(a);
    }
    let len = a.len();
    let pool = crate::thread_pool::global_pool();
    if pool.num_threads() > 1 {
        let n_chunks = (pool.num_threads() * 4).min(64);
        let chunk = len.div_ceil(n_chunks);
        let actual = len.div_ceil(chunk);
        let mut partials = [T::zero(); 64];
        pool.parallel_for_chunks_mut(&mut partials[..actual], 1, |tid, slot| {
            let start = tid * chunk;
            let end = (start + chunk).min(len);
            slot[0] = T::sum_sq_contiguous(&a[start..end]);
        });
        let mut acc = T::zero();
        for &p in &partials[..actual] {
            acc += p;
        }
        return acc;
    }
    T::sum_sq_contiguous(a)
}

/// Parallel SIMD dot product of two equal-length contiguous slices.
#[inline]
pub(crate) fn dot_slices<T: Ring>(a: &[T], b: &[T]) -> T {
    debug_assert_eq!(a.len(), b.len());
    if a.len() < 131_072 {
        return T::dot_contiguous(a, b);
    }
    dot_slices_parallel(a, b)
}

#[inline(never)]
fn dot_slices_parallel<T: Ring>(a: &[T], b: &[T]) -> T {
    let len = a.len();
    let pool = crate::thread_pool::global_pool();
    if pool.num_threads() > 1 {
        let n_chunks = (pool.num_threads() * 4).min(64);
        let chunk = len.div_ceil(n_chunks);
        let actual = len.div_ceil(chunk);
        let mut partials = [T::zero(); 64];
        pool.parallel_for_chunks_mut(&mut partials[..actual], 1, |tid, slot| {
            let start = tid * chunk;
            let end = (start + chunk).min(len);
            slot[0] = T::dot_contiguous(&a[start..end], &b[start..end]);
        });
        let mut sum = T::zero();
        for &v in &partials[..actual] {
            sum += v;
        }
        return sum;
    }
    T::dot_contiguous(a, b)
}

// ============================================================================
// Indexing & Operator Overloading
// ============================================================================

impl<T> Index<(usize, usize)> for Matrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        assert!(
            r < self.rows && c < self.cols,
            "index ({r}, {c}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        &self.data[r * self.cols + c]
    }
}

impl<T> IndexMut<(usize, usize)> for Matrix<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        assert!(
            r < self.rows && c < self.cols,
            "index ({r}, {c}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let cols = self.cols;
        &mut self.data[r * cols + c]
    }
}

impl<T: Ring> Add<&Matrix<T>> for &Matrix<T> {
    type Output = Matrix<T>;
    fn add(self, rhs: &Matrix<T>) -> Matrix<T> {
        self.try_add(rhs).expect("Matrix::add dimension mismatch")
    }
}

impl<T: Ring> Add<Matrix<T>> for Matrix<T> {
    type Output = Matrix<T>;
    fn add(mut self, rhs: Matrix<T>) -> Matrix<T> {
        self += &rhs;
        self
    }
}

impl<T: Ring> AddAssign<&Matrix<T>> for Matrix<T> {
    fn add_assign(&mut self, rhs: &Matrix<T>) {
        assert_eq!(
            self.shape(),
            rhs.shape(),
            "Matrix::add_assign dimension mismatch"
        );
        for (a, &b) in self.data.iter_mut().zip(rhs.data.iter()) {
            *a += b;
        }
    }
}

impl<T: Ring> Sub<&Matrix<T>> for &Matrix<T> {
    type Output = Matrix<T>;
    fn sub(self, rhs: &Matrix<T>) -> Matrix<T> {
        self.try_sub(rhs).expect("Matrix::sub dimension mismatch")
    }
}

impl<T: Ring> Sub<Matrix<T>> for Matrix<T> {
    type Output = Matrix<T>;
    fn sub(mut self, rhs: Matrix<T>) -> Matrix<T> {
        self -= &rhs;
        self
    }
}

impl<T: Ring> SubAssign<&Matrix<T>> for Matrix<T> {
    fn sub_assign(&mut self, rhs: &Matrix<T>) {
        assert_eq!(
            self.shape(),
            rhs.shape(),
            "Matrix::sub_assign dimension mismatch"
        );
        for (a, &b) in self.data.iter_mut().zip(rhs.data.iter()) {
            *a -= b;
        }
    }
}

impl<T: Ring> Mul<&Matrix<T>> for &Matrix<T> {
    type Output = Matrix<T>;
    fn mul(self, rhs: &Matrix<T>) -> Matrix<T> {
        self.matmul(rhs).expect("Matrix::mul dimension mismatch")
    }
}

impl<T: Ring> Mul<Matrix<T>> for Matrix<T> {
    type Output = Matrix<T>;
    fn mul(self, rhs: Matrix<T>) -> Matrix<T> {
        self.matmul(&rhs).expect("Matrix::mul dimension mismatch")
    }
}

impl<T: Ring> Mul<T> for &Matrix<T> {
    type Output = Matrix<T>;
    fn mul(self, scalar: T) -> Matrix<T> {
        self.scale(scalar)
    }
}

impl<T: Ring> Mul<T> for Matrix<T> {
    type Output = Matrix<T>;
    fn mul(mut self, scalar: T) -> Matrix<T> {
        self.scale_in_place(scalar);
        self
    }
}

impl<T: Ring> MulAssign<T> for Matrix<T> {
    fn mul_assign(&mut self, scalar: T) {
        self.scale_in_place(scalar);
    }
}

macro_rules! impl_left_scalar_mul_matrix {
    ($($t:ty),* $(,)?) => {
        $(
            impl Mul<Matrix<$t>> for $t {
                type Output = Matrix<$t>;
                #[inline]
                fn mul(self, mut rhs: Matrix<$t>) -> Matrix<$t> {
                    rhs.scale_in_place(self);
                    rhs
                }
            }

            impl Mul<&Matrix<$t>> for $t {
                type Output = Matrix<$t>;
                #[inline]
                fn mul(self, rhs: &Matrix<$t>) -> Matrix<$t> {
                    rhs.scale(self)
                }
            }
        )*
    };
}

impl_left_scalar_mul_matrix!(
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

impl<T: Field> Div<T> for &Matrix<T> {
    type Output = Matrix<T>;
    fn div(self, scalar: T) -> Matrix<T> {
        self.scale(scalar.inv())
    }
}

impl<T: Field> Div<T> for Matrix<T> {
    type Output = Matrix<T>;
    fn div(mut self, scalar: T) -> Matrix<T> {
        self.scale_in_place(scalar.inv());
        self
    }
}

impl<T: Field> DivAssign<T> for Matrix<T> {
    fn div_assign(&mut self, scalar: T) {
        self.scale_in_place(scalar.inv());
    }
}

impl<T: SignedRing> Neg for &Matrix<T> {
    type Output = Matrix<T>;
    fn neg(self) -> Matrix<T> {
        self.map(|x| -x)
    }
}

impl<T: SignedRing> Neg for Matrix<T> {
    type Output = Matrix<T>;
    fn neg(mut self) -> Matrix<T> {
        self.map_in_place(|x| -x);
        self
    }
}

impl<T: fmt::Debug> fmt::Debug for Matrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Matrix({}x{}) [", self.rows, self.cols)?;
        for r in 0..self.rows {
            write!(f, "  [")?;
            for c in 0..self.cols {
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

impl<T: fmt::Display> fmt::Display for Matrix<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in 0..self.rows {
            write!(f, "[")?;
            for c in 0..self.cols {
                if c > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", self[(r, c)])?;
            }
            writeln!(f, "]")?;
        }
        Ok(())
    }
}

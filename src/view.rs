//! Zero-copy strided matrix views ([`MatrixView`] and [`MatrixViewMut`]).
//!
//! Both views encode arbitrary `(row_stride, col_stride)` layouts so transposing
//! (`.t()`) and slicing (`.slice()`) run in `O(1)` time without copying data, while
//! remaining directly compatible with [`crate::gemm_views`], [`crate::matmul_views`],
//! and [`crate::kronecker_views`].
//!
//! # Example
//!
//! ```
//! use matrix::Matrix;
//!
//! let m = Matrix::from_fn(4, 4, |r, c| (r * 10 + c) as f64);
//! let sub = m.slice(1..3, 2..4)?;
//! assert_eq!(sub.shape(), (2, 2));
//! assert_eq!(sub[(0, 0)], 12.0);
//!
//! // Zero-copy transpose of the submatrix
//! let sub_t = sub.t();
//! assert_eq!(sub_t[(1, 0)], 13.0);
//! # Ok::<(), matrix::MatrixError>(())
//! ```

use std::fmt;
use std::ops::{Index, IndexMut, Mul, MulAssign, Range};

use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::traits::{Ring, Scalar};

/// Read-only strided view into a 2D matrix.
///
/// Element `(r, c)` is located at `data[offset + r * row_stride + c * col_stride]`.
/// Supports zero-copy transpose (`.t()`) and arbitrary submatrix slicing (`.slice()`).
#[derive(Copy, Clone)]
pub struct MatrixView<'a, T> {
    pub(crate) data: &'a [T],
    pub(crate) offset: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_stride: usize,
    pub(crate) col_stride: usize,
}

/// Mutable strided view into a 2D matrix.
///
/// Element `(r, c)` is located at `data[offset + r * row_stride + c * col_stride]`.
pub struct MatrixViewMut<'a, T> {
    pub(crate) data: &'a mut [T],
    pub(crate) offset: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_stride: usize,
    pub(crate) col_stride: usize,
}

impl<'a, T> MatrixView<'a, T> {
    /// Creates a strided view after validating that all addressable elements lie within `data`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] on stride overflow or
    /// [`MatrixError::InvalidLength`] if `data` is too short for the requested shape and strides.
    pub fn from_raw_parts(
        data: &'a [T],
        offset: usize,
        rows: usize,
        cols: usize,
        row_stride: usize,
        col_stride: usize,
    ) -> Result<Self> {
        if rows > 0 && cols > 0 {
            let max_idx = offset
                .checked_add(
                    (rows - 1)
                        .checked_mul(row_stride)
                        .ok_or(MatrixError::InvalidArgument("stride overflow"))?,
                )
                .and_then(|v| v.checked_add((cols - 1).checked_mul(col_stride)?))
                .ok_or(MatrixError::InvalidArgument("stride overflow"))?;
            if max_idx >= data.len() {
                return Err(MatrixError::InvalidLength {
                    expected: max_idx + 1,
                    actual: data.len(),
                });
            }
        }
        Ok(Self {
            data,
            offset,
            rows,
            cols,
            row_stride,
            col_stride,
        })
    }

    /// Returns the number of rows in this view.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns in this view.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the `(rows, cols)` shape of this view.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Returns the total number of addressable elements (`rows * cols`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Returns `true` if `rows == 0 || cols == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Returns `true` if `rows == cols`.
    #[inline]
    #[must_use]
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Returns the stride (in elements) between consecutive rows.
    #[inline]
    #[must_use]
    pub fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Returns the stride (in elements) between consecutive columns.
    #[inline]
    #[must_use]
    pub fn col_stride(&self) -> usize {
        self.col_stride
    }

    /// Returns true if the view is contiguous row-major (`col_stride == 1 && row_stride == cols`).
    #[inline]
    #[must_use]
    pub fn is_contiguous_row_major(&self) -> bool {
        self.col_stride == 1 && (self.rows <= 1 || self.row_stride == self.cols)
    }

    /// Returns the underlying contiguous slice if the view is contiguous row-major.
    #[inline]
    #[must_use]
    pub fn as_contiguous_slice(&self) -> Option<&'a [T]> {
        if self.is_empty() {
            Some(&[])
        } else if self.is_contiguous_row_major() {
            Some(&self.data[self.offset..self.offset + self.rows * self.cols])
        } else {
            None
        }
    }

    /// Returns the raw backing slice starting at `self.offset`.
    #[inline]
    pub(crate) fn data_from_offset(&self) -> &'a [T] {
        &self.data[self.offset..]
    }

    /// Zero-copy transpose view: swaps `rows`/`cols` and `row_stride`/`col_stride` in `O(1)`.
    #[inline]
    #[must_use]
    pub fn t(&self) -> Self {
        Self {
            data: self.data,
            offset: self.offset,
            rows: self.cols,
            cols: self.rows,
            row_stride: self.col_stride,
            col_stride: self.row_stride,
        }
    }

    /// Zero-copy submatrix slice view.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `rows` or `cols` exceeds the view bounds.
    pub fn slice(&self, rows: Range<usize>, cols: Range<usize>) -> Result<Self> {
        if rows.start > rows.end
            || rows.end > self.rows
            || cols.start > cols.end
            || cols.end > self.cols
        {
            return Err(MatrixError::OutOfBounds {
                index: (rows.end, cols.end),
                shape: (self.rows, self.cols),
            });
        }
        let new_rows = rows.end - rows.start;
        let new_cols = cols.end - cols.start;
        let new_offset = if new_rows == 0 || new_cols == 0 {
            self.offset
        } else {
            self.offset + rows.start * self.row_stride + cols.start * self.col_stride
        };
        Ok(Self {
            data: self.data,
            offset: new_offset,
            rows: new_rows,
            cols: new_cols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        })
    }

    /// Zero-copy `1 × cols` view of row `r`.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `r >= self.rows()`.
    #[inline]
    pub fn row_view(&self, r: usize) -> Result<Self> {
        self.slice(r..r + 1, 0..self.cols)
    }

    /// Zero-copy `rows × 1` view of column `c`.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `c >= self.cols()`.
    #[inline]
    pub fn col_view(&self, c: usize) -> Result<Self> {
        self.slice(0..self.rows, c..c + 1)
    }

    /// Returns a contiguous slice of row `r` if `col_stride == 1`.
    #[inline]
    #[must_use]
    pub fn row_slice(&self, r: usize) -> Option<&'a [T]> {
        if r >= self.rows || self.col_stride != 1 {
            return None;
        }
        let start = self.offset + r * self.row_stride;
        Some(&self.data[start..start + self.cols])
    }

    /// Returns a reference to element `(r, c)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Option<&'a T> {
        if r < self.rows && c < self.cols {
            Some(&self.data[self.offset + r * self.row_stride + c * self.col_stride])
        } else {
            None
        }
    }
}

impl<T: Scalar> MatrixView<'_, T> {
    /// Materializes this view into an owned contiguous row-major `Matrix<T>`.
    /// Uses a cache-blocked transpose path when `row_stride == 1 && col_stride >= rows`.
    #[must_use]
    pub fn to_owned_matrix(&self) -> Matrix<T> {
        const BLOCK: usize = 32;
        if self.is_empty() {
            return Matrix::zeros_shape(self.rows, self.cols);
        }
        if let Some(sl) = self.as_contiguous_slice() {
            return Matrix::from_vec_unchecked(self.rows, self.cols, sl.to_vec());
        }
        // Fast cache-blocked path for transposed contiguous matrices
        if self.row_stride == 1 && self.col_stride >= self.rows {
            let mut out = vec![T::default(); self.rows * self.cols];
            let src = self.data_from_offset();
            let src_cols = self.col_stride;
            let mut j0 = 0;
            while j0 < self.cols {
                let j_end = (j0 + BLOCK).min(self.cols);
                let mut i0 = 0;
                while i0 < self.rows {
                    let i_end = (i0 + BLOCK).min(self.rows);
                    for j in j0..j_end {
                        let srow = &src[j * src_cols..j * src_cols + self.rows];
                        for i in i0..i_end {
                            out[i * self.cols + j] = srow[i];
                        }
                    }
                    i0 += BLOCK;
                }
                j0 += BLOCK;
            }
            return Matrix::from_vec_unchecked(self.rows, self.cols, out);
        }
        let mut out = vec![T::default(); self.rows * self.cols];
        if self.col_stride == 1 {
            for r in 0..self.rows {
                let src_start = self.offset + r * self.row_stride;
                out[r * self.cols..(r + 1) * self.cols]
                    .copy_from_slice(&self.data[src_start..src_start + self.cols]);
            }
        } else {
            for r in 0..self.rows {
                let row_base = self.offset + r * self.row_stride;
                let dst_row = &mut out[r * self.cols..(r + 1) * self.cols];
                for (c, cell) in dst_row.iter_mut().enumerate() {
                    *cell = self.data[row_base + c * self.col_stride];
                }
            }
        }
        Matrix::from_vec_unchecked(self.rows, self.cols, out)
    }
}

impl<T: Ring> MatrixView<'_, T> {
    /// Matrix multiplication `self * rhs` returning a newly allocated `Matrix<T>`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `self.cols() != rhs.rows()`.
    #[inline]
    pub fn matmul(&self, rhs: MatrixView<'_, T>) -> Result<Matrix<T>> {
        crate::gemm::matmul_views(*self, rhs)
    }

    /// Kronecker product `self ⊗ rhs`.
    #[inline]
    #[must_use]
    pub fn kron(&self, rhs: MatrixView<'_, T>) -> Matrix<T> {
        crate::ops::kronecker_views(*self, rhs)
    }

    /// Scalar multiplication `alpha * self`, returning an owned contiguous [`Matrix<T>`].
    #[must_use]
    pub fn scale(&self, alpha: T) -> Matrix<T> {
        if self.is_empty() {
            return Matrix::zeros(self.rows, self.cols);
        }
        let mut out = vec![T::zero(); self.rows * self.cols];
        if let Some(sl) = self.as_contiguous_slice() {
            T::scale_contiguous(alpha, sl, &mut out);
        } else if self.col_stride == 1 {
            for r in 0..self.rows {
                let src_start = self.offset + r * self.row_stride;
                let src_row = &self.data[src_start..src_start + self.cols];
                let dst_row = &mut out[r * self.cols..(r + 1) * self.cols];
                T::scale_contiguous(alpha, src_row, dst_row);
            }
        } else {
            for r in 0..self.rows {
                let row_base = self.offset + r * self.row_stride;
                let dst_row = &mut out[r * self.cols..(r + 1) * self.cols];
                for (c, cell) in dst_row.iter_mut().enumerate() {
                    *cell = alpha * self.data[row_base + c * self.col_stride];
                }
            }
        }
        Matrix::from_vec_unchecked(self.rows, self.cols, out)
    }

    /// Trace (sum of diagonal elements) for square views.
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
        let mut acc = T::zero();
        for i in 0..self.rows {
            acc += self[(i, i)];
        }
        Ok(acc)
    }
}

impl<T> Index<(usize, usize)> for MatrixView<'_, T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        assert!(
            r < self.rows && c < self.cols,
            "index ({r}, {c}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        &self.data[self.offset + r * self.row_stride + c * self.col_stride]
    }
}

impl<T: Ring> Mul<T> for MatrixView<'_, T> {
    type Output = Matrix<T>;
    #[inline]
    fn mul(self, scalar: T) -> Matrix<T> {
        self.scale(scalar)
    }
}

impl<T: Ring> Mul<T> for &MatrixView<'_, T> {
    type Output = Matrix<T>;
    #[inline]
    fn mul(self, scalar: T) -> Matrix<T> {
        self.scale(scalar)
    }
}

macro_rules! impl_left_scalar_mul_view {
    ($($t:ty),* $(,)?) => {
        $(
            impl Mul<MatrixView<'_, $t>> for $t {
                type Output = Matrix<$t>;
                #[inline]
                fn mul(self, rhs: MatrixView<'_, $t>) -> Matrix<$t> {
                    rhs.scale(self)
                }
            }

            impl Mul<&MatrixView<'_, $t>> for $t {
                type Output = Matrix<$t>;
                #[inline]
                fn mul(self, rhs: &MatrixView<'_, $t>) -> Matrix<$t> {
                    rhs.scale(self)
                }
            }
        )*
    };
}

impl_left_scalar_mul_view!(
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

impl<T: PartialEq> PartialEq for MatrixView<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        if self.shape() != other.shape() {
            return false;
        }
        for r in 0..self.rows {
            for c in 0..self.cols {
                if self[(r, c)] != other[(r, c)] {
                    return false;
                }
            }
        }
        true
    }
}

impl<T: fmt::Debug> fmt::Debug for MatrixView<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "MatrixView({}x{}) [", self.rows, self.cols)?;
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

// ============================================================================
// MatrixViewMut
// ============================================================================

impl<'a, T> MatrixViewMut<'a, T> {
    /// Creates a mutable strided view after validating that all addressable elements lie within `data`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] on stride overflow or
    /// [`MatrixError::InvalidLength`] if `data` is too short for the requested shape and strides.
    pub fn from_raw_parts_mut(
        data: &'a mut [T],
        offset: usize,
        rows: usize,
        cols: usize,
        row_stride: usize,
        col_stride: usize,
    ) -> Result<Self> {
        if rows > 0 && cols > 0 {
            let max_idx = offset
                .checked_add(
                    (rows - 1)
                        .checked_mul(row_stride)
                        .ok_or(MatrixError::InvalidArgument("stride overflow"))?,
                )
                .and_then(|v| v.checked_add((cols - 1).checked_mul(col_stride)?))
                .ok_or(MatrixError::InvalidArgument("stride overflow"))?;
            if max_idx >= data.len() {
                return Err(MatrixError::InvalidLength {
                    expected: max_idx + 1,
                    actual: data.len(),
                });
            }
        }
        Ok(Self {
            data,
            offset,
            rows,
            cols,
            row_stride,
            col_stride,
        })
    }

    /// Returns the number of rows in this view.
    #[inline]
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns in this view.
    #[inline]
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the `(rows, cols)` shape of this view.
    #[inline]
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Returns the total number of addressable elements (`rows * cols`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Returns `true` if `rows == 0 || cols == 0`.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows == 0 || self.cols == 0
    }

    /// Returns the stride (in elements) between consecutive rows.
    #[inline]
    #[must_use]
    pub fn row_stride(&self) -> usize {
        self.row_stride
    }

    /// Returns the stride (in elements) between consecutive columns.
    #[inline]
    #[must_use]
    pub fn col_stride(&self) -> usize {
        self.col_stride
    }

    /// Returns `true` if this view is contiguous row-major (`col_stride == 1 && row_stride == cols`).
    #[inline]
    #[must_use]
    pub fn is_contiguous_row_major(&self) -> bool {
        self.col_stride == 1 && (self.rows <= 1 || self.row_stride == self.cols)
    }

    /// Reborrows this mutable view as a read-only [`MatrixView`].
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> MatrixView<'_, T> {
        MatrixView {
            data: self.data,
            offset: self.offset,
            rows: self.rows,
            cols: self.cols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        }
    }

    /// Returns the underlying mutable slice if this view is contiguous row-major.
    #[inline]
    pub fn as_contiguous_slice_mut(&mut self) -> Option<&mut [T]> {
        if self.is_empty() {
            Some(&mut [])
        } else if self.is_contiguous_row_major() {
            Some(&mut self.data[self.offset..self.offset + self.rows * self.cols])
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn data_from_offset_mut(&mut self) -> &mut [T] {
        &mut self.data[self.offset..]
    }

    /// Zero-copy mutable transpose view.
    #[inline]
    #[must_use]
    pub fn t_mut(self) -> Self {
        Self {
            data: self.data,
            offset: self.offset,
            rows: self.cols,
            cols: self.rows,
            row_stride: self.col_stride,
            col_stride: self.row_stride,
        }
    }

    /// Zero-copy mutable submatrix slice.
    ///
    /// # Errors
    /// Returns [`MatrixError::OutOfBounds`] if `rows` or `cols` exceeds the view bounds.
    pub fn slice_mut(self, rows: Range<usize>, cols: Range<usize>) -> Result<Self> {
        if rows.start > rows.end
            || rows.end > self.rows
            || cols.start > cols.end
            || cols.end > self.cols
        {
            return Err(MatrixError::OutOfBounds {
                index: (rows.end, cols.end),
                shape: (self.rows, self.cols),
            });
        }
        let new_rows = rows.end - rows.start;
        let new_cols = cols.end - cols.start;
        let new_offset = if new_rows == 0 || new_cols == 0 {
            self.offset
        } else {
            self.offset + rows.start * self.row_stride + cols.start * self.col_stride
        };
        Ok(Self {
            data: self.data,
            offset: new_offset,
            rows: new_rows,
            cols: new_cols,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        })
    }

    /// Returns a reference to element `(r, c)`, or `None` if out of bounds.
    #[inline]
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Option<&T> {
        if r < self.rows && c < self.cols {
            Some(&self.data[self.offset + r * self.row_stride + c * self.col_stride])
        } else {
            None
        }
    }

    /// Returns a mutable reference to element `(r, c)`, or `None` if out of bounds.
    #[inline]
    pub fn get_mut(&mut self, r: usize, c: usize) -> Option<&mut T> {
        if r < self.rows && c < self.cols {
            let idx = self.offset + r * self.row_stride + c * self.col_stride;
            Some(&mut self.data[idx])
        } else {
            None
        }
    }

    /// Fills every element in this view with `val`.
    pub fn fill(&mut self, val: T)
    where
        T: Copy,
    {
        if let Some(sl) = self.as_contiguous_slice_mut() {
            sl.fill(val);
            return;
        }
        if self.col_stride == 1 {
            for r in 0..self.rows {
                let start = self.offset + r * self.row_stride;
                self.data[start..start + self.cols].fill(val);
            }
        } else {
            for r in 0..self.rows {
                let base = self.offset + r * self.row_stride;
                for c in 0..self.cols {
                    self.data[base + c * self.col_stride] = val;
                }
            }
        }
    }
}

impl<T: Ring> MatrixViewMut<'_, T> {
    /// In-place scalar multiplication `self *= alpha`.
    pub fn scale_in_place(&mut self, alpha: T) {
        if let Some(sl) = self.as_contiguous_slice_mut() {
            for x in sl {
                *x *= alpha;
            }
            return;
        }
        if self.col_stride == 1 {
            for r in 0..self.rows {
                let start = self.offset + r * self.row_stride;
                for x in &mut self.data[start..start + self.cols] {
                    *x *= alpha;
                }
            }
        } else {
            for r in 0..self.rows {
                let base = self.offset + r * self.row_stride;
                for c in 0..self.cols {
                    self.data[base + c * self.col_stride] *= alpha;
                }
            }
        }
    }
}

impl<T: Ring> MulAssign<T> for MatrixViewMut<'_, T> {
    #[inline]
    fn mul_assign(&mut self, scalar: T) {
        self.scale_in_place(scalar);
    }
}

impl<T> Index<(usize, usize)> for MatrixViewMut<'_, T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        assert!(
            r < self.rows && c < self.cols,
            "index ({r}, {c}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        &self.data[self.offset + r * self.row_stride + c * self.col_stride]
    }
}

impl<T> IndexMut<(usize, usize)> for MatrixViewMut<'_, T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        assert!(
            r < self.rows && c < self.cols,
            "index ({r}, {c}) out of bounds for {}x{}",
            self.rows,
            self.cols
        );
        let idx = self.offset + r * self.row_stride + c * self.col_stride;
        &mut self.data[idx]
    }
}

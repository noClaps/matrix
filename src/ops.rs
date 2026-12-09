//! Tensor-style matrix operations: Kronecker product, 2D broadcasting, axis reductions,
//! and vertical/horizontal concatenation.
//!
//! # Example
//!
//! ```
//! use matrix::{Axis, Matrix};
//!
//! let a = Matrix::from_rows(&[&[1.0f64, 2.0], &[3.0, 4.0]])?;
//! let b = Matrix::from_rows(&[&[0.0f64, 5.0], &[6.0, 7.0]])?;
//!
//! // Kronecker product A ⊗ B
//! let k = a.kron(&b);
//! assert_eq!(k.shape(), (4, 4));
//! assert_eq!(k[(1, 3)], 14.0);
//!
//! // 2D Broadcasting and axis reductions
//! let row_means = a.mean_axis(Axis::Cols)?;
//! let centered = a.broadcast_sub(&row_means)?;
//! assert_eq!(centered.sum_axis(Axis::Cols).as_slice(), &[0.0, 0.0]);
//! # Ok::<(), matrix::MatrixError>(())
//! ```

use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::thread_pool::{ChunkWriter, global_pool};
use crate::traits::{Field, Float, Ring, Scalar};
use crate::view::MatrixView;

/// Axis selector for matrix reductions and concatenation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Reduce along rows (down each column), producing a `1 × cols` result.
    Rows,
    /// Reduce along columns (across each row), producing a `rows × 1` result.
    Cols,
}

/// Computes the Kronecker product `A ⊗ B` of two strided matrix views.
///
/// If `A` is `m × n` and `B` is `p × q`, the result is `(m * p) × (n * q)` with
/// `out[i * p + r, j * q + s] = A[i, j] * B[r, s]`.
///
/// Parallelizes across disjoint output row slabs via [`crate::ThreadPool`] in 100% safe Rust.
#[must_use]
pub fn kronecker_views<T: Ring>(lhs: MatrixView<'_, T>, rhs: MatrixView<'_, T>) -> Matrix<T> {
    let (lhs_rows, lhs_cols) = lhs.shape();
    let (rhs_rows, rhs_cols) = rhs.shape();
    let out_rows = lhs_rows * rhs_rows;
    let out_cols = lhs_cols * rhs_cols;
    let total = out_rows * out_cols;
    if total == 0 {
        return Matrix::zeros(out_rows, out_cols);
    }

    let rhs_contig = rhs.col_stride() == 1;
    let lhs_contig = lhs.col_stride() == 1;

    let fill_lhs_rows = |i_start: usize, i_end: usize, writer: &mut ChunkWriter<'_, T>| {
        if rhs_contig && lhs_contig {
            let rhs_data = rhs.data_from_offset();
            let rhs_rs = rhs.row_stride();
            let lhs_data = lhs.data_from_offset();
            let lhs_rs = lhs.row_stride();

            for i in i_start..i_end {
                let a_row = &lhs_data[i * lhs_rs..i * lhs_rs + lhs_cols];
                for r in 0..rhs_rows {
                    let b_row = &rhs_data[r * rhs_rs..r * rhs_rs + rhs_cols];
                    for &a_ij in a_row {
                        writer.write_mapped(b_row, |bv| a_ij * bv);
                    }
                }
            }
        } else if rhs_contig {
            let rhs_data = rhs.data_from_offset();
            let rhs_rs = rhs.row_stride();
            let lhs_data = lhs.data_from_offset();
            let lhs_rs = lhs.row_stride();
            let lhs_cs = lhs.col_stride();

            for i in i_start..i_end {
                for r in 0..rhs_rows {
                    let b_row = &rhs_data[r * rhs_rs..r * rhs_rs + rhs_cols];
                    for j in 0..lhs_cols {
                        let a_ij = lhs_data[i * lhs_rs + j * lhs_cs];
                        writer.write_mapped(b_row, |bv| a_ij * bv);
                    }
                }
            }
        } else {
            for i in i_start..i_end {
                for r in 0..rhs_rows {
                    for j in 0..lhs_cols {
                        let a_ij = lhs[(i, j)];
                        for s in 0..rhs_cols {
                            writer.push(a_ij * rhs[(r, s)]);
                        }
                    }
                }
            }
        }
    };

    // Cap participating threads to 4 with dynamic work-stealing slabs for memory-write-bound
    // Kronecker products so P-cores saturate DRAM write bandwidth without E-core tail stalls.
    let pool = global_pool();
    let out = if total >= 65_536 && lhs_rows >= 4 && pool.num_threads() > 1 {
        let max_t = pool.num_threads().min(4);
        let num_tasks = (max_t * 4).min(lhs_rows);
        let rows_per_task = lhs_rows.div_ceil(num_tasks);
        let chunk_elems = rows_per_task * rhs_rows * out_cols;
        pool.parallel_init_vec_capped(max_t, total, chunk_elems, |tid, writer| {
            let i_start = tid * rows_per_task;
            let i_end = (i_start + rows_per_task).min(lhs_rows);
            fill_lhs_rows(i_start, i_end, writer);
        })
    } else {
        kronecker_serial(lhs, rhs, total)
    };

    Matrix::from_vec_unchecked(out_rows, out_cols, out)
}

fn kronecker_serial<T: Ring>(
    lhs: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    total: usize,
) -> Vec<T> {
    let (lhs_rows, lhs_cols) = lhs.shape();
    let (rhs_rows, rhs_cols) = rhs.shape();
    let mut out = Vec::with_capacity(total);
    if rhs.col_stride() == 1 && lhs.col_stride() == 1 {
        let rhs_data = rhs.data_from_offset();
        let rhs_rs = rhs.row_stride();
        let lhs_data = lhs.data_from_offset();
        let lhs_rs = lhs.row_stride();
        for i in 0..lhs_rows {
            let a_row = &lhs_data[i * lhs_rs..i * lhs_rs + lhs_cols];
            for r in 0..rhs_rows {
                let b_row = &rhs_data[r * rhs_rs..r * rhs_rs + rhs_cols];
                for &a_ij in a_row {
                    out.extend(b_row.iter().map(|&bv| a_ij * bv));
                }
            }
        }
    } else if rhs.col_stride() == 1 {
        let rhs_data = rhs.data_from_offset();
        let rhs_rs = rhs.row_stride();
        let lhs_data = lhs.data_from_offset();
        let lhs_rs = lhs.row_stride();
        let lhs_cs = lhs.col_stride();
        for i in 0..lhs_rows {
            for r in 0..rhs_rows {
                let b_row = &rhs_data[r * rhs_rs..r * rhs_rs + rhs_cols];
                for j in 0..lhs_cols {
                    let a_ij = lhs_data[i * lhs_rs + j * lhs_cs];
                    out.extend(b_row.iter().map(|&bv| a_ij * bv));
                }
            }
        }
    } else {
        for i in 0..lhs_rows {
            for r in 0..rhs_rows {
                for j in 0..lhs_cols {
                    let a_ij = lhs[(i, j)];
                    for s in 0..rhs_cols {
                        out.push(a_ij * rhs[(r, s)]);
                    }
                }
            }
        }
    }
    out
}

/// Computes the 2D broadcast output shape for two shapes, following `NumPy` broadcasting rules.
///
/// # Errors
/// Returns [`MatrixError::BroadcastIncompatible`] if the shapes cannot be broadcast together.
pub fn broadcast_shape(lhs: (usize, usize), rhs: (usize, usize)) -> Result<(usize, usize)> {
    let rows = if lhs.0 == rhs.0 {
        lhs.0
    } else if lhs.0 == 1 {
        rhs.0
    } else if rhs.0 == 1 {
        lhs.0
    } else {
        return Err(MatrixError::BroadcastIncompatible { lhs, rhs });
    };
    let cols = if lhs.1 == rhs.1 {
        lhs.1
    } else if lhs.1 == 1 {
        rhs.1
    } else if rhs.1 == 1 {
        lhs.1
    } else {
        return Err(MatrixError::BroadcastIncompatible { lhs, rhs });
    };
    Ok((rows, cols))
}

impl<T: Scalar> Matrix<T> {
    /// Vertically concatenates matrices with identical column counts (`vstack`).
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if any matrix has a different column count.
    pub fn vstack(matrices: &[&Matrix<T>]) -> Result<Self> {
        if matrices.is_empty() {
            return Ok(Self::zeros_shape(0, 0));
        }
        let cols = matrices[0].cols();
        let mut total_rows = 0usize;
        for m in matrices {
            if m.cols() != cols {
                return Err(MatrixError::DimensionMismatch {
                    expected: (m.rows(), cols),
                    actual: m.shape(),
                });
            }
            total_rows += m.rows();
        }
        let mut data = Vec::with_capacity(total_rows * cols);
        for m in matrices {
            data.extend_from_slice(m.as_slice());
        }
        Ok(Self::from_vec_unchecked(total_rows, cols, data))
    }

    /// Horizontally concatenates matrices with identical row counts (`hstack`).
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if any matrix has a different row count.
    pub fn hstack(matrices: &[&Matrix<T>]) -> Result<Self> {
        if matrices.is_empty() {
            return Ok(Self::zeros_shape(0, 0));
        }
        let rows = matrices[0].rows();
        let mut total_cols = 0usize;
        for m in matrices {
            if m.rows() != rows {
                return Err(MatrixError::DimensionMismatch {
                    expected: (rows, m.cols()),
                    actual: m.shape(),
                });
            }
            total_cols += m.cols();
        }
        let mut data = Vec::with_capacity(rows * total_cols);
        for r in 0..rows {
            for m in matrices {
                data.extend_from_slice(m.row(r));
            }
        }
        Ok(Self::from_vec_unchecked(rows, total_cols, data))
    }

    /// Generic `NumPy`-style 2D broadcast binary operation.
    ///
    /// # Errors
    /// Returns [`MatrixError::BroadcastIncompatible`] if `self.shape()` and `rhs.shape()`
    /// are not broadcast-compatible.
    pub fn broadcast_zip<U: Scalar, V: Scalar, F: FnMut(T, U) -> V>(
        &self,
        rhs: &Matrix<U>,
        mut f: F,
    ) -> Result<Matrix<V>> {
        let (rows, cols) = broadcast_shape(self.shape(), rhs.shape())?;
        let mut data = Vec::with_capacity(rows * cols);
        let lhs_row_mask = if self.rows() == 1 { 0 } else { usize::MAX };
        let lhs_col_mask = if self.cols() == 1 { 0 } else { usize::MAX };
        let rhs_row_mask = if rhs.rows() == 1 { 0 } else { usize::MAX };
        let rhs_col_mask = if rhs.cols() == 1 { 0 } else { usize::MAX };

        let lhs_slice = self.as_slice();
        let rhs_slice = rhs.as_slice();
        let lhs_width = self.cols();
        let rhs_width = rhs.cols();

        for r in 0..rows {
            let lhs_off = (r & lhs_row_mask) * lhs_width;
            let rhs_off = (r & rhs_row_mask) * rhs_width;
            if lhs_col_mask != 0 && rhs_col_mask != 0 {
                let lhs_row = &lhs_slice[lhs_off..lhs_off + cols];
                let rhs_row = &rhs_slice[rhs_off..rhs_off + cols];
                for c in 0..cols {
                    data.push(f(lhs_row[c], rhs_row[c]));
                }
            } else {
                for c in 0..cols {
                    let lv = lhs_slice[lhs_off + (c & lhs_col_mask)];
                    let rv = rhs_slice[rhs_off + (c & rhs_col_mask)];
                    data.push(f(lv, rv));
                }
            }
        }
        Ok(Matrix::from_vec_unchecked(rows, cols, data))
    }
}

impl<T: Ring> Matrix<T> {
    /// Broadcast addition (`(m, n) + (1, n)`, `(m, n) + (m, 1)`, etc.).
    ///
    /// # Errors
    /// Returns [`MatrixError::BroadcastIncompatible`] if shapes are incompatible.
    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.try_add(rhs);
        }
        self.broadcast_zip(rhs, |a, b| a + b)
    }

    /// Broadcast subtraction.
    ///
    /// # Errors
    /// Returns [`MatrixError::BroadcastIncompatible`] if shapes are incompatible.
    pub fn broadcast_sub(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.try_sub(rhs);
        }
        self.broadcast_zip(rhs, |a, b| a - b)
    }

    /// Broadcast elementwise multiplication.
    ///
    /// # Errors
    /// Returns [`MatrixError::BroadcastIncompatible`] if shapes are incompatible.
    pub fn broadcast_mul(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.hadamard(rhs);
        }
        self.broadcast_zip(rhs, |a, b| a * b)
    }

    /// Sum along `axis`:
    /// - `Axis::Rows` sums down each column -> `1 × cols`
    /// - `Axis::Cols` sums across each row -> `rows × 1`
    #[must_use]
    pub fn sum_axis(&self, axis: Axis) -> Self {
        match axis {
            Axis::Rows => {
                let mut acc = vec![T::zero(); self.cols()];
                for r in 0..self.rows() {
                    let row = self.row(r);
                    for (a, &v) in acc.iter_mut().zip(row.iter()) {
                        *a += v;
                    }
                }
                Self::from_vec_unchecked(1, self.cols(), acc)
            }
            Axis::Cols => {
                let mut acc = Vec::with_capacity(self.rows());
                for r in 0..self.rows() {
                    let mut s = T::zero();
                    for &v in self.row(r) {
                        s += v;
                    }
                    acc.push(s);
                }
                Self::from_vec_unchecked(self.rows(), 1, acc)
            }
        }
    }
}

impl<T: Field> Matrix<T> {
    /// Broadcast elementwise division.
    ///
    /// # Errors
    /// Returns [`MatrixError::BroadcastIncompatible`] if shapes are incompatible.
    pub fn broadcast_div(&self, rhs: &Self) -> Result<Self> {
        if self.shape() == rhs.shape() {
            return self.elementwise_div(rhs);
        }
        self.broadcast_zip(rhs, |a, b| a / b)
    }
}

impl<T: Float> Matrix<T> {
    /// Mean along `axis`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the reduced axis has length 0.
    pub fn mean_axis(&self, axis: Axis) -> Result<Self> {
        let denom = match axis {
            Axis::Rows => self.rows(),
            Axis::Cols => self.cols(),
        };
        if denom == 0 {
            return Err(MatrixError::InvalidArgument(
                "mean_axis over zero-length axis",
            ));
        }
        let inv = T::one() / T::from_usize(denom);
        Ok(self.sum_axis(axis).scale(inv))
    }

    /// Minimum along `axis`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the reduced axis has length 0.
    pub fn min_axis(&self, axis: Axis) -> Result<Self> {
        match axis {
            Axis::Rows => {
                if self.rows() == 0 {
                    return Err(MatrixError::InvalidArgument("min_axis on 0 rows"));
                }
                let mut acc = self.row(0).to_vec();
                for r in 1..self.rows() {
                    for (a, &v) in acc.iter_mut().zip(self.row(r).iter()) {
                        *a = a.min_val(v);
                    }
                }
                Ok(Self::from_vec_unchecked(1, self.cols(), acc))
            }
            Axis::Cols => {
                if self.cols() == 0 {
                    return Err(MatrixError::InvalidArgument("min_axis on 0 cols"));
                }
                let mut acc = Vec::with_capacity(self.rows());
                for r in 0..self.rows() {
                    let row = self.row(r);
                    let mut best = row[0];
                    for &v in &row[1..] {
                        best = best.min_val(v);
                    }
                    acc.push(best);
                }
                Ok(Self::from_vec_unchecked(self.rows(), 1, acc))
            }
        }
    }

    /// Maximum along `axis`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the reduced axis has length 0.
    pub fn max_axis(&self, axis: Axis) -> Result<Self> {
        match axis {
            Axis::Rows => {
                if self.rows() == 0 {
                    return Err(MatrixError::InvalidArgument("max_axis on 0 rows"));
                }
                let mut acc = self.row(0).to_vec();
                for r in 1..self.rows() {
                    for (a, &v) in acc.iter_mut().zip(self.row(r).iter()) {
                        *a = a.max_val(v);
                    }
                }
                Ok(Self::from_vec_unchecked(1, self.cols(), acc))
            }
            Axis::Cols => {
                if self.cols() == 0 {
                    return Err(MatrixError::InvalidArgument("max_axis on 0 cols"));
                }
                let mut acc = Vec::with_capacity(self.rows());
                for r in 0..self.rows() {
                    let row = self.row(r);
                    let mut best = row[0];
                    for &v in &row[1..] {
                        best = best.max_val(v);
                    }
                    acc.push(best);
                }
                Ok(Self::from_vec_unchecked(self.rows(), 1, acc))
            }
        }
    }

    /// Index of the maximum element along `axis`.
    ///
    /// # Errors
    /// Returns [`MatrixError::InvalidArgument`] if the reduced axis has length 0.
    pub fn argmax_axis(&self, axis: Axis) -> Result<Vec<usize>> {
        match axis {
            Axis::Rows => {
                if self.rows() == 0 {
                    return Err(MatrixError::InvalidArgument("argmax_axis on 0 rows"));
                }
                let mut best_val = self.row(0).to_vec();
                let mut best_idx = vec![0usize; self.cols()];
                for r in 1..self.rows() {
                    for (c, &v) in self.row(r).iter().enumerate() {
                        if v > best_val[c] {
                            best_val[c] = v;
                            best_idx[c] = r;
                        }
                    }
                }
                Ok(best_idx)
            }
            Axis::Cols => {
                if self.cols() == 0 {
                    return Err(MatrixError::InvalidArgument("argmax_axis on 0 cols"));
                }
                let mut out = Vec::with_capacity(self.rows());
                for r in 0..self.rows() {
                    let row = self.row(r);
                    let mut best_val = row[0];
                    let mut best_idx = 0usize;
                    for (c, &v) in row.iter().enumerate().skip(1) {
                        if v > best_val {
                            best_val = v;
                            best_idx = c;
                        }
                    }
                    out.push(best_idx);
                }
                Ok(out)
            }
        }
    }
}

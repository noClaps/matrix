use crate::error::{MatrixError, Result};
use crate::gemm::{gemm_sub, syrk_lower_sub};
use crate::matrix::Matrix;
use crate::submat::{SubMatMut, SubMatRef};
use crate::thread_pool::global_pool;
use crate::traits::Float;
use crate::vector::ColVector;

/// Cholesky decomposition `A = L * L^T` for symmetric positive definite matrices.
///
/// Reads the lower triangle of `A` and uses a recursive Level-3 algorithm delegating
/// `TRSM` and lower-triangular `SYRK` updates (`A22 -= L21 * L21^T`) to the zero-copy
/// multi-threaded SIMD GEMM/SYRK engine.
///
/// # Example
///
/// ```
/// use matrix::{Cholesky, Matrix, matmul_views};
///
/// let a = Matrix::from_rows(&[
///     &[4.0f64, 12.0, -16.0],
///     &[12.0, 37.0, -43.0],
///     &[-16.0, -43.0, 98.0],
/// ])?;
/// let chol = Cholesky::decompose(&a)?;
/// let recon = matmul_views(chol.l().as_view(), chol.l().t())?;
/// assert!((recon[(2, 2)] - 98.0).abs() < 1e-12);
/// assert!((chol.det() - 36.0).abs() < 1e-10);
/// # Ok::<(), matrix::MatrixError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Cholesky<T> {
    l: Matrix<T>,
}

/// Fast unblocked row-major Cholesky-Banachiewicz on a `dim × dim` block `a`.
/// Every inner dot product is 100% row-contiguous SIMD (`T::dot_contiguous`).
fn cholesky_unblocked<T: Float>(mut a: SubMatMut<'_, T>) -> Result<()> {
    let dim = a.rows();
    debug_assert_eq!(dim, a.cols());
    let mut inv_diag = [T::zero(); 64];
    let mut inv_diag_vec = Vec::new();
    let inv_d: &mut [T] = if dim <= 64 {
        &mut inv_diag[..dim]
    } else {
        inv_diag_vec.resize(dim, T::zero());
        &mut inv_diag_vec
    };

    for i in 0..dim {
        let (prev, mut rest) = a.rb_mut().split_at_row_mut(i);
        let row_i = &mut rest.row_mut(0)[..=i];
        for j in 0..i {
            let row_j = &prev.row(j)[..j];
            let dot = T::dot_contiguous(&row_i[..j], row_j);
            row_i[j] = (row_i[j] - dot) * inv_d[j];
        }
        let norm_sq = T::dot_contiguous(&row_i[..i], &row_i[..i]);
        let diag_sq = row_i[i] - norm_sq;
        if diag_sq <= T::zero() || !diag_sq.is_finite() {
            return Err(MatrixError::NotPositiveDefinite);
        }
        let d = diag_sq.sqrt();
        row_i[i] = d;
        inv_d[i] = d.inv();
    }
    Ok(())
}

/// Solves `X * L^T = B` in place (`B <- B * L^{-T}`) where `L` is `k × k` lower-triangular
/// and `B` is `m × k` (both row-major, disjoint submatrices).
#[allow(clippy::many_single_char_names)]
fn trsm_right_lower_trans<T: Float>(l: SubMatRef<'_, T>, mut b: SubMatMut<'_, T>) {
    const BASE: usize = 32;
    let m = b.rows();
    let k = b.cols();
    debug_assert_eq!((k, k), (l.rows(), l.cols()));
    if m == 0 || k == 0 {
        return;
    }
    if k <= BASE {
        // Precompute inverse diagonal of L once
        let mut inv_diag = [T::zero(); BASE];
        for (j, slot) in inv_diag.iter_mut().enumerate().take(k) {
            *slot = l.get(j, j).inv();
        }

        let solve_chunk = |mut chunk: SubMatMut<'_, T>| {
            let rows = chunk.rows();
            // Process 4 rows at a time to reuse each `l_row_j` across 4 rows in registers
            let mut r = 0;
            while r + 4 <= rows {
                let (r0, r1, r2, r3) = chunk.rows4_mut(r);
                for j in 0..k {
                    let l_row = &l.row(j)[..j];
                    let [d0, d1, d2, d3] =
                        T::dot4_contiguous(&r0[..j], &r1[..j], &r2[..j], &r3[..j], l_row);
                    let id = inv_diag[j];
                    r0[j] = (r0[j] - d0) * id;
                    r1[j] = (r1[j] - d1) * id;
                    r2[j] = (r2[j] - d2) * id;
                    r3[j] = (r3[j] - d3) * id;
                }
                r += 4;
            }
            while r < rows {
                let row = chunk.row_mut(r);
                for j in 0..k {
                    let l_row = &l.row(j)[..j];
                    let dot = T::dot_contiguous(&row[..j], l_row);
                    row[j] = (row[j] - dot) * inv_diag[j];
                }
                r += 1;
            }
        };

        let pool = global_pool();
        if m >= 48 && m * k * k >= 32_768 && pool.num_threads() > 1 {
            let num_tasks = (pool.num_threads() * 2).min(m.div_ceil(8));
            let chunk_rows = m.div_ceil(num_tasks);
            b.par_for_row_chunks_mut(chunk_rows, |_, chunk| solve_chunk(chunk));
        } else {
            solve_chunk(b);
        }
        return;
    }

    // Recursive Level-3 TRSM: split L into L00 (k1×k1), L10 (k2×k1), L11 (k2×k2)
    let k1 = ((k / 2) & !7).max(8);
    let (l_top, l_bot) = l.split_at_row(k1);
    let (l00, _) = l_top.split_at_col(k1);
    let (l10, l11) = l_bot.split_at_col(k1);
    let (mut b0, mut b1) = b.split_at_col_mut(k1);

    // 1. B0 = B0 * L00^{-T}
    trsm_right_lower_trans(l00, b0.rb_mut());
    // 2. B1 -= B0 * L10^T
    gemm_sub(-T::one(), b0.as_ref(), l10.t(), T::one(), b1.rb_mut());
    // 3. B1 = B1 * L11^{-T}
    trsm_right_lower_trans(l11, b1);
}

/// Recursive Cholesky factorization of a `dim × dim` lower-triangular block `a`.
fn cholesky_rec<T: Float>(a: SubMatMut<'_, T>) -> Result<()> {
    const BASE: usize = 32;
    let dim = a.rows();
    debug_assert_eq!(dim, a.cols());
    if dim == 0 {
        return Ok(());
    }
    if dim <= BASE {
        return cholesky_unblocked(a);
    }

    let n1 = ((dim / 2) & !7).max(8);
    let (mut a11, _, mut a21, mut a22) = a.split_at_mut(n1, n1);

    // 1. Factor A11 = L11 * L11^T
    cholesky_rec(a11.rb_mut())?;
    // 2. Solve L21 = A21 * L11^{-T}
    trsm_right_lower_trans(a11.as_ref(), a21.rb_mut());
    // 3. Symmetric lower-triangular rank-k update: A22_lower -= L21 * L21^T
    syrk_lower_sub(-T::one(), a21.as_ref(), T::one(), a22.rb_mut());
    // 4. Factor A22 = L22 * L22^T
    cholesky_rec(a22)?;
    Ok(())
}

impl<T: Float> Cholesky<T> {
    /// Computes the lower-triangular Cholesky factor `L` such that `A = L * L^T`.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `a` is not square, or
    /// [`MatrixError::NotPositiveDefinite`] if `a` is not symmetric positive definite.
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        if !a.is_square() {
            return Err(MatrixError::NotSquare {
                rows: a.rows(),
                cols: a.cols(),
            });
        }
        let dim = a.rows();
        if dim == 0 {
            return Ok(Self {
                l: Matrix::zeros(0, 0),
            });
        }
        // O(1)-probed diagonal fast path: L = diag(sqrt(a_ii)) in O(n)
        if a.is_diagonal() {
            let mut lower = Matrix::zeros(dim, dim);
            for i in 0..dim {
                let d = a[(i, i)];
                if d <= T::zero() || !d.is_finite() {
                    return Err(MatrixError::NotPositiveDefinite);
                }
                lower[(i, i)] = d.sqrt();
            }
            return Ok(Self { l: lower });
        }

        let mut lower = a.clone();

        // Factor lower triangle in place recursively (reads only lower triangle of `lower`)
        cholesky_rec(SubMatMut::from_matrix(&mut lower))?;

        // Zero strict upper triangle in one sequential pass
        let slice = lower.as_mut_slice();
        for row in 0..dim {
            slice[row * dim + row + 1..(row + 1) * dim].fill(T::zero());
        }

        Ok(Self { l: lower })
    }

    /// Returns the lower-triangular factor `L`.
    #[inline]
    #[must_use]
    pub fn l(&self) -> &Matrix<T> {
        &self.l
    }

    /// Determinant `det(A) = (prod_i L_{ii})^2`.
    #[must_use]
    pub fn det(&self) -> T {
        let mut prod = T::one();
        for i in 0..self.l.rows() {
            prod *= self.l[(i, i)];
        }
        prod * prod
    }

    /// Solves `A * X = B` (`L * L^T * X = B`).
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.rows() != self.l().rows()`.
    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        let n = self.l.rows();
        if b.rows() != n {
            return Err(MatrixError::DimensionMismatch {
                expected: (n, b.cols()),
                actual: b.shape(),
            });
        }
        let nrhs = b.cols();
        let mut x = b.clone();

        // Forward substitution: L * Y = B
        for i in 0..n {
            for k in 0..i {
                let lik = self.l[(i, k)];
                if !lik.is_zero() {
                    let neg_lik = -lik;
                    let data = x.as_mut_slice();
                    let (top, bot) = data.split_at_mut(i * nrhs);
                    T::axpy_contiguous(neg_lik, &top[k * nrhs..(k + 1) * nrhs], &mut bot[..nrhs]);
                }
            }
            let inv_d = self.l[(i, i)].inv();
            for v in x.row_mut(i) {
                *v *= inv_d;
            }
        }

        // Backward substitution: L^T * X = Y
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let lki = self.l[(k, i)];
                if !lki.is_zero() {
                    let neg_lki = -lki;
                    let data = x.as_mut_slice();
                    let (top, bot) = data.split_at_mut(k * nrhs);
                    T::axpy_contiguous(neg_lki, &bot[..nrhs], &mut top[i * nrhs..(i + 1) * nrhs]);
                }
            }
            let inv_d = self.l[(i, i)].inv();
            for v in x.row_mut(i) {
                *v *= inv_d;
            }
        }

        Ok(x)
    }

    /// Solves `A * x = b` (`L * L^T * x = b`) for a column vector `b`, returning a [`ColVector<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.len() != self.l().rows()`.
    #[inline]
    pub fn solve_vec(&self, b: &ColVector<T>) -> Result<ColVector<T>> {
        Ok(ColVector::from_matrix_unchecked(self.solve(b.as_matrix())?))
    }

    /// Computes `A^{-1}` using the Cholesky factor.
    ///
    /// # Errors
    /// Never fails for a valid Cholesky factor (propagates [`Self::solve`] signature).
    pub fn inverse(&self) -> Result<Matrix<T>> {
        let n = self.l.rows();
        self.solve(&Matrix::eye(n))
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the Cholesky decomposition `A = L * L^T` for a symmetric positive definite matrix.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] or [`MatrixError::NotPositiveDefinite`].
    #[inline]
    pub fn cholesky(&self) -> Result<Cholesky<T>> {
        Cholesky::decompose(self)
    }
}

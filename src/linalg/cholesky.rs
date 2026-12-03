use crate::error::{MatrixError, Result};
use crate::gemm::{SyncMutPtr, gemm_raw, syrk_lower_raw};
use crate::matrix::Matrix;
use crate::thread_pool::global_pool;
use crate::traits::Float;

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

/// Fast unblocked row-major Cholesky-Banachiewicz on a `dim × dim` block at `base` with stride `ld`.
/// Every inner dot product is 100% row-contiguous SIMD (`T::dot_contiguous`).
unsafe fn cholesky_unblocked<T: Float>(base: *mut T, ld: usize, dim: usize) -> Result<()> {
    let mut inv_diag = [T::zero(); 64];
    let mut inv_diag_vec = Vec::new();
    let inv_d: &mut [T] = if dim <= 64 {
        &mut inv_diag[..dim]
    } else {
        inv_diag_vec.resize(dim, T::zero());
        &mut inv_diag_vec
    };

    for i in 0..dim {
        let row_i = unsafe { std::slice::from_raw_parts_mut(base.add(i * ld), i + 1) };
        for j in 0..i {
            let row_j = unsafe { std::slice::from_raw_parts(base.add(j * ld), j) };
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
/// and `B` is `m × k` (both row-major with row stride `ld`, disjoint submatrices).
#[allow(clippy::too_many_lines)]
unsafe fn trsm_right_lower_trans<T: Float>(
    l_ptr: *const T,
    b_ptr: *mut T,
    ld: usize,
    m: usize,
    k: usize,
) {
    const BASE: usize = 32;
    if m == 0 || k == 0 {
        return;
    }
    if k <= BASE {
        // Precompute inverse diagonal of L once
        let mut inv_diag = [T::zero(); BASE];
        for (j, slot) in inv_diag.iter_mut().enumerate().take(k) {
            *slot = unsafe { (*l_ptr.add(j * ld + j)).inv() };
        }

        let solve_rows = |r_start: usize, r_end: usize| {
            // Process 4 rows at a time to reuse each `l_row_j` across 4 rows in registers
            let mut r = r_start;
            while r + 4 <= r_end {
                let r0 = unsafe { std::slice::from_raw_parts_mut(b_ptr.add(r * ld), k) };
                let r1 = unsafe { std::slice::from_raw_parts_mut(b_ptr.add((r + 1) * ld), k) };
                let r2 = unsafe { std::slice::from_raw_parts_mut(b_ptr.add((r + 2) * ld), k) };
                let r3 = unsafe { std::slice::from_raw_parts_mut(b_ptr.add((r + 3) * ld), k) };
                for j in 0..k {
                    let l_row = unsafe { std::slice::from_raw_parts(l_ptr.add(j * ld), j) };
                    let d0 = T::dot_contiguous(&r0[..j], l_row);
                    let d1 = T::dot_contiguous(&r1[..j], l_row);
                    let d2 = T::dot_contiguous(&r2[..j], l_row);
                    let d3 = T::dot_contiguous(&r3[..j], l_row);
                    let id = inv_diag[j];
                    r0[j] = (r0[j] - d0) * id;
                    r1[j] = (r1[j] - d1) * id;
                    r2[j] = (r2[j] - d2) * id;
                    r3[j] = (r3[j] - d3) * id;
                }
                r += 4;
            }
            while r < r_end {
                let row = unsafe { std::slice::from_raw_parts_mut(b_ptr.add(r * ld), k) };
                for j in 0..k {
                    let l_row = unsafe { std::slice::from_raw_parts(l_ptr.add(j * ld), j) };
                    let dot = T::dot_contiguous(&row[..j], l_row);
                    row[j] = (row[j] - dot) * inv_diag[j];
                }
                r += 1;
            }
        };

        let pool = global_pool();
        if m >= 48 && m * k * k >= 32_768 && pool.num_threads() > 1 {
            let b_sync = SyncMutPtr(b_ptr);
            let l_sync = SyncMutPtr(l_ptr.cast_mut());
            let num_tasks = (pool.num_threads() * 2).min(m.div_ceil(8));
            let chunk = m.div_ceil(num_tasks);
            let actual = m.div_ceil(chunk);
            pool.parallel_for(actual, |tid| {
                let r0 = tid * chunk;
                let r1 = (r0 + chunk).min(m);
                let l_s = l_sync;
                let b_s = b_sync;
                let lp: *const T = l_s.0.cast_const();
                let bp: *mut T = b_s.0;
                let mut r = r0;
                while r + 4 <= r1 {
                    let row0 = unsafe { std::slice::from_raw_parts_mut(bp.add(r * ld), k) };
                    let row1 = unsafe { std::slice::from_raw_parts_mut(bp.add((r + 1) * ld), k) };
                    let row2 = unsafe { std::slice::from_raw_parts_mut(bp.add((r + 2) * ld), k) };
                    let row3 = unsafe { std::slice::from_raw_parts_mut(bp.add((r + 3) * ld), k) };
                    for j in 0..k {
                        let l_row = unsafe { std::slice::from_raw_parts(lp.add(j * ld), j) };
                        let d0 = T::dot_contiguous(&row0[..j], l_row);
                        let d1 = T::dot_contiguous(&row1[..j], l_row);
                        let d2 = T::dot_contiguous(&row2[..j], l_row);
                        let d3 = T::dot_contiguous(&row3[..j], l_row);
                        let id = inv_diag[j];
                        row0[j] = (row0[j] - d0) * id;
                        row1[j] = (row1[j] - d1) * id;
                        row2[j] = (row2[j] - d2) * id;
                        row3[j] = (row3[j] - d3) * id;
                    }
                    r += 4;
                }
                while r < r1 {
                    let row = unsafe { std::slice::from_raw_parts_mut(bp.add(r * ld), k) };
                    for j in 0..k {
                        let l_row = unsafe { std::slice::from_raw_parts(lp.add(j * ld), j) };
                        let dot = T::dot_contiguous(&row[..j], l_row);
                        row[j] = (row[j] - dot) * inv_diag[j];
                    }
                    r += 1;
                }
            });
        } else {
            solve_rows(0, m);
        }
        return;
    }

    // Recursive Level-3 TRSM: split L into L00 (k1×k1), L10 (k2×k1), L11 (k2×k2)
    let k1 = ((k / 2) & !7).max(8);
    let k2 = k - k1;
    let l00 = l_ptr;
    let l10 = unsafe { l_ptr.add(k1 * ld) };
    let l11 = unsafe { l_ptr.add(k1 * ld + k1) };
    let b0 = b_ptr;
    let b1 = unsafe { b_ptr.add(k1) };

    // 1. B0 = B0 * L00^{-T}
    unsafe {
        trsm_right_lower_trans(l00, b0, ld, m, k1);
    }
    // 2. B1 -= B0 * L10^T (note L10^T has row_stride = 1, col_stride = ld)
    unsafe {
        gemm_raw(
            m,
            k2,
            k1,
            -T::one(),
            b0.cast_const(),
            ld,
            1,
            l10,
            1,
            ld,
            T::one(),
            b1,
            ld,
            1,
        );
    }
    // 3. B1 = B1 * L11^{-T}
    unsafe {
        trsm_right_lower_trans(l11, b1, ld, m, k2);
    }
}

/// Recursive Cholesky factorization of a `dim × dim` lower-triangular block at `base` (stride `ld`).
unsafe fn cholesky_rec<T: Float>(base: *mut T, ld: usize, dim: usize) -> Result<()> {
    const BASE: usize = 32;
    if dim == 0 {
        return Ok(());
    }
    if dim <= BASE {
        return unsafe { cholesky_unblocked(base, ld, dim) };
    }

    let n1 = ((dim / 2) & !7).max(8);
    let n2 = dim - n1;

    let a11 = base;
    let a21 = unsafe { base.add(n1 * ld) };
    let a22 = unsafe { base.add(n1 * ld + n1) };

    // 1. Factor A11 = L11 * L11^T
    unsafe {
        cholesky_rec(a11, ld, n1)?;
    }
    // 2. Solve L21 = A21 * L11^{-T}
    unsafe {
        trsm_right_lower_trans(a11.cast_const(), a21, ld, n2, n1);
    }
    // 3. Symmetric lower-triangular rank-k update: A22_lower -= L21 * L21^T
    unsafe {
        syrk_lower_raw(n2, n1, -T::one(), a21.cast_const(), ld, T::one(), a22, ld);
    }
    // 4. Factor A22 = L22 * L22^T
    unsafe {
        cholesky_rec(a22, ld, n2)?;
    }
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
        unsafe {
            cholesky_rec(lower.as_mut_slice().as_mut_ptr(), dim, dim)?;
        }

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

use crate::error::{MatrixError, Result};
use crate::gemm::{SyncMutPtr, gemm_raw};
use crate::matrix::Matrix;
use crate::thread_pool::global_pool;
use crate::traits::PivotNorm;

/// LU decomposition with partial pivoting: `P * A = L * U`.
///
/// Works over any `T: PivotNorm` (`f32`, `f64`, [`crate::Complex<f32>`], [`crate::Complex<f64>`]).
/// Uses Toledo's recursive Level-3 partial-pivoted algorithm with L1-compact panel factorization,
/// parallel row permutations, recursive Level-3 `TRSM`, and zero-copy multi-threaded SIMD GEMM.
///
/// # Example
///
/// ```
/// use matrix::{Lu, Matrix};
///
/// let a = Matrix::from_rows(&[
///     &[2.0f64, 1.0, -1.0],
///     &[-3.0, -1.0, 2.0],
///     &[-2.0, 1.0, 2.0],
/// ])?;
/// let b = Matrix::from_col_vec(vec![8.0, -11.0, -3.0]);
/// let lu = Lu::decompose(&a)?;
/// let x = lu.solve(&b)?;
/// assert!((x[(0, 0)] - 2.0).abs() < 1e-12);
/// assert!((x[(1, 0)] - 3.0).abs() < 1e-12);
/// assert!((x[(2, 0)] - (-1.0)).abs() < 1e-12);
/// # Ok::<(), matrix::MatrixError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Lu<T> {
    factors: Matrix<T>,
    pivots: Vec<usize>,
    sign: i8,
    singular: bool,
}

/// Applies row swaps `ipiv[0..k]` (each relative to `base`) to `ncols` contiguous columns at `base`.
/// Parallelizes across independent column slabs when the swap volume is large.
unsafe fn apply_row_swaps<T: Copy + Send + Sync>(
    base: *mut T,
    ld: usize,
    ncols: usize,
    ipiv: &[usize],
) {
    if ncols == 0 || ipiv.is_empty() {
        return;
    }
    let swap_count = ipiv.iter().enumerate().filter(|&(j, &p)| p != j).count();
    if swap_count == 0 {
        return;
    }

    let pool = global_pool();
    if ncols >= 128 && swap_count * ncols >= 8192 && pool.num_threads() > 1 {
        let base_sync = SyncMutPtr(base);
        let num_tasks = pool.num_threads().min(ncols.div_ceil(64));
        let col_chunk = ncols.div_ceil(num_tasks);
        let actual = ncols.div_ceil(col_chunk);
        pool.parallel_for(actual, |tid| {
            let c0 = tid * col_chunk;
            let len = (ncols - c0).min(col_chunk);
            let bs = base_sync;
            let bp = bs.0;
            for (j, &piv) in ipiv.iter().enumerate() {
                if piv != j {
                    let r1 = unsafe { std::slice::from_raw_parts_mut(bp.add(j * ld + c0), len) };
                    let r2 = unsafe { std::slice::from_raw_parts_mut(bp.add(piv * ld + c0), len) };
                    r1.swap_with_slice(r2);
                }
            }
        });
    } else {
        for (j, &piv) in ipiv.iter().enumerate() {
            if piv != j {
                let r1 = unsafe { std::slice::from_raw_parts_mut(base.add(j * ld), ncols) };
                let r2 = unsafe { std::slice::from_raw_parts_mut(base.add(piv * ld), ncols) };
                r1.swap_with_slice(r2);
            }
        }
    }
}

/// Solves `L * X = B` in place (`B <- L^{-1} * B`) where `L` is `k × k` unit lower-triangular
/// and `B` is `k × n` (both row-major with row stride `ld`, disjoint submatrices).
#[allow(clippy::too_many_lines)]
unsafe fn trsm_left_unit_lower<T: PivotNorm>(
    l_ptr: *const T,
    b_ptr: *mut T,
    ld: usize,
    k: usize,
    n: usize,
) {
    const BASE: usize = 32;
    if k <= 1 || n == 0 {
        return;
    }
    if k <= BASE {
        let pool = global_pool();
        if n >= 64 && k * n >= 4096 && pool.num_threads() > 1 {
            let l_sync = SyncMutPtr(l_ptr.cast_mut());
            let b_sync = SyncMutPtr(b_ptr);
            let num_tasks = (pool.num_threads() * 2).min(n.div_ceil(32));
            let col_chunk = n.div_ceil(num_tasks);
            let actual = n.div_ceil(col_chunk);
            pool.parallel_for(actual, |tid| {
                let c0 = tid * col_chunk;
                let c1 = (c0 + col_chunk).min(n);
                let len = c1 - c0;
                let l_s = l_sync;
                let b_s = b_sync;
                let lp: *const T = l_s.0.cast_const();
                let bp: *mut T = b_s.0;
                for i in 1..k {
                    let dst = unsafe { std::slice::from_raw_parts_mut(bp.add(i * ld + c0), len) };
                    let mut p = 0;
                    while p + 4 <= i {
                        let a = unsafe {
                            [
                                -*lp.add(i * ld + p),
                                -*lp.add(i * ld + p + 1),
                                -*lp.add(i * ld + p + 2),
                                -*lp.add(i * ld + p + 3),
                            ]
                        };
                        unsafe {
                            let s0 = std::slice::from_raw_parts(bp.add(p * ld + c0), len);
                            let s1 = std::slice::from_raw_parts(bp.add((p + 1) * ld + c0), len);
                            let s2 = std::slice::from_raw_parts(bp.add((p + 2) * ld + c0), len);
                            let s3 = std::slice::from_raw_parts(bp.add((p + 3) * ld + c0), len);
                            T::axpy4_contiguous(a, s0, s1, s2, s3, dst);
                        }
                        p += 4;
                    }
                    while p < i {
                        let lip = unsafe { *lp.add(i * ld + p) };
                        if !lip.is_zero() {
                            let src =
                                unsafe { std::slice::from_raw_parts(bp.add(p * ld + c0), len) };
                            T::axpy_contiguous(-lip, src, dst);
                        }
                        p += 1;
                    }
                }
            });
        } else {
            for i in 1..k {
                let dst = unsafe { std::slice::from_raw_parts_mut(b_ptr.add(i * ld), n) };
                let mut p = 0;
                while p + 4 <= i {
                    let a = unsafe {
                        [
                            -*l_ptr.add(i * ld + p),
                            -*l_ptr.add(i * ld + p + 1),
                            -*l_ptr.add(i * ld + p + 2),
                            -*l_ptr.add(i * ld + p + 3),
                        ]
                    };
                    unsafe {
                        let s0 = std::slice::from_raw_parts(b_ptr.add(p * ld), n);
                        let s1 = std::slice::from_raw_parts(b_ptr.add((p + 1) * ld), n);
                        let s2 = std::slice::from_raw_parts(b_ptr.add((p + 2) * ld), n);
                        let s3 = std::slice::from_raw_parts(b_ptr.add((p + 3) * ld), n);
                        T::axpy4_contiguous(a, s0, s1, s2, s3, dst);
                    }
                    p += 4;
                }
                while p < i {
                    let lip = unsafe { *l_ptr.add(i * ld + p) };
                    if !lip.is_zero() {
                        let src = unsafe { std::slice::from_raw_parts(b_ptr.add(p * ld), n) };
                        T::axpy_contiguous(-lip, src, dst);
                    }
                    p += 1;
                }
            }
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
    let b1 = unsafe { b_ptr.add(k1 * ld) };

    // 1. B0 = L00^{-1} * B0
    unsafe {
        trsm_left_unit_lower(l00, b0, ld, k1, n);
    }
    // 2. B1 -= L10 * B0
    unsafe {
        gemm_raw(
            k2,
            n,
            k1,
            -T::one(),
            l10,
            ld,
            1,
            b0.cast_const(),
            ld,
            1,
            T::one(),
            b1,
            ld,
            1,
        );
    }
    // 3. B1 = L11^{-1} * B1
    unsafe {
        trsm_left_unit_lower(l11, b1, ld, k2, n);
    }
}

/// Unblocked LU panel factorization on an `m × n` panel (`m >= n`, `n <= BASE`) at `base` (stride `ld`).
/// Packs tall strided panels into a contiguous L1-resident scratch buffer so pivot search,
/// row swaps, and rank-1 updates avoid power-of-2 L1 set conflicts and TLB misses.
#[allow(clippy::too_many_arguments)]
unsafe fn lu_panel_unblocked<T: PivotNorm>(
    base: *mut T,
    ld: usize,
    m: usize,
    n: usize,
    tol: f64,
    ipiv: &mut [usize],
    singular: &mut bool,
    panel_buf: &mut Vec<T>,
) {
    // Pack into compact m × n scratch when matrix stride is large relative to panel width
    let use_compact = ld >= 64 && m >= 32;
    let (ptr, stride) = if use_compact {
        let need = m * n;
        if panel_buf.len() < need {
            panel_buf.resize(need, T::zero());
        }
        let dst = panel_buf.as_mut_ptr();
        for r in 0..m {
            unsafe {
                std::ptr::copy_nonoverlapping(base.add(r * ld), dst.add(r * n), n);
            }
        }
        (dst, n)
    } else {
        (base, ld)
    };

    for (j, ipiv_slot) in ipiv.iter_mut().enumerate().take(n) {
        // Find pivot in rows j..m
        let mut piv_row = j;
        let mut piv_val = unsafe { (*ptr.add(j * stride + j)).pivot_norm() };
        for i in (j + 1)..m {
            let v = unsafe { (*ptr.add(i * stride + j)).pivot_norm() };
            if v > piv_val {
                piv_val = v;
                piv_row = i;
            }
        }
        *ipiv_slot = piv_row;
        if piv_val <= tol {
            *singular = true;
            continue;
        }
        if piv_row != j {
            let r1 = unsafe { std::slice::from_raw_parts_mut(ptr.add(j * stride), n) };
            let r2 = unsafe { std::slice::from_raw_parts_mut(ptr.add(piv_row * stride), n) };
            r1.swap_with_slice(r2);
        }

        let inv_piv = unsafe { (*ptr.add(j * stride + j)).inv() };
        let rem_cols = n - (j + 1);
        if rem_cols == 0 {
            for i in (j + 1)..m {
                unsafe {
                    *ptr.add(i * stride + j) *= inv_piv;
                }
            }
        } else {
            let u_row =
                unsafe { std::slice::from_raw_parts(ptr.add(j * stride + j + 1), rem_cols) };
            for i in (j + 1)..m {
                let lij = unsafe {
                    let p = ptr.add(i * stride + j);
                    *p *= inv_piv;
                    *p
                };
                if !lij.is_zero() {
                    let a_row = unsafe {
                        std::slice::from_raw_parts_mut(ptr.add(i * stride + j + 1), rem_cols)
                    };
                    T::axpy_contiguous(-lij, u_row, a_row);
                }
            }
        }
    }

    if use_compact {
        let src = panel_buf.as_ptr();
        for r in 0..m {
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(r * n), base.add(r * ld), n);
            }
        }
    }
}

/// Toledo's recursive partial-pivoted LU factorization on an `m × n` submatrix (`m >= n`).
#[allow(clippy::too_many_arguments)]
unsafe fn lu_rec<T: PivotNorm>(
    base: *mut T,
    ld: usize,
    m: usize,
    n: usize,
    tol: f64,
    ipiv: &mut [usize],
    singular: &mut bool,
    panel_buf: &mut Vec<T>,
) {
    const BASE: usize = 16;
    if n == 0 {
        return;
    }
    if n <= BASE {
        unsafe {
            lu_panel_unblocked(base, ld, m, n, tol, ipiv, singular, panel_buf);
        }
        return;
    }

    let n1 = ((n / 2) & !7).max(8);
    let n2 = n - n1;

    // 1. Factor left m × n1 panel recursively
    unsafe {
        lu_rec(base, ld, m, n1, tol, &mut ipiv[..n1], singular, panel_buf);
    }

    // 2. Apply left pivots to right m × n2 columns
    let right_top = unsafe { base.add(n1) };
    unsafe {
        apply_row_swaps(right_top, ld, n2, &ipiv[..n1]);
    }

    // 3. Solve U12 = L11^{-1} * A12 (n1 × n2)
    unsafe {
        trsm_left_unit_lower(base.cast_const(), right_top, ld, n1, n2);
    }

    // 4. Trailing GEMM update: A22 -= L21 * U12 ((m - n1) × n2, inner n1)
    let m2 = m - n1;
    let l21 = unsafe { base.add(n1 * ld) };
    let a22 = unsafe { base.add(n1 * ld + n1) };
    unsafe {
        gemm_raw(
            m2,
            n2,
            n1,
            -T::one(),
            l21.cast_const(),
            ld,
            1,
            right_top.cast_const(),
            ld,
            1,
            T::one(),
            a22,
            ld,
            1,
        );
    }

    // 5. Factor right-bottom m2 × n2 panel recursively
    unsafe {
        lu_rec(a22, ld, m2, n2, tol, &mut ipiv[n1..n], singular, panel_buf);
    }

    // 6. Apply right pivots to left-bottom L21 (m2 × n1), and shift right ipiv to local frame
    unsafe {
        apply_row_swaps(l21, ld, n1, &ipiv[n1..n]);
    }
    for p in &mut ipiv[n1..n] {
        *p += n1;
    }
}

impl<T: PivotNorm> Lu<T> {
    /// Computes the partial-pivoted LU factorization of a square matrix `a`.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `a` is not square.
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        if !a.is_square() {
            return Err(MatrixError::NotSquare {
                rows: a.rows(),
                cols: a.cols(),
            });
        }
        let n = a.rows();
        let mut factors = a.clone();
        let mut pivots: Vec<usize> = (0..n).collect();
        let mut sign: i8 = 1;
        let mut singular = false;

        if n == 0 {
            return Ok(Self {
                factors,
                pivots,
                sign,
                singular,
            });
        }

        // O(1)-probed diagonal fast path: L = I, U = A, pivots = 0..n in O(n)
        if a.is_diagonal() {
            let mut max_diag = 0.0f64;
            for i in 0..n {
                max_diag = max_diag.max(factors[(i, i)].pivot_norm());
            }
            let tol = max_diag * T::pivot_tol();
            for i in 0..n {
                if factors[(i, i)].pivot_norm() <= tol {
                    singular = true;
                    break;
                }
            }
            return Ok(Self {
                factors,
                pivots,
                sign,
                singular,
            });
        }

        // Estimate matrix scale for singularity tolerance (4-way unrolled for auto-vectorization)
        let mut m0 = 0.0f64;
        let mut m1 = 0.0f64;
        let mut m2 = 0.0f64;
        let mut m3 = 0.0f64;
        let (chunks, rem) = factors.as_slice().as_chunks::<4>();
        for c in chunks {
            m0 = m0.max(c[0].pivot_norm());
            m1 = m1.max(c[1].pivot_norm());
            m2 = m2.max(c[2].pivot_norm());
            m3 = m3.max(c[3].pivot_norm());
        }
        let mut max_elem = m0.max(m1).max(m2.max(m3));
        for &v in rem {
            max_elem = max_elem.max(v.pivot_norm());
        }
        let tol = max_elem * T::pivot_tol();

        let mut ipiv = vec![0usize; n];
        let mut panel_buf = Vec::new();
        unsafe {
            lu_rec(
                factors.as_mut_slice().as_mut_ptr(),
                n,
                n,
                n,
                tol,
                &mut ipiv,
                &mut singular,
                &mut panel_buf,
            );
        }

        for (j, &piv) in ipiv.iter().enumerate() {
            if piv != j {
                pivots.swap(j, piv);
                sign = -sign;
            }
        }

        Ok(Self {
            factors,
            pivots,
            sign,
            singular,
        })
    }

    /// Returns `true` if a zero or numerically negligible pivot was encountered.
    #[inline]
    #[must_use]
    pub fn is_singular(&self) -> bool {
        self.singular
    }

    /// Returns the row permutation vector `p` where row `i` of `P * A` is row `p[i]` of `A`.
    #[inline]
    #[must_use]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Extracts unit lower-triangular factor `L`.
    #[must_use]
    pub fn l(&self) -> Matrix<T> {
        let n = self.factors.rows();
        let mut l = Matrix::zeros(n, n);
        for i in 0..n {
            l[(i, i)] = T::one();
            for j in 0..i {
                l[(i, j)] = self.factors[(i, j)];
            }
        }
        l
    }

    /// Extracts upper-triangular factor `U`.
    #[must_use]
    pub fn u(&self) -> Matrix<T> {
        let n = self.factors.rows();
        let mut u = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                u[(i, j)] = self.factors[(i, j)];
            }
        }
        u
    }

    /// Computes the determinant `det(A)`.
    #[must_use]
    pub fn det(&self) -> T {
        if self.singular {
            return T::zero();
        }
        let n = self.factors.rows();
        let mut prod = if self.sign < 0 { -T::one() } else { T::one() };
        for i in 0..n {
            prod *= self.factors[(i, i)];
        }
        prod
    }

    /// Solves `A * X = B` for single or multiple right-hand sides.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.rows() != n`, or
    /// [`MatrixError::SingularMatrix`] if the factored matrix is singular.
    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        let n = self.factors.rows();
        if b.rows() != n {
            return Err(MatrixError::DimensionMismatch {
                expected: (n, b.cols()),
                actual: b.shape(),
            });
        }
        if self.singular {
            return Err(MatrixError::SingularMatrix);
        }
        let nrhs = b.cols();
        // Apply row permutation P * B
        let mut x = Matrix::zeros(n, nrhs);
        for (i, &piv) in self.pivots.iter().enumerate() {
            x.row_mut(i).copy_from_slice(b.row(piv));
        }

        // Forward substitution: L * Y = P * B
        for i in 1..n {
            for k in 0..i {
                let lik = self.factors[(i, k)];
                if !lik.is_zero() {
                    let neg_lik = -lik;
                    let data = x.as_mut_slice();
                    let (top, bot) = data.split_at_mut(i * nrhs);
                    T::axpy_contiguous(neg_lik, &top[k * nrhs..(k + 1) * nrhs], &mut bot[..nrhs]);
                }
            }
        }

        // Backward substitution: U * X = Y
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let uik = self.factors[(i, k)];
                if !uik.is_zero() {
                    let neg_uik = -uik;
                    let data = x.as_mut_slice();
                    let (top, bot) = data.split_at_mut(k * nrhs);
                    T::axpy_contiguous(neg_uik, &bot[..nrhs], &mut top[i * nrhs..(i + 1) * nrhs]);
                }
            }
            let inv_diag = self.factors[(i, i)].inv();
            for v in x.row_mut(i) {
                *v *= inv_diag;
            }
        }

        Ok(x)
    }

    /// Computes the matrix inverse `A^{-1}`.
    ///
    /// # Errors
    /// Returns [`MatrixError::SingularMatrix`] if the factored matrix is singular.
    pub fn inverse(&self) -> Result<Matrix<T>> {
        let n = self.factors.rows();
        self.solve(&Matrix::eye(n))
    }
}

impl<T: PivotNorm> Matrix<T> {
    /// Computes the LU decomposition with partial pivoting.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `self` is not square.
    #[inline]
    pub fn lu(&self) -> Result<Lu<T>> {
        Lu::decompose(self)
    }

    /// Computes the determinant via LU decomposition.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `self` is not square.
    pub fn det(&self) -> Result<T> {
        Ok(Lu::decompose(self)?.det())
    }

    /// Solves the linear system `self * X = b`.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`], [`MatrixError::DimensionMismatch`], or
    /// [`MatrixError::SingularMatrix`].
    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        Lu::decompose(self)?.solve(b)
    }

    /// Computes the matrix inverse `self^{-1}`.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] or [`MatrixError::SingularMatrix`].
    pub fn inverse(&self) -> Result<Matrix<T>> {
        Lu::decompose(self)?.inverse()
    }
}

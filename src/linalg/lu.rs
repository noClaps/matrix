use crate::error::{MatrixError, Result};
use crate::gemm::gemm_sub;
use crate::matrix::Matrix;
use crate::submat::{SubMatMut, SubMatRef};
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

/// Applies row swaps `ipiv[0..k]` to `a`.
/// Parallelizes across independent column slabs when the swap volume is large.
fn apply_row_swaps<T: Copy + Send + Sync>(mut a: SubMatMut<'_, T>, ipiv: &[usize]) {
    let ncols = a.cols();
    if ncols == 0 || ipiv.is_empty() {
        return;
    }
    let swap_count = ipiv.iter().enumerate().filter(|&(j, &p)| p != j).count();
    if swap_count == 0 {
        return;
    }

    let pool = global_pool();
    if ncols >= 128 && swap_count * ncols >= 8192 && pool.num_threads() > 1 {
        let num_tasks = pool.num_threads().min(ncols.div_ceil(64));
        let col_chunk = ncols.div_ceil(num_tasks);
        a.par_for_col_chunks_mut(col_chunk, |_, mut slab| {
            for (j, &piv) in ipiv.iter().enumerate() {
                if piv != j {
                    slab.swap_rows(j, piv);
                }
            }
        });
    } else {
        for (j, &piv) in ipiv.iter().enumerate() {
            if piv != j {
                a.swap_rows(j, piv);
            }
        }
    }
}

/// Solves `L * X = B` in place (`B <- L^{-1} * B`) where `L` is `k × k` unit lower-triangular
/// and `B` is `k × n` (both row-major, disjoint submatrices).
#[allow(clippy::many_single_char_names)]
fn trsm_left_unit_lower<T: PivotNorm>(l: SubMatRef<'_, T>, mut b: SubMatMut<'_, T>) {
    const BASE: usize = 32;
    let k = b.rows();
    let n = b.cols();
    debug_assert_eq!((k, k), (l.rows(), l.cols()));
    if k <= 1 || n == 0 {
        return;
    }
    if k <= BASE {
        let solve_slab = |mut slab: SubMatMut<'_, T>| {
            for i in 1..k {
                let (prev, mut rest) = slab.rb_mut().split_at_row_mut(i);
                let dst = rest.row_mut(0);
                let l_row = l.row(i);
                let mut p = 0;
                while p + 4 <= i {
                    let a = [-l_row[p], -l_row[p + 1], -l_row[p + 2], -l_row[p + 3]];
                    T::axpy4_contiguous(
                        a,
                        prev.row(p),
                        prev.row(p + 1),
                        prev.row(p + 2),
                        prev.row(p + 3),
                        dst,
                    );
                    p += 4;
                }
                while p < i {
                    let lip = l_row[p];
                    if !lip.is_zero() {
                        T::axpy_contiguous(-lip, prev.row(p), dst);
                    }
                    p += 1;
                }
            }
        };

        let pool = global_pool();
        if n >= 64 && k * n >= 4096 && pool.num_threads() > 1 {
            let num_tasks = (pool.num_threads() * 2).min(n.div_ceil(32));
            let col_chunk = n.div_ceil(num_tasks);
            b.par_for_col_chunks_mut(col_chunk, |_, slab| solve_slab(slab));
        } else {
            solve_slab(b);
        }
        return;
    }

    // Recursive Level-3 TRSM: split L into L00 (k1×k1), L10 (k2×k1), L11 (k2×k2)
    let k1 = ((k / 2) & !7).max(8);
    let (l_top, l_bot) = l.split_at_row(k1);
    let (l00, _) = l_top.split_at_col(k1);
    let (l10, l11) = l_bot.split_at_col(k1);
    let (mut b0, mut b1) = b.split_at_row_mut(k1);

    // 1. B0 = L00^{-1} * B0
    trsm_left_unit_lower(l00, b0.rb_mut());
    // 2. B1 -= L10 * B0
    gemm_sub(-T::one(), l10, b0.as_ref(), T::one(), b1.rb_mut());
    // 3. B1 = L11^{-1} * B1
    trsm_left_unit_lower(l11, b1);
}

/// Core unblocked LU panel factorization on an `m × n` row-major `SubMatMut`.
fn lu_panel_core<T: PivotNorm>(
    mut panel: SubMatMut<'_, T>,
    tol: f64,
    ipiv: &mut [usize],
    singular: &mut bool,
) {
    let m = panel.rows();
    let n = panel.cols();
    for (j, ipiv_slot) in ipiv.iter_mut().enumerate().take(n) {
        // Find pivot in rows j..m
        let mut piv_row = j;
        let mut piv_val = panel.get(j, j).pivot_norm();
        for i in (j + 1)..m {
            let v = panel.get(i, j).pivot_norm();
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
            panel.swap_rows(j, piv_row);
        }

        let inv_piv = panel.get(j, j).inv();
        let rem_cols = n - (j + 1);
        let (top, mut bot) = panel.rb_mut().split_at_row_mut(j + 1);
        let bot_rows = bot.rows();
        if rem_cols == 0 {
            for i in 0..bot_rows {
                *bot.get_mut(i, j) *= inv_piv;
            }
        } else {
            let u_row = &top.row(j)[j + 1..];
            for i in 0..bot_rows {
                let row = bot.row_mut(i);
                row[j] *= inv_piv;
                let lij = row[j];
                if !lij.is_zero() {
                    T::axpy_contiguous(-lij, u_row, &mut row[j + 1..]);
                }
            }
        }
    }
}

/// Unblocked LU panel factorization on an `m × n` panel (`m >= n`, `n <= BASE`).
/// Packs tall strided panels into a contiguous L1-resident scratch buffer so pivot search,
/// row swaps, and rank-1 updates avoid power-of-2 L1 set conflicts and TLB misses.
fn lu_panel_unblocked<T: PivotNorm>(
    mut base: SubMatMut<'_, T>,
    tol: f64,
    ipiv: &mut [usize],
    singular: &mut bool,
    panel_buf: &mut Vec<T>,
) {
    let m = base.rows();
    let n = base.cols();
    let ld = base.row_stride();

    // Pack into compact m × n scratch when matrix stride is large relative to panel width
    if ld >= 64 && m >= 32 {
        let need = m * n;
        if panel_buf.len() < need {
            panel_buf.resize(need, T::zero());
        }
        for r in 0..m {
            panel_buf[r * n..(r + 1) * n].copy_from_slice(base.row(r));
        }
        lu_panel_core(
            SubMatMut::from_row_major(&mut panel_buf[..need], m, n, n),
            tol,
            ipiv,
            singular,
        );
        for r in 0..m {
            base.row_mut(r)
                .copy_from_slice(&panel_buf[r * n..(r + 1) * n]);
        }
    } else {
        lu_panel_core(base, tol, ipiv, singular);
    }
}

/// Toledo's recursive partial-pivoted LU factorization on an `m × n` submatrix (`m >= n`).
fn lu_rec<T: PivotNorm>(
    a: SubMatMut<'_, T>,
    tol: f64,
    ipiv: &mut [usize],
    singular: &mut bool,
    panel_buf: &mut Vec<T>,
) {
    const BASE: usize = 16;
    let n = a.cols();
    if n == 0 {
        return;
    }
    if n <= BASE {
        lu_panel_unblocked(a, tol, ipiv, singular, panel_buf);
        return;
    }

    let n1 = ((n / 2) & !7).max(8);
    let (mut left, mut right) = a.split_at_col_mut(n1);

    // 1. Factor left m × n1 panel recursively
    lu_rec(left.rb_mut(), tol, &mut ipiv[..n1], singular, panel_buf);

    // 2. Apply left pivots to right m × n2 columns
    apply_row_swaps(right.rb_mut(), &ipiv[..n1]);

    // Split left into [L11; L21] and right into [U12; A22]
    let (l11, mut l21) = left.split_at_row_mut(n1);
    let (mut u12, mut a22) = right.split_at_row_mut(n1);

    // 3. Solve U12 = L11^{-1} * A12 (n1 × n2)
    trsm_left_unit_lower(l11.as_ref(), u12.rb_mut());

    // 4. Trailing GEMM update: A22 -= L21 * U12 ((m - n1) × n2, inner n1)
    gemm_sub(
        -T::one(),
        l21.as_ref(),
        u12.as_ref(),
        T::one(),
        a22.rb_mut(),
    );

    // 5. Factor right-bottom m2 × n2 panel recursively
    lu_rec(a22, tol, &mut ipiv[n1..n], singular, panel_buf);

    // 6. Apply right pivots to left-bottom L21 (m2 × n1), and shift right ipiv to local frame
    apply_row_swaps(l21.rb_mut(), &ipiv[n1..n]);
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
        lu_rec(
            SubMatMut::from_matrix(&mut factors),
            tol,
            &mut ipiv,
            &mut singular,
            &mut panel_buf,
        );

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

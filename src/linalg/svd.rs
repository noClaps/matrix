use crate::error::{MatrixError, Result};
use crate::gemm::gemm_raw;
use crate::linalg::{
    apply_givens_pair_parallel, apply_givens_parallel, apply_wy_block_to_identity_panel,
    build_wy_t, fast_hypot,
};
use crate::matrix::Matrix;
use crate::traits::Float;

/// Thin Singular Value Decomposition `A = U * diag(s) * V^T`.
///
/// For an `m × n` matrix with `k = min(m, n)`:
/// - [`Self::u`]: `m × k` with orthonormal columns (`U^T U = I_k`)
/// - [`Self::s`]: length-`k` singular values sorted in descending order (`s[0] >= s[1] >= ... >= 0`)
/// - [`Self::v`]: `n × k` with orthonormal columns (`V^T V = I_k`), so `A = U * diag(s) * V^T`
///
/// Algorithm: Blocked Householder bidiagonalization (`DGEBRD`/`DLABRD`), Compact WY orthogonal
/// accumulation (`DORGBR`), and Golub-Kahan-Reinsch implicit bidiagonal QR with single-barrier
/// parallel L1-blocked SIMD Givens replay.
///
/// # Example
///
/// ```
/// use matrix::{Matrix, Svd, matmul_views};
///
/// let a = Matrix::from_rows(&[
///     &[3.0f64, 2.0, 2.0],
///     &[2.0, 3.0, -2.0],
/// ])?;
/// let svd = Svd::decompose(&a)?;
/// assert!((svd.s[0] - 5.0).abs() < 1e-12);
/// assert!((svd.s[1] - 3.0).abs() < 1e-12);
///
/// // Reconstruct A = U * diag(s) * V^T
/// let recon = matmul_views(svd.u.matmul(&Matrix::from_diag(&svd.s))?.as_view(), svd.v.t())?;
/// assert!((recon[(0, 0)] - 3.0).abs() < 1e-12);
/// # Ok::<(), matrix::MatrixError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Svd<T> {
    /// Left singular vectors `U` (`m × min(m, n)`), with orthonormal columns.
    pub u: Matrix<T>,
    /// Non-negative singular values sorted in descending order.
    pub s: Vec<T>,
    /// Right singular vectors `V` (`n × min(m, n)`), with orthonormal columns.
    pub v: Matrix<T>,
}

impl<T: Float> Svd<T> {
    /// Computes the thin SVD of any `m × n` matrix `a`.
    ///
    /// # Errors
    /// Returns [`MatrixError::ConvergenceFailure`] if Golub-Kahan QR fails to converge.
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        let (m, n) = a.shape();
        if m == 0 || n == 0 {
            let k = m.min(n);
            return Ok(Self {
                u: Matrix::zeros(m, k),
                s: Vec::new(),
                v: Matrix::zeros(n, k),
            });
        }
        // O(1)-probed square diagonal fast path: s = sort_desc(|a_ii|) in O(n log n)
        if m == n && a.is_diagonal() {
            let mut perm: Vec<usize> = (0..n).collect();
            perm.sort_by(|&i, &j| {
                a[(j, j)]
                    .abs()
                    .partial_cmp(&a[(i, i)].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut u_mat = Matrix::zeros(n, n);
            let mut v_mat = Matrix::zeros(n, n);
            let mut s_vals = Vec::with_capacity(n);
            for (col, &idx) in perm.iter().enumerate() {
                let val = a[(idx, idx)];
                s_vals.push(val.abs());
                u_mat[(idx, col)] = if val < T::zero() { -T::one() } else { T::one() };
                v_mat[(idx, col)] = T::one();
            }
            return Ok(Self {
                u: u_mat,
                s: s_vals,
                v: v_mat,
            });
        }
        // If wide (m < n), compute SVD of A^T and swap U <-> V
        if m < n {
            let at = a.transpose();
            let svd_t = Self::decompose_tall(&at)?;
            return Ok(Self {
                u: svd_t.v,
                s: svd_t.s,
                v: svd_t.u,
            });
        }
        Self::decompose_tall(a)
    }

    /// Blocked Golub-Kahan-Reinsch SVD for `m >= n`.
    fn decompose_tall(a: &Matrix<T>) -> Result<Self> {
        let (rows, cols) = a.shape();
        debug_assert!(rows >= cols);

        let mut work = a.clone();
        let mut singular_vals = vec![T::zero(); cols];
        let mut super_diag = vec![T::zero(); cols];
        let mut tau_q = vec![T::zero(); cols];
        let mut tau_p = vec![T::zero(); cols.saturating_sub(1)];

        // Phase 1: Blocked Householder bidiagonalization (`DGEBRD`/`DLABRD`)
        let anorm = gebrd_blocked(
            &mut work,
            &mut singular_vals,
            &mut super_diag,
            &mut tau_q,
            &mut tau_p,
        );

        // Phase 2 & 3: Blocked Compact WY accumulation of U (m × n) and V (n × n)
        let mut v_mat = orgbr_v_blocked(&work, &tau_p);
        let mut u_mat = orgbr_u_blocked(&work, &tau_q);

        // Phase 4: Implicit Golub-Kahan bidiagonal QR + parallel L1-blocked SIMD Givens replay
        diagonalize_bidiagonal_batched(
            &mut u_mat,
            &mut singular_vals,
            &mut super_diag,
            &mut v_mat,
            anorm,
        )?;

        // Phase 5: Sort singular triplets descending in one row-sequential pass
        sort_singular_triplets(&mut u_mat, &mut singular_vals, &mut v_mat);

        Ok(Self {
            u: u_mat,
            s: singular_vals,
            v: v_mat,
        })
    }

    /// Returns `V^T` (`k × n`).
    #[inline]
    #[must_use]
    pub fn vt(&self) -> Matrix<T> {
        self.v.transpose()
    }

    /// Numerical rank counting singular values strictly greater than `tol`.
    /// Defaults to `max(m, n) * eps * s[0]`.
    #[must_use]
    pub fn rank(&self, tol: Option<T>) -> usize {
        if self.s.is_empty() {
            return 0;
        }
        let max_dim = self.u.rows().max(self.v.rows());
        let threshold = tol.unwrap_or_else(|| self.s[0] * T::eps() * T::from_usize(max_dim));
        self.s.iter().filter(|&&sv| sv > threshold).count()
    }

    /// 2-norm condition number `s_max / s_min` (returns `inf` if singular).
    #[must_use]
    pub fn cond(&self) -> T {
        let Some(&s_min) = self.s.last() else {
            return T::zero();
        };
        if s_min <= T::min_positive() {
            T::one() / T::zero()
        } else {
            self.s[0] / s_min
        }
    }

    /// Computes the Moore-Penrose pseudoinverse `A^+ = V * Σ^+ * U^T`.
    #[must_use]
    pub fn pinv(&self, tol: Option<T>) -> Matrix<T> {
        let m = self.u.rows();
        let n = self.v.rows();
        let k = self.s.len();
        if k == 0 {
            return Matrix::zeros(n, m);
        }
        let max_dim = m.max(n);
        let threshold = tol.unwrap_or_else(|| self.s[0] * T::eps() * T::from_usize(max_dim));

        let mut v_scaled = Matrix::zeros(n, k);
        for (j, &sv) in self.s.iter().enumerate() {
            if sv > threshold {
                let inv_s = sv.inv();
                for i in 0..n {
                    v_scaled[(i, j)] = self.v[(i, j)] * inv_s;
                }
            }
        }
        crate::gemm::matmul_views(v_scaled.as_view(), self.u.t())
            .unwrap_or_else(|_| Matrix::zeros(n, m))
    }
}

/// Generates Householder reflector `H = I - tau * v * v^T` annihilating `x[1..]`:
/// `H * x = [alpha, 0, ..., 0]^T`. Normalizes `x[0] = 1` and returns `(alpha, tau)`.
#[inline]
fn householder_vec<T: Float>(x: &mut [T]) -> (T, T) {
    let len = x.len();
    if len == 0 {
        return (T::zero(), T::zero());
    }
    let x0 = x[0];
    if len == 1 {
        x[0] = T::one();
        return (x0, T::zero());
    }
    let tail_sq = T::dot_contiguous(&x[1..], &x[1..]);
    if tail_sq <= T::min_positive() * T::min_positive() {
        x[0] = T::one();
        return (x0, T::zero());
    }
    let norm = (x0 * x0 + tail_sq).sqrt();
    let alpha = if x0 >= T::zero() { -norm } else { norm };
    let v0 = x0 - alpha;
    let inv_v0 = v0.inv();
    for val in &mut x[1..] {
        *val *= inv_v0;
    }
    x[0] = T::one();
    let tau = (alpha - x0) / alpha;
    (alpha, tau)
}

/// Phase 1: Blocked Householder bidiagonalization (`DGEBRD` / `DLABRD`) for `m × n` (`m >= n`).
///
/// Writes:
/// - `s[0..n]`: diagonal of bidiagonal `B`
/// - `e[0..n]`: `e[0] = 0`, `e[j + 1] = B[j, j + 1]` superdiagonal for `j = 0..n-1`
/// - Left Householder vectors below diagonal of `a` (implicit 1 at `(j, j)`), `tau_q[0..n]`
/// - Right Householder vectors strictly above superdiagonal of `a` (implicit 1 at `(j, j+1)`), `tau_p[0..n-1]`
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names
)]
fn gebrd_blocked<T: Float>(
    a: &mut Matrix<T>,
    s: &mut [T],
    e: &mut [T],
    tau_q: &mut [T],
    tau_p: &mut [T],
) -> T {
    const NB: usize = 32;
    let (m, n) = a.shape();
    let a_ptr = a.as_mut_slice().as_mut_ptr();
    e[0] = T::zero();

    // Store `[U, X]` contiguously in `ux_col` (`2 * NB` cols of height `m_rem`) and
    // `[Y, V]` contiguously in `yv_col` (`2 * NB` cols of height `n_rem`) so the trailing
    // rank-2k update `A22 -= U*Y^T + X*V^T = [U, X] * [Y^T; V^T]` executes in ONE `gemm_raw` call.
    let mut ux_col = vec![T::zero(); 2 * NB * m];
    let mut yv_col = vec![T::zero(); 2 * NB * n];

    let mut k = 0;
    while k + NB < n {
        let m_rem = m - k;
        let n_rem = n - k;
        let nb = NB;
        let a_sub = unsafe { a_ptr.add(k * n + k) };
        let (u_col, x_col) = ux_col.split_at_mut(nb * m_rem);
        let (y_col, v_col) = yv_col.split_at_mut(nb * n_rem);

        // DLABRD: reduce `nb` columns and `nb` rows of `A_sub` (`m_rem × n_rem`)
        for j in 0..nb {
            let uj_off = j * m_rem;
            let yj_off = j * n_rem;
            let vj_off = j * n_rem;
            let xj_off = j * m_rem;

            // 1. Copy column `j` (rows `j..m_rem`) into `u_col[uj_off + j..]` and apply pending updates
            u_col[uj_off..uj_off + j].fill(T::zero());
            for r in j..m_rem {
                u_col[uj_off + r] = unsafe { *a_sub.add(r * n + j) };
            }
            for p in 0..j {
                let yp_j = y_col[p * n_rem + j];
                let vp_j = v_col[p * n_rem + j];
                if !yp_j.is_zero() {
                    let (left, right) = u_col.split_at_mut(uj_off);
                    T::axpy_contiguous(
                        -yp_j,
                        &left[p * m_rem + j..p * m_rem + m_rem],
                        &mut right[j..m_rem],
                    );
                }
                if !vp_j.is_zero() {
                    T::axpy_contiguous(
                        -vp_j,
                        &x_col[p * m_rem + j..p * m_rem + m_rem],
                        &mut u_col[uj_off + j..uj_off + m_rem],
                    );
                }
            }

            // 2. Generate left Householder reflector H_j on `u_col[uj_off + j..uj_off + m_rem]`
            let (alpha_s, tq) = householder_vec(&mut u_col[uj_off + j..uj_off + m_rem]);
            s[k + j] = alpha_s;
            tau_q[k + j] = tq;
            for r in (j + 1)..m_rem {
                unsafe {
                    *a_sub.add(r * n + j) = u_col[uj_off + r];
                }
            }

            // 3. Compute Y[:, j] = tq * A_cur^T * u_j on columns `j+1..n_rem`
            y_col[yj_off..yj_off + n_rem].fill(T::zero());
            if !tq.is_zero() && j + 1 < n_rem {
                let c_start = j + 1;
                let c_len = n_rem - c_start;
                let yj_tail = &mut y_col[yj_off + c_start..yj_off + n_rem];
                let uj_slice = &u_col[uj_off + j..uj_off + m_rem];

                // A_sub[j..m_rem, j+1..n_rem]^T * u_j[j..m_rem] (4-row fused SIMD AXPY!)
                let mut r = j;
                while r + 4 <= m_rem {
                    let a_u = [
                        u_col[uj_off + r],
                        u_col[uj_off + r + 1],
                        u_col[uj_off + r + 2],
                        u_col[uj_off + r + 3],
                    ];
                    unsafe {
                        let r0 = std::slice::from_raw_parts(a_sub.add(r * n + c_start), c_len);
                        let r1 =
                            std::slice::from_raw_parts(a_sub.add((r + 1) * n + c_start), c_len);
                        let r2 =
                            std::slice::from_raw_parts(a_sub.add((r + 2) * n + c_start), c_len);
                        let r3 =
                            std::slice::from_raw_parts(a_sub.add((r + 3) * n + c_start), c_len);
                        T::axpy4_contiguous(a_u, r0, r1, r2, r3, yj_tail);
                    }
                    r += 4;
                }
                while r < m_rem {
                    let ur = u_col[uj_off + r];
                    if !ur.is_zero() {
                        let a_row = unsafe {
                            std::slice::from_raw_parts(a_sub.add(r * n + c_start), c_len)
                        };
                        T::axpy_contiguous(ur, a_row, yj_tail);
                    }
                    r += 1;
                }

                // Subtract pending block updates for p in 0..j (4-way fused dot4 & axpy4)
                let mut p = 0;
                while p + 4 <= j {
                    let d_u = T::dot4_contiguous(
                        &u_col[p * m_rem + j..p * m_rem + m_rem],
                        &u_col[(p + 1) * m_rem + j..(p + 1) * m_rem + m_rem],
                        &u_col[(p + 2) * m_rem + j..(p + 2) * m_rem + m_rem],
                        &u_col[(p + 3) * m_rem + j..(p + 3) * m_rem + m_rem],
                        uj_slice,
                    );
                    let d_x = T::dot4_contiguous(
                        &x_col[p * m_rem + j..p * m_rem + m_rem],
                        &x_col[(p + 1) * m_rem + j..(p + 1) * m_rem + m_rem],
                        &x_col[(p + 2) * m_rem + j..(p + 2) * m_rem + m_rem],
                        &x_col[(p + 3) * m_rem + j..(p + 3) * m_rem + m_rem],
                        uj_slice,
                    );
                    let (left, right) = y_col.split_at_mut(yj_off);
                    T::axpy4_contiguous(
                        [-d_u[0], -d_u[1], -d_u[2], -d_u[3]],
                        &left[p * n_rem + c_start..p * n_rem + n_rem],
                        &left[(p + 1) * n_rem + c_start..(p + 1) * n_rem + n_rem],
                        &left[(p + 2) * n_rem + c_start..(p + 2) * n_rem + n_rem],
                        &left[(p + 3) * n_rem + c_start..(p + 3) * n_rem + n_rem],
                        &mut right[c_start..n_rem],
                    );
                    T::axpy4_contiguous(
                        [-d_x[0], -d_x[1], -d_x[2], -d_x[3]],
                        &v_col[p * n_rem + c_start..p * n_rem + n_rem],
                        &v_col[(p + 1) * n_rem + c_start..(p + 1) * n_rem + n_rem],
                        &v_col[(p + 2) * n_rem + c_start..(p + 2) * n_rem + n_rem],
                        &v_col[(p + 3) * n_rem + c_start..(p + 3) * n_rem + n_rem],
                        &mut y_col[yj_off + c_start..yj_off + n_rem],
                    );
                    p += 4;
                }
                while p < j {
                    let dot_u =
                        T::dot_contiguous(&u_col[p * m_rem + j..p * m_rem + m_rem], uj_slice);
                    let dot_x =
                        T::dot_contiguous(&x_col[p * m_rem + j..p * m_rem + m_rem], uj_slice);
                    if !dot_u.is_zero() {
                        let (left, right) = y_col.split_at_mut(yj_off);
                        T::axpy_contiguous(
                            -dot_u,
                            &left[p * n_rem + c_start..p * n_rem + n_rem],
                            &mut right[c_start..n_rem],
                        );
                    }
                    if !dot_x.is_zero() {
                        T::axpy_contiguous(
                            -dot_x,
                            &v_col[p * n_rem + c_start..p * n_rem + n_rem],
                            &mut y_col[yj_off + c_start..yj_off + n_rem],
                        );
                    }
                    p += 1;
                }

                for yv in &mut y_col[yj_off + c_start..yj_off + n_rem] {
                    *yv *= tq;
                }
            }

            // 4. Copy row `j` (cols `j+1..n_rem`) into `v_col[vj_off + j+1..]` and apply pending updates
            v_col[vj_off..=vj_off + j].fill(T::zero());
            if j + 1 < n_rem {
                let c_start = j + 1;
                let c_len = n_rem - c_start;
                let a_row =
                    unsafe { std::slice::from_raw_parts(a_sub.add(j * n + c_start), c_len) };
                v_col[vj_off + c_start..vj_off + n_rem].copy_from_slice(a_row);

                // Subtract sum_{p=0..=j} U[j, p] * Y[c_start..n_rem, p]
                for p in 0..=j {
                    let up_j = u_col[p * m_rem + j];
                    if !up_j.is_zero() {
                        T::axpy_contiguous(
                            -up_j,
                            &y_col[p * n_rem + c_start..p * n_rem + n_rem],
                            &mut v_col[vj_off + c_start..vj_off + n_rem],
                        );
                    }
                }
                // Subtract sum_{p=0..j} X[j, p] * V[c_start..n_rem, p]
                for p in 0..j {
                    let xp_j = x_col[p * m_rem + j];
                    if !xp_j.is_zero() {
                        let (left, right) = v_col.split_at_mut(vj_off);
                        T::axpy_contiguous(
                            -xp_j,
                            &left[p * n_rem + c_start..p * n_rem + n_rem],
                            &mut right[c_start..n_rem],
                        );
                    }
                }

                // 5. Generate right Householder reflector G_j on `v_col[vj_off + j+1..vj_off + n_rem]`
                let (alpha_e, tp) = householder_vec(&mut v_col[vj_off + c_start..vj_off + n_rem]);
                e[k + j + 1] = alpha_e;
                tau_p[k + j] = tp;
                for c in (j + 2)..n_rem {
                    unsafe {
                        *a_sub.add(j * n + c) = v_col[vj_off + c];
                    }
                }

                // 6. Compute X[:, j] = tp * A_mid * v_j on rows `j+1..m_rem`
                x_col[xj_off..xj_off + m_rem].fill(T::zero());
                if !tp.is_zero() && j + 1 < m_rem {
                    let r_start = j + 1;
                    let vj_slice = &v_col[vj_off + c_start..vj_off + n_rem];

                    // A_sub[j+1..m_rem, j+1..n_rem] * v_j (4-row fused SIMD dot!)
                    let mut r = r_start;
                    while r + 4 <= m_rem {
                        let [d0, d1, d2, d3] = unsafe {
                            let r0 = std::slice::from_raw_parts(a_sub.add(r * n + c_start), c_len);
                            let r1 =
                                std::slice::from_raw_parts(a_sub.add((r + 1) * n + c_start), c_len);
                            let r2 =
                                std::slice::from_raw_parts(a_sub.add((r + 2) * n + c_start), c_len);
                            let r3 =
                                std::slice::from_raw_parts(a_sub.add((r + 3) * n + c_start), c_len);
                            T::dot4_contiguous(r0, r1, r2, r3, vj_slice)
                        };
                        x_col[xj_off + r] = d0;
                        x_col[xj_off + r + 1] = d1;
                        x_col[xj_off + r + 2] = d2;
                        x_col[xj_off + r + 3] = d3;
                        r += 4;
                    }
                    while r < m_rem {
                        let row = unsafe {
                            std::slice::from_raw_parts(a_sub.add(r * n + c_start), c_len)
                        };
                        x_col[xj_off + r] = T::dot_contiguous(row, vj_slice);
                        r += 1;
                    }

                    // Subtract pending updates: U_{0..=j} * (Y_{0..=j}^T * v_j) and X_{0..j} * (V_{0..j}^T * v_j)
                    let mut p = 0;
                    while p + 4 <= j + 1 {
                        let d_y = T::dot4_contiguous(
                            &y_col[p * n_rem + c_start..p * n_rem + n_rem],
                            &y_col[(p + 1) * n_rem + c_start..(p + 1) * n_rem + n_rem],
                            &y_col[(p + 2) * n_rem + c_start..(p + 2) * n_rem + n_rem],
                            &y_col[(p + 3) * n_rem + c_start..(p + 3) * n_rem + n_rem],
                            vj_slice,
                        );
                        T::axpy4_contiguous(
                            [-d_y[0], -d_y[1], -d_y[2], -d_y[3]],
                            &u_col[p * m_rem + r_start..p * m_rem + m_rem],
                            &u_col[(p + 1) * m_rem + r_start..(p + 1) * m_rem + m_rem],
                            &u_col[(p + 2) * m_rem + r_start..(p + 2) * m_rem + m_rem],
                            &u_col[(p + 3) * m_rem + r_start..(p + 3) * m_rem + m_rem],
                            &mut x_col[xj_off + r_start..xj_off + m_rem],
                        );
                        p += 4;
                    }
                    while p <= j {
                        let dot_y = T::dot_contiguous(
                            &y_col[p * n_rem + c_start..p * n_rem + n_rem],
                            vj_slice,
                        );
                        if !dot_y.is_zero() {
                            T::axpy_contiguous(
                                -dot_y,
                                &u_col[p * m_rem + r_start..p * m_rem + m_rem],
                                &mut x_col[xj_off + r_start..xj_off + m_rem],
                            );
                        }
                        p += 1;
                    }
                    let mut p = 0;
                    while p + 4 <= j {
                        let d_v = T::dot4_contiguous(
                            &v_col[p * n_rem + c_start..p * n_rem + n_rem],
                            &v_col[(p + 1) * n_rem + c_start..(p + 1) * n_rem + n_rem],
                            &v_col[(p + 2) * n_rem + c_start..(p + 2) * n_rem + n_rem],
                            &v_col[(p + 3) * n_rem + c_start..(p + 3) * n_rem + n_rem],
                            vj_slice,
                        );
                        let (left, right) = x_col.split_at_mut(xj_off);
                        T::axpy4_contiguous(
                            [-d_v[0], -d_v[1], -d_v[2], -d_v[3]],
                            &left[p * m_rem + r_start..p * m_rem + m_rem],
                            &left[(p + 1) * m_rem + r_start..(p + 1) * m_rem + m_rem],
                            &left[(p + 2) * m_rem + r_start..(p + 2) * m_rem + m_rem],
                            &left[(p + 3) * m_rem + r_start..(p + 3) * m_rem + m_rem],
                            &mut right[r_start..m_rem],
                        );
                        p += 4;
                    }
                    while p < j {
                        let dot_v = T::dot_contiguous(
                            &v_col[p * n_rem + c_start..p * n_rem + n_rem],
                            vj_slice,
                        );
                        if !dot_v.is_zero() {
                            let (left, right) = x_col.split_at_mut(xj_off);
                            T::axpy_contiguous(
                                -dot_v,
                                &left[p * m_rem + r_start..p * m_rem + m_rem],
                                &mut right[r_start..m_rem],
                            );
                        }
                        p += 1;
                    }

                    for xv in &mut x_col[xj_off + r_start..xj_off + m_rem] {
                        *xv *= tp;
                    }
                }
            } else {
                x_col[xj_off..xj_off + m_rem].fill(T::zero());
            }
        }

        // 7. Fused single-pass trailing matrix update:
        //    A22 -= [U_bot, X_bot] * [Y_bot^T; V_bot^T]  (m2 × n2, inner 2 * nb)
        let m2 = m_rem - nb;
        let n2 = n_rem - nb;
        let a22 = unsafe { a_sub.add(nb * n + nb) };
        unsafe {
            gemm_raw(
                m2,
                n2,
                2 * nb,
                -T::one(),
                ux_col.as_ptr().add(nb),
                1,
                m_rem,
                yv_col.as_ptr().add(nb),
                n_rem,
                1,
                T::one(),
                a22,
                n,
                1,
            );
        }

        k += nb;
    }

    // Unblocked row-contiguous finish (`GEBD2`) for remaining `n - k <= NB` columns
    let mut u_rem = vec![T::zero(); m - k];
    let mut v_rem = vec![T::zero(); n - k];
    let mut work = vec![T::zero(); n - k];

    for j in k..n {
        let r_len = m - j;
        for (r, slot) in u_rem.iter_mut().enumerate().take(r_len) {
            *slot = unsafe { *a_ptr.add((j + r) * n + j) };
        }
        let (alpha_s, tq) = householder_vec(&mut u_rem[..r_len]);
        s[j] = alpha_s;
        tau_q[j] = tq;
        for (r, &val) in u_rem.iter().enumerate().take(r_len).skip(1) {
            unsafe {
                *a_ptr.add((j + r) * n + j) = val;
            }
        }

        // Apply H_j from the left to A[j..m, j+1..n] (row-contiguous SIMD!)
        if !tq.is_zero() && j + 1 < n {
            let c_start = j + 1;
            let c_len = n - c_start;
            work[..c_len].fill(T::zero());
            for (r, &ur) in u_rem.iter().enumerate().take(r_len) {
                if !ur.is_zero() {
                    let row = unsafe {
                        std::slice::from_raw_parts(a_ptr.add((j + r) * n + c_start), c_len)
                    };
                    T::axpy_contiguous(ur, row, &mut work[..c_len]);
                }
            }
            let neg_tq = -tq;
            for (r, &ur) in u_rem.iter().enumerate().take(r_len) {
                let scale = neg_tq * ur;
                if !scale.is_zero() {
                    let row = unsafe {
                        std::slice::from_raw_parts_mut(a_ptr.add((j + r) * n + c_start), c_len)
                    };
                    T::axpy_contiguous(scale, &work[..c_len], row);
                }
            }
        }

        // Right Householder reflector G_j on row `j`, cols `j+1..n`
        if j + 1 < n {
            let c_start = j + 1;
            let c_len = n - c_start;
            let row_j = unsafe { std::slice::from_raw_parts(a_ptr.add(j * n + c_start), c_len) };
            v_rem[..c_len].copy_from_slice(row_j);
            let (alpha_e, tp) = householder_vec(&mut v_rem[..c_len]);
            e[j + 1] = alpha_e;
            tau_p[j] = tp;
            for (c, &val) in v_rem.iter().enumerate().take(c_len).skip(1) {
                unsafe {
                    *a_ptr.add(j * n + c_start + c) = val;
                }
            }

            // Apply G_j from the right to A[j+1..m, j+1..n] (row-contiguous SIMD!)
            if !tp.is_zero() && j + 1 < m {
                let neg_tp = -tp;
                for r in (j + 1)..m {
                    let row = unsafe {
                        std::slice::from_raw_parts_mut(a_ptr.add(r * n + c_start), c_len)
                    };
                    let dot = T::dot_contiguous(row, &v_rem[..c_len]);
                    let scale = neg_tp * dot;
                    if !scale.is_zero() {
                        T::axpy_contiguous(scale, &v_rem[..c_len], row);
                    }
                }
            }
        }
    }

    let mut anorm = T::zero();
    for i in 0..n {
        anorm = anorm.max_val(s[i].abs() + e[i].abs());
    }
    anorm
}

/// Phase 2: Forms `V` (`n × n`) from the `n - 1` right Householder vectors stored in rows
/// `0..n-1` of `a` (starting at `(k, k + 1)`), using Blocked Compact WY GEMM updates.
#[allow(clippy::similar_names)]
fn orgbr_v_blocked<T: Float>(a: &Matrix<T>, tau_p: &[T]) -> Matrix<T> {
    const NB: usize = 32;
    let n = a.cols();
    let mut v = Matrix::zeros(n, n);
    if n == 0 {
        return v;
    }
    v[(0, 0)] = T::one();
    if n == 1 {
        return v;
    }

    let n_ref = n - 1;
    let a_ptr = a.as_slice().as_ptr();
    let v_ptr = v.as_mut_slice().as_mut_ptr();

    let mut v_col = vec![T::zero(); NB * n_ref];
    let mut t_mat = [T::zero(); NB * NB];
    let mut z_vec = [T::zero(); NB];
    let mut w_buf = vec![T::zero(); NB * n_ref];
    let mut w2_buf = vec![T::zero(); NB * n_ref];
    let mut tv_buf = [T::zero(); NB * NB];

    let mut end = n_ref;
    while end > 0 {
        let nb = end.min(NB);
        let start = end - nb;
        let m_rem = n_ref - start;

        for j in 0..nb {
            let col_off = j * m_rem;
            v_col[col_off..col_off + j].fill(T::zero());
            v_col[col_off + j] = T::one();
            let a_row = start + j;
            let tail_len = m_rem - (j + 1);
            if tail_len > 0 {
                let src = unsafe {
                    std::slice::from_raw_parts(a_ptr.add(a_row * n + start + 1 + j + 1), tail_len)
                };
                v_col[col_off + j + 1..col_off + m_rem].copy_from_slice(src);
            }
        }

        build_wy_t(
            &v_col,
            m_rem,
            nb,
            &tau_p[start..end],
            &mut t_mat,
            &mut z_vec,
        );

        let v_sub = unsafe { v_ptr.add((start + 1) * n + (start + 1)) };
        unsafe {
            apply_wy_block_to_identity_panel(
                &v_col,
                &t_mat,
                m_rem,
                nb,
                v_sub,
                n,
                m_rem,
                &mut w_buf,
                &mut w2_buf,
                &mut tv_buf,
            );
        }

        end = start;
    }

    v
}

/// Phase 3: Forms thin `U` (`m × n`, `m >= n`) from the `n` left Householder vectors stored
/// below the diagonal of `a`, using Blocked Compact WY GEMM updates.
#[allow(clippy::similar_names)]
fn orgbr_u_blocked<T: Float>(a: &Matrix<T>, tau_q: &[T]) -> Matrix<T> {
    const NB: usize = 32;
    let (m, n) = a.shape();
    let mut u = Matrix::zeros(m, n);
    if n == 0 {
        return u;
    }

    let a_ptr = a.as_slice().as_ptr();
    let u_ptr = u.as_mut_slice().as_mut_ptr();

    let mut v_col = vec![T::zero(); NB * m];
    let mut t_mat = [T::zero(); NB * NB];
    let mut z_vec = [T::zero(); NB];
    let mut w_buf = vec![T::zero(); NB * n];
    let mut w2_buf = vec![T::zero(); NB * n];
    let mut tv_buf = [T::zero(); NB * NB];

    let mut end = n;
    while end > 0 {
        let nb = end.min(NB);
        let start = end - nb;
        let m_rem = m - start;
        let q_cols = n - start;

        for j in 0..nb {
            let col_off = j * m_rem;
            v_col[col_off..col_off + j].fill(T::zero());
            v_col[col_off + j] = T::one();
            let a_col = start + j;
            for r in (j + 1)..m_rem {
                v_col[col_off + r] = unsafe { *a_ptr.add((start + r) * n + a_col) };
            }
        }

        build_wy_t(
            &v_col,
            m_rem,
            nb,
            &tau_q[start..end],
            &mut t_mat,
            &mut z_vec,
        );

        let u_sub = unsafe { u_ptr.add(start * n + start) };
        unsafe {
            apply_wy_block_to_identity_panel(
                &v_col,
                &t_mat,
                m_rem,
                nb,
                u_sub,
                n,
                q_cols,
                &mut w_buf,
                &mut w2_buf,
                &mut tv_buf,
            );
        }

        end = start;
    }

    u
}

/// Phase 4: Diagonalization of bidiagonal form via Golub-Kahan implicit QR iterations.
/// Computes pure 1D bidiagonal QR with inline `fast_hypot`, recording plane rotations in batches
/// and replaying them in parallel L1-blocked SIMD strips onto `u` and `v`.
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn diagonalize_bidiagonal_batched<T: Float>(
    u: &mut Matrix<T>,
    s: &mut [T],
    e: &mut [T],
    v: &mut Matrix<T>,
    anorm: T,
) -> Result<()> {
    const FLUSH_THRESHOLD: usize = 65_536;
    let n = u.cols();
    let eps = T::eps();
    let tiny = T::min_positive() / eps;
    let two = T::from_f64(2.0);

    let mut u_rots: Vec<(u32, u32, T, T)> = Vec::with_capacity((n * n).min(FLUSH_THRESHOLD));
    let mut v_rots: Vec<(u32, u32, T, T)> = Vec::with_capacity((n * n).min(FLUSH_THRESHOLD));
    let mut v_negate = vec![false; n];

    for k in (0..n).rev() {
        let mut converged = false;
        for _its in 0..100 {
            let mut split_flag = true;
            let mut l = k;
            let mut nm = 0usize;
            for ll in (0..=k).rev() {
                l = ll;
                if l == 0 {
                    split_flag = false;
                    break;
                }
                nm = l - 1;
                if e[l].abs() <= eps * (s[nm].abs() + s[l].abs()) || e[l].abs() <= tiny {
                    split_flag = false;
                    break;
                }
                if s[nm].abs() <= eps * anorm || s[nm].abs() <= tiny {
                    break;
                }
            }

            // Cancellation of e[l] if s[l - 1] is negligible
            if split_flag {
                let mut c = T::zero();
                let mut sn = T::one();
                for i in l..=k {
                    let f = sn * e[i];
                    e[i] *= c;
                    if f.abs() <= eps * anorm {
                        break;
                    }
                    let gi = s[i];
                    let h = fast_hypot(f, gi);
                    s[i] = h;
                    let inv_h = h.inv();
                    c = gi * inv_h;
                    sn = -f * inv_h;
                    #[allow(clippy::cast_possible_truncation)]
                    u_rots.push((nm as u32, i as u32, c, sn));
                }
            }

            let mut z = s[k];
            if l == k {
                if z < T::zero() {
                    s[k] = -z;
                    v_negate[k] = true;
                }
                converged = true;
                break;
            }

            // Shift from bottom 2×2 minor
            let mut x = s[l];
            nm = k - 1;
            let mut y = s[nm];
            let g_val = e[nm];
            let h_val = e[k];
            let mut f = ((y - z) * (y + z) + (g_val - h_val) * (g_val + h_val)) / (two * h_val * y);
            let g_shift = fast_hypot(f, T::one());
            f = ((x - z) * (x + z) + h_val * ((y / (f + g_shift.copysign(f))) - h_val)) / x;

            // Next QR transformation (bulge chase from l to k)
            let mut c = T::one();
            let mut sn = T::one();
            for j in l..=nm {
                let i = j + 1;
                let mut gi = e[i];
                y = s[i];
                let h = sn * gi;
                gi *= c;
                z = fast_hypot(f, h);
                e[j] = z;
                let inv_z = z.inv();
                c = f * inv_z;
                sn = h * inv_z;
                f = x * c + gi * sn;
                gi = gi * c - x * sn;
                let hi = y * sn;
                y *= c;

                #[allow(clippy::cast_possible_truncation)]
                v_rots.push((j as u32, i as u32, c, sn));

                z = fast_hypot(f, hi);
                s[j] = z;
                if z != T::zero() {
                    let inv_z2 = z.inv();
                    c = f * inv_z2;
                    sn = hi * inv_z2;
                }
                f = c * gi + sn * y;
                x = c * y - sn * gi;

                #[allow(clippy::cast_possible_truncation)]
                u_rots.push((j as u32, i as u32, c, sn));
            }
            e[l] = T::zero();
            e[k] = f;
            s[k] = x;

            if u_rots.len() >= FLUSH_THRESHOLD {
                apply_givens_parallel(u, &u_rots);
                u_rots.clear();
            }
            if v_rots.len() >= FLUSH_THRESHOLD {
                apply_givens_parallel(v, &v_rots);
                v_rots.clear();
            }
        }
        if !converged {
            return Err(MatrixError::ConvergenceFailure);
        }
    }

    if !u_rots.is_empty() || !v_rots.is_empty() {
        apply_givens_pair_parallel(u, &u_rots, v, &v_rots);
    }

    // Apply deferred sign flips to columns of V (column k was never touched after converging)
    if v_negate.iter().any(|&neg| neg) {
        let vn = v.rows();
        for r in 0..vn {
            let row = v.row_mut(r);
            for (c, &neg) in v_negate.iter().enumerate() {
                if neg {
                    row[c] = -row[c];
                }
            }
        }
    }

    Ok(())
}

/// Sorts singular values descending and permutes columns of `U` and `V` in one row-sequential pass.
fn sort_singular_triplets<T: Float>(
    u_mat: &mut Matrix<T>,
    singular_vals: &mut [T],
    v_mat: &mut Matrix<T>,
) {
    let (rows, cols) = u_mat.shape();
    let mut perm: Vec<usize> = (0..cols).collect();
    perm.sort_by(|&a, &b| {
        singular_vals[b]
            .partial_cmp(&singular_vals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    if perm.iter().enumerate().all(|(i, &p)| i == p) {
        return;
    }

    let s_sorted: Vec<T> = perm.iter().map(|&p| singular_vals[p]).collect();
    singular_vals.copy_from_slice(&s_sorted);

    let mut row_tmp = vec![T::zero(); cols];
    for r in 0..rows {
        let row = u_mat.row_mut(r);
        for (dst_c, &src_c) in perm.iter().enumerate() {
            row_tmp[dst_c] = row[src_c];
        }
        row.copy_from_slice(&row_tmp);
    }
    for r in 0..cols {
        let row = v_mat.row_mut(r);
        for (dst_c, &src_c) in perm.iter().enumerate() {
            row_tmp[dst_c] = row[src_c];
        }
        row.copy_from_slice(&row_tmp);
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the thin Singular Value Decomposition `A = U * diag(s) * V^T`.
    ///
    /// # Errors
    /// Returns [`MatrixError::ConvergenceFailure`] if the bidiagonal QR iteration does not converge.
    #[inline]
    pub fn svd(&self) -> Result<Svd<T>> {
        Svd::decompose(self)
    }

    /// Computes the Moore-Penrose pseudoinverse `A^+` via SVD.
    ///
    /// # Errors
    /// Returns [`MatrixError::ConvergenceFailure`] if the underlying SVD does not converge.
    pub fn pinv(&self, tol: Option<T>) -> Result<Matrix<T>> {
        Ok(Svd::decompose(self)?.pinv(tol))
    }
}

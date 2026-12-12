use crate::error::{MatrixError, Result};
use crate::gemm::gemm_sub;
use crate::matrix::Matrix;
use crate::submat::{SubMatMut, SubMatRef};
use crate::traits::Float;
use crate::vector::ColVector;

/// Householder QR decomposition `A = Q * R` for any `m × n` matrix with `m >= n`.
///
/// Uses a blocked Compact WY Level-3 algorithm (`DGEQRF` / `DLARFT` / `DLARFB`):
/// each column panel is factored in a contiguous column-major scratch buffer using
/// SIMD dot/AXPY kernels, then trailing updates `A -= V * (T^T * (V^T * A))` are
/// delegated to the zero-copy multi-threaded SIMD GEMM engine.
///
/// # Example
///
/// ```
/// use matrix::{ColVector, Matrix, Qr};
///
/// // Overdetermined linear least-squares problem: fit y ≈ c0 + c1 * x
/// let a = Matrix::from_rows(&[
///     &[1.0f64, 0.0],
///     &[1.0, 1.0],
///     &[1.0, 2.0],
/// ])?;
/// let y = ColVector::from_vec(vec![1.0, 3.0, 5.0]);
/// let qr = Qr::decompose(&a)?;
/// let coeffs = qr.solve_least_squares_vec(&y)?;
/// assert!((coeffs[0] - 1.0).abs() < 1e-12);
/// assert!((coeffs[1] - 2.0).abs() < 1e-12);
/// # Ok::<(), matrix::MatrixError>(())
/// ```
#[derive(Clone, Debug)]
pub struct Qr<T> {
    /// Packed storage: upper triangle holds `R`, below diagonal holds Householder vectors `v_k`
    /// (normalized with implicit leading 1 at `(k, k)`).
    qr: Matrix<T>,
    /// Householder scaling factors `tau_k = 2 / (v_k^T v_k)`.
    taus: Vec<T>,
}

impl<T: Float> Qr<T> {
    /// Computes the Householder QR factorization of `a` (`m × n`, `m >= n`).
    ///
    /// # Errors
    /// Returns [`MatrixError::Underdetermined`] if `a.rows() < a.cols()`.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        const NB_OUTER: usize = 64;
        let (m, n) = a.shape();
        if m < n {
            return Err(MatrixError::Underdetermined { rows: m, cols: n });
        }
        let mut qr = a.clone();
        let mut taus = vec![T::zero(); n];
        if m == 0 || n == 0 {
            return Ok(Self { qr, taus });
        }

        // O(1)-probed diagonal fast path: Q = I, R = A (taus = 0) in O(n)
        if m == n && a.is_diagonal() {
            return Ok(Self { qr, taus });
        }

        // Small matrices: unblocked row-major fast path (avoids panel copy overhead)
        if n <= 24 {
            let mut work = vec![T::zero(); n];
            decompose_unblocked(&mut qr, &mut taus, &mut work);
            return Ok(Self { qr, taus });
        }

        // Two-level Elmroth-Gustavson recursive Compact WY Householder QR:
        // Factor panels of up to `NB_OUTER` columns recursively down to L1-resident `BASE = 16`,
        // then apply each `NB_OUTER`-wide block reflector in place via zero-copy Level-3 GEMM.
        let panel_cap = n.min(NB_OUTER);
        let mut scratch = QrScratch {
            v_panel: vec![T::zero(); 16 * (m + 8)],
            r_save: vec![T::zero(); panel_cap * (panel_cap + 1) / 2],
            t_mat: vec![T::zero(); panel_cap * panel_cap],
            w1: vec![T::zero(); panel_cap * n],
            w2: vec![T::zero(); panel_cap * n],
            z_vec: [T::zero(); 16],
            r_diag: [T::zero(); 16],
        };

        let mut k = 0;
        while k < n {
            let nb = (n - k).min(NB_OUTER);
            let m_rem = m - k;
            let k_end = k + nb;
            let n_rem = n - k_end;
            let sub = SubMatMut::from_matrix(&mut qr).submatrix_mut(k, k, m_rem, n - k);

            if n_rem > 0 {
                let (mut a_panel, a_trail) = sub.split_at_col_mut(nb);
                scratch.t_mat[..nb * nb].fill(T::zero());
                let mut t_view = SubMatMut::from_row_major(&mut scratch.t_mat, nb, nb, nb);
                qr_rec(
                    a_panel.rb_mut(),
                    &mut taus[k..k_end],
                    Some(t_view.rb_mut()),
                    &mut scratch.v_panel,
                    &mut scratch.r_save,
                    &mut scratch.w1,
                    &mut scratch.w2,
                    &mut scratch.z_vec,
                    &mut scratch.r_diag,
                );
                // Apply Q_block^T = I - V * T^T * V^T to trailing `m_rem × n_rem` columns in place
                apply_qt_in_place_gemm(
                    a_panel,
                    a_trail,
                    t_view.as_ref(),
                    &mut scratch.r_save,
                    &mut scratch.w1,
                    &mut scratch.w2,
                );
            } else {
                qr_rec(
                    sub,
                    &mut taus[k..k_end],
                    None,
                    &mut scratch.v_panel,
                    &mut scratch.r_save,
                    &mut scratch.w1,
                    &mut scratch.w2,
                    &mut scratch.z_vec,
                    &mut scratch.r_diag,
                );
            }

            k = k_end;
        }

        Ok(Self { qr, taus })
    }

    /// Returns the thin upper-triangular factor `R` (`n × n`).
    #[must_use]
    pub fn r(&self) -> Matrix<T> {
        let n = self.qr.cols();
        let mut r = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                r[(i, j)] = self.qr[(i, j)];
            }
        }
        r
    }

    /// Returns the full `m × n` upper-trapezoidal factor `R`.
    #[must_use]
    pub fn r_full(&self) -> Matrix<T> {
        let (m, n) = self.qr.shape();
        let mut r = Matrix::zeros(m, n);
        for i in 0..n {
            for j in i..n {
                r[(i, j)] = self.qr[(i, j)];
            }
        }
        r
    }

    /// Forms the thin orthogonal matrix `Q` (`m × n`) with orthonormal columns (`Q^T Q = I_n`).
    #[must_use]
    pub fn q(&self) -> Matrix<T> {
        let (m, n) = self.qr.shape();
        let mut q = Matrix::zeros(m, n);
        for i in 0..n {
            q[(i, i)] = T::one();
        }
        self.apply_q_in_place(&mut q);
        q
    }

    /// Forms the full orthogonal matrix `Q` (`m × m`) with `Q^T Q = Q Q^T = I_m`.
    #[must_use]
    pub fn q_full(&self) -> Matrix<T> {
        let m = self.qr.rows();
        let mut q = Matrix::eye(m);
        self.apply_q_in_place(&mut q);
        q
    }

    /// Applies `Q` in place to `b` (`m × nrhs`) from the left: `b <- Q * b`.
    fn apply_q_in_place(&self, b: &mut Matrix<T>) {
        let (m, n) = self.qr.shape();
        let nrhs = b.cols();
        let mut work = vec![T::zero(); nrhs];

        for k in (0..n).rev() {
            let tau = self.taus[k];
            if tau.is_zero() {
                continue;
            }
            work.copy_from_slice(b.row(k));
            for i in (k + 1)..m {
                let vi = self.qr[(i, k)];
                if !vi.is_zero() {
                    T::axpy_contiguous(vi, b.row(i), &mut work);
                }
            }
            let neg_tau = -tau;
            T::axpy_contiguous(neg_tau, &work, b.row_mut(k));
            for i in (k + 1)..m {
                let scale = neg_tau * self.qr[(i, k)];
                if !scale.is_zero() {
                    T::axpy_contiguous(scale, &work, b.row_mut(i));
                }
            }
        }
    }

    /// Applies `Q^T` to `b` (`m × nrhs`) without forming `Q` explicitly.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.rows() != m`.
    pub fn apply_qt(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        let (m, n) = self.qr.shape();
        if b.rows() != m {
            return Err(MatrixError::DimensionMismatch {
                expected: (m, b.cols()),
                actual: b.shape(),
            });
        }
        let nrhs = b.cols();
        let mut y = b.clone();
        let mut work = vec![T::zero(); nrhs];

        for k in 0..n {
            let tau = self.taus[k];
            if tau.is_zero() {
                continue;
            }
            work.copy_from_slice(y.row(k));
            for i in (k + 1)..m {
                let vi = self.qr[(i, k)];
                if !vi.is_zero() {
                    T::axpy_contiguous(vi, y.row(i), &mut work);
                }
            }
            let neg_tau = -tau;
            T::axpy_contiguous(neg_tau, &work, y.row_mut(k));
            for i in (k + 1)..m {
                let scale = neg_tau * self.qr[(i, k)];
                if !scale.is_zero() {
                    T::axpy_contiguous(scale, &work, y.row_mut(i));
                }
            }
        }
        Ok(y)
    }

    /// Solves the linear least-squares problem `min_X ||A * X - B||_F` (or exact `A * X = B`
    /// when `m == n`) via `R * X = (Q^T * B)[0..n, :]`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.rows() != m`, or
    /// [`MatrixError::SingularMatrix`] if `R` is numerically rank-deficient.
    pub fn solve_least_squares(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        let n = self.qr.cols();
        let nrhs = b.cols();
        let qtb = self.apply_qt(b)?;
        let mut x = Matrix::zeros(n, nrhs);
        for i in 0..n {
            x.row_mut(i).copy_from_slice(qtb.row(i));
        }

        // Scale tolerance from max diagonal of R
        let mut max_diag = T::zero();
        for i in 0..n {
            max_diag = max_diag.max_val(self.qr[(i, i)].abs());
        }
        let tol = max_diag * T::eps() * T::from_usize(n.max(1) * 16);

        // Back substitution: R * X = Y
        for i in (0..n).rev() {
            let diag = self.qr[(i, i)];
            if diag.abs() <= tol {
                return Err(MatrixError::SingularMatrix);
            }
            for k in (i + 1)..n {
                let rik = self.qr[(i, k)];
                if !rik.is_zero() {
                    let neg_rik = -rik;
                    let data = x.as_mut_slice();
                    let (top, bot) = data.split_at_mut(k * nrhs);
                    T::axpy_contiguous(neg_rik, &bot[..nrhs], &mut top[i * nrhs..(i + 1) * nrhs]);
                }
            }
            let inv_d = diag.inv();
            for v in x.row_mut(i) {
                *v *= inv_d;
            }
        }
        Ok(x)
    }

    /// Solves the linear least-squares problem `min_x ||A * x - b||_2` for a column vector `b`,
    /// returning a [`ColVector<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.len() != m`, or
    /// [`MatrixError::SingularMatrix`] if `R` is numerically rank-deficient.
    #[inline]
    pub fn solve_least_squares_vec(&self, b: &ColVector<T>) -> Result<ColVector<T>> {
        Ok(ColVector::from_matrix_unchecked(
            self.solve_least_squares(b.as_matrix())?,
        ))
    }
}

struct QrScratch<T> {
    v_panel: Vec<T>,
    r_save: Vec<T>,
    t_mat: Vec<T>,
    w1: Vec<T>,
    w2: Vec<T>,
    z_vec: [T; 16],
    r_diag: [T; 16],
}

/// Temporarily replaces the upper triangle of `v` (`k × k` top of `v`) with unit
/// lower-triangular form (1s on diagonal, 0s strictly above), saving `R` into `r_save`.
#[inline]
fn mask_r_to_unit_lower<T: Float>(v: &mut SubMatMut<'_, T>, k: usize, r_save: &mut [T]) {
    let mut idx = 0;
    for r in 0..k {
        let row = v.row_mut(r);
        r_save[idx] = row[r];
        idx += 1;
        row[r] = T::one();
        for cell in &mut row[(r + 1)..k] {
            r_save[idx] = *cell;
            idx += 1;
            *cell = T::zero();
        }
    }
}

/// Restores the saved upper triangle `R` back into `v` (`k × k` top of `v`).
#[inline]
fn restore_r_upper<T: Float>(v: &mut SubMatMut<'_, T>, k: usize, r_save: &[T]) {
    let mut idx = 0;
    for r in 0..k {
        let row = v.row_mut(r);
        for cell in &mut row[r..k] {
            *cell = r_save[idx];
            idx += 1;
        }
    }
}

/// Applies `Q_block^T = I - V * T^T * V^T` to `a_trail` (`m × n_trail`) in place using
/// zero-copy multi-threaded GEMM by temporarily masking `R` out of the top `k × k` of `v`.
#[allow(clippy::too_many_arguments)]
fn apply_qt_in_place_gemm<T: Float>(
    mut v: SubMatMut<'_, T>,
    mut a_trail: SubMatMut<'_, T>,
    t: SubMatRef<'_, T>,
    r_save: &mut [T],
    w1: &mut [T],
    w2: &mut [T],
) {
    let k = v.cols();
    let n_trail = a_trail.cols();
    if n_trail == 0 || k == 0 {
        return;
    }
    mask_r_to_unit_lower(&mut v, k, r_save);

    // 1. W1 = V^T * A_trail  (k × n_trail = (k × m) * (m × n_trail))
    gemm_sub(
        T::one(),
        v.as_ref().t(),
        a_trail.as_ref(),
        T::zero(),
        SubMatMut::from_row_major(w1, k, n_trail, n_trail),
    );

    // 2. W2 = T^T * W1  (k × n_trail = (k × k) * (k × n_trail))
    gemm_sub(
        T::one(),
        t.t(),
        SubMatRef::from_row_major(w1, k, n_trail, n_trail),
        T::zero(),
        SubMatMut::from_row_major(w2, k, n_trail, n_trail),
    );

    // 3. A_trail -= V * W2  (m × n_trail -= (m × k) * (k × n_trail))
    gemm_sub(
        -T::one(),
        v.as_ref(),
        SubMatRef::from_row_major(w2, k, n_trail, n_trail),
        T::one(),
        a_trail.rb_mut(),
    );

    restore_r_upper(&mut v, k, r_save);
}

/// Base-case L1-resident Householder QR on an `m × n` panel (`n <= 16`).
/// Optionally builds the `n × n` upper-triangular Compact WY factor `T` in `t_out`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn qr_panel_base<T: Float>(
    mut base: SubMatMut<'_, T>,
    taus: &mut [T],
    t_out: Option<SubMatMut<'_, T>>,
    v_col: &mut [T],
    z_vec: &mut [T; 16],
    r_diag: &mut [T; 16],
) {
    let m = base.rows();
    let n = base.cols();
    // Odd stride breaks power-of-2 L1d set-associativity conflicts (e.g. m = 512 -> 4 KiB)
    let v_ld = if m.is_multiple_of(8) { m + 1 } else { m };

    // 1. Pack `m × n` panel into contiguous column-major L1-resident buffer `v_col`
    for r in 0..m {
        let src_row = base.row(r);
        for (j, &val) in src_row.iter().enumerate() {
            v_col[j * v_ld + r] = val;
        }
    }

    // 2. Unblocked Householder QR on contiguous column-major `v_col`
    for j in 0..n {
        let col_off = j * v_ld;
        let col_slice = &v_col[col_off + j..col_off + m];
        let norm_sq = T::dot_contiguous(col_slice, col_slice);
        let norm = norm_sq.sqrt();
        if norm <= T::min_positive() {
            taus[j] = T::zero();
            r_diag[j] = v_col[col_off + j];
            v_col[col_off + j] = T::one();
            continue;
        }

        let x0 = v_col[col_off + j];
        let alpha = if x0 >= T::zero() { -norm } else { norm };
        let v0 = x0 - alpha;
        let inv_v0 = v0.inv();

        let v_tail = &mut v_col[col_off + j + 1..col_off + m];
        for x in v_tail.iter_mut() {
            *x *= inv_v0;
        }
        r_diag[j] = alpha;
        v_col[col_off + j] = T::one();

        let tau = (alpha - x0) / alpha;
        taus[j] = tau;

        if j + 1 < n {
            let (left, right) = v_col.split_at_mut((j + 1) * v_ld);
            let vj = &left[col_off + j..col_off + m];
            let neg_tau = -tau;
            let rem_c = n - j - 1;
            let mut c = 0;
            while c + 4 <= rem_c {
                let dots = T::dot4_contiguous(
                    &right[c * v_ld + j..c * v_ld + m],
                    &right[(c + 1) * v_ld + j..(c + 1) * v_ld + m],
                    &right[(c + 2) * v_ld + j..(c + 2) * v_ld + m],
                    &right[(c + 3) * v_ld + j..(c + 3) * v_ld + m],
                    vj,
                );
                for (k, &dot) in dots.iter().enumerate() {
                    let scale = neg_tau * dot;
                    if !scale.is_zero() {
                        let col_c = &mut right[(c + k) * v_ld + j..(c + k) * v_ld + m];
                        T::axpy_contiguous(scale, vj, col_c);
                    }
                }
                c += 4;
            }
            while c < rem_c {
                let col_c = &mut right[c * v_ld + j..c * v_ld + m];
                let dot = T::dot_contiguous(vj, col_c);
                let scale = neg_tau * dot;
                if !scale.is_zero() {
                    T::axpy_contiguous(scale, vj, col_c);
                }
                c += 1;
            }
        }
    }

    // 3. Write factored panel (`R` upper triangle + Householder vectors) back into `base`
    for r in 0..n {
        let dst_row = base.row_mut(r);
        for (j, cell) in dst_row.iter_mut().enumerate().take(r) {
            *cell = v_col[j * v_ld + r];
        }
        dst_row[r] = r_diag[r];
        for (j, cell) in dst_row.iter_mut().enumerate().skip(r + 1) {
            *cell = v_col[j * v_ld + r];
            v_col[j * v_ld + r] = T::zero();
        }
    }
    for r in n..m {
        let dst_row = base.row_mut(r);
        for (j, cell) in dst_row.iter_mut().enumerate() {
            *cell = v_col[j * v_ld + r];
        }
    }

    // 4. Optionally build `n × n` upper-triangular `T` (`DLARFT`)
    if let Some(mut t_mat) = t_out {
        for j in 0..n {
            let tau_j = taus[j];
            if tau_j.is_zero() {
                continue;
            }
            let neg_tau = -tau_j;
            let vj = &v_col[j * v_ld + j..j * v_ld + m];
            for i in 0..j {
                let vi = &v_col[i * v_ld + j..i * v_ld + m];
                z_vec[i] = neg_tau * T::dot_contiguous(vi, vj);
            }
            for i in 0..j {
                let t_row = &t_mat.row(i)[i..j];
                let val = T::dot_contiguous(t_row, &z_vec[i..j]);
                t_mat.set(i, j, val);
            }
            t_mat.set(j, j, tau_j);
        }
    }
}

/// Elmroth-Gustavson recursive Compact WY Householder QR on `m × n` submatrix (`m >= n`).
/// If `t_out` is `Some(t_mat)`, fills the zero-initialized `n × n` upper-triangular `T`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
fn qr_rec<T: Float>(
    base: SubMatMut<'_, T>,
    taus: &mut [T],
    t_out: Option<SubMatMut<'_, T>>,
    v_panel: &mut [T],
    r_save: &mut [T],
    w1: &mut [T],
    w2: &mut [T],
    z_vec: &mut [T; 16],
    r_diag: &mut [T; 16],
) {
    const BASE: usize = 16;
    let n = base.cols();
    if n == 0 {
        return;
    }
    if n <= BASE {
        qr_panel_base(base, taus, t_out, v_panel, z_vec, r_diag);
        return;
    }

    let n1 = ((n / 2) & !7).max(8);
    let n2 = n - n1;
    let (mut left, mut right) = base.split_at_col_mut(n1);

    if let Some(t_mat) = t_out {
        let (mut t1, t12, _, mut t2) = t_mat.split_at_mut(n1, n1);

        // 1. Factor left `m × n1` panel recursively -> produces `V1` and `T1`
        qr_rec(
            left.rb_mut(),
            &mut taus[..n1],
            Some(t1.rb_mut()),
            v_panel,
            r_save,
            w1,
            w2,
            z_vec,
            r_diag,
        );

        // 2. Apply `Q1^T = I - V1 * T1^T * V1^T` to right `m × n2` columns via zero-copy GEMM
        apply_qt_in_place_gemm(left.rb_mut(), right.rb_mut(), t1.as_ref(), r_save, w1, w2);

        // 3. Factor bottom-right `(m - n1) × n2` panel recursively -> produces `V2` and `T2`
        let (_, v1_bot) = left.split_at_row_mut(n1);
        let (_, mut a22) = right.split_at_row_mut(n1);
        qr_rec(
            a22.rb_mut(),
            &mut taus[n1..n],
            Some(t2.rb_mut()),
            v_panel,
            r_save,
            w1,
            w2,
            z_vec,
            r_diag,
        );

        // 4. Combine `T12 = -T1 * (V1_bot^T * V2) * T2`
        mask_r_to_unit_lower(&mut a22, n2, r_save);
        gemm_sub(
            T::one(),
            v1_bot.as_ref().t(),
            a22.as_ref(),
            T::zero(),
            SubMatMut::from_row_major(w1, n1, n2, n2),
        );
        restore_r_upper(&mut a22, n2, r_save);

        gemm_sub(
            T::one(),
            SubMatRef::from_row_major(w1, n1, n2, n2),
            t2.as_ref(),
            T::zero(),
            SubMatMut::from_row_major(w2, n1, n2, n2),
        );

        gemm_sub(
            -T::one(),
            t1.as_ref(),
            SubMatRef::from_row_major(w2, n1, n2, n2),
            T::zero(),
            t12,
        );
    } else {
        let mut local_t1 = vec![T::zero(); n1 * n1];
        let mut t1 = SubMatMut::from_row_major(&mut local_t1, n1, n1, n1);

        // 1. Factor left `m × n1` panel recursively -> produces `V1` and `T1`
        qr_rec(
            left.rb_mut(),
            &mut taus[..n1],
            Some(t1.rb_mut()),
            v_panel,
            r_save,
            w1,
            w2,
            z_vec,
            r_diag,
        );

        // 2. Apply `Q1^T = I - V1 * T1^T * V1^T` to right `m × n2` columns via zero-copy GEMM
        apply_qt_in_place_gemm(left.rb_mut(), right.rb_mut(), t1.as_ref(), r_save, w1, w2);

        // 3. Factor bottom-right `(m - n1) × n2` panel recursively
        let (_, a22) = right.split_at_row_mut(n1);
        qr_rec(
            a22,
            &mut taus[n1..n],
            None,
            v_panel,
            r_save,
            w1,
            w2,
            z_vec,
            r_diag,
        );
    }
}

/// Unblocked Householder QR for small matrices (`n <= 24`).
fn decompose_unblocked<T: Float>(qr: &mut Matrix<T>, taus: &mut [T], work: &mut [T]) {
    let (m, n) = qr.shape();
    for k in 0..n {
        let mut norm_sq = T::zero();
        for i in k..m {
            let v = qr[(i, k)];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm <= T::min_positive() {
            taus[k] = T::zero();
            continue;
        }

        let x0 = qr[(k, k)];
        let alpha = if x0 >= T::zero() { -norm } else { norm };
        let v0 = x0 - alpha;
        let inv_v0 = v0.inv();

        for i in (k + 1)..m {
            qr[(i, k)] *= inv_v0;
        }
        qr[(k, k)] = alpha;
        let tau = (alpha - x0) / alpha;
        taus[k] = tau;

        if k + 1 < n {
            work[k + 1..n].copy_from_slice(&qr.row(k)[k + 1..n]);
            for i in (k + 1)..m {
                let vi = qr[(i, k)];
                if !vi.is_zero() {
                    let row = &qr.row(i)[k + 1..n];
                    T::axpy_contiguous(vi, row, &mut work[k + 1..n]);
                }
            }
            let neg_tau = -tau;
            T::axpy_contiguous(neg_tau, &work[k + 1..n], &mut qr.row_mut(k)[k + 1..n]);
            for i in (k + 1)..m {
                let scale = neg_tau * qr[(i, k)];
                if !scale.is_zero() {
                    T::axpy_contiguous(scale, &work[k + 1..n], &mut qr.row_mut(i)[k + 1..n]);
                }
            }
        }
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the Householder QR decomposition `A = Q * R` (`m >= n`).
    ///
    /// # Errors
    /// Returns [`MatrixError::Underdetermined`] if `self.rows() < self.cols()`.
    #[inline]
    pub fn qr(&self) -> Result<Qr<T>> {
        Qr::decompose(self)
    }

    /// Solves the linear least-squares problem `min_X ||self * X - b||_F`.
    ///
    /// # Errors
    /// Returns [`MatrixError::Underdetermined`], [`MatrixError::DimensionMismatch`], or
    /// [`MatrixError::SingularMatrix`].
    #[inline]
    pub fn solve_least_squares(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        Qr::decompose(self)?.solve_least_squares(b)
    }

    /// Solves the linear least-squares problem `min_x ||self * x - b||_2` for a column vector `b`,
    /// returning a [`ColVector<T>`].
    ///
    /// # Errors
    /// Returns [`MatrixError::Underdetermined`], [`MatrixError::DimensionMismatch`], or
    /// [`MatrixError::SingularMatrix`].
    #[inline]
    pub fn solve_least_squares_vec(&self, b: &ColVector<T>) -> Result<ColVector<T>> {
        Qr::decompose(self)?.solve_least_squares_vec(b)
    }
}

use crate::error::{MatrixError, Result};
use crate::gemm::gemm_raw;
use crate::matrix::Matrix;
use crate::traits::Float;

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
/// use matrix::{Matrix, Qr};
///
/// // Overdetermined linear least-squares problem: fit y ≈ c0 + c1 * x
/// let a = Matrix::from_rows(&[
///     &[1.0f64, 0.0],
///     &[1.0, 1.0],
///     &[1.0, 2.0],
/// ])?;
/// let y = Matrix::from_col_vec(vec![1.0, 3.0, 5.0]);
/// let qr = Qr::decompose(&a)?;
/// let coeffs = qr.solve_least_squares(&y)?;
/// assert!((coeffs[(0, 0)] - 1.0).abs() < 1e-12);
/// assert!((coeffs[(1, 0)] - 2.0).abs() < 1e-12);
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
        const NB: usize = 48;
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
        if n <= 32 {
            let mut work = vec![T::zero(); n];
            decompose_unblocked(&mut qr, &mut taus, &mut work);
            return Ok(Self { qr, taus });
        }

        // Blocked Compact WY Householder QR
        let mut v_col = vec![T::zero(); NB * m]; // Column-major panel buffer: nb columns of length m_rem
        let mut r_diag = [T::zero(); NB];
        let mut t_mat = [T::zero(); NB * NB]; // Upper-triangular nb × nb block reflector T
        let mut w_buf = vec![T::zero(); NB * n]; // Scratch W = V^T * A_trail (nb × n_rem)
        let mut w2_buf = vec![T::zero(); NB * n]; // Scratch W2 = T^T * W (nb × n_rem)
        let mut z_vec = [T::zero(); NB];

        let qr_ptr = qr.as_mut_slice().as_mut_ptr();
        let mut k = 0;
        while k < n {
            let nb = (n - k).min(NB);
            let m_rem = m - k;
            let k_end = k + nb;
            let n_rem = n - k_end;

            // 1. Copy m_rem × nb panel into contiguous column-major buffer `v_col`
            for r in 0..m_rem {
                let src_row = unsafe { qr_ptr.add((k + r) * n + k) };
                for j in 0..nb {
                    v_col[j * m_rem + r] = unsafe { *src_row.add(j) };
                }
            }

            // 2. Unblocked Householder QR on column-major `v_col` (100% contiguous SIMD dot & axpy)
            for j in 0..nb {
                let col_off = j * m_rem;
                let col_slice = &v_col[col_off + j..col_off + m_rem];
                let norm_sq = T::dot_contiguous(col_slice, col_slice);
                let norm = norm_sq.sqrt();
                if norm <= T::min_positive() {
                    taus[k + j] = T::zero();
                    r_diag[j] = v_col[col_off + j];
                    v_col[col_off + j] = T::one();
                    continue;
                }

                let x0 = v_col[col_off + j];
                let alpha = if x0 >= T::zero() { -norm } else { norm };
                let v0 = x0 - alpha;
                let inv_v0 = v0.inv();

                let v_tail = &mut v_col[col_off + j + 1..col_off + m_rem];
                for x in v_tail.iter_mut() {
                    *x *= inv_v0;
                }
                r_diag[j] = alpha;
                v_col[col_off + j] = T::one();

                let tau = (alpha - x0) / alpha;
                taus[k + j] = tau;

                // Apply H_j = I - tau * v_j * v_j^T to remaining panel columns (j+1..nb)
                if j + 1 < nb {
                    let (left, right) = v_col.split_at_mut((j + 1) * m_rem);
                    let vj = &left[col_off + j..col_off + m_rem];
                    let neg_tau = -tau;
                    for c in 0..(nb - j - 1) {
                        let col_c = &mut right[c * m_rem + j..(c + 1) * m_rem];
                        let dot = T::dot_contiguous(vj, col_c);
                        let scale = neg_tau * dot;
                        if !scale.is_zero() {
                            T::axpy_contiguous(scale, vj, col_c);
                        }
                    }
                }
            }

            // 3. Write factored panel (R upper triangle + Householder vectors) back into `qr`,
            //    and zero strict upper triangle of `v_col` so `v_col` is exact unit-lower-trapezoidal V.
            for r in 0..nb {
                let dst_row = unsafe { qr_ptr.add((k + r) * n + k) };
                for j in 0..r {
                    unsafe {
                        *dst_row.add(j) = v_col[j * m_rem + r];
                    }
                }
                unsafe {
                    *dst_row.add(r) = r_diag[r];
                }
                for j in (r + 1)..nb {
                    unsafe {
                        *dst_row.add(j) = v_col[j * m_rem + r];
                    }
                    v_col[j * m_rem + r] = T::zero();
                }
            }
            for r in nb..m_rem {
                let dst_row = unsafe { qr_ptr.add((k + r) * n + k) };
                for j in 0..nb {
                    unsafe {
                        *dst_row.add(j) = v_col[j * m_rem + r];
                    }
                }
            }

            // 4. Apply Compact WY block reflector Q_block^T = I - V * T^T * V^T to trailing columns
            if n_rem > 0 {
                // Build nb × nb upper-triangular T (`DLARFT`)
                t_mat[..nb * nb].fill(T::zero());
                for j in 0..nb {
                    let tau_j = taus[k + j];
                    if tau_j.is_zero() {
                        continue;
                    }
                    let neg_tau = -tau_j;
                    let vj = &v_col[j * m_rem + j..(j + 1) * m_rem];
                    for i in 0..j {
                        let vi = &v_col[i * m_rem + j..(i + 1) * m_rem];
                        z_vec[i] = neg_tau * T::dot_contiguous(vi, vj);
                    }
                    // T[0..j, j] = T[0..j, 0..j] * z[0..j]
                    for i in 0..j {
                        let t_row = &t_mat[i * nb + i..i * nb + j];
                        t_mat[i * nb + j] = T::dot_contiguous(t_row, &z_vec[i..j]);
                    }
                    t_mat[j * nb + j] = tau_j;
                }

                let a_trail = unsafe { qr_ptr.add(k * n + k_end) };

                // 4a. W = V^T * A_trail  (nb × n_rem = (nb × m_rem) * (m_rem × n_rem))
                //     Note: V^T is stored row-major in `v_col` with row_stride = m_rem, col_stride = 1!
                unsafe {
                    gemm_raw(
                        nb,
                        n_rem,
                        m_rem,
                        T::one(),
                        v_col.as_ptr(),
                        m_rem,
                        1,
                        a_trail.cast_const(),
                        n,
                        1,
                        T::zero(),
                        w_buf.as_mut_ptr(),
                        n_rem,
                        1,
                    );
                }

                // 4b. W2 = T^T * W  (nb × n_rem = (nb × nb) * (nb × n_rem))
                //     Note: T^T has row_stride = 1, col_stride = nb.
                unsafe {
                    gemm_raw(
                        nb,
                        n_rem,
                        nb,
                        T::one(),
                        t_mat.as_ptr(),
                        1,
                        nb,
                        w_buf.as_ptr(),
                        n_rem,
                        1,
                        T::zero(),
                        w2_buf.as_mut_ptr(),
                        n_rem,
                        1,
                    );
                }

                // 4c. A_trail -= V * W2  (m_rem × n_rem -= (m_rem × nb) * (nb × n_rem))
                //     Note: V is column-major in `v_col` with row_stride = 1, col_stride = m_rem!
                unsafe {
                    gemm_raw(
                        m_rem,
                        n_rem,
                        nb,
                        -T::one(),
                        v_col.as_ptr(),
                        1,
                        m_rem,
                        w2_buf.as_ptr(),
                        n_rem,
                        1,
                        T::one(),
                        a_trail,
                        n,
                        1,
                    );
                }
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
}

/// Unblocked Householder QR for small matrices (`n <= 32`).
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
}

use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::traits::Float;

/// Householder QR decomposition `A = Q * R` for any `m × n` matrix with `m >= n`.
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
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        let (m, n) = a.shape();
        if m < n {
            return Err(MatrixError::Underdetermined { rows: m, cols: n });
        }
        let mut qr = a.clone();
        let mut taus = vec![T::zero(); n];
        let mut work = vec![T::zero(); n];

        for k in 0..n {
            // Compute norm of column k from row k..m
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

            // Normalize Householder vector so v[0] = 1
            for i in (k + 1)..m {
                qr[(i, k)] *= inv_v0;
            }
            qr[(k, k)] = alpha;
            let tau = (alpha - x0) / alpha; // equals 2 / (1 + sum_{i>k} v_i^2)
            taus[k] = tau;

            // Apply H_k = I - tau * v * v^T from the left to trailing columns k+1..n
            // First compute work[j] = v^T * qr[k..m, j] in row-major order (cache-friendly!)
            if k + 1 < n {
                work[k + 1..n].copy_from_slice(&qr.row(k)[k + 1..n]);
                for i in (k + 1)..m {
                    let vi = qr[(i, k)];
                    if !vi.is_zero() {
                        let row = &qr.row(i)[k + 1..n];
                        T::axpy_contiguous(vi, row, &mut work[k + 1..n]);
                    }
                }
                // Update qr[k..m, k+1..n] -= (tau * v) * work^T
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

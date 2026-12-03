use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::traits::Float;

/// Thin Singular Value Decomposition `A = U * diag(s) * V^T`.
///
/// For an `m × n` matrix with `k = min(m, n)`:
/// - [`Self::u`]: `m × k` with orthonormal columns (`U^T U = I_k`)
/// - [`Self::s`]: length-`k` singular values sorted in descending order (`s[0] >= s[1] >= ... >= 0`)
/// - [`Self::v`]: `n × k` with orthonormal columns (`V^T V = I_k`), so `A = U * diag(s) * V^T`
///
/// Algorithm: Golub-Kahan-Reinsch Householder bidiagonalization + implicit QR
/// with Wilkinson shift (full machine accuracy even for ill-conditioned matrices).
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

    /// Golub-Kahan-Reinsch SVD for `m >= n`.
    fn decompose_tall(a: &Matrix<T>) -> Result<Self> {
        let (m, n) = a.shape();
        debug_assert!(m >= n);

        let mut u = a.clone(); // m × n
        let mut s = vec![T::zero(); n];
        let mut e = vec![T::zero(); n];
        let mut v = Matrix::zeros(n, n);
        let eps = T::eps();
        let tiny = T::min_positive() / eps;

        // --------------------------------------------------------------------
        // Phase 1: Householder reduction to bidiagonal form
        // --------------------------------------------------------------------
        let mut g = T::zero();
        let mut scale = T::zero();
        let mut anorm = T::zero();

        for i in 0..n {
            let l = i + 1;
            e[i] = scale * g;
            g = T::zero();
            let mut sum_sq = T::zero();
            scale = T::zero();

            if i < m {
                for k in i..m {
                    scale += u[(k, i)].abs();
                }
                if scale != T::zero() {
                    let inv_scale = scale.inv();
                    for k in i..m {
                        let val = u[(k, i)] * inv_scale;
                        u[(k, i)] = val;
                        sum_sq += val * val;
                    }
                    let f = u[(i, i)];
                    g = -sum_sq.sqrt().copysign(f);
                    let h = f * g - sum_sq;
                    u[(i, i)] = f - g;
                    for j in l..n {
                        let mut dot = T::zero();
                        for k in i..m {
                            dot += u[(k, i)] * u[(k, j)];
                        }
                        let factor = dot / h;
                        for k in i..m {
                            let val = u[(k, j)] + factor * u[(k, i)];
                            u[(k, j)] = val;
                        }
                    }
                    for k in i..m {
                        u[(k, i)] *= scale;
                    }
                }
            }
            s[i] = scale * g;

            g = T::zero();
            sum_sq = T::zero();
            scale = T::zero();

            if i < m && i + 1 < n {
                for k in l..n {
                    scale += u[(i, k)].abs();
                }
                if scale != T::zero() {
                    let inv_scale = scale.inv();
                    for k in l..n {
                        let val = u[(i, k)] * inv_scale;
                        u[(i, k)] = val;
                        sum_sq += val * val;
                    }
                    let f = u[(i, l)];
                    g = -sum_sq.sqrt().copysign(f);
                    let h = f * g - sum_sq;
                    u[(i, l)] = f - g;
                    for k in l..n {
                        e[k] = u[(i, k)] / h;
                    }
                    for j in l..m {
                        let mut dot = T::zero();
                        for k in l..n {
                            dot += u[(j, k)] * u[(i, k)];
                        }
                        for k in l..n {
                            let val = u[(j, k)] + dot * e[k];
                            u[(j, k)] = val;
                        }
                    }
                    for k in l..n {
                        u[(i, k)] *= scale;
                    }
                }
            }
            anorm = anorm.max_val(s[i].abs() + e[i].abs());
        }

        // --------------------------------------------------------------------
        // Phase 2: Accumulate right-hand transformations V (n × n)
        // --------------------------------------------------------------------
        for i in (0..n).rev() {
            let l = i + 1;
            if i + 1 < n {
                if g != T::zero() {
                    let inv_uil_g = (u[(i, l)] * g).inv();
                    for j in l..n {
                        v[(j, i)] = u[(i, j)] * inv_uil_g;
                    }
                    for j in l..n {
                        let mut dot = T::zero();
                        for k in l..n {
                            dot += u[(i, k)] * v[(k, j)];
                        }
                        for k in l..n {
                            let val = v[(k, j)] + dot * v[(k, i)];
                            v[(k, j)] = val;
                        }
                    }
                }
                for j in l..n {
                    v[(i, j)] = T::zero();
                    v[(j, i)] = T::zero();
                }
            }
            v[(i, i)] = T::one();
            g = e[i];
        }

        // --------------------------------------------------------------------
        // Phase 3: Accumulate left-hand transformations U (m × n)
        // --------------------------------------------------------------------
        for i in (0..n).rev() {
            let l = i + 1;
            g = s[i];
            for j in l..n {
                u[(i, j)] = T::zero();
            }
            if g != T::zero() {
                let inv_g = g.inv();
                for j in l..n {
                    let mut dot = T::zero();
                    for k in l..m {
                        dot += u[(k, i)] * u[(k, j)];
                    }
                    let f = (dot / u[(i, i)]) * inv_g;
                    for k in i..m {
                        let val = u[(k, j)] + f * u[(k, i)];
                        u[(k, j)] = val;
                    }
                }
                for j in i..m {
                    u[(j, i)] *= inv_g;
                }
            } else {
                for j in i..m {
                    u[(j, i)] = T::zero();
                }
            }
            u[(i, i)] += T::one();
        }

        // --------------------------------------------------------------------
        // Phase 4: Diagonalization of bidiagonal form (Golub-Kahan QR)
        // --------------------------------------------------------------------
        let two = T::from_f64(2.0);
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
                        let h = f.hypot(gi);
                        s[i] = h;
                        let inv_h = h.inv();
                        c = gi * inv_h;
                        sn = -f * inv_h;
                        for j in 0..m {
                            let y = u[(j, nm)];
                            let z = u[(j, i)];
                            u[(j, nm)] = y * c + z * sn;
                            u[(j, i)] = z * c - y * sn;
                        }
                    }
                }

                let mut z = s[k];
                if l == k {
                    if z < T::zero() {
                        s[k] = -z;
                        for j in 0..n {
                            v[(j, k)] = -v[(j, k)];
                        }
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
                let mut f = ((y - z) * (y + z) + (g_val - h_val) * (g_val + h_val))
                    / (two * h_val * y);
                let g_shift = f.hypot(T::one());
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
                    z = f.hypot(h);
                    e[j] = z;
                    c = f / z;
                    sn = h / z;
                    f = x * c + gi * sn;
                    gi = gi * c - x * sn;
                    let hi = y * sn;
                    y *= c;

                    for jj in 0..n {
                        let vx = v[(jj, j)];
                        let vz = v[(jj, i)];
                        v[(jj, j)] = vx * c + vz * sn;
                        v[(jj, i)] = vz * c - vx * sn;
                    }

                    z = f.hypot(hi);
                    s[j] = z;
                    if z != T::zero() {
                        let inv_z = z.inv();
                        c = f * inv_z;
                        sn = hi * inv_z;
                    }
                    f = c * gi + sn * y;
                    x = c * y - sn * gi;
                    for jj in 0..m {
                        let ux = u[(jj, j)];
                        let uz = u[(jj, i)];
                        u[(jj, j)] = ux * c + uz * sn;
                        u[(jj, i)] = uz * c - ux * sn;
                    }
                }
                e[l] = T::zero();
                e[k] = f;
                s[k] = x;
            }
            if !converged {
                return Err(MatrixError::ConvergenceFailure);
            }
        }

        // Sort singular values in descending order and permute columns of U and V
        for i in 0..n {
            let mut max_idx = i;
            let mut max_val = s[i];
            for j in (i + 1)..n {
                if s[j] > max_val {
                    max_val = s[j];
                    max_idx = j;
                }
            }
            if max_idx != i {
                s.swap(i, max_idx);
                for row in 0..m {
                    let tmp = u[(row, i)];
                    u[(row, i)] = u[(row, max_idx)];
                    u[(row, max_idx)] = tmp;
                }
                for row in 0..n {
                    let tmp = v[(row, i)];
                    v[(row, i)] = v[(row, max_idx)];
                    v[(row, max_idx)] = tmp;
                }
            }
        }

        Ok(Self { u, s, v })
    }

    /// Returns `V^T` (`k × n`).
    #[inline]
    pub fn vt(&self) -> Matrix<T> {
        self.v.transpose()
    }

    /// Numerical rank counting singular values strictly greater than `tol`.
    /// Defaults to `max(m, n) * eps * s[0]`.
    pub fn rank(&self, tol: Option<T>) -> usize {
        if self.s.is_empty() {
            return 0;
        }
        let max_dim = self.u.rows().max(self.v.rows());
        let threshold = tol.unwrap_or_else(|| self.s[0] * T::eps() * T::from_usize(max_dim));
        self.s.iter().filter(|&&sv| sv > threshold).count()
    }

    /// 2-norm condition number `s_max / s_min` (returns `inf` if singular).
    pub fn cond(&self) -> T {
        if self.s.is_empty() {
            return T::zero();
        }
        let s_min = *self.s.last().unwrap();
        if s_min <= T::min_positive() {
            T::one() / T::zero()
        } else {
            self.s[0] / s_min
        }
    }

    /// Computes the Moore-Penrose pseudoinverse `A^+ = V * Σ^+ * U^T`.
    pub fn pinv(&self, tol: Option<T>) -> Matrix<T> {
        let m = self.u.rows();
        let n = self.v.rows();
        let k = self.s.len();
        if k == 0 {
            return Matrix::zeros(n, m);
        }
        let max_dim = m.max(n);
        let threshold = tol.unwrap_or_else(|| self.s[0] * T::eps() * T::from_usize(max_dim));

        // Form V_scaled = V * diag(s_inv) (`n × k`)
        let mut v_scaled = Matrix::zeros(n, k);
        for j in 0..k {
            if self.s[j] > threshold {
                let inv_s = self.s[j].inv();
                for i in 0..n {
                    v_scaled[(i, j)] = self.v[(i, j)] * inv_s;
                }
            }
        }
        // A^+ = V_scaled * U^T
        crate::gemm::matmul_views(v_scaled.as_view(), self.u.t())
            .expect("SVD dimensions are consistent")
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the thin Singular Value Decomposition `A = U * diag(s) * V^T`.
    #[inline]
    pub fn svd(&self) -> Result<Svd<T>> {
        Svd::decompose(self)
    }

    /// Computes the Moore-Penrose pseudoinverse `A^+` via SVD.
    pub fn pinv(&self, tol: Option<T>) -> Result<Matrix<T>> {
        Ok(Svd::decompose(self)?.pinv(tol))
    }
}

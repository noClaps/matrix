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
        let (rows, cols) = a.shape();
        debug_assert!(rows >= cols);

        let mut u_mat = a.clone();
        let mut singular_vals = vec![T::zero(); cols];
        let mut super_diag = vec![T::zero(); cols];
        let mut v_mat = Matrix::zeros(cols, cols);

        let (anorm, last_g) = bidiagonalize(&mut u_mat, &mut singular_vals, &mut super_diag);
        accumulate_v(&u_mat, &super_diag, last_g, &mut v_mat);
        accumulate_u(&mut u_mat, &singular_vals);
        diagonalize_bidiagonal(
            &mut u_mat,
            &mut singular_vals,
            &mut super_diag,
            &mut v_mat,
            anorm,
        )?;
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

/// Phase 1: Householder reduction of `u` (`m × n`, `m >= n`) to bidiagonal form `(s, e)`.
#[allow(clippy::many_single_char_names)]
fn bidiagonalize<T: Float>(u: &mut Matrix<T>, s: &mut [T], e: &mut [T]) -> (T, T) {
    let (m, n) = u.shape();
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

    (anorm, g)
}

/// Phase 2: Accumulate right-hand orthogonal transformations `V` (`n × n`).
#[allow(clippy::many_single_char_names)]
fn accumulate_v<T: Float>(u: &Matrix<T>, e: &[T], mut g: T, v: &mut Matrix<T>) {
    let n = u.cols();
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
}

/// Phase 3: Accumulate left-hand orthogonal transformations `U` (`m × n`).
#[allow(clippy::many_single_char_names)]
fn accumulate_u<T: Float>(u: &mut Matrix<T>, s: &[T]) {
    let (m, n) = u.shape();
    for i in (0..n).rev() {
        let l = i + 1;
        let g = s[i];
        for j in l..n {
            u[(i, j)] = T::zero();
        }
        if g == T::zero() {
            for j in i..m {
                u[(j, i)] = T::zero();
            }
        } else {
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
        }
        u[(i, i)] += T::one();
    }
}

/// Phase 4: Diagonalization of bidiagonal form via Golub-Kahan implicit QR iterations.
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn diagonalize_bidiagonal<T: Float>(
    u: &mut Matrix<T>,
    s: &mut [T],
    e: &mut [T],
    v: &mut Matrix<T>,
    anorm: T,
) -> Result<()> {
    let (m, n) = u.shape();
    let eps = T::eps();
    let tiny = T::min_positive() / eps;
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
            let mut f = ((y - z) * (y + z) + (g_val - h_val) * (g_val + h_val)) / (two * h_val * y);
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
    Ok(())
}

/// Sorts singular values descending and permutes columns of `U` and `V` accordingly.
fn sort_singular_triplets<T: Float>(
    u_mat: &mut Matrix<T>,
    singular_vals: &mut [T],
    v_mat: &mut Matrix<T>,
) {
    let (rows, cols) = u_mat.shape();
    for i in 0..cols {
        let mut max_idx = i;
        let mut max_val = singular_vals[i];
        for (j, &sj) in singular_vals.iter().enumerate().skip(i + 1) {
            if sj > max_val {
                max_val = sj;
                max_idx = j;
            }
        }
        if max_idx != i {
            singular_vals.swap(i, max_idx);
            for row in 0..rows {
                let tmp = u_mat[(row, i)];
                u_mat[(row, i)] = u_mat[(row, max_idx)];
                u_mat[(row, max_idx)] = tmp;
            }
            for row in 0..cols {
                let tmp = v_mat[(row, i)];
                v_mat[(row, i)] = v_mat[(row, max_idx)];
                v_mat[(row, max_idx)] = tmp;
            }
        }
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

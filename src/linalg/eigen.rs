use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::traits::Float;

/// Symmetric eigendecomposition `A = V * diag(eigenvalues) * V^T`.
///
/// Eigenvalues are sorted in ascending order, and the `i`-th column of [`Self::eigenvectors`]
/// is the unit-length eigenvector corresponding to `eigenvalues[i]`.
///
/// Algorithm: Householder reduction to symmetric tridiagonal form (`TRED2`) followed by
/// the implicit symmetric tridiagonal QR algorithm with Wilkinson shift (`TQL2`).
///
/// # Example
///
/// ```
/// use matrix::{Matrix, SymmetricEigen};
///
/// let a = Matrix::from_rows(&[
///     &[2.0f64, 1.0],
///     &[1.0, 2.0],
/// ])?;
/// let eig = SymmetricEigen::decompose(&a)?;
/// assert!((eig.eigenvalues[0] - 1.0).abs() < 1e-12);
/// assert!((eig.eigenvalues[1] - 3.0).abs() < 1e-12);
/// # Ok::<(), matrix::MatrixError>(())
/// ```
#[derive(Clone, Debug)]
pub struct SymmetricEigen<T> {
    /// Real eigenvalues sorted in ascending order.
    pub eigenvalues: Vec<T>,
    /// Orthogonal matrix `V` (`n × n`) whose columns are unit eigenvectors.
    pub eigenvectors: Matrix<T>,
}

impl<T: Float> SymmetricEigen<T> {
    /// Computes the eigendecomposition of a real symmetric matrix (reads the lower triangle).
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        if !a.is_square() {
            return Err(MatrixError::NotSquare {
                rows: a.rows(),
                cols: a.cols(),
            });
        }
        let n = a.rows();
        if n == 0 {
            return Ok(Self {
                eigenvalues: Vec::new(),
                eigenvectors: Matrix::zeros(0, 0),
            });
        }
        if n == 1 {
            return Ok(Self {
                eigenvalues: vec![a[(0, 0)]],
                eigenvectors: Matrix::eye(1),
            });
        }

        // Copy lower triangle symmetrically into Z
        let mut z = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = a[(i, j)];
                z[(i, j)] = v;
                z[(j, i)] = v;
            }
        }

        let mut d = vec![T::zero(); n];
        let mut e = vec![T::zero(); n];

        // --------------------------------------------------------------------
        // Phase 1: Householder tridiagonalization (TRED2)
        // --------------------------------------------------------------------
        for j in 0..n {
            d[j] = z[(n - 1, j)];
        }

        for i in (1..n).rev() {
            let mut scale = T::zero();
            let mut h = T::zero();
            for k in 0..i {
                scale += d[k].abs();
            }
            if scale == T::zero() {
                e[i] = d[i - 1];
                for j in 0..i {
                    d[j] = z[(i - 1, j)];
                    z[(i, j)] = T::zero();
                    z[(j, i)] = T::zero();
                }
            } else {
                let inv_scale = scale.inv();
                for k in 0..i {
                    d[k] *= inv_scale;
                    h += d[k] * d[k];
                }
                let mut f = d[i - 1];
                let mut g = h.sqrt();
                if f > T::zero() {
                    g = -g;
                }
                e[i] = scale * g;
                h -= f * g;
                d[i - 1] = f - g;
                for j in 0..i {
                    e[j] = T::zero();
                }

                // Apply similarity transformation to remaining columns
                for j in 0..i {
                    f = d[j];
                    z[(j, i)] = f;
                    g = e[j] + z[(j, j)] * f;
                    for k in (j + 1)..i {
                        g += z[(k, j)] * d[k];
                        e[k] += z[(k, j)] * f;
                    }
                    e[j] = g;
                }
                f = T::zero();
                let inv_h = h.inv();
                for j in 0..i {
                    e[j] *= inv_h;
                    f += e[j] * d[j];
                }
                let hh = f / (h + h);
                for j in 0..i {
                    e[j] -= hh * d[j];
                }
                for j in 0..i {
                    f = d[j];
                    g = e[j];
                    for k in j..i {
                        let val = z[(k, j)] - (f * e[k] + g * d[k]);
                        z[(k, j)] = val;
                    }
                    d[j] = z[(i - 1, j)];
                    z[(i, j)] = T::zero();
                }
            }
            d[i] = h;
        }

        // Accumulate orthogonal transformations in Z
        for i in 0..(n - 1) {
            z[(n - 1, i)] = z[(i, i)];
            z[(i, i)] = T::one();
            let h = d[i + 1];
            if h != T::zero() {
                let inv_h = h.inv();
                for k in 0..=i {
                    d[k] = z[(k, i + 1)] * inv_h;
                }
                for j in 0..=i {
                    let mut g = T::zero();
                    for k in 0..=i {
                        g += z[(k, i + 1)] * z[(k, j)];
                    }
                    for k in 0..=i {
                        let prev = z[(k, j)];
                        z[(k, j)] = prev - g * d[k];
                    }
                }
            }
            for k in 0..=i {
                z[(k, i + 1)] = T::zero();
            }
        }
        for j in 0..n {
            d[j] = z[(n - 1, j)];
            z[(n - 1, j)] = T::zero();
        }
        z[(n - 1, n - 1)] = T::one();
        e[0] = T::zero();

        // --------------------------------------------------------------------
        // Phase 2: Implicit Tridiagonal QR Algorithm with Wilkinson Shift (TQL2)
        // --------------------------------------------------------------------
        for i in 1..n {
            e[i - 1] = e[i];
        }
        e[n - 1] = T::zero();

        let mut f = T::zero();
        let mut tst1 = T::zero();
        let eps = T::eps();
        let half = T::from_f64(0.5);
        let two = T::from_f64(2.0);

        for l in 0..n {
            tst1 = tst1.max_val(d[l].abs() + e[l].abs());
            let mut m = l;
            while m < n {
                if e[m].abs() <= eps * tst1 {
                    break;
                }
                m += 1;
            }
            if m > l {
                let mut iter = 0usize;
                loop {
                    iter += 1;
                    if iter > 100 {
                        return Err(MatrixError::ConvergenceFailure);
                    }
                    // Compute implicit Wilkinson shift
                    let mut g = d[l];
                    let mut p = (d[l + 1] - g) / (two * e[l]);
                    let mut r = p.hypot(T::one());
                    if p < T::zero() {
                        r = -r;
                    }
                    d[l] = e[l] / (p + r);
                    d[l + 1] = e[l] * (p + r);
                    let dl1 = d[l + 1];
                    let mut h = g - d[l];
                    for i in (l + 2)..n {
                        d[i] -= h;
                    }
                    f += h;

                    // Implicit QL transformation
                    p = d[m];
                    let mut c = T::one();
                    let mut c2 = c;
                    let mut c3 = c;
                    let el1 = e[l + 1];
                    let mut s = T::zero();
                    let mut s2 = T::zero();

                    for i in (l..m).rev() {
                        c3 = c2;
                        c2 = c;
                        s2 = s;
                        g = c * e[i];
                        h = c * p;
                        r = p.hypot(e[i]);
                        e[i + 1] = s * r;
                        s = e[i] / r;
                        c = p / r;
                        p = c * d[i] - s * g;
                        d[i + 1] = h + s * (c * g + s * d[i]);

                        // Accumulate eigenvector rotations
                        for k in 0..n {
                            let h_z = z[(k, i + 1)];
                            let zki = z[(k, i)];
                            z[(k, i + 1)] = s * zki + c * h_z;
                            z[(k, i)] = c * zki - s * h_z;
                        }
                    }
                    p = -s * s2 * c3 * el1 * e[l] / dl1;
                    e[l] = s * p;
                    d[l] = c * p;

                    let _ = half;
                    if e[l].abs() <= eps * tst1 {
                        break;
                    }
                }
            }
            d[l] += f;
            e[l] = T::zero();
        }

        // Sort eigenvalues ascending and reorder eigenvector columns
        for i in 0..(n - 1) {
            let mut k = i;
            let mut p = d[i];
            for j in (i + 1)..n {
                if d[j] < p {
                    k = j;
                    p = d[j];
                }
            }
            if k != i {
                d[k] = d[i];
                d[i] = p;
                for row in 0..n {
                    let tmp = z[(row, i)];
                    z[(row, i)] = z[(row, k)];
                    z[(row, k)] = tmp;
                }
            }
        }

        Ok(Self {
            eigenvalues: d,
            eigenvectors: z,
        })
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the symmetric eigendecomposition `A = V * D * V^T` (reads lower triangle).
    #[inline]
    pub fn symmetric_eigen(&self) -> Result<SymmetricEigen<T>> {
        SymmetricEigen::decompose(self)
    }
}

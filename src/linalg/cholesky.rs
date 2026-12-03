use crate::error::{MatrixError, Result};
use crate::gemm::gemm_views;
use crate::matrix::Matrix;
use crate::traits::Float;

/// Cholesky decomposition `A = L * L^T` for symmetric positive definite matrices.
///
/// Reads the lower triangle of `A` and uses a blocked Level-3 algorithm delegating
/// trailing updates `A22 -= L21 * L21^T` to the SIMD multi-threaded GEMM engine.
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

impl<T: Float> Cholesky<T> {
    /// Computes the lower-triangular Cholesky factor `L` such that `A = L * L^T`.
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        if !a.is_square() {
            return Err(MatrixError::NotSquare {
                rows: a.rows(),
                cols: a.cols(),
            });
        }
        let n = a.rows();
        let mut l = Matrix::zeros(n, n);
        // Copy lower triangle
        for i in 0..n {
            for j in 0..=i {
                l[(i, j)] = a[(i, j)];
            }
        }

        const NB: usize = 64;
        let mut k = 0;
        while k < n {
            let nb = (n - k).min(NB);
            let k_end = k + nb;

            // 1. Unblocked Cholesky on diagonal block L11 (k..k_end, k..k_end)
            for j in k..k_end {
                let mut sum = l[(j, j)];
                for p in k..j {
                    let ljp = l[(j, p)];
                    sum -= ljp * ljp;
                }
                if !(sum > T::zero()) || !sum.is_finite() {
                    return Err(MatrixError::NotPositiveDefinite);
                }
                let diag = sum.sqrt();
                l[(j, j)] = diag;
                let inv_diag = diag.inv();

                for i in (j + 1)..k_end {
                    let mut s = l[(i, j)];
                    for p in k..j {
                        s -= l[(i, p)] * l[(j, p)];
                    }
                    l[(i, j)] = s * inv_diag;
                }
            }

            // 2. Solve L21 = A21 * L11^{-T}
            if k_end < n {
                for j in k..k_end {
                    let inv_diag = l[(j, j)].inv();
                    for i in k_end..n {
                        let mut s = l[(i, j)];
                        for p in k..j {
                            s -= l[(i, p)] * l[(j, p)];
                        }
                        l[(i, j)] = s * inv_diag;
                    }
                }

                // 3. Trailing update: A22 -= L21 * L21^T via GEMM
                let l21 = l.slice(k_end..n, k..k_end)?.to_owned_matrix();
                let a22 = l.slice_mut(k_end..n, k_end..n)?;
                gemm_views(-T::one(), l21.as_view(), l21.t(), T::one(), a22)?;

                // Zero strict upper triangle of updated A22 block
                for i in k_end..n {
                    for j in (i + 1)..n {
                        l[(i, j)] = T::zero();
                    }
                }
            }

            k = k_end;
        }

        Ok(Self { l })
    }

    /// Returns the lower-triangular factor `L`.
    #[inline]
    pub fn l(&self) -> &Matrix<T> {
        &self.l
    }

    /// Determinant `det(A) = (prod_i L_{ii})^2`.
    pub fn det(&self) -> T {
        let mut prod = T::one();
        for i in 0..self.l.rows() {
            prod *= self.l[(i, i)];
        }
        prod * prod
    }

    /// Solves `A * X = B` (`L * L^T * X = B`).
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
                    T::axpy_contiguous(
                        neg_lik,
                        &top[k * nrhs..(k + 1) * nrhs],
                        &mut bot[..nrhs],
                    );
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
                    T::axpy_contiguous(
                        neg_lki,
                        &bot[..nrhs],
                        &mut top[i * nrhs..(i + 1) * nrhs],
                    );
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
    pub fn inverse(&self) -> Result<Matrix<T>> {
        let n = self.l.rows();
        self.solve(&Matrix::eye(n))
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the Cholesky decomposition `A = L * L^T` for a symmetric positive definite matrix.
    #[inline]
    pub fn cholesky(&self) -> Result<Cholesky<T>> {
        Cholesky::decompose(self)
    }
}

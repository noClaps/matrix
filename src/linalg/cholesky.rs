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
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `a` is not square, or
    /// [`MatrixError::NotPositiveDefinite`] if `a` is not symmetric positive definite.
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        const NB: usize = 64;
        if !a.is_square() {
            return Err(MatrixError::NotSquare {
                rows: a.rows(),
                cols: a.cols(),
            });
        }
        let dim = a.rows();
        let mut lower = Matrix::zeros(dim, dim);
        // Copy lower triangle
        for row in 0..dim {
            for col in 0..=row {
                lower[(row, col)] = a[(row, col)];
            }
        }

        let mut blk = 0;
        while blk < dim {
            let nb = (dim - blk).min(NB);
            let blk_end = blk + nb;

            // 1. Unblocked Cholesky on diagonal block L11 (blk..blk_end, blk..blk_end)
            for col in blk..blk_end {
                let mut sum = lower[(col, col)];
                for p in blk..col {
                    let ljp = lower[(col, p)];
                    sum -= ljp * ljp;
                }
                if sum <= T::zero() || !sum.is_finite() {
                    return Err(MatrixError::NotPositiveDefinite);
                }
                let diag = sum.sqrt();
                lower[(col, col)] = diag;
                let inv_diag = diag.inv();

                for row in (col + 1)..blk_end {
                    let mut acc = lower[(row, col)];
                    for p in blk..col {
                        acc -= lower[(row, p)] * lower[(col, p)];
                    }
                    lower[(row, col)] = acc * inv_diag;
                }
            }

            // 2. Solve L21 = A21 * L11^{-T}
            if blk_end < dim {
                for col in blk..blk_end {
                    let inv_diag = lower[(col, col)].inv();
                    for row in blk_end..dim {
                        let mut acc = lower[(row, col)];
                        for p in blk..col {
                            acc -= lower[(row, p)] * lower[(col, p)];
                        }
                        lower[(row, col)] = acc * inv_diag;
                    }
                }

                // 3. Trailing update: A22 -= L21 * L21^T via GEMM
                let l21 = lower.slice(blk_end..dim, blk..blk_end)?.to_owned_matrix();
                let a22 = lower.slice_mut(blk_end..dim, blk_end..dim)?;
                gemm_views(-T::one(), l21.as_view(), l21.t(), T::one(), a22)?;

                // Zero strict upper triangle of updated A22 block
                for row in blk_end..dim {
                    for col in (row + 1)..dim {
                        lower[(row, col)] = T::zero();
                    }
                }
            }

            blk = blk_end;
        }

        Ok(Self { l: lower })
    }

    /// Returns the lower-triangular factor `L`.
    #[inline]
    #[must_use]
    pub fn l(&self) -> &Matrix<T> {
        &self.l
    }

    /// Determinant `det(A) = (prod_i L_{ii})^2`.
    #[must_use]
    pub fn det(&self) -> T {
        let mut prod = T::one();
        for i in 0..self.l.rows() {
            prod *= self.l[(i, i)];
        }
        prod * prod
    }

    /// Solves `A * X = B` (`L * L^T * X = B`).
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `b.rows() != self.l().rows()`.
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
                    T::axpy_contiguous(neg_lik, &top[k * nrhs..(k + 1) * nrhs], &mut bot[..nrhs]);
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
                    T::axpy_contiguous(neg_lki, &bot[..nrhs], &mut top[i * nrhs..(i + 1) * nrhs]);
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
    ///
    /// # Errors
    /// Never fails for a valid Cholesky factor (propagates [`Self::solve`] signature).
    pub fn inverse(&self) -> Result<Matrix<T>> {
        let n = self.l.rows();
        self.solve(&Matrix::eye(n))
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the Cholesky decomposition `A = L * L^T` for a symmetric positive definite matrix.
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] or [`MatrixError::NotPositiveDefinite`].
    #[inline]
    pub fn cholesky(&self) -> Result<Cholesky<T>> {
        Cholesky::decompose(self)
    }
}

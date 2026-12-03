use crate::error::{MatrixError, Result};
use crate::gemm::gemm_views;
use crate::matrix::Matrix;
use crate::traits::PivotNorm;
use crate::view::{MatrixView, MatrixViewMut};

/// LU decomposition with partial pivoting: `P * A = L * U`.
///
/// Works over any `T: PivotNorm` (`f32`, `f64`, [`crate::Complex<f32>`], [`crate::Complex<f64>`]).
/// Uses a blocked right-looking Level-3 algorithm delegating trailing updates
/// `A22 -= L21 * U12` to the multi-threaded SIMD GEMM engine.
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
    lu: Matrix<T>,
    pivots: Vec<usize>,
    sign: i8,
    singular: bool,
}

impl<T: PivotNorm> Lu<T> {
    /// Computes the partial-pivoted LU factorization of a square matrix `a`.
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        if !a.is_square() {
            return Err(MatrixError::NotSquare {
                rows: a.rows(),
                cols: a.cols(),
            });
        }
        let n = a.rows();
        let mut lu = a.clone();
        let mut pivots: Vec<usize> = (0..n).collect();
        let mut sign: i8 = 1;
        let mut singular = false;

        // Estimate matrix scale for singularity tolerance
        let mut max_elem = 0.0f64;
        for &v in lu.as_slice() {
            let m = v.pivot_norm();
            if m > max_elem {
                max_elem = m;
            }
        }
        let tol = max_elem * T::pivot_tol();

        const NB: usize = 64;
        let mut k = 0;
        while k < n {
            let nb = (n - k).min(NB);
            let k_end = k + nb;

            // 1. Unblocked panel factorization on columns k..k_end
            for j in k..k_end {
                // Find pivot in rows j..n
                let mut piv_row = j;
                let mut piv_val = lu[(j, j)].pivot_norm();
                for i in (j + 1)..n {
                    let v = lu[(i, j)].pivot_norm();
                    if v > piv_val {
                        piv_val = v;
                        piv_row = i;
                    }
                }
                if piv_val <= tol {
                    singular = true;
                    continue;
                }
                if piv_row != j {
                    lu.swap_rows(j, piv_row);
                    pivots.swap(j, piv_row);
                    sign = -sign;
                }
                let inv_piv = lu[(j, j)].inv();
                for i in (j + 1)..n {
                    lu[(i, j)] *= inv_piv;
                }
                // Update remaining columns inside the panel: j+1..k_end
                for i in (j + 1)..n {
                    let lij = lu[(i, j)];
                    if !lij.is_zero() {
                        for col in (j + 1)..k_end {
                            let ujc = lu[(j, col)];
                            let prev = lu[(i, col)];
                            lu[(i, col)] = (-lij).mul_add(ujc, prev);
                        }
                    }
                }
            }

            // 2. Solve U12 = L11^{-1} A12 (forward substitution across columns k_end..n)
            if k_end < n {
                let n_rem = n - k_end;
                for i in (k + 1)..k_end {
                    for p in k..i {
                        let lip = lu[(i, p)];
                        if !lip.is_zero() {
                            let neg_lip = -lip;
                            let data = lu.as_mut_slice();
                            let (top, bot) = data.split_at_mut(i * n);
                            let u_src = &top[p * n + k_end..p * n + n];
                            let u_dst = &mut bot[k_end..n];
                            T::axpy_contiguous(neg_lip, u_src, u_dst);
                        }
                    }
                }

                // 3. Trailing matrix GEMM update: A22 -= L21 * U12
                let m_rem = n - k_end;
                let data = lu.as_slice();
                // Copy small L21 and U12 views? Actually L21 (rows k_end..n, cols k..k_end),
                // U12 (rows k..k_end, cols k_end..n), and A22 (rows k_end..n, cols k_end..n)
                // are strictly non-overlapping slices! Because `lu` is single Vec, split at `k_end * n`!
                let _ = (m_rem, n_rem, data);
                let l21 = lu.slice(k_end..n, k..k_end)?.to_owned_matrix();
                let u12 = lu.slice(k..k_end, k_end..n)?.to_owned_matrix();
                let a22_view: MatrixViewMut<'_, T> = lu.slice_mut(k_end..n, k_end..n)?;
                let l21_view: MatrixView<'_, T> = l21.as_view();
                let u12_view: MatrixView<'_, T> = u12.as_view();
                gemm_views(-T::one(), l21_view, u12_view, T::one(), a22_view)?;
            }

            k = k_end;
        }

        Ok(Self {
            lu,
            pivots,
            sign,
            singular,
        })
    }

    /// Returns `true` if a zero or numerically negligible pivot was encountered.
    #[inline]
    pub fn is_singular(&self) -> bool {
        self.singular
    }

    /// Returns the row permutation vector `p` where row `i` of `P * A` is row `p[i]` of `A`.
    #[inline]
    pub fn pivots(&self) -> &[usize] {
        &self.pivots
    }

    /// Extracts unit lower-triangular factor `L`.
    pub fn l(&self) -> Matrix<T> {
        let n = self.lu.rows();
        let mut l = Matrix::zeros(n, n);
        for i in 0..n {
            l[(i, i)] = T::one();
            for j in 0..i {
                l[(i, j)] = self.lu[(i, j)];
            }
        }
        l
    }

    /// Extracts upper-triangular factor `U`.
    pub fn u(&self) -> Matrix<T> {
        let n = self.lu.rows();
        let mut u = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                u[(i, j)] = self.lu[(i, j)];
            }
        }
        u
    }

    /// Computes the determinant `det(A)`.
    pub fn det(&self) -> T {
        if self.singular {
            return T::zero();
        }
        let n = self.lu.rows();
        let mut prod = if self.sign < 0 { -T::one() } else { T::one() };
        for i in 0..n {
            prod *= self.lu[(i, i)];
        }
        prod
    }

    /// Solves `A * X = B` for single or multiple right-hand sides.
    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        let n = self.lu.rows();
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
        for i in 0..n {
            let src_row = b.row(self.pivots[i]);
            x.row_mut(i).copy_from_slice(src_row);
        }

        // Forward substitution: L * Y = P * B
        for i in 1..n {
            for k in 0..i {
                let lik = self.lu[(i, k)];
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
        }

        // Backward substitution: U * X = Y
        for i in (0..n).rev() {
            for k in (i + 1)..n {
                let uik = self.lu[(i, k)];
                if !uik.is_zero() {
                    let neg_uik = -uik;
                    let data = x.as_mut_slice();
                    let (top, bot) = data.split_at_mut(k * nrhs);
                    T::axpy_contiguous(
                        neg_uik,
                        &bot[..nrhs],
                        &mut top[i * nrhs..(i + 1) * nrhs],
                    );
                }
            }
            let inv_diag = self.lu[(i, i)].inv();
            for v in x.row_mut(i) {
                *v *= inv_diag;
            }
        }

        Ok(x)
    }

    /// Computes the matrix inverse `A^{-1}`.
    pub fn inverse(&self) -> Result<Matrix<T>> {
        let n = self.lu.rows();
        self.solve(&Matrix::eye(n))
    }
}

impl<T: PivotNorm> Matrix<T> {
    /// Computes the LU decomposition with partial pivoting.
    #[inline]
    pub fn lu(&self) -> Result<Lu<T>> {
        Lu::decompose(self)
    }

    /// Computes the determinant via LU decomposition.
    pub fn det(&self) -> Result<T> {
        Ok(Lu::decompose(self)?.det())
    }

    /// Solves the linear system `self * X = b`.
    pub fn solve(&self, b: &Matrix<T>) -> Result<Matrix<T>> {
        Lu::decompose(self)?.solve(b)
    }

    /// Computes the matrix inverse `self^{-1}`.
    pub fn inverse(&self) -> Result<Matrix<T>> {
        Lu::decompose(self)?.inverse()
    }
}

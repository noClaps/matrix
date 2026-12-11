//! Stack-allocated, compile-time fixed-size matrix [`SMatrix<T, R, C>`].
//!
//! Backed by `[[T; C]; R]` with zero heap allocation and contiguous row-major layout.
//! Ideal for small geometric transforms (2×2, 3×3, 4×4), physics state vectors, and
//! tight inner loops where heap allocation overhead would dominate.

use std::fmt;
use std::ops::{Add, AddAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::traits::{Field, Float, PivotNorm, Ring, Scalar, SignedRing};
use crate::view::{MatrixView, MatrixViewMut};

/// Compile-time fixed-size, stack-allocated row-major matrix `SMatrix<T, R, C>`.
///
/// Backed by `[[T; C]; R]` with zero heap allocation and contiguous row-major layout.
/// Interoperates with [`MatrixView`] / [`MatrixViewMut`] via `slice::as_flattened` in 100% safe Rust.
#[derive(Copy, Clone, PartialEq)]
pub struct SMatrix<T, const R: usize, const C: usize> {
    data: [[T; C]; R],
}

impl<T, const R: usize, const C: usize> SMatrix<T, R, C> {
    /// Constructs a fixed-size matrix from a 2D row-major array `[[T; C]; R]`.
    #[inline]
    #[must_use]
    pub const fn from_array(data: [[T; C]; R]) -> Self {
        Self { data }
    }

    /// Consumes the matrix and returns the underlying 2D array `[[T; C]; R]`.
    #[inline]
    #[must_use]
    pub fn into_array(self) -> [[T; C]; R] {
        self.data
    }

    /// Returns the compile-time row count `R`.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        R
    }

    /// Returns the compile-time column count `C`.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        C
    }

    /// Returns the compile-time `(R, C)` shape.
    #[inline]
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (R, C)
    }

    /// Returns a flat contiguous row-major slice of length `R * C`.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        self.data.as_flattened()
    }

    /// Returns a mutable flat contiguous row-major slice of length `R * C`.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data.as_flattened_mut()
    }

    /// Returns a zero-copy read-only [`MatrixView`] into this stack-allocated matrix.
    #[inline]
    #[must_use]
    pub fn as_view(&self) -> MatrixView<'_, T> {
        MatrixView {
            data: self.data.as_flattened(),
            offset: 0,
            rows: R,
            cols: C,
            row_stride: C,
            col_stride: 1,
        }
    }

    /// Returns a zero-copy mutable [`MatrixViewMut`] into this stack-allocated matrix.
    #[inline]
    pub fn as_view_mut(&mut self) -> MatrixViewMut<'_, T> {
        MatrixViewMut {
            data: self.data.as_flattened_mut(),
            offset: 0,
            rows: R,
            cols: C,
            row_stride: C,
            col_stride: 1,
        }
    }

    /// Returns a zero-copy transposed [`MatrixView`].
    #[inline]
    #[must_use]
    pub fn t(&self) -> MatrixView<'_, T> {
        self.as_view().t()
    }
}

impl<T: Scalar, const R: usize, const C: usize> SMatrix<T, R, C> {
    /// Creates an `R × C` matrix with every entry set to `val`.
    #[inline]
    #[must_use]
    pub fn full(val: T) -> Self {
        Self {
            data: [[val; C]; R],
        }
    }

    /// Creates an `R × C` matrix by invoking `f(row, col)` for each entry.
    #[inline]
    #[must_use]
    pub fn from_fn<F: FnMut(usize, usize) -> T>(mut f: F) -> Self {
        let mut data = [[T::default(); C]; R];
        for (r, row) in data.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = f(r, c);
            }
        }
        Self { data }
    }

    /// Returns the transposed `C × R` stack-allocated matrix.
    #[inline]
    #[must_use]
    pub fn transpose(&self) -> SMatrix<T, C, R> {
        let mut out = [[T::default(); R]; C];
        for r in 0..R {
            for c in 0..C {
                out[c][r] = self.data[r][c];
            }
        }
        SMatrix { data: out }
    }

    /// Converts this stack-allocated matrix into a dynamic `Matrix<T>`.
    #[must_use]
    pub fn to_matrix(&self) -> Matrix<T> {
        Matrix::from_vec_unchecked(R, C, self.as_slice().to_vec())
    }

    /// Attempts to convert a dynamic `Matrix<T>` into `SMatrix<T, R, C>`.
    ///
    /// # Errors
    /// Returns [`MatrixError::DimensionMismatch`] if `m.shape() != (R, C)`.
    pub fn try_from_matrix(m: &Matrix<T>) -> Result<Self> {
        if m.shape() != (R, C) {
            return Err(MatrixError::DimensionMismatch {
                expected: (R, C),
                actual: m.shape(),
            });
        }
        let mut data = [[T::default(); C]; R];
        for (r, row) in data.iter_mut().enumerate() {
            row.copy_from_slice(m.row(r));
        }
        Ok(Self { data })
    }

    /// Applies `f` elementwise, returning a new `SMatrix<U, R, C>`.
    #[inline]
    #[must_use]
    pub fn map<U: Scalar, F: FnMut(T) -> U>(&self, mut f: F) -> SMatrix<U, R, C> {
        let mut out = [[U::default(); C]; R];
        for (dst_row, src_row) in out.iter_mut().zip(&self.data) {
            for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                *dst = f(src);
            }
        }
        SMatrix { data: out }
    }
}

impl<T: Ring, const R: usize, const C: usize> SMatrix<T, R, C> {
    /// Creates an `R × C` zero matrix.
    #[inline]
    #[must_use]
    pub fn zeros() -> Self {
        Self {
            data: [[T::zero(); C]; R],
        }
    }

    /// Creates an `R × C` matrix of ones.
    #[inline]
    #[must_use]
    pub fn ones() -> Self {
        Self {
            data: [[T::one(); C]; R],
        }
    }

    /// Returns `alpha * self`.
    #[inline]
    #[must_use]
    pub fn scale(&self, alpha: T) -> Self {
        let mut out = *self;
        out.scale_in_place(alpha);
        out
    }

    /// In-place scalar multiplication `self *= alpha`.
    #[inline]
    pub fn scale_in_place(&mut self, alpha: T) {
        for row in &mut self.data {
            for cell in row {
                *cell *= alpha;
            }
        }
    }

    /// Returns the Frobenius / Euclidean inner product `sum_{r,c} self[r,c] * rhs[r,c]`.
    #[inline]
    #[must_use]
    pub fn dot(&self, rhs: &Self) -> T {
        T::dot_contiguous(self.as_slice(), rhs.as_slice())
    }

    /// Stack-allocated matrix multiplication `(R × C) * (C × P) -> (R × P)`.
    /// Dispatches to a pairwise-tree SIMD kernel for 4×4 matrices, IKJ loops for
    /// small sizes, and cache-blocked GEMM for large fixed matrices.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    pub fn matmul<const P: usize>(&self, rhs: &SMatrix<T, C, P>) -> SMatrix<T, R, P> {
        if R == 2 && C == 2 && P == 2 {
            let mut out = SMatrix::<T, R, P>::zeros();
            let a00 = self.data[0][0];
            let a01 = self.data[0][1];
            let a10 = self.data[1][0];
            let a11 = self.data[1][1];
            let b00 = rhs.data[0][0];
            let b01 = rhs.data[0][1];
            let b10 = rhs.data[1][0];
            let b11 = rhs.data[1][1];
            out.data[0][0] = a00.mul_add(b00, a01 * b10);
            out.data[0][1] = a00.mul_add(b01, a01 * b11);
            out.data[1][0] = a10.mul_add(b00, a11 * b10);
            out.data[1][1] = a10.mul_add(b01, a11 * b11);
            return out;
        }
        if R == 3 && C == 3 && P == 3 {
            let mut out = SMatrix::<T, R, P>::zeros();
            for i in 0..3 {
                let ai0 = self.data[i][0];
                let ai1 = self.data[i][1];
                let ai2 = self.data[i][2];
                for j in 0..3 {
                    out.data[i][j] = ai2.mul_add(
                        rhs.data[2][j],
                        ai1.mul_add(rhs.data[1][j], ai0 * rhs.data[0][j]),
                    );
                }
            }
            return out;
        }
        if R == 4
            && C == 4
            && P == 4
            && let (Ok(lhs_arr), Ok(rhs_arr)) = (
                <&[T; 16]>::try_from(self.data.as_flattened()),
                <&[T; 16]>::try_from(rhs.data.as_flattened()),
            )
        {
            let res = T::matmul_4x4_flat(lhs_arr, rhs_arr);
            let mut out = SMatrix::<T, R, P>::zeros();
            out.data.as_flattened_mut().copy_from_slice(&res);
            return out;
        }
        let mut out = SMatrix::<T, R, P>::zeros();
        if R * C * P >= 32 * 32 * 32 {
            let _ = crate::gemm::gemm_views(
                T::one(),
                self.as_view(),
                rhs.as_view(),
                T::zero(),
                out.as_view_mut(),
            );
            return out;
        }
        for i in 0..R {
            let out_row = &mut out.data[i];
            for k in 0..C {
                let aik = self.data[i][k];
                let b_row = &rhs.data[k];
                for j in 0..P {
                    out_row[j] = aik.mul_add(b_row[j], out_row[j]);
                }
            }
        }
        out
    }

    /// Kronecker product returning a dynamic `Matrix<T>` of size `(R*P) × (C*Q)`.
    #[inline]
    #[must_use]
    pub fn kron<const P: usize, const Q: usize>(&self, rhs: &SMatrix<T, P, Q>) -> Matrix<T> {
        crate::ops::kronecker_views(self.as_view(), rhs.as_view())
    }
}

impl<T: Ring, const N: usize> SMatrix<T, N, N> {
    /// Creates an `N × N` identity matrix.
    #[inline]
    #[must_use]
    pub fn eye() -> Self {
        let mut out = Self::zeros();
        for (i, row) in out.data.iter_mut().enumerate() {
            row[i] = T::one();
        }
        out
    }

    /// Returns the trace (sum of main diagonal entries).
    #[inline]
    #[must_use]
    pub fn trace(&self) -> T {
        let mut sum = T::zero();
        for (i, row) in self.data.iter().enumerate() {
            sum += row[i];
        }
        sum
    }
}

// Fast closed-form specialized determinants & inverses for 2×2 and 3×3
impl<T: Ring> SMatrix<T, 2, 2> {
    /// Closed-form determinant `a00 * a11 - a01 * a10` for 2×2 matrices over any [`Ring`].
    #[inline]
    #[must_use]
    pub fn det2(&self) -> T {
        self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
    }
}

impl<T: Field> SMatrix<T, 2, 2> {
    /// Closed-form inverse for 2×2 matrices over any [`Field`].
    ///
    /// # Errors
    /// Returns [`MatrixError::SingularMatrix`] if the determinant is zero.
    #[inline]
    pub fn try_inverse2(&self) -> Result<Self> {
        let d = self.det2();
        if d.is_zero() {
            return Err(MatrixError::SingularMatrix);
        }
        let inv_d = d.inv();
        Ok(Self::from_array([
            [self.data[1][1] * inv_d, -self.data[0][1] * inv_d],
            [-self.data[1][0] * inv_d, self.data[0][0] * inv_d],
        ]))
    }
}

impl<T: Ring> SMatrix<T, 3, 3> {
    /// Closed-form determinant for 3×3 matrices over any [`Ring`].
    #[inline]
    #[must_use]
    pub fn det3(&self) -> T {
        let a = &self.data;
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
            - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    }
}

impl<T: Field> SMatrix<T, 3, 3> {
    /// Closed-form cofactor inverse for 3×3 matrices over any [`Field`].
    ///
    /// # Errors
    /// Returns [`MatrixError::SingularMatrix`] if the determinant is zero.
    #[inline]
    pub fn try_inverse3(&self) -> Result<Self> {
        let a = &self.data;
        let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
        let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
        let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
        let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
        if det.is_zero() {
            return Err(MatrixError::SingularMatrix);
        }
        let inv_det = det.inv();
        let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
        let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
        let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
        let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
        let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
        let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
        Ok(Self::from_array([
            [c00 * inv_det, c10 * inv_det, c20 * inv_det],
            [c01 * inv_det, c11 * inv_det, c21 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ]))
    }
}

impl<T: Ring> SMatrix<T, 3, 1> {
    /// 3D cross product for 3×1 column vectors.
    #[inline]
    #[must_use]
    pub fn cross(&self, rhs: &Self) -> Self {
        let a = [self.data[0][0], self.data[1][0], self.data[2][0]];
        let b = [rhs.data[0][0], rhs.data[1][0], rhs.data[2][0]];
        Self::from_array([
            [a[1] * b[2] - a[2] * b[1]],
            [a[2] * b[0] - a[0] * b[2]],
            [a[0] * b[1] - a[1] * b[0]],
        ])
    }
}

impl<T: PivotNorm, const N: usize> SMatrix<T, N, N> {
    /// Determinant for arbitrary `N × N` fixed-size matrices (fast path for N <= 3, LU otherwise).
    #[must_use]
    pub fn det(&self) -> T {
        if N == 0 {
            return T::one();
        }
        if N == 1 {
            return self.data[0][0];
        }
        if N == 2 {
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0];
        }
        if N == 3 {
            let a = &self.data;
            return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
                - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        }
        match crate::linalg::Lu::decompose(&self.to_matrix()) {
            Ok(lu) => lu.det(),
            Err(_) => T::zero(),
        }
    }

    /// Matrix inverse for arbitrary `N × N` fixed-size matrices.
    ///
    /// # Errors
    /// Returns [`MatrixError::SingularMatrix`] if the matrix is singular.
    pub fn try_inverse(&self) -> Result<Self> {
        if N == 0 {
            return Ok(Self::zeros());
        }
        if N == 1 {
            let v = self.data[0][0];
            if v.pivot_norm() <= T::pivot_tol() {
                return Err(MatrixError::SingularMatrix);
            }
            let mut out = Self::zeros();
            out.data[0][0] = v.inv();
            return Ok(out);
        }
        if N == 2 {
            let d = self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0];
            if d.pivot_norm() <= T::pivot_tol() {
                return Err(MatrixError::SingularMatrix);
            }
            let inv_d = d.inv();
            let mut out = Self::zeros();
            out.data[0][0] = self.data[1][1] * inv_d;
            out.data[0][1] = -self.data[0][1] * inv_d;
            out.data[1][0] = -self.data[1][0] * inv_d;
            out.data[1][1] = self.data[0][0] * inv_d;
            return Ok(out);
        }
        if N == 3 {
            let a = &self.data;
            let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
            let c01 = -(a[1][0] * a[2][2] - a[1][2] * a[2][0]);
            let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
            let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
            if det.pivot_norm() <= T::pivot_tol() {
                return Err(MatrixError::SingularMatrix);
            }
            let inv_det = det.inv();
            let c10 = -(a[0][1] * a[2][2] - a[0][2] * a[2][1]);
            let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
            let c12 = -(a[0][0] * a[2][1] - a[0][1] * a[2][0]);
            let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
            let c21 = -(a[0][0] * a[1][2] - a[0][2] * a[1][0]);
            let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
            let mut out = Self::zeros();
            out.data[0][0] = c00 * inv_det;
            out.data[0][1] = c10 * inv_det;
            out.data[0][2] = c20 * inv_det;
            out.data[1][0] = c01 * inv_det;
            out.data[1][1] = c11 * inv_det;
            out.data[1][2] = c21 * inv_det;
            out.data[2][0] = c02 * inv_det;
            out.data[2][1] = c12 * inv_det;
            out.data[2][2] = c22 * inv_det;
            return Ok(out);
        }
        let lu = crate::linalg::Lu::decompose(&self.to_matrix())?;
        let inv = lu.inverse()?;
        Self::try_from_matrix(&inv)
    }
}

impl<T: Float, const R: usize, const C: usize> SMatrix<T, R, C> {
    /// Returns the Frobenius (Euclidean L2) norm `sqrt(sum_{r,c} self[r,c]^2)`.
    #[inline]
    #[must_use]
    pub fn norm_fro(&self) -> T {
        self.dot(self).sqrt()
    }
}

impl<T, const R: usize, const C: usize> Index<(usize, usize)> for SMatrix<T, R, C> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        &self.data[r][c]
    }
}

impl<T, const R: usize, const C: usize> IndexMut<(usize, usize)> for SMatrix<T, R, C> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        &mut self.data[r][c]
    }
}

impl<T: Ring, const R: usize, const C: usize> Add for SMatrix<T, R, C> {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: Self) -> Self {
        self += rhs;
        self
    }
}

impl<T: Ring, const R: usize, const C: usize> AddAssign for SMatrix<T, R, C> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        for (dst_row, src_row) in self.data.iter_mut().zip(&rhs.data) {
            for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                *dst += src;
            }
        }
    }
}

impl<T: Ring, const R: usize, const C: usize> Sub for SMatrix<T, R, C> {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: Self) -> Self {
        self -= rhs;
        self
    }
}

impl<T: Ring, const R: usize, const C: usize> SubAssign for SMatrix<T, R, C> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        for (dst_row, src_row) in self.data.iter_mut().zip(&rhs.data) {
            for (dst, &src) in dst_row.iter_mut().zip(src_row) {
                *dst -= src;
            }
        }
    }
}

impl<T: Ring, const R: usize, const K: usize, const C: usize> Mul<SMatrix<T, K, C>>
    for SMatrix<T, R, K>
{
    type Output = SMatrix<T, R, C>;
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn mul(self, rhs: SMatrix<T, K, C>) -> Self::Output {
        self.matmul(&rhs)
    }
}

impl<T: Ring, const R: usize, const C: usize> Mul<T> for SMatrix<T, R, C> {
    type Output = Self;
    #[inline]
    fn mul(mut self, scalar: T) -> Self {
        self.scale_in_place(scalar);
        self
    }
}

impl<T: Ring, const R: usize, const C: usize> Mul<T> for &SMatrix<T, R, C> {
    type Output = SMatrix<T, R, C>;
    #[inline]
    fn mul(self, scalar: T) -> SMatrix<T, R, C> {
        self.scale(scalar)
    }
}

impl<T: Ring, const R: usize, const C: usize> MulAssign<T> for SMatrix<T, R, C> {
    #[inline]
    fn mul_assign(&mut self, scalar: T) {
        self.scale_in_place(scalar);
    }
}

macro_rules! impl_left_scalar_mul_smatrix {
    ($($t:ty),* $(,)?) => {
        $(
            impl<const R: usize, const C: usize> Mul<SMatrix<$t, R, C>> for $t {
                type Output = SMatrix<$t, R, C>;
                #[inline]
                fn mul(self, mut rhs: SMatrix<$t, R, C>) -> SMatrix<$t, R, C> {
                    rhs.scale_in_place(self);
                    rhs
                }
            }

            impl<const R: usize, const C: usize> Mul<&SMatrix<$t, R, C>> for $t {
                type Output = SMatrix<$t, R, C>;
                #[inline]
                fn mul(self, rhs: &SMatrix<$t, R, C>) -> SMatrix<$t, R, C> {
                    rhs.scale(self)
                }
            }
        )*
    };
}

impl_left_scalar_mul_smatrix!(
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    f32,
    f64,
    crate::complex::Complex<i8>,
    crate::complex::Complex<i16>,
    crate::complex::Complex<i32>,
    crate::complex::Complex<i64>,
    crate::complex::Complex<i128>,
    crate::complex::Complex<isize>,
    crate::complex::Complex<u8>,
    crate::complex::Complex<u16>,
    crate::complex::Complex<u32>,
    crate::complex::Complex<u64>,
    crate::complex::Complex<u128>,
    crate::complex::Complex<usize>,
    crate::complex::Complex<f32>,
    crate::complex::Complex<f64>,
);

impl<T: SignedRing, const R: usize, const C: usize> Neg for SMatrix<T, R, C> {
    type Output = Self;
    #[inline]
    fn neg(mut self) -> Self {
        for row in &mut self.data {
            for cell in row {
                *cell = -*cell;
            }
        }
        self
    }
}

impl<T: fmt::Debug, const R: usize, const C: usize> fmt::Debug for SMatrix<T, R, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "SMatrix({R}x{C}) [")?;
        for row in &self.data {
            writeln!(f, "  {row:?}")?;
        }
        write!(f, "]")
    }
}

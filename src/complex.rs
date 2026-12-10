//! Generic [`Complex<T>`] number type implementing [`Scalar`], [`Ring`], [`Field`],
//! and [`PivotNorm`].
//!
//! Matrices of `Complex<f32>` and `Complex<f64>` work seamlessly with GEMM, Kronecker
//! products, LU decomposition, linear solvers, determinants, and matrix inversion.
//!
//! # Example
//!
//! ```
//! use matrix::{Complex, Matrix};
//!
//! let a = Matrix::from_rows(&[
//!     &[Complex::new(2.0f64, 1.0), Complex::new(1.0, -1.0)],
//!     &[Complex::new(0.0, 2.0), Complex::new(3.0, 1.0)],
//! ])?;
//! let inv = a.inverse()?;
//! let id = a.matmul(&inv)?;
//! assert!((id[(0, 0)] - Complex::new(1.0, 0.0)).abs() < 1e-12);
//! assert!(id[(0, 1)].abs() < 1e-12);
//! # Ok::<(), matrix::MatrixError>(())
//! ```

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::traits::{
    Field, Float, PivotNorm, Ring, RingConsts, Scalar, SignedRing, SignedRingConsts,
};

/// Generic complex number `re + im * i` stored with `#[repr(C)]` layout.
#[derive(Copy, Clone, Default, PartialEq, Debug)]
#[repr(C)]
pub struct Complex<T> {
    /// Real component.
    pub re: T,
    /// Imaginary component.
    pub im: T,
}

impl<T> Complex<T> {
    /// Creates a new complex number `re + im * i`.
    #[inline]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: RingConsts> Complex<T> {
    /// Additive identity `0 + 0i`.
    pub const ZERO: Self = Self::new(T::ZERO, T::ZERO);

    /// Real multiplicative identity `1 + 0i`.
    pub const ONE: Self = Self::new(T::ONE, T::ZERO);

    /// Imaginary unit `0 + 1i`.
    pub const I: Self = Self::new(T::ZERO, T::ONE);
}

impl<T: SignedRingConsts> Complex<T> {
    /// Real negative unit `-1 + 0i`.
    pub const NEG_ONE: Self = Self::new(T::NEG_ONE, T::ZERO);

    /// Negative imaginary unit `0 - 1i`.
    pub const NEG_I: Self = Self::new(T::ZERO, T::NEG_ONE);
}

impl<T: SignedRing> Complex<T> {
    /// Returns the complex conjugate `re - im * i`.
    #[inline]
    #[must_use]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Returns the squared modulus `re^2 + im^2`.
    #[inline]
    pub fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }
}

impl<T: Float> Complex<T> {
    /// Returns the unit complex number `cos(theta) + i * sin(theta)` (`e^(i * theta)`).
    #[inline]
    #[must_use]
    pub fn cis(theta: T) -> Self {
        let (im, re) = theta.sin_cos();
        Self { re, im }
    }

    /// Returns the Euclidean magnitude `sqrt(re^2 + im^2)` computed via `hypot`.
    #[inline]
    pub fn abs(self) -> T {
        self.re.hypot(self.im)
    }
}

impl<T: Ring> From<T> for Complex<T> {
    #[inline]
    fn from(re: T) -> Self {
        Self { re, im: T::zero() }
    }
}

impl<T: fmt::Display> fmt::Display for Complex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({} + {}i)", self.re, self.im)
    }
}

impl<T: Add<Output = T>> Add for Complex<T> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<T: AddAssign> AddAssign for Complex<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<T: Sub<Output = T>> Sub for Complex<T> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<T: SubAssign> SubAssign for Complex<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<T: Ring> Mul for Complex<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<T: Ring> MulAssign for Complex<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: Ring> Mul<T> for Complex<T> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: T) -> Self::Output {
        Self {
            re: self.re * rhs,
            im: self.im * rhs,
        }
    }
}

impl<T: Ring> MulAssign<T> for Complex<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: T) {
        self.re *= rhs;
        self.im *= rhs;
    }
}

impl<T: Neg<Output = T>> Neg for Complex<T> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<T: Field> Div for Complex<T> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self::Output {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / denom,
            im: (self.im * rhs.re - self.re * rhs.im) / denom,
        }
    }
}

impl<T: Field> DivAssign for Complex<T> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<T: Scalar> Scalar for Complex<T> {}

impl<T: Ring> Ring for Complex<T> {
    #[inline]
    fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }

    #[inline]
    fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }

    const GEMM_MR: usize = T::COMPLEX_GEMM_MR;
    const GEMM_NR: usize = T::COMPLEX_GEMM_NR;
    const GEMM_MC: usize = T::COMPLEX_GEMM_MC;
    const GEMM_KC: usize = T::COMPLEX_GEMM_KC;
    const GEMM_NC: usize = T::COMPLEX_GEMM_NC;

    #[inline]
    fn with_gemm_scratch<R, F: FnOnce(&mut [Self], &mut [Self]) -> R>(
        a_len: usize,
        b_len: usize,
        f: F,
    ) -> R {
        Self::with_gemm_a_scratch(a_len, |a| Self::with_gemm_b_scratch(b_len, |b| f(a, b)))
    }

    #[inline]
    fn with_gemm_a_scratch<R, F: FnOnce(&mut [Self]) -> R>(a_len: usize, f: F) -> R {
        T::complex_with_gemm_a_scratch(a_len, f)
    }

    #[inline]
    fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(b_len: usize, f: F) -> R {
        T::complex_with_gemm_b_scratch(b_len, f)
    }

    #[inline]
    fn gemm_microkernel(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_packed: &[Self],
        beta: Self,
        c: &mut [Self],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        T::complex_gemm_microkernel(
            kc,
            alpha,
            a_packed,
            b_packed,
            beta,
            c,
            c_row_stride,
            c_col_stride,
            mr_eff,
            nr_eff,
        );
    }

    #[inline]
    fn gemm_microkernel_tile(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_packed: &[Self],
        beta: Self,
        c: crate::traits::MicroTileMut<'_, Self>,
    ) {
        T::complex_gemm_microkernel_tile(kc, alpha, a_packed, b_packed, beta, c);
    }
}

impl<T: SignedRing> SignedRing for Complex<T> {}

impl<T: RingConsts> RingConsts for Complex<T> {
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;
}

impl<T: SignedRingConsts> SignedRingConsts for Complex<T> {
    const NEG_ONE: Self = Self::NEG_ONE;
}

impl<T: Field> Field for Complex<T> {}

impl<T: Float> PivotNorm for Complex<T> {
    #[inline]
    fn pivot_norm(self) -> f64 {
        self.abs().to_f64()
    }

    #[inline]
    fn pivot_tol() -> f64 {
        T::eps().to_f64() * 64.0
    }
}

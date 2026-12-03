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

use crate::traits::{Field, Float, PivotNorm, Ring, Scalar, SignedRing};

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
    #[inline(always)]
    pub const fn new(re: T, im: T) -> Self {
        Self { re, im }
    }
}

impl<T: SignedRing> Complex<T> {
    /// Returns the complex conjugate `re - im * i`.
    #[inline(always)]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Returns the squared modulus `re^2 + im^2`.
    #[inline(always)]
    pub fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }
}

impl<T: Float> Complex<T> {
    /// Returns the Euclidean magnitude `sqrt(re^2 + im^2)` computed via `hypot`.
    #[inline(always)]
    pub fn abs(self) -> T {
        self.re.hypot(self.im)
    }
}

impl<T: fmt::Display> fmt::Display for Complex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({} + {}i)", self.re, self.im)
    }
}

impl<T: Add<Output = T>> Add for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<T: AddAssign> AddAssign for Complex<T> {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

impl<T: Sub<Output = T>> Sub for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<T: SubAssign> SubAssign for Complex<T> {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.re -= rhs.re;
        self.im -= rhs.im;
    }
}

impl<T: Ring> Mul for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self::Output {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<T: Ring> MulAssign for Complex<T> {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<T: Neg<Output = T>> Neg for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self::Output {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<T: Field> Div for Complex<T> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self::Output {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / denom,
            im: (self.im * rhs.re - self.re * rhs.im) / denom,
        }
    }
}

impl<T: Field> DivAssign for Complex<T> {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<T: Scalar> Scalar for Complex<T> {}

impl<T: Ring> Ring for Complex<T> {
    #[inline(always)]
    fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }

    #[inline(always)]
    fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }

    #[inline(always)]
    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }
}

impl<T: SignedRing> SignedRing for Complex<T> {}

impl<T: Field> Field for Complex<T> {}

impl<T: Float> PivotNorm for Complex<T> {
    #[inline(always)]
    fn pivot_norm(self) -> f64 {
        self.abs().to_f64()
    }

    #[inline(always)]
    fn pivot_tol() -> f64 {
        T::eps().to_f64() * 64.0
    }
}

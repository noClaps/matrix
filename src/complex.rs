//! Re-exports [`num_complex`] and implements [`Scalar`], [`Ring`], [`SignedRing`],
//! [`Field`], and [`PivotNorm`] for [`Complex<T>`].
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
//! assert!((id[(0, 0)] - Complex::ONE).norm() < 1e-12);
//! assert!(id[(0, 1)].norm() < 1e-12);
//! # Ok::<(), matrix::MatrixError>(())
//! ```

pub use num_complex::*;

use crate::traits::{Field, Float, PivotNorm, Ring, Scalar, SignedRing};

impl<T: Scalar> Scalar for Complex<T> {}

macro_rules! impl_complex_ring {
    ($($t:ty),* $(,)?) => {
        $(
            impl Ring for Complex<$t> {
                #[inline]
                fn zero() -> Self {
                    Self {
                        re: <$t as Ring>::zero(),
                        im: <$t as Ring>::zero(),
                    }
                }

                #[inline]
                fn one() -> Self {
                    Self {
                        re: <$t as Ring>::one(),
                        im: <$t as Ring>::zero(),
                    }
                }

                #[inline]
                fn is_zero(&self) -> bool {
                    self.re.is_zero() && self.im.is_zero()
                }

                const GEMM_MR: usize = <$t as Ring>::COMPLEX_GEMM_MR;
                const GEMM_NR: usize = <$t as Ring>::COMPLEX_GEMM_NR;
                const GEMM_MC: usize = <$t as Ring>::COMPLEX_GEMM_MC;
                const GEMM_KC: usize = <$t as Ring>::COMPLEX_GEMM_KC;
                const GEMM_NC: usize = <$t as Ring>::COMPLEX_GEMM_NC;

                #[inline]
                fn with_gemm_scratch<R, F: FnOnce(&mut [Self], &mut [Self]) -> R>(
                    a_len: usize,
                    b_len: usize,
                    f: F,
                ) -> R {
                    Self::with_gemm_a_scratch(a_len, |a| {
                        Self::with_gemm_b_scratch(b_len, |b| f(a, b))
                    })
                }

                #[inline]
                fn with_gemm_a_scratch<R, F: FnOnce(&mut [Self]) -> R>(
                    a_len: usize,
                    f: F,
                ) -> R {
                    <$t as Ring>::complex_with_gemm_a_scratch(a_len, f)
                }

                #[inline]
                fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(
                    b_len: usize,
                    f: F,
                ) -> R {
                    <$t as Ring>::complex_with_gemm_b_scratch(b_len, f)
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
                    <$t as Ring>::complex_gemm_microkernel(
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
                    <$t as Ring>::complex_gemm_microkernel_tile(
                        kc,
                        alpha,
                        a_packed,
                        b_packed,
                        beta,
                        c,
                    );
                }
            }
        )*
    };
}

macro_rules! impl_complex_signed_ring {
    ($($t:ty),* $(,)?) => {
        $(
            impl SignedRing for Complex<$t> {}
        )*
    };
}

macro_rules! impl_complex_field_pivot {
    ($($t:ty),* $(,)?) => {
        $(
            impl Field for Complex<$t> {}

            impl PivotNorm for Complex<$t> {
                #[inline]
                fn pivot_norm(self) -> f64 {
                    self.norm().to_f64()
                }

                #[inline]
                fn pivot_tol() -> f64 {
                    <$t as Float>::eps().to_f64() * 64.0
                }
            }
        )*
    };
}

impl_complex_ring!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);
impl_complex_signed_ring!(i8, i16, i32, i64, i128, isize, f32, f64);
impl_complex_field_pivot!(f32, f64);

//! Algebraic trait hierarchy powering generic matrices and zero-cost SIMD dispatch.
//!
//! The hierarchy progresses from general storage elements to full real floating-point
//! fields:
//!
//! `Scalar` -> `Ring` -> `SignedRing` -> `Field` -> `PivotNorm` -> `Float`
//!
//! Custom user types only need to implement [`Scalar`] and three methods on [`Ring`]
//! (`zero`, `one`, `is_zero`) to unlock matrix multiplication, Kronecker products,
//! broadcasting, and views. Primitive types (`f32`, `f64`, `i32`) override the kernel
//! hooks on [`Ring`] for static, zero-overhead SIMD dispatch.
//!
//! # Custom Ring Example
//!
//! ```
//! use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};
//! use matrix::{Matrix, Ring, Scalar};
//!
//! #[derive(Copy, Clone, Default, PartialEq, Debug)]
//! struct Mod7(i32);
//!
//! impl Add for Mod7 { type Output = Self; fn add(self, r: Self) -> Self { Self((self.0 + r.0).rem_euclid(7)) } }
//! impl AddAssign for Mod7 { fn add_assign(&mut self, r: Self) { *self = *self + r; } }
//! impl Sub for Mod7 { type Output = Self; fn sub(self, r: Self) -> Self { Self((self.0 - r.0).rem_euclid(7)) } }
//! impl SubAssign for Mod7 { fn sub_assign(&mut self, r: Self) { *self = *self - r; } }
//! impl Mul for Mod7 { type Output = Self; fn mul(self, r: Self) -> Self { Self((self.0 * r.0).rem_euclid(7)) } }
//! impl MulAssign for Mod7 { fn mul_assign(&mut self, r: Self) { *self = *self * r; } }
//! impl Scalar for Mod7 {}
//! impl Ring for Mod7 {
//!     fn zero() -> Self { Self(0) }
//!     fn one() -> Self { Self(1) }
//!     fn is_zero(&self) -> bool { self.0 == 0 }
//! }
//!
//! let a = Matrix::from_rows(&[&[Mod7(3), Mod7(4)], &[Mod7(2), Mod7(5)]])?;
//! let b = a.matmul(&a)?;
//! assert_eq!(b[(0, 0)], Mod7(3)); // (3*3 + 4*2) % 7 = 17 % 7 = 3
//! # Ok::<(), matrix::MatrixError>(())
//! ```

use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::complex::Complex;

/// Base trait for any element stored in a [`crate::Matrix`] or [`crate::SMatrix`].
pub trait Scalar: Copy + Clone + Default + PartialEq + Debug + Send + Sync {}

/// Algebraic ring supporting addition, subtraction, multiplication, and zero-cost
/// specialized dense compute kernels.
///
/// Any custom user type only needs to implement [`Ring::zero`], [`Ring::one`], and
/// [`Ring::is_zero`]. All kernel hooks provide fast generic fallback implementations
/// and are overridden for primitive types (`f32`, `f64`, `i32`).
pub trait Ring:
    Scalar
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + AddAssign
    + SubAssign
    + MulAssign
{
    /// Returns the additive identity `0`.
    fn zero() -> Self;
    /// Returns the multiplicative identity `1`.
    fn one() -> Self;
    /// Returns `true` if `self == 0`.
    fn is_zero(&self) -> bool;

    /// Fused multiply-add (`self * a + b`) when hardware supports it.
    #[inline]
    #[must_use]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }

    /// GEMM micro-kernel register block height (`MR`).
    const GEMM_MR: usize = 4;
    /// GEMM micro-kernel register block width (`NR`).
    const GEMM_NR: usize = 4;
    /// GEMM L2 cache block height (`MC`, multiple of `GEMM_MR`).
    const GEMM_MC: usize = 64;
    /// GEMM L1/L2 inner cache block depth (`KC`).
    const GEMM_KC: usize = 128;
    /// GEMM L3 cache block width (`NC`, multiple of `GEMM_NR`).
    const GEMM_NC: usize = 128;

    /// Provides reusable per-thread scratch buffers `(a_pack, b_pack)` of at least
    /// `(a_len, b_len)` elements for GEMM packing. Primitive types override this with
    /// zero-allocation `thread_local!` buffers.
    #[inline]
    fn with_gemm_scratch<R, F: FnOnce(&mut [Self], &mut [Self]) -> R>(
        a_len: usize,
        b_len: usize,
        f: F,
    ) -> R {
        let mut a_buf = vec![Self::zero(); a_len];
        let mut b_buf = vec![Self::zero(); b_len];
        f(&mut a_buf, &mut b_buf)
    }

    /// Provides a reusable per-thread scratch buffer for `A` packing (`a_pack`).
    /// Kept separate from [`Self::with_gemm_b_scratch`] so a caller thread can hold
    /// a shared `b_pack` slice while also executing worker tasks that borrow `a_pack`.
    #[inline]
    fn with_gemm_a_scratch<R, F: FnOnce(&mut [Self]) -> R>(a_len: usize, f: F) -> R {
        let mut a_buf = vec![Self::zero(); a_len];
        f(&mut a_buf)
    }

    /// Provides a reusable per-thread scratch buffer for `B` packing (`b_pack`).
    #[inline]
    fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(b_len: usize, f: F) -> R {
        let mut b_buf = vec![Self::zero(); b_len];
        f(&mut b_buf)
    }

    /// Packs a full `GEMM_MR × kc` row-major (`col_stride == 1`) panel of `A` into
    /// contiguous `kc` columns of height `GEMM_MR`.
    ///
    /// # Safety
    /// Caller must ensure `src` is valid for reads up to `(GEMM_MR - 1) * row_stride + kc`
    /// elements and `dst` is valid for writes of `kc * GEMM_MR` elements.
    #[inline]
    unsafe fn pack_a_panel_row_major(
        kc: usize,
        src: *const Self,
        row_stride: usize,
        dst: *mut Self,
    ) {
        let mr = Self::GEMM_MR;
        let mut d = dst;
        for p in 0..kc {
            let col_ptr = unsafe { src.add(p) };
            for r in 0..mr {
                unsafe {
                    *d.add(r) = *col_ptr.add(r * row_stride);
                }
            }
            d = unsafe { d.add(mr) };
        }
    }

    /// Packs 8 contiguous row-major rows (`src` of length `>= 8 * cols`) into transposed
    /// 8-lane column strips `strip[col][lane] = src[lane * cols + col]`.
    #[inline]
    fn pack_8_rows_to_strip(src: &[Self], cols: usize, strip: &mut [[Self; 8]]) {
        assert!(src.len() >= 8 * cols && strip.len() >= cols);
        for lane in 0..8 {
            let row = &src[lane * cols..(lane + 1) * cols];
            for (c, &val) in row.iter().enumerate() {
                strip[c][lane] = val;
            }
        }
    }

    /// Unpacks transposed 8-lane column strips `strip[col][lane]` back into 8 contiguous
    /// row-major rows (`dst` of length `>= 8 * cols`).
    #[inline]
    fn unpack_8_rows_from_strip(strip: &[[Self; 8]], dst: &mut [Self], cols: usize) {
        assert!(strip.len() >= cols && dst.len() >= 8 * cols);
        for lane in 0..8 {
            let row = &mut dst[lane * cols..(lane + 1) * cols];
            for (c, cell) in row.iter_mut().enumerate() {
                *cell = strip[c][lane];
            }
        }
    }

    /// Packs a full `kc × GEMM_NR` column-major (`row_stride == 1`) panel of `B` into
    /// contiguous `kc` rows of width `GEMM_NR`.
    ///
    /// # Safety
    /// Caller must ensure `src` is valid for reads up to `(GEMM_NR - 1) * col_stride + kc`
    /// elements and `dst` is valid for writes of `kc * GEMM_NR` elements.
    #[inline]
    unsafe fn pack_b_panel_col_major(
        kc: usize,
        src: *const Self,
        col_stride: usize,
        dst: *mut Self,
    ) {
        let nr = Self::GEMM_NR;
        let mut d = dst;
        for p in 0..kc {
            let row_ptr = unsafe { src.add(p) };
            for c in 0..nr {
                unsafe {
                    *d.add(c) = *row_ptr.add(c * col_stride);
                }
            }
            d = unsafe { d.add(nr) };
        }
    }

    /// Micro-kernel computing `C[0..mr_eff, 0..nr_eff] = beta * C + alpha * A_pack * B_pack`.
    ///
    /// Layout of packed panels:
    /// - `a_packed`: `kc` blocks of `GEMM_MR` elements (`a_packed[p * GEMM_MR + i]`)
    /// - `b_packed`: `kc` blocks of `GEMM_NR` elements (`b_packed[p * GEMM_NR + j]`)
    /// - `c`: strided slice where element `(i, j)` lives at `c[i * c_row_stride + j * c_col_stride]`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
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
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < c.len());
        }
        // SAFETY: Upfront assertion verifies every `(i, j)` in `0..mr_eff × 0..nr_eff`
        // lies within `c`, which is exclusively borrowed.
        unsafe {
            Self::gemm_microkernel_ptr(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                c_row_stride,
                c_col_stride,
                mr_eff,
                nr_eff,
            );
        }
    }

    /// Raw-pointer micro-kernel writing strictly to the 2D strided tile
    /// `c[i * c_row_stride + j * c_col_stride]` (`0 <= i < mr_eff`, `0 <= j < nr_eff`)
    /// without constructing an overlapping 1D `&mut [Self]` slice.
    ///
    /// # Safety
    /// Caller must ensure `c.add(i * c_row_stride + j * c_col_stride)` is valid for
    /// exclusive reads/writes for all `0 <= i < mr_eff`, `0 <= j < nr_eff`.
    #[doc(hidden)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_microkernel_ptr(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_packed: &[Self],
        beta: Self,
        c: *mut Self,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        let mr = Self::GEMM_MR;
        let nr = Self::GEMM_NR;
        assert!(mr_eff <= mr && nr_eff <= nr);
        assert!(a_packed.len() >= kc * mr);
        assert!(b_packed.len() >= kc * nr);

        let mut acc = [[Self::zero(); 4]; 4];
        for p in 0..kc {
            let a_row = &a_packed[p * mr..p * mr + mr_eff];
            let b_row = &b_packed[p * nr..p * nr + nr_eff];
            for (acc_row, &ai) in acc.iter_mut().take(mr_eff).zip(a_row) {
                for (acc_cell, &bj) in acc_row.iter_mut().take(nr_eff).zip(b_row) {
                    *acc_cell = ai.mul_add(bj, *acc_cell);
                }
            }
        }

        let beta_zero = beta.is_zero();
        for (i, acc_row) in acc.iter().take(mr_eff).enumerate() {
            let row_off = i * c_row_stride;
            for (j, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
                let prod = alpha * acc_cell;
                // SAFETY: Caller guarantees `(i, j)` is in bounds and exclusively accessible.
                unsafe {
                    let cell = c.add(row_off + j * c_col_stride);
                    if beta_zero {
                        *cell = prod;
                    } else {
                        *cell = beta.mul_add(*cell, prod);
                    }
                }
            }
        }
    }

    /// Dot product of two equal-length contiguous slices.
    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        debug_assert_eq!(a.len(), b.len());
        let mut s0 = Self::zero();
        let mut s1 = Self::zero();
        let mut s2 = Self::zero();
        let mut s3 = Self::zero();
        let (chunks_a, rem_a) = a.as_chunks::<4>();
        let (chunks_b, rem_b) = b.as_chunks::<4>();
        for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
            s0 = ca[0].mul_add(cb[0], s0);
            s1 = ca[1].mul_add(cb[1], s1);
            s2 = ca[2].mul_add(cb[2], s2);
            s3 = ca[3].mul_add(cb[3], s3);
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
            sum = x.mul_add(y, sum);
        }
        sum
    }

    /// `y[i] += alpha * x[i]` for equal-length contiguous slices.
    #[inline]
    fn axpy_contiguous(alpha: Self, x: &[Self], y: &mut [Self]) {
        debug_assert_eq!(x.len(), y.len());
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi = alpha.mul_add(xi, *yi);
        }
    }

    /// `out[i] = a[i] + b[i]` for equal-length contiguous slices.
    #[inline]
    fn add_contiguous(a: &[Self], b: &[Self], out: &mut [Self]) {
        debug_assert_eq!(a.len(), b.len());
        debug_assert_eq!(a.len(), out.len());
        for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
            *o = x + y;
        }
    }

    /// `out[i] = a[i] - b[i]` for equal-length contiguous slices.
    #[inline]
    fn sub_contiguous(a: &[Self], b: &[Self], out: &mut [Self]) {
        debug_assert_eq!(a.len(), b.len());
        debug_assert_eq!(a.len(), out.len());
        for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
            *o = x - y;
        }
    }

    /// `out[i] = a[i] * b[i]` for equal-length contiguous slices.
    #[inline]
    fn mul_contiguous(a: &[Self], b: &[Self], out: &mut [Self]) {
        debug_assert_eq!(a.len(), b.len());
        debug_assert_eq!(a.len(), out.len());
        for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
            *o = x * y;
        }
    }

    /// `out[i] = alpha * a[i]` for equal-length contiguous slices.
    #[inline]
    fn scale_contiguous(alpha: Self, a: &[Self], out: &mut [Self]) {
        debug_assert_eq!(a.len(), out.len());
        for (o, &x) in out.iter_mut().zip(a.iter()) {
            *o = alpha * x;
        }
    }

    /// Single-pass fused symmetric lower-row matvec step:
    /// computes `dot(row, v)` while updating `y[j] += vr * row[j]` in one read of `row`.
    #[inline]
    fn symv_lower_row(row: &[Self], v: &[Self], y: &mut [Self], vr: Self) -> Self {
        debug_assert_eq!(row.len(), v.len());
        debug_assert_eq!(row.len(), y.len());
        let mut dot = Self::zero();
        for ((&a, &vj), yj) in row.iter().zip(v.iter()).zip(y.iter_mut()) {
            dot = a.mul_add(vj, dot);
            *yj = vr.mul_add(a, *yj);
        }
        dot
    }

    /// Four-row fused symmetric lower-triangle matvec step:
    /// computes `dot(r_k, v)` for `k = 0..4` while updating `y[j] += sum_k vr[k] * r_k[j]`
    /// in a single pass over `v` and `y` (4x lower `v`/`y` memory traffic).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn symv_lower_4rows(
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        v: &[Self],
        y: &mut [Self],
        vr: [Self; 4],
    ) -> [Self; 4] {
        let len = v.len();
        debug_assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        debug_assert_eq!(y.len(), len);
        let mut d0 = Self::zero();
        let mut d1 = Self::zero();
        let mut d2 = Self::zero();
        let mut d3 = Self::zero();
        for j in 0..len {
            let a0 = r0[j];
            let a1 = r1[j];
            let a2 = r2[j];
            let a3 = r3[j];
            let vj = v[j];
            d0 = a0.mul_add(vj, d0);
            d1 = a1.mul_add(vj, d1);
            d2 = a2.mul_add(vj, d2);
            d3 = a3.mul_add(vj, d3);
            let mut yj = y[j];
            yj = vr[0].mul_add(a0, yj);
            yj = vr[1].mul_add(a1, yj);
            yj = vr[2].mul_add(a2, yj);
            yj = vr[3].mul_add(a3, yj);
            y[j] = yj;
        }
        [d0, d1, d2, d3]
    }

    /// Computes 4 dot products `[dot(r0, x), dot(r1, x), dot(r2, x), dot(r3, x)]` in one pass over `x`.
    #[inline]
    fn dot4_contiguous(
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        x: &[Self],
    ) -> [Self; 4] {
        [
            Self::dot_contiguous(r0, x),
            Self::dot_contiguous(r1, x),
            Self::dot_contiguous(r2, x),
            Self::dot_contiguous(r3, x),
        ]
    }

    /// Fused 4-row AXPY: `y[j] += a[0]*r0[j] + a[1]*r1[j] + a[2]*r2[j] + a[3]*r3[j]` in one pass over `y`.
    #[inline]
    fn axpy4_contiguous(
        a: [Self; 4],
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        y: &mut [Self],
    ) {
        let len = y.len();
        debug_assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        for j in 0..len {
            let mut yj = y[j];
            yj = a[0].mul_add(r0[j], yj);
            yj = a[1].mul_add(r1[j], yj);
            yj = a[2].mul_add(r2[j], yj);
            yj = a[3].mul_add(r3[j], yj);
            y[j] = yj;
        }
    }

    /// Replays a batch of plane Givens rotations `(i1, i2, c, s)` on a transposed 8-row strip
    /// `strip` (`strip[col][lane]`), keeping chained sweep columns (`next.i1 == prev.i2`) live
    /// in SIMD registers across the entire sweep.
    ///
    /// # Panics
    /// Panics if any `(i1, i2)` in `rots` is out of bounds for `strip` or if `i1 == i2`.
    #[inline]
    fn apply_givens_8_batch(strip: &mut [[Self; 8]], rots: &[(u32, u32, Self, Self)]) {
        for &(i1, i2, c, s) in rots {
            let idx1 = i1 as usize;
            let idx2 = i2 as usize;
            assert!(idx1 < strip.len() && idx2 < strip.len() && idx1 != idx2);
            let a = strip[idx1];
            let b = strip[idx2];
            for k in 0..8 {
                strip[idx1][k] = c * a[k] + s * b[k];
                strip[idx2][k] = c * b[k] - s * a[k];
            }
        }
    }

    /// Specialized 4×4 row-major matrix multiplication `lhs * rhs` (length-16 arrays).
    /// Primitive floating-point types override this with pairwise-tree SIMD kernels.
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    fn matmul_4x4_flat(lhs: &[Self; 16], rhs: &[Self; 16]) -> [Self; 16] {
        let mut out = [Self::zero(); 16];
        for i in 0..4 {
            for k in 0..4 {
                let aik = lhs[i * 4 + k];
                for j in 0..4 {
                    out[i * 4 + j] = aik.mul_add(rhs[k * 4 + j], out[i * 4 + j]);
                }
            }
        }
        out
    }

    /// GEMM micro-kernel height for `Complex<Self>`.
    const COMPLEX_GEMM_MR: usize = 4;
    /// GEMM micro-kernel width for `Complex<Self>`.
    const COMPLEX_GEMM_NR: usize = 4;
    /// GEMM L2 block height for `Complex<Self>`.
    const COMPLEX_GEMM_MC: usize = 64;
    /// GEMM inner block depth for `Complex<Self>`.
    const COMPLEX_GEMM_KC: usize = 128;
    /// GEMM L3 block width for `Complex<Self>`.
    const COMPLEX_GEMM_NC: usize = 128;

    /// Thread-local A-pack scratch hook for `Complex<Self>`.
    #[inline]
    fn complex_with_gemm_a_scratch<R, F: FnOnce(&mut [Complex<Self>]) -> R>(
        a_len: usize,
        f: F,
    ) -> R {
        let mut a_buf = vec![Complex::new(Self::zero(), Self::zero()); a_len];
        f(&mut a_buf)
    }

    /// Thread-local B-pack scratch hook for `Complex<Self>`.
    #[inline]
    fn complex_with_gemm_b_scratch<R, F: FnOnce(&mut [Complex<Self>]) -> R>(
        b_len: usize,
        f: F,
    ) -> R {
        let mut b_buf = vec![Complex::new(Self::zero(), Self::zero()); b_len];
        f(&mut b_buf)
    }

    /// Specialized GEMM micro-kernel hook for `Complex<Self>`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn complex_gemm_microkernel(
        kc: usize,
        alpha: Complex<Self>,
        a_packed: &[Complex<Self>],
        b_packed: &[Complex<Self>],
        beta: Complex<Self>,
        c: &mut [Complex<Self>],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < c.len());
        }
        unsafe {
            Self::complex_gemm_microkernel_ptr(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                c_row_stride,
                c_col_stride,
                mr_eff,
                nr_eff,
            );
        }
    }

    /// Raw-pointer GEMM micro-kernel hook for `Complex<Self>`.
    ///
    /// # Safety
    /// Caller must ensure `c.add(i * c_row_stride + j * c_col_stride)` is valid for
    /// exclusive reads/writes for all `0 <= i < mr_eff`, `0 <= j < nr_eff`.
    #[doc(hidden)]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn complex_gemm_microkernel_ptr(
        kc: usize,
        alpha: Complex<Self>,
        a_packed: &[Complex<Self>],
        b_packed: &[Complex<Self>],
        beta: Complex<Self>,
        c: *mut Complex<Self>,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        let mr = Self::COMPLEX_GEMM_MR;
        let nr = Self::COMPLEX_GEMM_NR;
        assert!(mr_eff <= mr && nr_eff <= nr);
        assert!(a_packed.len() >= kc * mr);
        assert!(b_packed.len() >= kc * nr);

        let mut acc = [[Complex::new(Self::zero(), Self::zero()); 4]; 4];
        for p in 0..kc {
            let a_row = &a_packed[p * mr..p * mr + mr_eff];
            let b_row = &b_packed[p * nr..p * nr + nr_eff];
            for (acc_row, &ai) in acc.iter_mut().take(mr_eff).zip(a_row) {
                for (acc_cell, &bj) in acc_row.iter_mut().take(nr_eff).zip(b_row) {
                    *acc_cell = ai * bj + *acc_cell;
                }
            }
        }
        let beta_zero = beta.is_zero();
        for (i, acc_row) in acc.iter().take(mr_eff).enumerate() {
            let row_off = i * c_row_stride;
            for (j, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
                let prod = alpha * acc_cell;
                unsafe {
                    let cell = c.add(row_off + j * c_col_stride);
                    if beta_zero {
                        *cell = prod;
                    } else {
                        *cell = beta * *cell + prod;
                    }
                }
            }
        }
    }
}

/// Ring with additive negation (`-x`).
pub trait SignedRing: Ring + Neg<Output = Self> {}

/// Algebraic field supporting multiplicative inversion and division.
pub trait Field: SignedRing + Div<Output = Self> + DivAssign {
    /// Returns the multiplicative inverse `1 / self`.
    #[inline]
    #[must_use]
    fn inv(self) -> Self {
        Self::one() / self
    }
}

/// Magnitude metric for partial pivoting in [`crate::Lu`] over arbitrary fields
/// (e.g. `f32`, `f64`, `Complex<f32>`, `Complex<f64>`).
pub trait PivotNorm: Field {
    /// Returns a non-negative `f64` magnitude used to select the largest pivot.
    fn pivot_norm(self) -> f64;
    /// Returns the relative singularity tolerance multiplier for this field.
    fn pivot_tol() -> f64;
}

/// Real floating-point field (`f32`, `f64`) supporting numerical linear algebra
/// decompositions ([`crate::Cholesky`], [`crate::Qr`], [`crate::SymmetricEigen`], [`crate::Svd`]).
pub trait Float: PivotNorm + PartialOrd {
    /// Square root `sqrt(self)`.
    #[must_use]
    fn sqrt(self) -> Self;
    /// Absolute value `|self|`.
    #[must_use]
    fn abs(self) -> Self;
    /// Overflow-safe Euclidean hypotenuse `sqrt(self^2 + other^2)`.
    #[must_use]
    fn hypot(self, other: Self) -> Self;
    /// Returns a value with the magnitude of `self` and the sign of `sign`.
    #[must_use]
    fn copysign(self, sign: Self) -> Self;
    /// Sine in radians.
    #[must_use]
    fn sin(self) -> Self;
    /// Cosine in radians.
    #[must_use]
    fn cos(self) -> Self;
    /// Four-quadrant arctangent `atan2(self, other)`.
    #[must_use]
    fn atan2(self, other: Self) -> Self;
    /// Machine epsilon (`f32::EPSILON` or `f64::EPSILON`).
    fn eps() -> Self;
    /// Smallest positive normal floating-point number.
    fn min_positive() -> Self;
    /// Converts an `f64` literal into `Self`.
    fn from_f64(v: f64) -> Self;
    /// Widens `self` to `f64`.
    fn to_f64(self) -> f64;
    /// Converts a `usize` count into `Self`.
    fn from_usize(v: usize) -> Self;
    /// Returns `true` if `self` is neither infinite nor `NaN`.
    fn is_finite(self) -> bool;
    /// Returns `true` if `self` is `NaN`.
    fn is_nan(self) -> bool;
    /// Returns the maximum of `self` and `other`.
    #[must_use]
    fn max_val(self, other: Self) -> Self;
    /// Returns the minimum of `self` and `other`.
    #[must_use]
    fn min_val(self, other: Self) -> Self;
}

macro_rules! impl_scalar_ring_int {
    ($($t:ty),*) => {
        $(
            impl Scalar for $t {}
            impl Ring for $t {
                #[inline]
                fn zero() -> Self { 0 }
                #[inline]
                fn one() -> Self { 1 }
                #[inline]
                fn is_zero(&self) -> bool { *self == 0 }
            }
        )*
    };
}

macro_rules! impl_signed_int {
    ($($t:ty),*) => {
        $(
            impl SignedRing for $t {}
        )*
    };
}

impl_scalar_ring_int!(i8, i16, i128, isize, u8, u16, u32, u64, u128, usize);
impl_signed_int!(i8, i16, i32, i64, i128, isize);

impl Scalar for i32 {}
impl Scalar for i64 {}
impl Scalar for f32 {}
impl Scalar for f64 {}

impl SignedRing for f32 {}
impl SignedRing for f64 {}
impl Field for f32 {}
impl Field for f64 {}

impl PivotNorm for f32 {
    #[inline]
    fn pivot_norm(self) -> f64 {
        f64::from(self).abs()
    }
    #[inline]
    fn pivot_tol() -> f64 {
        f64::from(f32::EPSILON) * 64.0
    }
}

impl PivotNorm for f64 {
    #[inline]
    fn pivot_norm(self) -> f64 {
        self.abs()
    }
    #[inline]
    fn pivot_tol() -> f64 {
        f64::EPSILON * 64.0
    }
}

impl Float for f32 {
    #[inline]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        f32::hypot(self, other)
    }
    #[inline]
    fn copysign(self, sign: Self) -> Self {
        f32::copysign(self, sign)
    }
    #[inline]
    fn sin(self) -> Self {
        f32::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        f32::cos(self)
    }
    #[inline]
    fn atan2(self, other: Self) -> Self {
        f32::atan2(self, other)
    }
    #[inline]
    fn eps() -> Self {
        f32::EPSILON
    }
    #[inline]
    fn min_positive() -> Self {
        f32::MIN_POSITIVE
    }
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn from_usize(v: usize) -> Self {
        v as f32
    }
    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    #[inline]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    #[inline]
    fn max_val(self, other: Self) -> Self {
        f32::max(self, other)
    }
    #[inline]
    fn min_val(self, other: Self) -> Self {
        f32::min(self, other)
    }
}

impl Float for f64 {
    #[inline]
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        f64::hypot(self, other)
    }
    #[inline]
    fn copysign(self, sign: Self) -> Self {
        f64::copysign(self, sign)
    }
    #[inline]
    fn sin(self) -> Self {
        f64::sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        f64::cos(self)
    }
    #[inline]
    fn atan2(self, other: Self) -> Self {
        f64::atan2(self, other)
    }
    #[inline]
    fn eps() -> Self {
        f64::EPSILON
    }
    #[inline]
    fn min_positive() -> Self {
        f64::MIN_POSITIVE
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn from_usize(v: usize) -> Self {
        v as f64
    }
    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    #[inline]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    #[inline]
    fn max_val(self, other: Self) -> Self {
        f64::max(self, other)
    }
    #[inline]
    fn min_val(self, other: Self) -> Self {
        f64::min(self, other)
    }
}

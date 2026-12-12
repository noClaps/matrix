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
#[doc(hidden)]
pub use crate::submat::{MicroTileMut, MicroTileRef};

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

    /// Whether this type supports reading row-major `B` directly without packing
    /// (e.g., Apple Silicon AMX `NR = 32` strided-B kernels).
    const GEMM_DIRECT_B: bool = false;

    /// Runs `f` inside an optional architecture-specific GEMM kernel context
    /// (e.g. keeping Apple AMX enabled across an entire tile loop instead of per micro-tile).
    #[inline]
    fn with_gemm_kernel_ctx<R, F: FnOnce() -> R>(f: F) -> R {
        f()
    }

    /// Micro-kernel variant reading directly from a row-contiguous `B` micro-tile.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn gemm_microkernel_tile_strided_b(
        _kc: usize,
        _alpha: Self,
        _a_packed: &[Self],
        _b: MicroTileRef<'_, Self>,
        _beta: Self,
        _c: MicroTileMut<'_, Self>,
    ) {
        unreachable!("gemm_microkernel_tile_strided_b called when GEMM_DIRECT_B is false");
    }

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

    /// Packs a full `GEMM_MR × kc` panel of `A`, given as `GEMM_MR` row slices (each of
    /// length `>= kc`), into `kc` contiguous columns of height `GEMM_MR`:
    /// `dst[p * GEMM_MR + r] = rows[r][p]`.
    ///
    /// # Panics
    /// Panics if any row is shorter than `kc` or `dst` is shorter than `kc * rows.len()`.
    #[doc(hidden)]
    #[inline]
    fn pack_a_panel(rows: &[&[Self]], kc: usize, dst: &mut [Self]) {
        pack_rows_transposed(rows, kc, dst);
    }

    /// Packs 8 contiguous row-major rows (`src` of length `>= 8 * cols`) into transposed
    /// 8-lane column strips `strip[col][lane] = src[lane * cols + col]`.
    #[inline]
    fn pack_8_rows_to_strip(src: &[Self], cols: usize, strip: &mut [[Self; 8]]) {
        let total = cols
            .checked_mul(8)
            .expect("pack_8_rows_to_strip size overflow");
        assert!(src.len() >= total && strip.len() >= cols);
        let r0 = &src[0..cols];
        let r1 = &src[cols..2 * cols];
        let r2 = &src[2 * cols..3 * cols];
        let r3 = &src[3 * cols..4 * cols];
        let r4 = &src[4 * cols..5 * cols];
        let r5 = &src[5 * cols..6 * cols];
        let r6 = &src[6 * cols..7 * cols];
        let r7 = &src[7 * cols..8 * cols];
        let (s2, srem) = strip[..cols].as_chunks_mut::<2>();
        let n = s2.len();
        let c0 = &r0.as_chunks::<2>().0[..n];
        let c1 = &r1.as_chunks::<2>().0[..n];
        let c2 = &r2.as_chunks::<2>().0[..n];
        let c3 = &r3.as_chunks::<2>().0[..n];
        let c4 = &r4.as_chunks::<2>().0[..n];
        let c5 = &r5.as_chunks::<2>().0[..n];
        let c6 = &r6.as_chunks::<2>().0[..n];
        let c7 = &r7.as_chunks::<2>().0[..n];
        for i in 0..n {
            let a0 = c0[i];
            let a1 = c1[i];
            let a2 = c2[i];
            let a3 = c3[i];
            let a4 = c4[i];
            let a5 = c5[i];
            let a6 = c6[i];
            let a7 = c7[i];
            s2[i][0] = [a0[0], a1[0], a2[0], a3[0], a4[0], a5[0], a6[0], a7[0]];
            s2[i][1] = [a0[1], a1[1], a2[1], a3[1], a4[1], a5[1], a6[1], a7[1]];
        }
        if let Some(last) = srem.first_mut() {
            let col = n * 2;
            *last = [
                r0[col], r1[col], r2[col], r3[col], r4[col], r5[col], r6[col], r7[col],
            ];
        }
    }

    /// Unpacks transposed 8-lane column strips `strip[col][lane]` back into 8 contiguous
    /// row-major rows (`dst` of length `>= 8 * cols`).
    #[inline]
    fn unpack_8_rows_from_strip(strip: &[[Self; 8]], dst: &mut [Self], cols: usize) {
        let total = cols
            .checked_mul(8)
            .expect("unpack_8_rows_from_strip size overflow");
        assert!(strip.len() >= cols && dst.len() >= total);
        let (r0, rest) = dst[..total].split_at_mut(cols);
        let (r1, rest) = rest.split_at_mut(cols);
        let (r2, rest) = rest.split_at_mut(cols);
        let (r3, rest) = rest.split_at_mut(cols);
        let (r4, rest) = rest.split_at_mut(cols);
        let (r5, rest) = rest.split_at_mut(cols);
        let (r6, r7) = rest.split_at_mut(cols);
        // Two columns per step: LLVM lowers the 2×8 transpose into paired loads/stores.
        let (s2, srem) = strip[..cols].as_chunks::<2>();
        let n = s2.len();
        let c0 = &mut r0.as_chunks_mut::<2>().0[..n];
        let c1 = &mut r1.as_chunks_mut::<2>().0[..n];
        let c2 = &mut r2.as_chunks_mut::<2>().0[..n];
        let c3 = &mut r3.as_chunks_mut::<2>().0[..n];
        let c4 = &mut r4.as_chunks_mut::<2>().0[..n];
        let c5 = &mut r5.as_chunks_mut::<2>().0[..n];
        let c6 = &mut r6.as_chunks_mut::<2>().0[..n];
        let c7 = &mut r7.as_chunks_mut::<2>().0[..n];
        for i in 0..n {
            let [a, b] = s2[i];
            c0[i] = [a[0], b[0]];
            c1[i] = [a[1], b[1]];
            c2[i] = [a[2], b[2]];
            c3[i] = [a[3], b[3]];
            c4[i] = [a[4], b[4]];
            c5[i] = [a[5], b[5]];
            c6[i] = [a[6], b[6]];
            c7[i] = [a[7], b[7]];
        }
        if let Some(last) = srem.first() {
            let col = n * 2;
            r0[col] = last[0];
            r1[col] = last[1];
            r2[col] = last[2];
            r3[col] = last[3];
            r4[col] = last[4];
            r5[col] = last[5];
            r6[col] = last[6];
            r7[col] = last[7];
        }
    }

    /// Packs a full `kc × GEMM_NR` panel of `B`, given as `GEMM_NR` column slices (each of
    /// length `>= kc`), into `kc` contiguous rows of width `GEMM_NR`:
    /// `dst[p * GEMM_NR + c] = cols[c][p]`.
    ///
    /// # Panics
    /// Panics if any column is shorter than `kc` or `dst` is shorter than `kc * cols.len()`.
    #[doc(hidden)]
    #[inline]
    fn pack_b_panel(cols: &[&[Self]], kc: usize, dst: &mut [Self]) {
        pack_rows_transposed(cols, kc, dst);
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
        let tile = MicroTileMut::from_strided_slice(c, mr_eff, nr_eff, c_row_stride, c_col_stride);
        Self::gemm_microkernel_tile(kc, alpha, a_packed, b_packed, beta, tile);
    }

    /// Safe 2D strided-tile micro-kernel writing strictly to `0..c.rows() × 0..c.cols()`
    /// without constructing an overlapping 1D `&mut [Self]` slice.
    #[doc(hidden)]
    #[inline]
    fn gemm_microkernel_tile(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_packed: &[Self],
        beta: Self,
        mut c: MicroTileMut<'_, Self>,
    ) {
        let mr = Self::GEMM_MR;
        let nr = Self::GEMM_NR;
        let mr_eff = c.rows();
        let nr_eff = c.cols();
        assert!(mr_eff <= mr && nr_eff <= nr);
        assert_packed_len(a_packed.len(), kc, mr);
        assert_packed_len(b_packed.len(), kc, nr);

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
            for (j, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
                let prod = alpha * acc_cell;
                let cell = c.get_mut(i, j);
                if beta_zero {
                    *cell = prod;
                } else {
                    *cell = beta.mul_add(*cell, prod);
                }
            }
        }
    }

    /// Dot product of two equal-length contiguous slices.
    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        assert_eq!(a.len(), b.len());
        let mut s = [Self::zero(); 8];
        let (chunks_a, rem_a) = a.as_chunks::<8>();
        let (chunks_b, rem_b) = b.as_chunks::<8>();
        for (ca, cb) in chunks_a.iter().zip(chunks_b.iter()) {
            for i in 0..8 {
                s[i] = ca[i].mul_add(cb[i], s[i]);
            }
        }
        let mut sum = ((s[0] + s[2]) + (s[4] + s[6])) + ((s[1] + s[3]) + (s[5] + s[7]));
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
        let len = row.len();
        assert_eq!(len, v.len());
        assert_eq!(len, y.len());
        let mut d = [Self::zero(); 8];
        let (cr, tr) = row.as_chunks::<8>();
        let (cv, tv) = v.as_chunks::<8>();
        let (cy, ty) = y.as_chunks_mut::<8>();
        for ((rc, vc), yc) in cr.iter().zip(cv).zip(cy) {
            for k in 0..8 {
                let a = rc[k];
                d[k] = a.mul_add(vc[k], d[k]);
                yc[k] = vr.mul_add(a, yc[k]);
            }
        }
        let mut dot = ((d[0] + d[2]) + (d[4] + d[6])) + ((d[1] + d[3]) + (d[5] + d[7]));
        for ((&a, &vj), yj) in tr.iter().zip(tv).zip(ty) {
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
        assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        assert_eq!(y.len(), len);
        let mut d0 = [Self::zero(); 4];
        let mut d1 = [Self::zero(); 4];
        let mut d2 = [Self::zero(); 4];
        let mut d3 = [Self::zero(); 4];
        let (cv, tv) = v.as_chunks::<4>();
        let (cy, ty) = y.as_chunks_mut::<4>();
        let (c0, t0) = r0.as_chunks::<4>();
        let (c1, t1) = r1.as_chunks::<4>();
        let (c2, t2) = r2.as_chunks::<4>();
        let (c3, t3) = r3.as_chunks::<4>();
        for (((((vc, yc), a0), a1), a2), a3) in cv.iter().zip(cy).zip(c0).zip(c1).zip(c2).zip(c3) {
            let mut yv = *yc;
            for k in 0..4 {
                d0[k] = a0[k].mul_add(vc[k], d0[k]);
            }
            for k in 0..4 {
                yv[k] = vr[0].mul_add(a0[k], yv[k]);
            }
            for k in 0..4 {
                d1[k] = a1[k].mul_add(vc[k], d1[k]);
            }
            for k in 0..4 {
                yv[k] = vr[1].mul_add(a1[k], yv[k]);
            }
            for k in 0..4 {
                d2[k] = a2[k].mul_add(vc[k], d2[k]);
            }
            for k in 0..4 {
                yv[k] = vr[2].mul_add(a2[k], yv[k]);
            }
            for k in 0..4 {
                d3[k] = a3[k].mul_add(vc[k], d3[k]);
            }
            for k in 0..4 {
                yv[k] = vr[3].mul_add(a3[k], yv[k]);
            }
            *yc = yv;
        }
        let mut s0 = (d0[0] + d0[2]) + (d0[1] + d0[3]);
        let mut s1 = (d1[0] + d1[2]) + (d1[1] + d1[3]);
        let mut s2 = (d2[0] + d2[2]) + (d2[1] + d2[3]);
        let mut s3 = (d3[0] + d3[2]) + (d3[1] + d3[3]);
        for (((((&vj, yj), &a0), &a1), &a2), &a3) in
            tv.iter().zip(ty).zip(t0).zip(t1).zip(t2).zip(t3)
        {
            s0 = a0.mul_add(vj, s0);
            s1 = a1.mul_add(vj, s1);
            s2 = a2.mul_add(vj, s2);
            s3 = a3.mul_add(vj, s3);
            let mut yv = *yj;
            yv = vr[0].mul_add(a0, yv);
            yv = vr[1].mul_add(a1, yv);
            yv = vr[2].mul_add(a2, yv);
            yv = vr[3].mul_add(a3, yv);
            *yj = yv;
        }
        [s0, s1, s2, s3]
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
        let len = x.len();
        assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        let mut d0 = [Self::zero(); 8];
        let mut d1 = [Self::zero(); 8];
        let mut d2 = [Self::zero(); 8];
        let mut d3 = [Self::zero(); 8];
        let (cx, tx) = x.as_chunks::<8>();
        let (c0, t0) = r0.as_chunks::<8>();
        let (c1, t1) = r1.as_chunks::<8>();
        let (c2, t2) = r2.as_chunks::<8>();
        let (c3, t3) = r3.as_chunks::<8>();
        for ((((xc, a0), a1), a2), a3) in cx.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
            for k in 0..8 {
                d0[k] = a0[k].mul_add(xc[k], d0[k]);
            }
            for k in 0..8 {
                d1[k] = a1[k].mul_add(xc[k], d1[k]);
            }
            for k in 0..8 {
                d2[k] = a2[k].mul_add(xc[k], d2[k]);
            }
            for k in 0..8 {
                d3[k] = a3[k].mul_add(xc[k], d3[k]);
            }
        }
        let mut s0 = ((d0[0] + d0[2]) + (d0[4] + d0[6])) + ((d0[1] + d0[3]) + (d0[5] + d0[7]));
        let mut s1 = ((d1[0] + d1[2]) + (d1[4] + d1[6])) + ((d1[1] + d1[3]) + (d1[5] + d1[7]));
        let mut s2 = ((d2[0] + d2[2]) + (d2[4] + d2[6])) + ((d2[1] + d2[3]) + (d2[5] + d2[7]));
        let mut s3 = ((d3[0] + d3[2]) + (d3[4] + d3[6])) + ((d3[1] + d3[3]) + (d3[5] + d3[7]));
        for ((((&xj, &a0), &a1), &a2), &a3) in tx.iter().zip(t0).zip(t1).zip(t2).zip(t3) {
            s0 = a0.mul_add(xj, s0);
            s1 = a1.mul_add(xj, s1);
            s2 = a2.mul_add(xj, s2);
            s3 = a3.mul_add(xj, s3);
        }
        [s0, s1, s2, s3]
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
        assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        let (cy, ry) = y.as_chunks_mut::<8>();
        let (c0, t0) = r0.as_chunks::<8>();
        let (c1, t1) = r1.as_chunks::<8>();
        let (c2, t2) = r2.as_chunks::<8>();
        let (c3, t3) = r3.as_chunks::<8>();
        for ((((yc, x0), x1), x2), x3) in cy.iter_mut().zip(c0).zip(c1).zip(c2).zip(c3) {
            for k in 0..8 {
                let mut yk = yc[k];
                yk = a[0].mul_add(x0[k], yk);
                yk = a[1].mul_add(x1[k], yk);
                yk = a[2].mul_add(x2[k], yk);
                yk = a[3].mul_add(x3[k], yk);
                yc[k] = yk;
            }
        }
        for ((((yk, &x0), &x1), &x2), &x3) in ry.iter_mut().zip(t0).zip(t1).zip(t2).zip(t3) {
            let mut v = *yk;
            v = a[0].mul_add(x0, v);
            v = a[1].mul_add(x1, v);
            v = a[2].mul_add(x2, v);
            v = a[3].mul_add(x3, v);
            *yk = v;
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
        let len = rots.len();
        let mut t = 0;
        while t < len {
            let (mut i1, mut i2, mut c, mut s) = rots[t];
            assert!(
                i1 != i2,
                "Givens rotation indices ({i1}, {i2}) must be distinct"
            );
            let mut a = strip[i1 as usize];
            loop {
                let b = strip[i2 as usize];
                let neg_s = Self::zero() - s;
                let mut out1 = [Self::zero(); 8];
                let mut next_a = [Self::zero(); 8];
                for k in 0..8 {
                    out1[k] = s.mul_add(b[k], c * a[k]);
                    next_a[k] = neg_s.mul_add(a[k], c * b[k]);
                }
                strip[i1 as usize] = out1;
                a = next_a;
                t += 1;
                if t < len {
                    let next = rots[t];
                    if next.0 == i2 && next.1 != i2 {
                        i1 = i2;
                        i2 = next.1;
                        c = next.2;
                        s = next.3;
                        continue;
                    }
                }
                strip[i2 as usize] = a;
                break;
            }
        }
    }

    /// Specialized 4×4 row-major matrix multiplication `lhs * rhs` (length-16 arrays)
    /// using 4-way FMA chains (16 SIMD instructions total across 4 independent rows).
    #[inline(always)]
    #[allow(clippy::inline_always)]
    #[must_use]
    fn matmul_4x4_flat(lhs: &[Self; 16], rhs: &[Self; 16]) -> [Self; 16] {
        let mut out = [Self::zero(); 16];
        let b0 = [rhs[0], rhs[1], rhs[2], rhs[3]];
        let b1 = [rhs[4], rhs[5], rhs[6], rhs[7]];
        let b2 = [rhs[8], rhs[9], rhs[10], rhs[11]];
        let b3 = [rhs[12], rhs[13], rhs[14], rhs[15]];
        for i in 0..4 {
            let a0 = lhs[i * 4];
            let a1 = lhs[i * 4 + 1];
            let a2 = lhs[i * 4 + 2];
            let a3 = lhs[i * 4 + 3];
            for j in 0..4 {
                out[i * 4 + j] =
                    a3.mul_add(b3[j], a2.mul_add(b2[j], a1.mul_add(b1[j], a0 * b0[j])));
            }
        }
        out
    }

    /// Computes `dst[r] = dot(mat[r * cols .. (r + 1) * cols], x)` for `r in 0..dst.len()`.
    #[doc(hidden)]
    #[inline]
    fn matvec_row_slab(mat: &[Self], cols: usize, x: &[Self], dst: &mut [Self]) {
        let rows = dst.len();
        assert_eq!(x.len(), cols);
        assert!(mat.len() >= rows * cols);
        let mut local = 0usize;
        while local + 4 <= rows {
            let base = local * cols;
            let dots = Self::dot4_contiguous(
                &mat[base..base + cols],
                &mat[base + cols..base + 2 * cols],
                &mat[base + 2 * cols..base + 3 * cols],
                &mat[base + 3 * cols..base + 4 * cols],
                x,
            );
            dst[local] = dots[0];
            dst[local + 1] = dots[1];
            dst[local + 2] = dots[2];
            dst[local + 3] = dots[3];
            local += 4;
        }
        while local < rows {
            let base = local * cols;
            dst[local] = Self::dot_contiguous(&mat[base..base + cols], x);
            local += 1;
        }
    }

    /// Computes `sum_i a[i] * a[i]` for a contiguous slice.
    #[doc(hidden)]
    #[inline]
    fn sum_sq_contiguous(a: &[Self]) -> Self {
        Self::dot_contiguous(a, a)
    }

    /// Returns `true` when single-threaded [`Self::vecmat_row_slab`] uses a hardware
    /// coprocessor fast path (e.g., Apple AMX `VECFP` broadcast) that outperforms multi-threading.
    #[doc(hidden)]
    #[inline]
    #[must_use]
    fn vecmat_single_threaded_fast(_rows: usize, _cols: usize) -> bool {
        false
    }

    /// Computes `dst[0..cols] += sum_{r=0..x.len()} x[r] * mat[r * cols .. (r + 1) * cols]`
    /// (or overwrites `dst` when `accumulate` is `false`).
    #[doc(hidden)]
    #[inline]
    fn vecmat_row_slab(x: &[Self], mat: &[Self], cols: usize, dst: &mut [Self], accumulate: bool) {
        let rows = x.len();
        assert_eq!(dst.len(), cols);
        assert!(mat.len() >= rows * cols);
        if !accumulate {
            dst.fill(Self::zero());
        }
        let mut row = 0usize;
        while row + 4 <= rows {
            let r0 = row * cols;
            let r1 = (row + 1) * cols;
            let r2 = (row + 2) * cols;
            let r3 = (row + 3) * cols;
            Self::axpy4_contiguous(
                [x[row], x[row + 1], x[row + 2], x[row + 3]],
                &mat[r0..r0 + cols],
                &mat[r1..r1 + cols],
                &mat[r2..r2 + cols],
                &mat[r3..r3 + cols],
                dst,
            );
            row += 4;
        }
        while row < rows {
            let xr = x[row];
            if !xr.is_zero() {
                let row_off = row * cols;
                Self::axpy_contiguous(xr, &mat[row_off..row_off + cols], dst);
            }
            row += 1;
        }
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
        let tile = MicroTileMut::from_strided_slice(c, mr_eff, nr_eff, c_row_stride, c_col_stride);
        Self::complex_gemm_microkernel_tile(kc, alpha, a_packed, b_packed, beta, tile);
    }

    /// Safe 2D strided-tile GEMM micro-kernel hook for `Complex<Self>`.
    #[doc(hidden)]
    #[inline]
    fn complex_gemm_microkernel_tile(
        kc: usize,
        alpha: Complex<Self>,
        a_packed: &[Complex<Self>],
        b_packed: &[Complex<Self>],
        beta: Complex<Self>,
        mut c: MicroTileMut<'_, Complex<Self>>,
    ) {
        let mr = Self::COMPLEX_GEMM_MR;
        let nr = Self::COMPLEX_GEMM_NR;
        let mr_eff = c.rows();
        let nr_eff = c.cols();
        assert!(mr_eff <= mr && nr_eff <= nr);
        assert_packed_len(a_packed.len(), kc, mr);
        assert_packed_len(b_packed.len(), kc, nr);

        let mut acc = [[Complex::new(Self::zero(), Self::zero()); 4]; 4];
        for p in 0..kc {
            let a_row = &a_packed[p * mr..p * mr + mr_eff];
            let b_row = &b_packed[p * nr..p * nr + nr_eff];
            for (acc_row, &ai) in acc.iter_mut().take(mr_eff).zip(a_row) {
                for (acc_cell, &bj) in acc_row.iter_mut().take(nr_eff).zip(b_row) {
                    acc_cell.re += ai.re * bj.re - ai.im * bj.im;
                    acc_cell.im += ai.re * bj.im + ai.im * bj.re;
                }
            }
        }
        let beta_zero = beta.re.is_zero() && beta.im.is_zero();
        for (i, acc_row) in acc.iter().take(mr_eff).enumerate() {
            for (j, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
                let prod = Complex::new(
                    alpha.re * acc_cell.re - alpha.im * acc_cell.im,
                    alpha.re * acc_cell.im + alpha.im * acc_cell.re,
                );
                let cell = c.get_mut(i, j);
                if beta_zero {
                    *cell = prod;
                } else {
                    let cur = *cell;
                    *cell = Complex::new(
                        beta.re * cur.re - beta.im * cur.im + prod.re,
                        beta.re * cur.im + beta.im * cur.re + prod.im,
                    );
                }
            }
        }
    }
}

/// Asserts that a packed GEMM panel of `len` elements holds at least `kc * width`
/// elements, rejecting `kc * width` overflow (which would otherwise wrap to a small
/// value in release builds and let micro-kernels read out of bounds).
#[inline]
#[track_caller]
pub(crate) fn assert_packed_len(len: usize, kc: usize, width: usize) {
    assert!(
        kc.checked_mul(width).is_some_and(|need| len >= need),
        "packed GEMM panel too short for kc = {kc}, width = {width}"
    );
}

/// Transposes `rows.len()` source slices (each `>= kc` long) into `dst` as `kc`
/// consecutive groups: `dst[p * rows.len() + r] = rows[r][p]`.
///
/// Common panel widths are dispatched to a const-generic 2-column kernel that LLVM
/// lowers to paired loads/stores with no bounds checks in the loop.
#[inline]
pub(crate) fn pack_rows_transposed<T: Copy>(rows: &[&[T]], kc: usize, dst: &mut [T]) {
    match rows.len() {
        0 => {}
        4 => pack_rows_transposed_n::<T, 4>(rows, kc, dst),
        6 => pack_rows_transposed_n::<T, 6>(rows, kc, dst),
        8 => pack_rows_transposed_n::<T, 8>(rows, kc, dst),
        12 => pack_rows_transposed_n::<T, 12>(rows, kc, dst),
        16 => pack_rows_transposed_n::<T, 16>(rows, kc, dst),
        n => {
            let total = kc.checked_mul(n).expect("pack size overflow");
            assert!(dst.len() >= total, "pack destination too short");
            let rows: Vec<&[T]> = rows.iter().map(|r| &r[..kc]).collect();
            for (p, out) in dst[..total].chunks_exact_mut(n).enumerate() {
                for (o, row) in out.iter_mut().zip(&rows) {
                    *o = row[p];
                }
            }
        }
    }
}

#[inline]
fn pack_rows_transposed_n<T: Copy, const N: usize>(rows: &[&[T]], kc: usize, dst: &mut [T]) {
    assert_eq!(rows.len(), N);
    let total = kc.checked_mul(N).expect("pack size overflow");
    assert!(dst.len() >= total, "pack destination too short");
    let rows: [&[T]; N] = std::array::from_fn(|r| &rows[r][..kc]);
    let n_pairs = kc / 2;
    let pairs: [&[[T; 2]]; N] = std::array::from_fn(|r| &rows[r].as_chunks::<2>().0[..n_pairs]);
    let (body, tail) = dst[..total].split_at_mut(n_pairs * 2 * N);
    for (i, out) in body.chunks_exact_mut(2 * N).enumerate() {
        let (lo, hi) = out.split_at_mut(N);
        for r in 0..N {
            let [x0, x1] = pairs[r][i];
            lo[r] = x0;
            hi[r] = x1;
        }
    }
    if kc % 2 == 1 {
        for (o, row) in tail.iter_mut().zip(&rows) {
            *o = row[kc - 1];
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
    /// Simultaneously computes `(sin(self), cos(self))` in radians.
    #[inline]
    #[must_use]
    fn sin_cos(self) -> (Self, Self) {
        (self.sin(), self.cos())
    }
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
    fn sin_cos(self) -> (Self, Self) {
        f32::sin_cos(self)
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
    fn sin_cos(self) -> (Self, Self) {
        f64::sin_cos(self)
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

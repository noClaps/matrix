//! Architecture-specialized SIMD micro-kernels and dot products for primitive types.
//!
//! Only kernels empirically verified to outperform safe Rust are implemented with
//! `unsafe` SIMD intrinsics (GEMM micro-kernels for `f32`, `f64`, `i32`, and `dot`
//! products for `f32`, `f64`). Elementwise ops (`add`, `sub`, `mul`, `scale`, `axpy`)
//! use safe Rust defaults where LLVM auto-vectorization matches or beats intrinsics.

use crate::complex::Complex;
use crate::traits::Ring;

// ============================================================================
// Portable Safe Micro-Kernel Fallbacks (used on non-NEON / non-AVX2 targets)
// ============================================================================

#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn micro_f32_scalar_8x12(
    kc: usize,
    alpha: f32,
    a_packed: &[f32],
    b_packed: &[f32],
    beta: f32,
    out: &mut [f32],
    c_row_stride: usize,
    c_col_stride: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0.0f32; 12]; 8];
    let (a_chunks, _) = a_packed[..kc * 8].as_chunks::<8>();
    let (b_chunks, _) = b_packed[..kc * 12].as_chunks::<12>();
    for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
        for (acc_row, &ar) in acc.iter_mut().zip(ap) {
            for (acc_cell, &bv) in acc_row.iter_mut().zip(bp) {
                *acc_cell = ar.mul_add(bv, *acc_cell);
            }
        }
    }
    let beta_zero = beta.is_zero();
    for (r, acc_row) in acc.iter().take(mr_eff).enumerate() {
        let row_off = r * c_row_stride;
        for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
            let idx = row_off + col * c_col_stride;
            let prod = alpha * acc_cell;
            out[idx] = if beta_zero {
                prod
            } else {
                beta.mul_add(out[idx], prod)
            };
        }
    }
}

#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn micro_f64_scalar_8x6(
    kc: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed: &[f64],
    beta: f64,
    out: &mut [f64],
    c_row_stride: usize,
    c_col_stride: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0.0f64; 6]; 8];
    let (a_chunks, _) = a_packed[..kc * 8].as_chunks::<8>();
    let (b_chunks, _) = b_packed[..kc * 6].as_chunks::<6>();
    for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
        for (acc_row, &ar) in acc.iter_mut().zip(ap) {
            for (acc_cell, &bv) in acc_row.iter_mut().zip(bp) {
                *acc_cell = ar.mul_add(bv, *acc_cell);
            }
        }
    }
    let beta_zero = beta.is_zero();
    for (r, acc_row) in acc.iter().take(mr_eff).enumerate() {
        let row_off = r * c_row_stride;
        for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
            let idx = row_off + col * c_col_stride;
            let prod = alpha * acc_cell;
            out[idx] = if beta_zero {
                prod
            } else {
                beta.mul_add(out[idx], prod)
            };
        }
    }
}

#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn micro_i32_scalar_8x8(
    kc: usize,
    alpha: i32,
    a_packed: &[i32],
    b_packed: &[i32],
    beta: i32,
    out: &mut [i32],
    c_row_stride: usize,
    c_col_stride: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0i32; 8]; 8];
    let (a_chunks, _) = a_packed[..kc * 8].as_chunks::<8>();
    let (b_chunks, _) = b_packed[..kc * 8].as_chunks::<8>();
    for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
        for (acc_row, &ar) in acc.iter_mut().zip(ap) {
            for (acc_cell, &bv) in acc_row.iter_mut().zip(bp) {
                *acc_cell = acc_cell.wrapping_add(ar.wrapping_mul(bv));
            }
        }
    }
    for (r, acc_row) in acc.iter().take(mr_eff).enumerate() {
        let row_off = r * c_row_stride;
        for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
            let idx = row_off + col * c_col_stride;
            let prod = alpha.wrapping_mul(acc_cell);
            out[idx] = if beta == 0 {
                prod
            } else {
                beta.wrapping_mul(out[idx]).wrapping_add(prod)
            };
        }
    }
}

// ============================================================================
// AArch64 NEON Micro-Kernels & Dot Products
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[allow(clippy::inline_always)]
mod neon {
    use std::arch::aarch64::{
        float64x2x2_t, vaddq_f32, vaddq_f64, vaddq_s32, vaddvq_f32, vaddvq_f64, vcombine_f32,
        vcombine_s32, vdupq_n_f32, vdupq_n_f64, vdupq_n_s32, vfmaq_f32, vfmaq_f64, vfmaq_laneq_f32,
        vfmaq_laneq_f64, vfmsq_f64, vfmsq_laneq_f64, vget_high_f32, vget_high_s32, vget_low_f32,
        vget_low_s32, vld1q_f32, vld1q_f64, vld1q_s32, vld2q_f64, vmlaq_laneq_s32, vmlaq_s32,
        vmulq_f32, vmulq_f64, vmulq_laneq_f32, vmulq_laneq_f64, vmulq_s32, vst1q_f32, vst1q_f64,
        vst1q_s32, vst2q_f64, vtrn1q_f32, vtrn1q_f64, vtrn1q_s32, vtrn2q_f32, vtrn2q_f64,
        vtrn2q_s32,
    };

    use crate::complex::Complex;

    /// Pairwise-tree NEON 4×4 `f32` matmul: `(a0*b0 + a1*b1) + (a2*b2 + a3*b3)` reduces
    /// critical-path latency from 15-16 cycles down to 10 cycles (mul + fma + add).
    #[inline(always)]
    pub fn matmul_4x4_f32(lhs: &[f32; 16], rhs: &[f32; 16]) -> [f32; 16] {
        unsafe {
            let lp = lhs.as_ptr();
            let rp = rhs.as_ptr();

            let b0 = vld1q_f32(rp);
            let b1 = vld1q_f32(rp.add(4));
            let b2 = vld1q_f32(rp.add(8));
            let b3 = vld1q_f32(rp.add(12));

            let a0 = vld1q_f32(lp);
            let a1 = vld1q_f32(lp.add(4));
            let a2 = vld1q_f32(lp.add(8));
            let a3 = vld1q_f32(lp.add(12));

            let r0 = vaddq_f32(
                vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a0), b1, a0),
                vfmaq_laneq_f32::<3>(vmulq_laneq_f32::<2>(b2, a0), b3, a0),
            );
            let r1 = vaddq_f32(
                vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a1), b1, a1),
                vfmaq_laneq_f32::<3>(vmulq_laneq_f32::<2>(b2, a1), b3, a1),
            );
            let r2 = vaddq_f32(
                vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a2), b1, a2),
                vfmaq_laneq_f32::<3>(vmulq_laneq_f32::<2>(b2, a2), b3, a2),
            );
            let r3 = vaddq_f32(
                vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a3), b1, a3),
                vfmaq_laneq_f32::<3>(vmulq_laneq_f32::<2>(b2, a3), b3, a3),
            );

            let mut out = std::mem::MaybeUninit::<[f32; 16]>::uninit();
            let op = out.as_mut_ptr().cast::<f32>();
            vst1q_f32(op, r0);
            vst1q_f32(op.add(4), r1);
            vst1q_f32(op.add(8), r2);
            vst1q_f32(op.add(12), r3);
            out.assume_init()
        }
    }

    /// Pairwise-tree NEON 4×4 `f64` matmul: `(a0*b0 + a1*b1) + (a2*b2 + a3*b3)`,
    /// unrolled row-by-row to stay within caller-saved NEON registers (<= 14 regs).
    #[inline(always)]
    pub fn matmul_4x4_f64(lhs: &[f64; 16], rhs: &[f64; 16]) -> [f64; 16] {
        unsafe {
            let lp = lhs.as_ptr();
            let rp = rhs.as_ptr();

            let b00 = vld1q_f64(rp);
            let b01 = vld1q_f64(rp.add(2));
            let b10 = vld1q_f64(rp.add(4));
            let b11 = vld1q_f64(rp.add(6));
            let b20 = vld1q_f64(rp.add(8));
            let b21 = vld1q_f64(rp.add(10));
            let b30 = vld1q_f64(rp.add(12));
            let b31 = vld1q_f64(rp.add(14));

            let mut out = std::mem::MaybeUninit::<[f64; 16]>::uninit();
            let op = out.as_mut_ptr().cast::<f64>();

            macro_rules! row4x4_f64 {
                ($off:expr) => {{
                    let a_lo = vld1q_f64(lp.add($off));
                    let a_hi = vld1q_f64(lp.add($off + 2));
                    let c0 = vaddq_f64(
                        vfmaq_laneq_f64::<1>(vmulq_laneq_f64::<0>(b00, a_lo), b10, a_lo),
                        vfmaq_laneq_f64::<1>(vmulq_laneq_f64::<0>(b20, a_hi), b30, a_hi),
                    );
                    let c1 = vaddq_f64(
                        vfmaq_laneq_f64::<1>(vmulq_laneq_f64::<0>(b01, a_lo), b11, a_lo),
                        vfmaq_laneq_f64::<1>(vmulq_laneq_f64::<0>(b21, a_hi), b31, a_hi),
                    );
                    vst1q_f64(op.add($off), c0);
                    vst1q_f64(op.add($off + 2), c1);
                }};
            }

            row4x4_f64!(0);
            row4x4_f64!(4);
            row4x4_f64!(8);
            row4x4_f64!(12);
            out.assume_init()
        }
    }

    /// NEON 4×4 f32 matrix transpose storing into `dst` with row stride `dst_stride`.
    #[inline(always)]
    unsafe fn transpose_4x4_f32(
        r0: *const f32,
        r1: *const f32,
        r2: *const f32,
        r3: *const f32,
        dst: *mut f32,
        dst_stride: usize,
    ) {
        unsafe {
            let v0 = vld1q_f32(r0);
            let v1 = vld1q_f32(r1);
            let v2 = vld1q_f32(r2);
            let v3 = vld1q_f32(r3);

            let t0 = vtrn1q_f32(v0, v1);
            let t1 = vtrn2q_f32(v0, v1);
            let t2 = vtrn1q_f32(v2, v3);
            let t3 = vtrn2q_f32(v2, v3);

            let c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
            let c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
            let c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
            let c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));

            vst1q_f32(dst, c0);
            vst1q_f32(dst.add(dst_stride), c1);
            vst1q_f32(dst.add(2 * dst_stride), c2);
            vst1q_f32(dst.add(3 * dst_stride), c3);
        }
    }

    #[inline]
    pub unsafe fn pack_a_8_row_major_f32(
        kc: usize,
        src: *const f32,
        row_stride: usize,
        dst: *mut f32,
    ) {
        unsafe {
            let r0 = src;
            let r1 = src.add(row_stride);
            let r2 = src.add(2 * row_stride);
            let r3 = src.add(3 * row_stride);
            let r4 = src.add(4 * row_stride);
            let r5 = src.add(5 * row_stride);
            let r6 = src.add(6 * row_stride);
            let r7 = src.add(7 * row_stride);

            let mut p = 0;
            let mut d = dst;
            while p + 4 <= kc {
                transpose_4x4_f32(r0.add(p), r1.add(p), r2.add(p), r3.add(p), d, 8);
                transpose_4x4_f32(r4.add(p), r5.add(p), r6.add(p), r7.add(p), d.add(4), 8);
                d = d.add(32);
                p += 4;
            }
            while p < kc {
                *d = *r0.add(p);
                *d.add(1) = *r1.add(p);
                *d.add(2) = *r2.add(p);
                *d.add(3) = *r3.add(p);
                *d.add(4) = *r4.add(p);
                *d.add(5) = *r5.add(p);
                *d.add(6) = *r6.add(p);
                *d.add(7) = *r7.add(p);
                d = d.add(8);
                p += 1;
            }
        }
    }

    #[inline]
    pub unsafe fn pack_b_12_col_major_f32(
        kc: usize,
        src: *const f32,
        col_stride: usize,
        dst: *mut f32,
    ) {
        unsafe {
            let mut p = 0;
            let mut d = dst;
            while p + 4 <= kc {
                transpose_4x4_f32(
                    src.add(p),
                    src.add(col_stride + p),
                    src.add(2 * col_stride + p),
                    src.add(3 * col_stride + p),
                    d,
                    12,
                );
                transpose_4x4_f32(
                    src.add(4 * col_stride + p),
                    src.add(5 * col_stride + p),
                    src.add(6 * col_stride + p),
                    src.add(7 * col_stride + p),
                    d.add(4),
                    12,
                );
                transpose_4x4_f32(
                    src.add(8 * col_stride + p),
                    src.add(9 * col_stride + p),
                    src.add(10 * col_stride + p),
                    src.add(11 * col_stride + p),
                    d.add(8),
                    12,
                );
                d = d.add(48);
                p += 4;
            }
            while p < kc {
                let row_ptr = src.add(p);
                for c in 0..12 {
                    *d.add(c) = *row_ptr.add(c * col_stride);
                }
                d = d.add(12);
                p += 1;
            }
        }
    }

    #[inline]
    pub unsafe fn pack_a_8_row_major_f64(
        kc: usize,
        src: *const f64,
        row_stride: usize,
        dst: *mut f64,
    ) {
        unsafe {
            let r0 = src;
            let r1 = src.add(row_stride);
            let r2 = src.add(2 * row_stride);
            let r3 = src.add(3 * row_stride);
            let r4 = src.add(4 * row_stride);
            let r5 = src.add(5 * row_stride);
            let r6 = src.add(6 * row_stride);
            let r7 = src.add(7 * row_stride);

            let mut p = 0;
            let mut d = dst;
            while p + 2 <= kc {
                let a0 = vld1q_f64(r0.add(p));
                let a1 = vld1q_f64(r1.add(p));
                let a2 = vld1q_f64(r2.add(p));
                let a3 = vld1q_f64(r3.add(p));
                let a4 = vld1q_f64(r4.add(p));
                let a5 = vld1q_f64(r5.add(p));
                let a6 = vld1q_f64(r6.add(p));
                let a7 = vld1q_f64(r7.add(p));

                vst1q_f64(d, vtrn1q_f64(a0, a1));
                vst1q_f64(d.add(2), vtrn1q_f64(a2, a3));
                vst1q_f64(d.add(4), vtrn1q_f64(a4, a5));
                vst1q_f64(d.add(6), vtrn1q_f64(a6, a7));

                vst1q_f64(d.add(8), vtrn2q_f64(a0, a1));
                vst1q_f64(d.add(10), vtrn2q_f64(a2, a3));
                vst1q_f64(d.add(12), vtrn2q_f64(a4, a5));
                vst1q_f64(d.add(14), vtrn2q_f64(a6, a7));

                d = d.add(16);
                p += 2;
            }
            if p < kc {
                *d = *r0.add(p);
                *d.add(1) = *r1.add(p);
                *d.add(2) = *r2.add(p);
                *d.add(3) = *r3.add(p);
                *d.add(4) = *r4.add(p);
                *d.add(5) = *r5.add(p);
                *d.add(6) = *r6.add(p);
                *d.add(7) = *r7.add(p);
            }
        }
    }

    #[inline]
    pub unsafe fn unpack_8_row_major_f64(
        cols: usize,
        src: *const f64,
        dst: *mut f64,
        row_stride: usize,
    ) {
        unsafe {
            let r0 = dst;
            let r1 = dst.add(row_stride);
            let r2 = dst.add(2 * row_stride);
            let r3 = dst.add(3 * row_stride);
            let r4 = dst.add(4 * row_stride);
            let r5 = dst.add(5 * row_stride);
            let r6 = dst.add(6 * row_stride);
            let r7 = dst.add(7 * row_stride);

            let mut c = 0;
            let mut s = src;
            while c + 2 <= cols {
                let s00 = vld1q_f64(s);
                let s01 = vld1q_f64(s.add(2));
                let s02 = vld1q_f64(s.add(4));
                let s03 = vld1q_f64(s.add(6));

                let s10 = vld1q_f64(s.add(8));
                let s11 = vld1q_f64(s.add(10));
                let s12 = vld1q_f64(s.add(12));
                let s13 = vld1q_f64(s.add(14));

                vst1q_f64(r0.add(c), vtrn1q_f64(s00, s10));
                vst1q_f64(r1.add(c), vtrn2q_f64(s00, s10));
                vst1q_f64(r2.add(c), vtrn1q_f64(s01, s11));
                vst1q_f64(r3.add(c), vtrn2q_f64(s01, s11));
                vst1q_f64(r4.add(c), vtrn1q_f64(s02, s12));
                vst1q_f64(r5.add(c), vtrn2q_f64(s02, s12));
                vst1q_f64(r6.add(c), vtrn1q_f64(s03, s13));
                vst1q_f64(r7.add(c), vtrn2q_f64(s03, s13));

                s = s.add(16);
                c += 2;
            }
            if c < cols {
                *r0.add(c) = *s;
                *r1.add(c) = *s.add(1);
                *r2.add(c) = *s.add(2);
                *r3.add(c) = *s.add(3);
                *r4.add(c) = *s.add(4);
                *r5.add(c) = *s.add(5);
                *r6.add(c) = *s.add(6);
                *r7.add(c) = *s.add(7);
            }
        }
    }

    #[inline]
    pub unsafe fn pack_b_6_col_major_f64(
        kc: usize,
        src: *const f64,
        col_stride: usize,
        dst: *mut f64,
    ) {
        unsafe {
            let c0 = src;
            let c1 = src.add(col_stride);
            let c2 = src.add(2 * col_stride);
            let c3 = src.add(3 * col_stride);
            let c4 = src.add(4 * col_stride);
            let c5 = src.add(5 * col_stride);

            let mut p = 0;
            let mut d = dst;
            while p + 2 <= kc {
                let b0 = vld1q_f64(c0.add(p));
                let b1 = vld1q_f64(c1.add(p));
                let b2 = vld1q_f64(c2.add(p));
                let b3 = vld1q_f64(c3.add(p));
                let b4 = vld1q_f64(c4.add(p));
                let b5 = vld1q_f64(c5.add(p));

                vst1q_f64(d, vtrn1q_f64(b0, b1));
                vst1q_f64(d.add(2), vtrn1q_f64(b2, b3));
                vst1q_f64(d.add(4), vtrn1q_f64(b4, b5));

                vst1q_f64(d.add(6), vtrn2q_f64(b0, b1));
                vst1q_f64(d.add(8), vtrn2q_f64(b2, b3));
                vst1q_f64(d.add(10), vtrn2q_f64(b4, b5));

                d = d.add(12);
                p += 2;
            }
            if p < kc {
                *d = *c0.add(p);
                *d.add(1) = *c1.add(p);
                *d.add(2) = *c2.add(p);
                *d.add(3) = *c3.add(p);
                *d.add(4) = *c4.add(p);
                *d.add(5) = *c5.add(p);
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub fn micro_f32_8x12(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        out: &mut [f32],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert!(a_packed.len() >= kc * 8 && b_packed.len() >= kc * 12);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < out.len());
        }

        unsafe {
            let zero = vdupq_n_f32(0.0);
            let (mut c00, mut c01, mut c02) = (zero, zero, zero);
            let (mut c10, mut c11, mut c12) = (zero, zero, zero);
            let (mut c20, mut c21, mut c22) = (zero, zero, zero);
            let (mut c30, mut c31, mut c32) = (zero, zero, zero);
            let (mut c40, mut c41, mut c42) = (zero, zero, zero);
            let (mut c50, mut c51, mut c52) = (zero, zero, zero);
            let (mut c60, mut c61, mut c62) = (zero, zero, zero);
            let (mut c70, mut c71, mut c72) = (zero, zero, zero);

            let mut ap = a_packed.as_ptr();
            let mut bp = b_packed.as_ptr();

            macro_rules! step_f32 {
                ($ao:expr, $bo:expr) => {
                    let a0 = vld1q_f32(ap.add($ao));
                    let a1 = vld1q_f32(ap.add($ao + 4));
                    let b0 = vld1q_f32(bp.add($bo));
                    let b1 = vld1q_f32(bp.add($bo + 4));
                    let b2 = vld1q_f32(bp.add($bo + 8));

                    c00 = vfmaq_laneq_f32::<0>(c00, b0, a0);
                    c01 = vfmaq_laneq_f32::<0>(c01, b1, a0);
                    c02 = vfmaq_laneq_f32::<0>(c02, b2, a0);

                    c10 = vfmaq_laneq_f32::<1>(c10, b0, a0);
                    c11 = vfmaq_laneq_f32::<1>(c11, b1, a0);
                    c12 = vfmaq_laneq_f32::<1>(c12, b2, a0);

                    c20 = vfmaq_laneq_f32::<2>(c20, b0, a0);
                    c21 = vfmaq_laneq_f32::<2>(c21, b1, a0);
                    c22 = vfmaq_laneq_f32::<2>(c22, b2, a0);

                    c30 = vfmaq_laneq_f32::<3>(c30, b0, a0);
                    c31 = vfmaq_laneq_f32::<3>(c31, b1, a0);
                    c32 = vfmaq_laneq_f32::<3>(c32, b2, a0);

                    c40 = vfmaq_laneq_f32::<0>(c40, b0, a1);
                    c41 = vfmaq_laneq_f32::<0>(c41, b1, a1);
                    c42 = vfmaq_laneq_f32::<0>(c42, b2, a1);

                    c50 = vfmaq_laneq_f32::<1>(c50, b0, a1);
                    c51 = vfmaq_laneq_f32::<1>(c51, b1, a1);
                    c52 = vfmaq_laneq_f32::<1>(c52, b2, a1);

                    c60 = vfmaq_laneq_f32::<2>(c60, b0, a1);
                    c61 = vfmaq_laneq_f32::<2>(c61, b1, a1);
                    c62 = vfmaq_laneq_f32::<2>(c62, b2, a1);

                    c70 = vfmaq_laneq_f32::<3>(c70, b0, a1);
                    c71 = vfmaq_laneq_f32::<3>(c71, b1, a1);
                    c72 = vfmaq_laneq_f32::<3>(c72, b2, a1);
                };
            }

            let mut k = 0;
            while k + 4 <= kc {
                step_f32!(0, 0);
                step_f32!(8, 12);
                step_f32!(16, 24);
                step_f32!(24, 36);
                ap = ap.add(32);
                bp = bp.add(48);
                k += 4;
            }
            while k < kc {
                step_f32!(0, 0);
                ap = ap.add(8);
                bp = bp.add(12);
                k += 1;
            }

            if alpha != 1.0 {
                let va = vdupq_n_f32(alpha);
                macro_rules! scale_row_f32 {
                    ($r0:ident, $r1:ident, $r2:ident) => {
                        $r0 = vmulq_f32($r0, va);
                        $r1 = vmulq_f32($r1, va);
                        $r2 = vmulq_f32($r2, va);
                    };
                }
                scale_row_f32!(c00, c01, c02);
                scale_row_f32!(c10, c11, c12);
                scale_row_f32!(c20, c21, c22);
                scale_row_f32!(c30, c31, c32);
                scale_row_f32!(c40, c41, c42);
                scale_row_f32!(c50, c51, c52);
                scale_row_f32!(c60, c61, c62);
                scale_row_f32!(c70, c71, c72);
            }

            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 8 && nr_eff == 12 {
                if beta == 0.0 {
                    macro_rules! store_z {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_f32($dst, $r0);
                            vst1q_f32($dst.add(4), $r1);
                            vst1q_f32($dst.add(8), $r2);
                        };
                    }
                    let mut dst = cp;
                    store_z!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c70, c71, c72);
                } else if beta == 1.0 {
                    macro_rules! store_add {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_f32($dst, vaddq_f32(vld1q_f32($dst), $r0));
                            vst1q_f32($dst.add(4), vaddq_f32(vld1q_f32($dst.add(4)), $r1));
                            vst1q_f32($dst.add(8), vaddq_f32(vld1q_f32($dst.add(8)), $r2));
                        };
                    }
                    let mut dst = cp;
                    store_add!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c70, c71, c72);
                } else {
                    let vb = vdupq_n_f32(beta);
                    macro_rules! store_fma {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_f32($dst, vfmaq_f32($r0, vld1q_f32($dst), vb));
                            vst1q_f32($dst.add(4), vfmaq_f32($r1, vld1q_f32($dst.add(4)), vb));
                            vst1q_f32($dst.add(8), vfmaq_f32($r2, vld1q_f32($dst.add(8)), vb));
                        };
                    }
                    let mut dst = cp;
                    store_fma!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c70, c71, c72);
                }
            } else {
                let rows = [
                    (c00, c01, c02),
                    (c10, c11, c12),
                    (c20, c21, c22),
                    (c30, c31, c32),
                    (c40, c41, c42),
                    (c50, c51, c52),
                    (c60, c61, c62),
                    (c70, c71, c72),
                ];
                let mut tmp = [0.0f32; 12];
                for (r, row) in rows.iter().take(mr_eff).enumerate() {
                    vst1q_f32(tmp.as_mut_ptr(), row.0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), row.1);
                    vst1q_f32(tmp.as_mut_ptr().add(8), row.2);
                    let row_ptr = cp.add(r * c_row_stride);
                    if beta == 0.0 {
                        for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                            *row_ptr.add(col * c_col_stride) = val;
                        }
                    } else if beta == 1.0 {
                        for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                            let ptr = row_ptr.add(col * c_col_stride);
                            *ptr += val;
                        }
                    } else {
                        for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                            let ptr = row_ptr.add(col * c_col_stride);
                            *ptr = beta.mul_add(*ptr, val);
                        }
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub fn micro_f64_8x6(
        kc: usize,
        alpha: f64,
        a_packed: &[f64],
        b_packed: &[f64],
        beta: f64,
        out: &mut [f64],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 6);
        assert!(a_packed.len() >= kc * 8 && b_packed.len() >= kc * 6);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < out.len());
        }

        unsafe {
            let zero = vdupq_n_f64(0.0);
            let (mut c00, mut c01, mut c02) = (zero, zero, zero);
            let (mut c10, mut c11, mut c12) = (zero, zero, zero);
            let (mut c20, mut c21, mut c22) = (zero, zero, zero);
            let (mut c30, mut c31, mut c32) = (zero, zero, zero);
            let (mut c40, mut c41, mut c42) = (zero, zero, zero);
            let (mut c50, mut c51, mut c52) = (zero, zero, zero);
            let (mut c60, mut c61, mut c62) = (zero, zero, zero);
            let (mut c70, mut c71, mut c72) = (zero, zero, zero);

            let mut ap = a_packed.as_ptr();
            let mut bp = b_packed.as_ptr();

            macro_rules! step_f64 {
                ($ao:expr, $bo:expr) => {
                    let b0 = vld1q_f64(bp.add($bo));
                    let b1 = vld1q_f64(bp.add($bo + 2));
                    let b2 = vld1q_f64(bp.add($bo + 4));

                    let a0 = vld1q_f64(ap.add($ao));
                    let a1 = vld1q_f64(ap.add($ao + 2));

                    c00 = vfmaq_laneq_f64::<0>(c00, b0, a0);
                    c01 = vfmaq_laneq_f64::<0>(c01, b1, a0);
                    c02 = vfmaq_laneq_f64::<0>(c02, b2, a0);

                    c10 = vfmaq_laneq_f64::<1>(c10, b0, a0);
                    c11 = vfmaq_laneq_f64::<1>(c11, b1, a0);
                    c12 = vfmaq_laneq_f64::<1>(c12, b2, a0);

                    c20 = vfmaq_laneq_f64::<0>(c20, b0, a1);
                    c21 = vfmaq_laneq_f64::<0>(c21, b1, a1);
                    c22 = vfmaq_laneq_f64::<0>(c22, b2, a1);

                    c30 = vfmaq_laneq_f64::<1>(c30, b0, a1);
                    c31 = vfmaq_laneq_f64::<1>(c31, b1, a1);
                    c32 = vfmaq_laneq_f64::<1>(c32, b2, a1);

                    let a2 = vld1q_f64(ap.add($ao + 4));
                    let a3 = vld1q_f64(ap.add($ao + 6));

                    c40 = vfmaq_laneq_f64::<0>(c40, b0, a2);
                    c41 = vfmaq_laneq_f64::<0>(c41, b1, a2);
                    c42 = vfmaq_laneq_f64::<0>(c42, b2, a2);

                    c50 = vfmaq_laneq_f64::<1>(c50, b0, a2);
                    c51 = vfmaq_laneq_f64::<1>(c51, b1, a2);
                    c52 = vfmaq_laneq_f64::<1>(c52, b2, a2);

                    c60 = vfmaq_laneq_f64::<0>(c60, b0, a3);
                    c61 = vfmaq_laneq_f64::<0>(c61, b1, a3);
                    c62 = vfmaq_laneq_f64::<0>(c62, b2, a3);

                    c70 = vfmaq_laneq_f64::<1>(c70, b0, a3);
                    c71 = vfmaq_laneq_f64::<1>(c71, b1, a3);
                    c72 = vfmaq_laneq_f64::<1>(c72, b2, a3);
                };
            }

            let mut k = 0;
            while k + 4 <= kc {
                step_f64!(0, 0);
                step_f64!(8, 6);
                step_f64!(16, 12);
                step_f64!(24, 18);
                ap = ap.add(32);
                bp = bp.add(24);
                k += 4;
            }
            while k < kc {
                step_f64!(0, 0);
                ap = ap.add(8);
                bp = bp.add(6);
                k += 1;
            }

            if alpha != 1.0 {
                let va = vdupq_n_f64(alpha);
                macro_rules! scale_row_f64 {
                    ($r0:ident, $r1:ident, $r2:ident) => {
                        $r0 = vmulq_f64($r0, va);
                        $r1 = vmulq_f64($r1, va);
                        $r2 = vmulq_f64($r2, va);
                    };
                }
                scale_row_f64!(c00, c01, c02);
                scale_row_f64!(c10, c11, c12);
                scale_row_f64!(c20, c21, c22);
                scale_row_f64!(c30, c31, c32);
                scale_row_f64!(c40, c41, c42);
                scale_row_f64!(c50, c51, c52);
                scale_row_f64!(c60, c61, c62);
                scale_row_f64!(c70, c71, c72);
            }

            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 8 && nr_eff == 6 {
                if beta == 0.0 {
                    macro_rules! store_z {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_f64($dst, $r0);
                            vst1q_f64($dst.add(2), $r1);
                            vst1q_f64($dst.add(4), $r2);
                        };
                    }
                    let mut dst = cp;
                    store_z!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c70, c71, c72);
                } else if beta == 1.0 {
                    macro_rules! store_add {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_f64($dst, vaddq_f64(vld1q_f64($dst), $r0));
                            vst1q_f64($dst.add(2), vaddq_f64(vld1q_f64($dst.add(2)), $r1));
                            vst1q_f64($dst.add(4), vaddq_f64(vld1q_f64($dst.add(4)), $r2));
                        };
                    }
                    let mut dst = cp;
                    store_add!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c70, c71, c72);
                } else {
                    let vb = vdupq_n_f64(beta);
                    macro_rules! store_fma {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_f64($dst, vfmaq_f64($r0, vld1q_f64($dst), vb));
                            vst1q_f64($dst.add(2), vfmaq_f64($r1, vld1q_f64($dst.add(2)), vb));
                            vst1q_f64($dst.add(4), vfmaq_f64($r2, vld1q_f64($dst.add(4)), vb));
                        };
                    }
                    let mut dst = cp;
                    store_fma!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_fma!(dst, c70, c71, c72);
                }
            } else {
                let rows = [
                    (c00, c01, c02),
                    (c10, c11, c12),
                    (c20, c21, c22),
                    (c30, c31, c32),
                    (c40, c41, c42),
                    (c50, c51, c52),
                    (c60, c61, c62),
                    (c70, c71, c72),
                ];
                let mut tmp = [0.0f64; 6];
                for (r, row) in rows.iter().take(mr_eff).enumerate() {
                    vst1q_f64(tmp.as_mut_ptr(), row.0);
                    vst1q_f64(tmp.as_mut_ptr().add(2), row.1);
                    vst1q_f64(tmp.as_mut_ptr().add(4), row.2);
                    let row_ptr = cp.add(r * c_row_stride);
                    if beta == 0.0 {
                        for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                            *row_ptr.add(col * c_col_stride) = val;
                        }
                    } else if beta == 1.0 {
                        for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                            let ptr = row_ptr.add(col * c_col_stride);
                            *ptr += val;
                        }
                    } else {
                        for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                            let ptr = row_ptr.add(col * c_col_stride);
                            *ptr = beta.mul_add(*ptr, val);
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn transpose_4x4_s32(
        r0: *const i32,
        r1: *const i32,
        r2: *const i32,
        r3: *const i32,
        dst: *mut i32,
        dst_stride: usize,
    ) {
        unsafe {
            let v0 = vld1q_s32(r0);
            let v1 = vld1q_s32(r1);
            let v2 = vld1q_s32(r2);
            let v3 = vld1q_s32(r3);

            let t0 = vtrn1q_s32(v0, v1);
            let t1 = vtrn2q_s32(v0, v1);
            let t2 = vtrn1q_s32(v2, v3);
            let t3 = vtrn2q_s32(v2, v3);

            let c0 = vcombine_s32(vget_low_s32(t0), vget_low_s32(t2));
            let c1 = vcombine_s32(vget_low_s32(t1), vget_low_s32(t3));
            let c2 = vcombine_s32(vget_high_s32(t0), vget_high_s32(t2));
            let c3 = vcombine_s32(vget_high_s32(t1), vget_high_s32(t3));

            vst1q_s32(dst, c0);
            vst1q_s32(dst.add(dst_stride), c1);
            vst1q_s32(dst.add(2 * dst_stride), c2);
            vst1q_s32(dst.add(3 * dst_stride), c3);
        }
    }

    #[inline]
    pub unsafe fn pack_a_8_row_major_i32(
        kc: usize,
        src: *const i32,
        row_stride: usize,
        dst: *mut i32,
    ) {
        unsafe {
            let r0 = src;
            let r1 = src.add(row_stride);
            let r2 = src.add(2 * row_stride);
            let r3 = src.add(3 * row_stride);
            let r4 = src.add(4 * row_stride);
            let r5 = src.add(5 * row_stride);
            let r6 = src.add(6 * row_stride);
            let r7 = src.add(7 * row_stride);

            let mut p = 0;
            let mut d = dst;
            while p + 4 <= kc {
                transpose_4x4_s32(r0.add(p), r1.add(p), r2.add(p), r3.add(p), d, 8);
                transpose_4x4_s32(r4.add(p), r5.add(p), r6.add(p), r7.add(p), d.add(4), 8);
                d = d.add(32);
                p += 4;
            }
            while p < kc {
                *d = *r0.add(p);
                *d.add(1) = *r1.add(p);
                *d.add(2) = *r2.add(p);
                *d.add(3) = *r3.add(p);
                *d.add(4) = *r4.add(p);
                *d.add(5) = *r5.add(p);
                *d.add(6) = *r6.add(p);
                *d.add(7) = *r7.add(p);
                d = d.add(8);
                p += 1;
            }
        }
    }

    #[inline]
    pub unsafe fn pack_b_12_col_major_i32(
        kc: usize,
        src: *const i32,
        col_stride: usize,
        dst: *mut i32,
    ) {
        unsafe {
            let mut p = 0;
            let mut d = dst;
            while p + 4 <= kc {
                transpose_4x4_s32(
                    src.add(p),
                    src.add(col_stride + p),
                    src.add(2 * col_stride + p),
                    src.add(3 * col_stride + p),
                    d,
                    12,
                );
                transpose_4x4_s32(
                    src.add(4 * col_stride + p),
                    src.add(5 * col_stride + p),
                    src.add(6 * col_stride + p),
                    src.add(7 * col_stride + p),
                    d.add(4),
                    12,
                );
                transpose_4x4_s32(
                    src.add(8 * col_stride + p),
                    src.add(9 * col_stride + p),
                    src.add(10 * col_stride + p),
                    src.add(11 * col_stride + p),
                    d.add(8),
                    12,
                );
                d = d.add(48);
                p += 4;
            }
            while p < kc {
                let row_ptr = src.add(p);
                for c in 0..12 {
                    *d.add(c) = *row_ptr.add(c * col_stride);
                }
                d = d.add(12);
                p += 1;
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn micro_i32_8x12(
        kc: usize,
        alpha: i32,
        a_packed: &[i32],
        b_packed: &[i32],
        beta: i32,
        out: &mut [i32],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert!(a_packed.len() >= kc * 8 && b_packed.len() >= kc * 12);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < out.len());
        }

        unsafe {
            let zero = vdupq_n_s32(0);
            let (mut c00, mut c01, mut c02) = (zero, zero, zero);
            let (mut c10, mut c11, mut c12) = (zero, zero, zero);
            let (mut c20, mut c21, mut c22) = (zero, zero, zero);
            let (mut c30, mut c31, mut c32) = (zero, zero, zero);
            let (mut c40, mut c41, mut c42) = (zero, zero, zero);
            let (mut c50, mut c51, mut c52) = (zero, zero, zero);
            let (mut c60, mut c61, mut c62) = (zero, zero, zero);
            let (mut c70, mut c71, mut c72) = (zero, zero, zero);

            let mut ap = a_packed.as_ptr();
            let mut bp = b_packed.as_ptr();

            macro_rules! step_i32 {
                ($ao:expr, $bo:expr) => {
                    let a0 = vld1q_s32(ap.add($ao));
                    let a1 = vld1q_s32(ap.add($ao + 4));
                    let b0 = vld1q_s32(bp.add($bo));
                    let b1 = vld1q_s32(bp.add($bo + 4));
                    let b2 = vld1q_s32(bp.add($bo + 8));

                    c00 = vmlaq_laneq_s32::<0>(c00, b0, a0);
                    c01 = vmlaq_laneq_s32::<0>(c01, b1, a0);
                    c02 = vmlaq_laneq_s32::<0>(c02, b2, a0);

                    c10 = vmlaq_laneq_s32::<1>(c10, b0, a0);
                    c11 = vmlaq_laneq_s32::<1>(c11, b1, a0);
                    c12 = vmlaq_laneq_s32::<1>(c12, b2, a0);

                    c20 = vmlaq_laneq_s32::<2>(c20, b0, a0);
                    c21 = vmlaq_laneq_s32::<2>(c21, b1, a0);
                    c22 = vmlaq_laneq_s32::<2>(c22, b2, a0);

                    c30 = vmlaq_laneq_s32::<3>(c30, b0, a0);
                    c31 = vmlaq_laneq_s32::<3>(c31, b1, a0);
                    c32 = vmlaq_laneq_s32::<3>(c32, b2, a0);

                    c40 = vmlaq_laneq_s32::<0>(c40, b0, a1);
                    c41 = vmlaq_laneq_s32::<0>(c41, b1, a1);
                    c42 = vmlaq_laneq_s32::<0>(c42, b2, a1);

                    c50 = vmlaq_laneq_s32::<1>(c50, b0, a1);
                    c51 = vmlaq_laneq_s32::<1>(c51, b1, a1);
                    c52 = vmlaq_laneq_s32::<1>(c52, b2, a1);

                    c60 = vmlaq_laneq_s32::<2>(c60, b0, a1);
                    c61 = vmlaq_laneq_s32::<2>(c61, b1, a1);
                    c62 = vmlaq_laneq_s32::<2>(c62, b2, a1);

                    c70 = vmlaq_laneq_s32::<3>(c70, b0, a1);
                    c71 = vmlaq_laneq_s32::<3>(c71, b1, a1);
                    c72 = vmlaq_laneq_s32::<3>(c72, b2, a1);
                };
            }

            let mut k = 0;
            while k + 4 <= kc {
                step_i32!(0, 0);
                step_i32!(8, 12);
                step_i32!(16, 24);
                step_i32!(24, 36);
                ap = ap.add(32);
                bp = bp.add(48);
                k += 4;
            }
            while k < kc {
                step_i32!(0, 0);
                ap = ap.add(8);
                bp = bp.add(12);
                k += 1;
            }

            if alpha != 1 {
                let va = vdupq_n_s32(alpha);
                macro_rules! scale_row_s32 {
                    ($r0:ident, $r1:ident, $r2:ident) => {
                        $r0 = vmulq_s32($r0, va);
                        $r1 = vmulq_s32($r1, va);
                        $r2 = vmulq_s32($r2, va);
                    };
                }
                scale_row_s32!(c00, c01, c02);
                scale_row_s32!(c10, c11, c12);
                scale_row_s32!(c20, c21, c22);
                scale_row_s32!(c30, c31, c32);
                scale_row_s32!(c40, c41, c42);
                scale_row_s32!(c50, c51, c52);
                scale_row_s32!(c60, c61, c62);
                scale_row_s32!(c70, c71, c72);
            }

            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 8 && nr_eff == 12 {
                if beta == 0 {
                    macro_rules! store_z {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_s32($dst, $r0);
                            vst1q_s32($dst.add(4), $r1);
                            vst1q_s32($dst.add(8), $r2);
                        };
                    }
                    let mut dst = cp;
                    store_z!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_z!(dst, c70, c71, c72);
                } else if beta == 1 {
                    macro_rules! store_add {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_s32($dst, vaddq_s32(vld1q_s32($dst), $r0));
                            vst1q_s32($dst.add(4), vaddq_s32(vld1q_s32($dst.add(4)), $r1));
                            vst1q_s32($dst.add(8), vaddq_s32(vld1q_s32($dst.add(8)), $r2));
                        };
                    }
                    let mut dst = cp;
                    store_add!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_add!(dst, c70, c71, c72);
                } else {
                    let vb = vdupq_n_s32(beta);
                    macro_rules! store_mla {
                        ($dst:expr, $r0:expr, $r1:expr, $r2:expr) => {
                            vst1q_s32($dst, vmlaq_s32($r0, vld1q_s32($dst), vb));
                            vst1q_s32($dst.add(4), vmlaq_s32($r1, vld1q_s32($dst.add(4)), vb));
                            vst1q_s32($dst.add(8), vmlaq_s32($r2, vld1q_s32($dst.add(8)), vb));
                        };
                    }
                    let mut dst = cp;
                    store_mla!(dst, c00, c01, c02);
                    dst = dst.add(c_row_stride);
                    store_mla!(dst, c10, c11, c12);
                    dst = dst.add(c_row_stride);
                    store_mla!(dst, c20, c21, c22);
                    dst = dst.add(c_row_stride);
                    store_mla!(dst, c30, c31, c32);
                    dst = dst.add(c_row_stride);
                    store_mla!(dst, c40, c41, c42);
                    dst = dst.add(c_row_stride);
                    store_mla!(dst, c50, c51, c52);
                    dst = dst.add(c_row_stride);
                    store_mla!(dst, c60, c61, c62);
                    dst = dst.add(c_row_stride);
                    store_mla!(dst, c70, c71, c72);
                }
            } else {
                let rows = [
                    (c00, c01, c02),
                    (c10, c11, c12),
                    (c20, c21, c22),
                    (c30, c31, c32),
                    (c40, c41, c42),
                    (c50, c51, c52),
                    (c60, c61, c62),
                    (c70, c71, c72),
                ];
                let mut tmp = [0i32; 12];
                for (r, row) in rows.iter().take(mr_eff).enumerate() {
                    vst1q_s32(tmp.as_mut_ptr(), row.0);
                    vst1q_s32(tmp.as_mut_ptr().add(4), row.1);
                    vst1q_s32(tmp.as_mut_ptr().add(8), row.2);
                    let row_ptr = cp.add(r * c_row_stride);
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        let ptr = row_ptr.add(col * c_col_stride);
                        *ptr = if beta == 0 {
                            val
                        } else {
                            beta.wrapping_mul(*ptr).wrapping_add(val)
                        };
                    }
                }
            }
        }
    }

    #[inline]
    pub fn dot_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
        assert_eq!(lhs.len(), rhs.len());
        let len = lhs.len();
        unsafe {
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            let mut idx = 0;
            let ap = lhs.as_ptr();
            let bp = rhs.as_ptr();
            while idx + 16 <= len {
                s0 = vfmaq_f32(s0, vld1q_f32(ap.add(idx)), vld1q_f32(bp.add(idx)));
                s1 = vfmaq_f32(s1, vld1q_f32(ap.add(idx + 4)), vld1q_f32(bp.add(idx + 4)));
                s2 = vfmaq_f32(s2, vld1q_f32(ap.add(idx + 8)), vld1q_f32(bp.add(idx + 8)));
                s3 = vfmaq_f32(s3, vld1q_f32(ap.add(idx + 12)), vld1q_f32(bp.add(idx + 12)));
                idx += 16;
            }
            let total_vec = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            let mut sum = vaddvq_f32(total_vec);
            while idx < len {
                sum = (*ap.add(idx)).mul_add(*bp.add(idx), sum);
                idx += 1;
            }
            sum
        }
    }

    #[inline]
    pub fn dot_f64(lhs: &[f64], rhs: &[f64]) -> f64 {
        assert_eq!(lhs.len(), rhs.len());
        let len = lhs.len();
        unsafe {
            let mut s0 = vdupq_n_f64(0.0);
            let mut s1 = vdupq_n_f64(0.0);
            let mut s2 = vdupq_n_f64(0.0);
            let mut s3 = vdupq_n_f64(0.0);
            let mut idx = 0;
            let ap = lhs.as_ptr();
            let bp = rhs.as_ptr();
            while idx + 8 <= len {
                s0 = vfmaq_f64(s0, vld1q_f64(ap.add(idx)), vld1q_f64(bp.add(idx)));
                s1 = vfmaq_f64(s1, vld1q_f64(ap.add(idx + 2)), vld1q_f64(bp.add(idx + 2)));
                s2 = vfmaq_f64(s2, vld1q_f64(ap.add(idx + 4)), vld1q_f64(bp.add(idx + 4)));
                s3 = vfmaq_f64(s3, vld1q_f64(ap.add(idx + 6)), vld1q_f64(bp.add(idx + 6)));
                idx += 8;
            }
            let total_vec = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
            let mut sum = vaddvq_f64(total_vec);
            while idx < len {
                sum = (*ap.add(idx)).mul_add(*bp.add(idx), sum);
                idx += 1;
            }
            sum
        }
    }

    #[inline]
    pub unsafe fn scale_to_uninit_f64(alpha: f64, src: &[f64], dst: *mut f64) {
        let len = src.len();
        let sp = src.as_ptr();
        unsafe {
            let va = vdupq_n_f64(alpha);
            let mut i = 0;
            while i + 8 <= len {
                vst1q_f64(dst.add(i), vmulq_f64(va, vld1q_f64(sp.add(i))));
                vst1q_f64(dst.add(i + 2), vmulq_f64(va, vld1q_f64(sp.add(i + 2))));
                vst1q_f64(dst.add(i + 4), vmulq_f64(va, vld1q_f64(sp.add(i + 4))));
                vst1q_f64(dst.add(i + 6), vmulq_f64(va, vld1q_f64(sp.add(i + 6))));
                i += 8;
            }
            while i + 2 <= len {
                vst1q_f64(dst.add(i), vmulq_f64(va, vld1q_f64(sp.add(i))));
                i += 2;
            }
            if i < len {
                dst.add(i).write(alpha * *sp.add(i));
            }
        }
    }

    #[inline]
    pub unsafe fn scale_to_uninit_f32(alpha: f32, src: &[f32], dst: *mut f32) {
        let len = src.len();
        let sp = src.as_ptr();
        unsafe {
            let va = vdupq_n_f32(alpha);
            let mut i = 0;
            while i + 16 <= len {
                vst1q_f32(dst.add(i), vmulq_f32(va, vld1q_f32(sp.add(i))));
                vst1q_f32(dst.add(i + 4), vmulq_f32(va, vld1q_f32(sp.add(i + 4))));
                vst1q_f32(dst.add(i + 8), vmulq_f32(va, vld1q_f32(sp.add(i + 8))));
                vst1q_f32(dst.add(i + 12), vmulq_f32(va, vld1q_f32(sp.add(i + 12))));
                i += 16;
            }
            while i + 4 <= len {
                vst1q_f32(dst.add(i), vmulq_f32(va, vld1q_f32(sp.add(i))));
                i += 4;
            }
            while i < len {
                dst.add(i).write(alpha * *sp.add(i));
                i += 1;
            }
        }
    }

    #[inline]
    pub fn symv_lower_row_f64(row: &[f64], v: &[f64], y: &mut [f64], vr: f64) -> f64 {
        let len = row.len();
        debug_assert_eq!(len, v.len());
        debug_assert_eq!(len, y.len());
        unsafe {
            let vvr = vdupq_n_f64(vr);
            let mut d0 = vdupq_n_f64(0.0);
            let mut d1 = vdupq_n_f64(0.0);
            let mut d2 = vdupq_n_f64(0.0);
            let mut d3 = vdupq_n_f64(0.0);
            let rp = row.as_ptr();
            let vp = v.as_ptr();
            let yp = y.as_mut_ptr();
            let mut idx = 0;
            while idx + 8 <= len {
                let a0 = vld1q_f64(rp.add(idx));
                let a1 = vld1q_f64(rp.add(idx + 2));
                let a2 = vld1q_f64(rp.add(idx + 4));
                let a3 = vld1q_f64(rp.add(idx + 6));

                d0 = vfmaq_f64(d0, a0, vld1q_f64(vp.add(idx)));
                d1 = vfmaq_f64(d1, a1, vld1q_f64(vp.add(idx + 2)));
                d2 = vfmaq_f64(d2, a2, vld1q_f64(vp.add(idx + 4)));
                d3 = vfmaq_f64(d3, a3, vld1q_f64(vp.add(idx + 6)));

                vst1q_f64(yp.add(idx), vfmaq_f64(vld1q_f64(yp.add(idx)), vvr, a0));
                vst1q_f64(
                    yp.add(idx + 2),
                    vfmaq_f64(vld1q_f64(yp.add(idx + 2)), vvr, a1),
                );
                vst1q_f64(
                    yp.add(idx + 4),
                    vfmaq_f64(vld1q_f64(yp.add(idx + 4)), vvr, a2),
                );
                vst1q_f64(
                    yp.add(idx + 6),
                    vfmaq_f64(vld1q_f64(yp.add(idx + 6)), vvr, a3),
                );
                idx += 8;
            }
            while idx + 2 <= len {
                let a0 = vld1q_f64(rp.add(idx));
                d0 = vfmaq_f64(d0, a0, vld1q_f64(vp.add(idx)));
                vst1q_f64(yp.add(idx), vfmaq_f64(vld1q_f64(yp.add(idx)), vvr, a0));
                idx += 2;
            }
            let mut sum = vaddvq_f64(vaddq_f64(vaddq_f64(d0, d1), vaddq_f64(d2, d3)));
            while idx < len {
                let a = *rp.add(idx);
                sum = a.mul_add(*vp.add(idx), sum);
                let yptr = yp.add(idx);
                *yptr = vr.mul_add(a, *yptr);
                idx += 1;
            }
            sum
        }
    }

    /// NEON 4×6 `Complex<f64>` micro-kernel using `vld2q_f64`/`vst2q_f64` de-interleaving
    /// loads/stores and 24 accumulator registers (`4 rows × 3 col-pairs × {re, im}`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub fn micro_c64_4x6(
        kc: usize,
        alpha: Complex<f64>,
        a_packed: &[Complex<f64>],
        b_packed: &[Complex<f64>],
        beta: Complex<f64>,
        out: &mut [Complex<f64>],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 4 && nr_eff <= 6);
        assert!(a_packed.len() >= kc * 4 && b_packed.len() >= kc * 6);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < out.len());
        }

        unsafe {
            let z = vdupq_n_f64(0.0);
            let (mut r00, mut i00, mut r01, mut i01, mut r02, mut i02) = (z, z, z, z, z, z);
            let (mut r10, mut i10, mut r11, mut i11, mut r12, mut i12) = (z, z, z, z, z, z);
            let (mut r20, mut i20, mut r21, mut i21, mut r22, mut i22) = (z, z, z, z, z, z);
            let (mut r30, mut i30, mut r31, mut i31, mut r32, mut i32) = (z, z, z, z, z, z);

            let mut ap = a_packed.as_ptr().cast::<f64>();
            let mut bp = b_packed.as_ptr().cast::<f64>();

            macro_rules! step_c64 {
                ($ao:expr, $bo:expr) => {
                    let a0 = vld1q_f64(ap.add($ao));
                    let a1 = vld1q_f64(ap.add($ao + 2));
                    let a2 = vld1q_f64(ap.add($ao + 4));
                    let a3 = vld1q_f64(ap.add($ao + 6));

                    // Group all lane-0 (`a.re`) FMAs before lane-1 (`a.im`) FMAs per col-pair
                    // to put 8 independent vector FMAs between dependent updates of each accumulator.
                    let b0 = vld2q_f64(bp.add($bo));
                    r00 = vfmaq_laneq_f64::<0>(r00, b0.0, a0);
                    i00 = vfmaq_laneq_f64::<0>(i00, b0.1, a0);
                    r10 = vfmaq_laneq_f64::<0>(r10, b0.0, a1);
                    i10 = vfmaq_laneq_f64::<0>(i10, b0.1, a1);
                    r20 = vfmaq_laneq_f64::<0>(r20, b0.0, a2);
                    i20 = vfmaq_laneq_f64::<0>(i20, b0.1, a2);
                    r30 = vfmaq_laneq_f64::<0>(r30, b0.0, a3);
                    i30 = vfmaq_laneq_f64::<0>(i30, b0.1, a3);

                    r00 = vfmsq_laneq_f64::<1>(r00, b0.1, a0);
                    i00 = vfmaq_laneq_f64::<1>(i00, b0.0, a0);
                    r10 = vfmsq_laneq_f64::<1>(r10, b0.1, a1);
                    i10 = vfmaq_laneq_f64::<1>(i10, b0.0, a1);
                    r20 = vfmsq_laneq_f64::<1>(r20, b0.1, a2);
                    i20 = vfmaq_laneq_f64::<1>(i20, b0.0, a2);
                    r30 = vfmsq_laneq_f64::<1>(r30, b0.1, a3);
                    i30 = vfmaq_laneq_f64::<1>(i30, b0.0, a3);

                    let b1 = vld2q_f64(bp.add($bo + 4));
                    r01 = vfmaq_laneq_f64::<0>(r01, b1.0, a0);
                    i01 = vfmaq_laneq_f64::<0>(i01, b1.1, a0);
                    r11 = vfmaq_laneq_f64::<0>(r11, b1.0, a1);
                    i11 = vfmaq_laneq_f64::<0>(i11, b1.1, a1);
                    r21 = vfmaq_laneq_f64::<0>(r21, b1.0, a2);
                    i21 = vfmaq_laneq_f64::<0>(i21, b1.1, a2);
                    r31 = vfmaq_laneq_f64::<0>(r31, b1.0, a3);
                    i31 = vfmaq_laneq_f64::<0>(i31, b1.1, a3);

                    r01 = vfmsq_laneq_f64::<1>(r01, b1.1, a0);
                    i01 = vfmaq_laneq_f64::<1>(i01, b1.0, a0);
                    r11 = vfmsq_laneq_f64::<1>(r11, b1.1, a1);
                    i11 = vfmaq_laneq_f64::<1>(i11, b1.0, a1);
                    r21 = vfmsq_laneq_f64::<1>(r21, b1.1, a2);
                    i21 = vfmaq_laneq_f64::<1>(i21, b1.0, a2);
                    r31 = vfmsq_laneq_f64::<1>(r31, b1.1, a3);
                    i31 = vfmaq_laneq_f64::<1>(i31, b1.0, a3);

                    let b2 = vld2q_f64(bp.add($bo + 8));
                    r02 = vfmaq_laneq_f64::<0>(r02, b2.0, a0);
                    i02 = vfmaq_laneq_f64::<0>(i02, b2.1, a0);
                    r12 = vfmaq_laneq_f64::<0>(r12, b2.0, a1);
                    i12 = vfmaq_laneq_f64::<0>(i12, b2.1, a1);
                    r22 = vfmaq_laneq_f64::<0>(r22, b2.0, a2);
                    i22 = vfmaq_laneq_f64::<0>(i22, b2.1, a2);
                    r32 = vfmaq_laneq_f64::<0>(r32, b2.0, a3);
                    i32 = vfmaq_laneq_f64::<0>(i32, b2.1, a3);

                    r02 = vfmsq_laneq_f64::<1>(r02, b2.1, a0);
                    i02 = vfmaq_laneq_f64::<1>(i02, b2.0, a0);
                    r12 = vfmsq_laneq_f64::<1>(r12, b2.1, a1);
                    i12 = vfmaq_laneq_f64::<1>(i12, b2.0, a1);
                    r22 = vfmsq_laneq_f64::<1>(r22, b2.1, a2);
                    i22 = vfmaq_laneq_f64::<1>(i22, b2.0, a2);
                    r32 = vfmsq_laneq_f64::<1>(r32, b2.1, a3);
                    i32 = vfmaq_laneq_f64::<1>(i32, b2.0, a3);
                };
            }

            let mut k = 0;
            while k + 2 <= kc {
                step_c64!(0, 0);
                step_c64!(8, 12);
                ap = ap.add(16);
                bp = bp.add(24);
                k += 2;
            }
            while k < kc {
                step_c64!(0, 0);
                ap = ap.add(8);
                bp = bp.add(12);
                k += 1;
            }

            if alpha.re != 1.0 || alpha.im != 0.0 {
                let ar = vdupq_n_f64(alpha.re);
                let ai = vdupq_n_f64(alpha.im);
                macro_rules! scale_c64 {
                    ($re:ident, $im:ident) => {
                        let nr = vfmsq_f64(vmulq_f64(ar, $re), ai, $im);
                        let ni = vfmaq_f64(vmulq_f64(ar, $im), ai, $re);
                        $re = nr;
                        $im = ni;
                    };
                }
                scale_c64!(r00, i00);
                scale_c64!(r01, i01);
                scale_c64!(r02, i02);
                scale_c64!(r10, i10);
                scale_c64!(r11, i11);
                scale_c64!(r12, i12);
                scale_c64!(r20, i20);
                scale_c64!(r21, i21);
                scale_c64!(r22, i22);
                scale_c64!(r30, i30);
                scale_c64!(r31, i31);
                scale_c64!(r32, i32);
            }

            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 4 && nr_eff == 6 {
                let cp_f = cp.cast::<f64>();
                let rs_f = c_row_stride * 2;
                if beta.re == 0.0 && beta.im == 0.0 {
                    macro_rules! store_c64_z {
                        ($dst:expr, $r0:expr, $i0:expr, $r1:expr, $i1:expr, $r2:expr, $i2:expr) => {
                            vst2q_f64($dst, float64x2x2_t($r0, $i0));
                            vst2q_f64($dst.add(4), float64x2x2_t($r1, $i1));
                            vst2q_f64($dst.add(8), float64x2x2_t($r2, $i2));
                        };
                    }
                    let mut dst = cp_f;
                    store_c64_z!(dst, r00, i00, r01, i01, r02, i02);
                    dst = dst.add(rs_f);
                    store_c64_z!(dst, r10, i10, r11, i11, r12, i12);
                    dst = dst.add(rs_f);
                    store_c64_z!(dst, r20, i20, r21, i21, r22, i22);
                    dst = dst.add(rs_f);
                    store_c64_z!(dst, r30, i30, r31, i31, r32, i32);
                } else if beta.re == 1.0 && beta.im == 0.0 {
                    macro_rules! store_c64_add {
                        ($dst:expr, $r0:expr, $i0:expr, $r1:expr, $i1:expr, $r2:expr, $i2:expr) => {
                            let cur0 = vld2q_f64($dst);
                            vst2q_f64(
                                $dst,
                                float64x2x2_t(vaddq_f64(cur0.0, $r0), vaddq_f64(cur0.1, $i0)),
                            );
                            let cur1 = vld2q_f64($dst.add(4));
                            vst2q_f64(
                                $dst.add(4),
                                float64x2x2_t(vaddq_f64(cur1.0, $r1), vaddq_f64(cur1.1, $i1)),
                            );
                            let cur2 = vld2q_f64($dst.add(8));
                            vst2q_f64(
                                $dst.add(8),
                                float64x2x2_t(vaddq_f64(cur2.0, $r2), vaddq_f64(cur2.1, $i2)),
                            );
                        };
                    }
                    let mut dst = cp_f;
                    store_c64_add!(dst, r00, i00, r01, i01, r02, i02);
                    dst = dst.add(rs_f);
                    store_c64_add!(dst, r10, i10, r11, i11, r12, i12);
                    dst = dst.add(rs_f);
                    store_c64_add!(dst, r20, i20, r21, i21, r22, i22);
                    dst = dst.add(rs_f);
                    store_c64_add!(dst, r30, i30, r31, i31, r32, i32);
                } else {
                    let br = vdupq_n_f64(beta.re);
                    let bi = vdupq_n_f64(beta.im);
                    macro_rules! store_c64_beta {
                        ($dst:expr, $r0:expr, $i0:expr, $r1:expr, $i1:expr, $r2:expr, $i2:expr) => {
                            let cur0 = vld2q_f64($dst);
                            vst2q_f64(
                                $dst,
                                float64x2x2_t(
                                    vfmsq_f64(vfmaq_f64($r0, br, cur0.0), bi, cur0.1),
                                    vfmaq_f64(vfmaq_f64($i0, br, cur0.1), bi, cur0.0),
                                ),
                            );
                            let cur1 = vld2q_f64($dst.add(4));
                            vst2q_f64(
                                $dst.add(4),
                                float64x2x2_t(
                                    vfmsq_f64(vfmaq_f64($r1, br, cur1.0), bi, cur1.1),
                                    vfmaq_f64(vfmaq_f64($i1, br, cur1.1), bi, cur1.0),
                                ),
                            );
                            let cur2 = vld2q_f64($dst.add(8));
                            vst2q_f64(
                                $dst.add(8),
                                float64x2x2_t(
                                    vfmsq_f64(vfmaq_f64($r2, br, cur2.0), bi, cur2.1),
                                    vfmaq_f64(vfmaq_f64($i2, br, cur2.1), bi, cur2.0),
                                ),
                            );
                        };
                    }
                    let mut dst = cp_f;
                    store_c64_beta!(dst, r00, i00, r01, i01, r02, i02);
                    dst = dst.add(rs_f);
                    store_c64_beta!(dst, r10, i10, r11, i11, r12, i12);
                    dst = dst.add(rs_f);
                    store_c64_beta!(dst, r20, i20, r21, i21, r22, i22);
                    dst = dst.add(rs_f);
                    store_c64_beta!(dst, r30, i30, r31, i31, r32, i32);
                }
            } else {
                let rows = [
                    (r00, i00, r01, i01, r02, i02),
                    (r10, i10, r11, i11, r12, i12),
                    (r20, i20, r21, i21, r22, i22),
                    (r30, i30, r31, i31, r32, i32),
                ];
                let mut tmp = [Complex::new(0.0f64, 0.0f64); 6];
                let tp = tmp.as_mut_ptr().cast::<f64>();
                let beta_zero = beta.re == 0.0 && beta.im == 0.0;
                for (r, row) in rows.iter().take(mr_eff).enumerate() {
                    vst2q_f64(tp, float64x2x2_t(row.0, row.1));
                    vst2q_f64(tp.add(4), float64x2x2_t(row.2, row.3));
                    vst2q_f64(tp.add(8), float64x2x2_t(row.4, row.5));
                    let row_ptr = cp.add(r * c_row_stride);
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        let ptr = row_ptr.add(col * c_col_stride);
                        *ptr = if beta_zero { val } else { beta * *ptr + val };
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn apply_givens_8_f64(a: *mut f64, b: *mut f64, c: f64, s: f64) {
        unsafe {
            let vc = vdupq_n_f64(c);
            let vs = vdupq_n_f64(s);
            let vns = vdupq_n_f64(-s);

            let a0 = vld1q_f64(a);
            let b0 = vld1q_f64(b);
            let a1 = vld1q_f64(a.add(2));
            let b1 = vld1q_f64(b.add(2));
            let a2 = vld1q_f64(a.add(4));
            let b2 = vld1q_f64(b.add(4));
            let a3 = vld1q_f64(a.add(6));
            let b3 = vld1q_f64(b.add(6));

            vst1q_f64(a, vfmaq_f64(vmulq_f64(vc, a0), vs, b0));
            vst1q_f64(b, vfmaq_f64(vmulq_f64(vc, b0), vns, a0));
            vst1q_f64(a.add(2), vfmaq_f64(vmulq_f64(vc, a1), vs, b1));
            vst1q_f64(b.add(2), vfmaq_f64(vmulq_f64(vc, b1), vns, a1));
            vst1q_f64(a.add(4), vfmaq_f64(vmulq_f64(vc, a2), vs, b2));
            vst1q_f64(b.add(4), vfmaq_f64(vmulq_f64(vc, b2), vns, a2));
            vst1q_f64(a.add(6), vfmaq_f64(vmulq_f64(vc, a3), vs, b3));
            vst1q_f64(b.add(6), vfmaq_f64(vmulq_f64(vc, b3), vns, a3));
        }
    }

    #[inline(always)]
    pub unsafe fn apply_givens_8_f32(a: *mut f32, b: *mut f32, c: f32, s: f32) {
        unsafe {
            let vc = vdupq_n_f32(c);
            let vs = vdupq_n_f32(s);
            let vns = vdupq_n_f32(-s);

            let a0 = vld1q_f32(a);
            let b0 = vld1q_f32(b);
            let a1 = vld1q_f32(a.add(4));
            let b1 = vld1q_f32(b.add(4));

            vst1q_f32(a, vfmaq_f32(vmulq_f32(vc, a0), vs, b0));
            vst1q_f32(b, vfmaq_f32(vmulq_f32(vc, b0), vns, a0));
            vst1q_f32(a.add(4), vfmaq_f32(vmulq_f32(vc, a1), vs, b1));
            vst1q_f32(b.add(4), vfmaq_f32(vmulq_f32(vc, b1), vns, a1));
        }
    }

    /// Register-chained NEON Givens replay for `f64` 8-row strips:
    /// keeps consecutive sweep columns (`next.i1 == cur.i2`) live in `v0..v3`,
    /// halving L1d loads/stores and eliminating store-to-load forwarding stalls.
    #[inline]
    pub unsafe fn apply_givens_8_batch_f64(sp: *mut f64, rots: &[(u32, u32, f64, f64)]) {
        let len = rots.len();
        let mut t = 0;
        unsafe {
            while t < len {
                let (i1_init, mut i2, mut c, mut s) = *rots.get_unchecked(t);
                let mut p1 = sp.add((i1_init as usize) * 8);
                let mut a0 = vld1q_f64(p1);
                let mut a1 = vld1q_f64(p1.add(2));
                let mut a2 = vld1q_f64(p1.add(4));
                let mut a3 = vld1q_f64(p1.add(6));

                loop {
                    let vc = vdupq_n_f64(c);
                    let vs = vdupq_n_f64(s);
                    let p2 = sp.add((i2 as usize) * 8);
                    let b0 = vld1q_f64(p2);
                    let b1 = vld1q_f64(p2.add(2));
                    let b2 = vld1q_f64(p2.add(4));
                    let b3 = vld1q_f64(p2.add(6));

                    vst1q_f64(p1, vfmaq_f64(vmulq_f64(vc, a0), vs, b0));
                    vst1q_f64(p1.add(2), vfmaq_f64(vmulq_f64(vc, a1), vs, b1));
                    vst1q_f64(p1.add(4), vfmaq_f64(vmulq_f64(vc, a2), vs, b2));
                    vst1q_f64(p1.add(6), vfmaq_f64(vmulq_f64(vc, a3), vs, b3));

                    a0 = vfmsq_f64(vmulq_f64(vc, b0), vs, a0);
                    a1 = vfmsq_f64(vmulq_f64(vc, b1), vs, a1);
                    a2 = vfmsq_f64(vmulq_f64(vc, b2), vs, a2);
                    a3 = vfmsq_f64(vmulq_f64(vc, b3), vs, a3);

                    t += 1;
                    if t < len {
                        let next = *rots.get_unchecked(t);
                        if next.0 == i2 && next.1 != i2 {
                            p1 = p2;
                            i2 = next.1;
                            c = next.2;
                            s = next.3;
                            continue;
                        }
                    }
                    vst1q_f64(p2, a0);
                    vst1q_f64(p2.add(2), a1);
                    vst1q_f64(p2.add(4), a2);
                    vst1q_f64(p2.add(6), a3);
                    break;
                }
            }
        }
    }

    /// Register-chained NEON Givens replay for `f32` 8-row strips.
    #[inline]
    pub unsafe fn apply_givens_8_batch_f32(sp: *mut f32, rots: &[(u32, u32, f32, f32)]) {
        let len = rots.len();
        let mut t = 0;
        unsafe {
            while t < len {
                let (mut i1, mut i2, mut c, mut s) = *rots.get_unchecked(t);
                let p1 = sp.add((i1 as usize) * 8);
                let mut a0 = vld1q_f32(p1);
                let mut a1 = vld1q_f32(p1.add(4));

                loop {
                    let vc = vdupq_n_f32(c);
                    let vs = vdupq_n_f32(s);
                    let vns = vdupq_n_f32(-s);
                    let p2 = sp.add((i2 as usize) * 8);
                    let b0 = vld1q_f32(p2);
                    let b1 = vld1q_f32(p2.add(4));

                    let dst1 = sp.add((i1 as usize) * 8);
                    vst1q_f32(dst1, vfmaq_f32(vmulq_f32(vc, a0), vs, b0));
                    vst1q_f32(dst1.add(4), vfmaq_f32(vmulq_f32(vc, a1), vs, b1));

                    a0 = vfmaq_f32(vmulq_f32(vc, b0), vns, a0);
                    a1 = vfmaq_f32(vmulq_f32(vc, b1), vns, a1);

                    t += 1;
                    if t < len {
                        let next = *rots.get_unchecked(t);
                        if next.0 == i2 && next.1 != i2 {
                            i1 = i2;
                            i2 = next.1;
                            c = next.2;
                            s = next.3;
                            continue;
                        }
                    }
                    vst1q_f32(p2, a0);
                    vst1q_f32(p2.add(4), a1);
                    break;
                }
            }
        }
    }

    /// Four-row fused NEON symmetric lower-triangle matvec step for `f64`:
    /// loads `v` and loads/stores `y` once per 4 rows of `A`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn symv_lower_4rows_f64(
        r0: &[f64],
        r1: &[f64],
        r2: &[f64],
        r3: &[f64],
        v: &[f64],
        y: &mut [f64],
        vr: [f64; 4],
    ) -> [f64; 4] {
        let len = v.len();
        debug_assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        debug_assert_eq!(y.len(), len);
        unsafe {
            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let p3 = r3.as_ptr();
            let vp = v.as_ptr();
            let yp = y.as_mut_ptr();

            let vr0 = vdupq_n_f64(vr[0]);
            let vr1 = vdupq_n_f64(vr[1]);
            let vr2 = vdupq_n_f64(vr[2]);
            let vr3 = vdupq_n_f64(vr[3]);

            let z = vdupq_n_f64(0.0);
            let (mut d0a, mut d0b) = (z, z);
            let (mut d1a, mut d1b) = (z, z);
            let (mut d2a, mut d2b) = (z, z);
            let (mut d3a, mut d3b) = (z, z);

            let mut j = 0;
            while j + 4 <= len {
                let va = vld1q_f64(vp.add(j));
                let vb = vld1q_f64(vp.add(j + 2));
                let mut ya = vld1q_f64(yp.add(j));
                let mut yb = vld1q_f64(yp.add(j + 2));

                let a0a = vld1q_f64(p0.add(j));
                let a0b = vld1q_f64(p0.add(j + 2));
                d0a = vfmaq_f64(d0a, a0a, va);
                d0b = vfmaq_f64(d0b, a0b, vb);
                ya = vfmaq_f64(ya, vr0, a0a);
                yb = vfmaq_f64(yb, vr0, a0b);

                let a1a = vld1q_f64(p1.add(j));
                let a1b = vld1q_f64(p1.add(j + 2));
                d1a = vfmaq_f64(d1a, a1a, va);
                d1b = vfmaq_f64(d1b, a1b, vb);
                ya = vfmaq_f64(ya, vr1, a1a);
                yb = vfmaq_f64(yb, vr1, a1b);

                let a2a = vld1q_f64(p2.add(j));
                let a2b = vld1q_f64(p2.add(j + 2));
                d2a = vfmaq_f64(d2a, a2a, va);
                d2b = vfmaq_f64(d2b, a2b, vb);
                ya = vfmaq_f64(ya, vr2, a2a);
                yb = vfmaq_f64(yb, vr2, a2b);

                let a3a = vld1q_f64(p3.add(j));
                let a3b = vld1q_f64(p3.add(j + 2));
                d3a = vfmaq_f64(d3a, a3a, va);
                d3b = vfmaq_f64(d3b, a3b, vb);
                ya = vfmaq_f64(ya, vr3, a3a);
                yb = vfmaq_f64(yb, vr3, a3b);

                vst1q_f64(yp.add(j), ya);
                vst1q_f64(yp.add(j + 2), yb);
                j += 4;
            }
            while j + 2 <= len {
                let va = vld1q_f64(vp.add(j));
                let mut ya = vld1q_f64(yp.add(j));
                let a0 = vld1q_f64(p0.add(j));
                let a1 = vld1q_f64(p1.add(j));
                let a2 = vld1q_f64(p2.add(j));
                let a3 = vld1q_f64(p3.add(j));
                d0a = vfmaq_f64(d0a, a0, va);
                d1a = vfmaq_f64(d1a, a1, va);
                d2a = vfmaq_f64(d2a, a2, va);
                d3a = vfmaq_f64(d3a, a3, va);
                ya = vfmaq_f64(ya, vr0, a0);
                ya = vfmaq_f64(ya, vr1, a1);
                ya = vfmaq_f64(ya, vr2, a2);
                ya = vfmaq_f64(ya, vr3, a3);
                vst1q_f64(yp.add(j), ya);
                j += 2;
            }
            let mut s0 = vaddvq_f64(vaddq_f64(d0a, d0b));
            let mut s1 = vaddvq_f64(vaddq_f64(d1a, d1b));
            let mut s2 = vaddvq_f64(vaddq_f64(d2a, d2b));
            let mut s3 = vaddvq_f64(vaddq_f64(d3a, d3b));
            while j < len {
                let vj = *vp.add(j);
                let a0 = *p0.add(j);
                let a1 = *p1.add(j);
                let a2 = *p2.add(j);
                let a3 = *p3.add(j);
                s0 = a0.mul_add(vj, s0);
                s1 = a1.mul_add(vj, s1);
                s2 = a2.mul_add(vj, s2);
                s3 = a3.mul_add(vj, s3);
                let yptr = yp.add(j);
                let mut yj = *yptr;
                yj = vr[0].mul_add(a0, yj);
                yj = vr[1].mul_add(a1, yj);
                yj = vr[2].mul_add(a2, yj);
                yj = vr[3].mul_add(a3, yj);
                *yptr = yj;
                j += 1;
            }
            [s0, s1, s2, s3]
        }
    }

    /// Four-row fused NEON dot product for `f64` (loads `x` once for 4 rows).
    #[inline]
    pub fn dot4_f64(r0: &[f64], r1: &[f64], r2: &[f64], r3: &[f64], x: &[f64]) -> [f64; 4] {
        let len = x.len();
        debug_assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        unsafe {
            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let p3 = r3.as_ptr();
            let xp = x.as_ptr();
            let z = vdupq_n_f64(0.0);
            let (mut d0a, mut d0b) = (z, z);
            let (mut d1a, mut d1b) = (z, z);
            let (mut d2a, mut d2b) = (z, z);
            let (mut d3a, mut d3b) = (z, z);

            let mut j = 0;
            while j + 4 <= len {
                let xa = vld1q_f64(xp.add(j));
                let xb = vld1q_f64(xp.add(j + 2));
                d0a = vfmaq_f64(d0a, vld1q_f64(p0.add(j)), xa);
                d0b = vfmaq_f64(d0b, vld1q_f64(p0.add(j + 2)), xb);
                d1a = vfmaq_f64(d1a, vld1q_f64(p1.add(j)), xa);
                d1b = vfmaq_f64(d1b, vld1q_f64(p1.add(j + 2)), xb);
                d2a = vfmaq_f64(d2a, vld1q_f64(p2.add(j)), xa);
                d2b = vfmaq_f64(d2b, vld1q_f64(p2.add(j + 2)), xb);
                d3a = vfmaq_f64(d3a, vld1q_f64(p3.add(j)), xa);
                d3b = vfmaq_f64(d3b, vld1q_f64(p3.add(j + 2)), xb);
                j += 4;
            }
            while j + 2 <= len {
                let xa = vld1q_f64(xp.add(j));
                d0a = vfmaq_f64(d0a, vld1q_f64(p0.add(j)), xa);
                d1a = vfmaq_f64(d1a, vld1q_f64(p1.add(j)), xa);
                d2a = vfmaq_f64(d2a, vld1q_f64(p2.add(j)), xa);
                d3a = vfmaq_f64(d3a, vld1q_f64(p3.add(j)), xa);
                j += 2;
            }
            let mut s0 = vaddvq_f64(vaddq_f64(d0a, d0b));
            let mut s1 = vaddvq_f64(vaddq_f64(d1a, d1b));
            let mut s2 = vaddvq_f64(vaddq_f64(d2a, d2b));
            let mut s3 = vaddvq_f64(vaddq_f64(d3a, d3b));
            while j < len {
                let xj = *xp.add(j);
                s0 = (*p0.add(j)).mul_add(xj, s0);
                s1 = (*p1.add(j)).mul_add(xj, s1);
                s2 = (*p2.add(j)).mul_add(xj, s2);
                s3 = (*p3.add(j)).mul_add(xj, s3);
                j += 1;
            }
            [s0, s1, s2, s3]
        }
    }

    /// Four-row fused NEON AXPY for `f64`: `y += a0*r0 + a1*r1 + a2*r2 + a3*r3` (loads/stores `y` once).
    #[inline]
    pub fn axpy4_f64(a: [f64; 4], r0: &[f64], r1: &[f64], r2: &[f64], r3: &[f64], y: &mut [f64]) {
        let len = y.len();
        debug_assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        unsafe {
            let p0 = r0.as_ptr();
            let p1 = r1.as_ptr();
            let p2 = r2.as_ptr();
            let p3 = r3.as_ptr();
            let yp = y.as_mut_ptr();
            let va0 = vdupq_n_f64(a[0]);
            let va1 = vdupq_n_f64(a[1]);
            let va2 = vdupq_n_f64(a[2]);
            let va3 = vdupq_n_f64(a[3]);

            let mut j = 0;
            while j + 4 <= len {
                let mut ya = vld1q_f64(yp.add(j));
                let mut yb = vld1q_f64(yp.add(j + 2));
                ya = vfmaq_f64(ya, va0, vld1q_f64(p0.add(j)));
                yb = vfmaq_f64(yb, va0, vld1q_f64(p0.add(j + 2)));
                ya = vfmaq_f64(ya, va1, vld1q_f64(p1.add(j)));
                yb = vfmaq_f64(yb, va1, vld1q_f64(p1.add(j + 2)));
                ya = vfmaq_f64(ya, va2, vld1q_f64(p2.add(j)));
                yb = vfmaq_f64(yb, va2, vld1q_f64(p2.add(j + 2)));
                ya = vfmaq_f64(ya, va3, vld1q_f64(p3.add(j)));
                yb = vfmaq_f64(yb, va3, vld1q_f64(p3.add(j + 2)));
                vst1q_f64(yp.add(j), ya);
                vst1q_f64(yp.add(j + 2), yb);
                j += 4;
            }
            while j + 2 <= len {
                let mut ya = vld1q_f64(yp.add(j));
                ya = vfmaq_f64(ya, va0, vld1q_f64(p0.add(j)));
                ya = vfmaq_f64(ya, va1, vld1q_f64(p1.add(j)));
                ya = vfmaq_f64(ya, va2, vld1q_f64(p2.add(j)));
                ya = vfmaq_f64(ya, va3, vld1q_f64(p3.add(j)));
                vst1q_f64(yp.add(j), ya);
                j += 2;
            }
            while j < len {
                let yptr = yp.add(j);
                let mut yj = *yptr;
                yj = a[0].mul_add(*p0.add(j), yj);
                yj = a[1].mul_add(*p1.add(j), yj);
                yj = a[2].mul_add(*p2.add(j), yj);
                yj = a[3].mul_add(*p3.add(j), yj);
                *yptr = yj;
                j += 1;
            }
        }
    }
}

// ============================================================================
// x86_64 AVX2 + FMA Micro-Kernels & Dot Products (runtime-dispatched)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_add_ps, _mm256_broadcast_sd, _mm256_broadcast_ss, _mm256_fmadd_pd,
        _mm256_fmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_pd, _mm256_mul_ps,
        _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_pd, _mm256_setzero_ps, _mm256_storeu_pd,
        _mm256_storeu_ps,
    };

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub unsafe fn micro_f32_6x16(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        out: &mut [f32],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 6 && nr_eff <= 16);
        assert!(a_packed.len() >= kc * 6 && b_packed.len() >= kc * 16);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < out.len());
        }
        unsafe {
            let zero = _mm256_setzero_ps();
            let (mut c00, mut c01) = (zero, zero);
            let (mut c10, mut c11) = (zero, zero);
            let (mut c20, mut c21) = (zero, zero);
            let (mut c30, mut c31) = (zero, zero);
            let (mut c40, mut c41) = (zero, zero);
            let (mut c50, mut c51) = (zero, zero);

            let mut ap = a_packed.as_ptr();
            let mut bp = b_packed.as_ptr();
            for _ in 0..kc {
                let b0 = _mm256_loadu_ps(bp);
                let b1 = _mm256_loadu_ps(bp.add(8));
                let a0 = _mm256_broadcast_ss(&*ap);
                let a1 = _mm256_broadcast_ss(&*ap.add(1));
                let a2 = _mm256_broadcast_ss(&*ap.add(2));
                let a3 = _mm256_broadcast_ss(&*ap.add(3));
                let a4 = _mm256_broadcast_ss(&*ap.add(4));
                let a5 = _mm256_broadcast_ss(&*ap.add(5));

                c00 = _mm256_fmadd_ps(a0, b0, c00);
                c01 = _mm256_fmadd_ps(a0, b1, c01);
                c10 = _mm256_fmadd_ps(a1, b0, c10);
                c11 = _mm256_fmadd_ps(a1, b1, c11);
                c20 = _mm256_fmadd_ps(a2, b0, c20);
                c21 = _mm256_fmadd_ps(a2, b1, c21);
                c30 = _mm256_fmadd_ps(a3, b0, c30);
                c31 = _mm256_fmadd_ps(a3, b1, c31);
                c40 = _mm256_fmadd_ps(a4, b0, c40);
                c41 = _mm256_fmadd_ps(a4, b1, c41);
                c50 = _mm256_fmadd_ps(a5, b0, c50);
                c51 = _mm256_fmadd_ps(a5, b1, c51);

                ap = ap.add(6);
                bp = bp.add(16);
            }

            let mut rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
            ];
            if alpha != 1.0 {
                let va = _mm256_set1_ps(alpha);
                for row in &mut rows {
                    row.0 = _mm256_mul_ps(row.0, va);
                    row.1 = _mm256_mul_ps(row.1, va);
                }
            }
            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 6 && nr_eff == 16 {
                if beta == 0.0 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        _mm256_storeu_ps(dst, row.0);
                        _mm256_storeu_ps(dst.add(8), row.1);
                    }
                } else {
                    let vb = _mm256_set1_ps(beta);
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_loadu_ps(dst), vb, row.0));
                        _mm256_storeu_ps(
                            dst.add(8),
                            _mm256_fmadd_ps(_mm256_loadu_ps(dst.add(8)), vb, row.1),
                        );
                    }
                }
            } else {
                let mut tmp = [0.0f32; 16];
                for (r, row) in rows.iter().take(mr_eff).enumerate() {
                    _mm256_storeu_ps(tmp.as_mut_ptr(), row.0);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), row.1);
                    let row_ptr = cp.add(r * c_row_stride);
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        let ptr = row_ptr.add(col * c_col_stride);
                        *ptr = if beta == 0.0 {
                            val
                        } else {
                            beta.mul_add(*ptr, val)
                        };
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub unsafe fn micro_f64_6x8(
        kc: usize,
        alpha: f64,
        a_packed: &[f64],
        b_packed: &[f64],
        beta: f64,
        out: &mut [f64],
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 6 && nr_eff <= 8);
        assert!(a_packed.len() >= kc * 6 && b_packed.len() >= kc * 8);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < out.len());
        }
        unsafe {
            let zero = _mm256_setzero_pd();
            let (mut c00, mut c01) = (zero, zero);
            let (mut c10, mut c11) = (zero, zero);
            let (mut c20, mut c21) = (zero, zero);
            let (mut c30, mut c31) = (zero, zero);
            let (mut c40, mut c41) = (zero, zero);
            let (mut c50, mut c51) = (zero, zero);

            let mut ap = a_packed.as_ptr();
            let mut bp = b_packed.as_ptr();
            for _ in 0..kc {
                let b0 = _mm256_loadu_pd(bp);
                let b1 = _mm256_loadu_pd(bp.add(4));
                let a0 = _mm256_broadcast_sd(&*ap);
                let a1 = _mm256_broadcast_sd(&*ap.add(1));
                let a2 = _mm256_broadcast_sd(&*ap.add(2));
                let a3 = _mm256_broadcast_sd(&*ap.add(3));
                let a4 = _mm256_broadcast_sd(&*ap.add(4));
                let a5 = _mm256_broadcast_sd(&*ap.add(5));

                c00 = _mm256_fmadd_pd(a0, b0, c00);
                c01 = _mm256_fmadd_pd(a0, b1, c01);
                c10 = _mm256_fmadd_pd(a1, b0, c10);
                c11 = _mm256_fmadd_pd(a1, b1, c11);
                c20 = _mm256_fmadd_pd(a2, b0, c20);
                c21 = _mm256_fmadd_pd(a2, b1, c21);
                c30 = _mm256_fmadd_pd(a3, b0, c30);
                c31 = _mm256_fmadd_pd(a3, b1, c31);
                c40 = _mm256_fmadd_pd(a4, b0, c40);
                c41 = _mm256_fmadd_pd(a4, b1, c41);
                c50 = _mm256_fmadd_pd(a5, b0, c50);
                c51 = _mm256_fmadd_pd(a5, b1, c51);

                ap = ap.add(6);
                bp = bp.add(8);
            }

            let mut rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
            ];
            if alpha != 1.0 {
                let va = _mm256_set1_pd(alpha);
                for row in &mut rows {
                    row.0 = _mm256_mul_pd(row.0, va);
                    row.1 = _mm256_mul_pd(row.1, va);
                }
            }
            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 6 && nr_eff == 8 {
                if beta == 0.0 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        _mm256_storeu_pd(dst, row.0);
                        _mm256_storeu_pd(dst.add(4), row.1);
                    }
                } else {
                    let vb = _mm256_set1_pd(beta);
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        _mm256_storeu_pd(dst, _mm256_fmadd_pd(_mm256_loadu_pd(dst), vb, row.0));
                        _mm256_storeu_pd(
                            dst.add(4),
                            _mm256_fmadd_pd(_mm256_loadu_pd(dst.add(4)), vb, row.1),
                        );
                    }
                }
            } else {
                let mut tmp = [0.0f64; 8];
                for (r, row) in rows.iter().take(mr_eff).enumerate() {
                    _mm256_storeu_pd(tmp.as_mut_ptr(), row.0);
                    _mm256_storeu_pd(tmp.as_mut_ptr().add(4), row.1);
                    let row_ptr = cp.add(r * c_row_stride);
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        let ptr = row_ptr.add(col * c_col_stride);
                        *ptr = if beta == 0.0 {
                            val
                        } else {
                            beta.mul_add(*ptr, val)
                        };
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
        assert_eq!(lhs.len(), rhs.len());
        let len = lhs.len();
        unsafe {
            let mut s0 = _mm256_setzero_ps();
            let mut s1 = _mm256_setzero_ps();
            let mut idx = 0;
            let ap = lhs.as_ptr();
            let bp = rhs.as_ptr();
            while idx + 16 <= len {
                s0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(idx)),
                    _mm256_loadu_ps(bp.add(idx)),
                    s0,
                );
                s1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(idx + 8)),
                    _mm256_loadu_ps(bp.add(idx + 8)),
                    s1,
                );
                idx += 16;
            }
            let total = _mm256_add_ps(s0, s1);
            let mut buf = [0.0f32; 8];
            _mm256_storeu_ps(buf.as_mut_ptr(), total);
            let mut sum: f32 = buf.iter().sum();
            while idx < len {
                sum = (*ap.add(idx)).mul_add(*bp.add(idx), sum);
                idx += 1;
            }
            sum
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f64(lhs: &[f64], rhs: &[f64]) -> f64 {
        assert_eq!(lhs.len(), rhs.len());
        let len = lhs.len();
        unsafe {
            let mut s0 = _mm256_setzero_pd();
            let mut s1 = _mm256_setzero_pd();
            let mut idx = 0;
            let ap = lhs.as_ptr();
            let bp = rhs.as_ptr();
            while idx + 8 <= len {
                s0 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ap.add(idx)),
                    _mm256_loadu_pd(bp.add(idx)),
                    s0,
                );
                s1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ap.add(idx + 4)),
                    _mm256_loadu_pd(bp.add(idx + 4)),
                    s1,
                );
                idx += 8;
            }
            let total = _mm256_add_pd(s0, s1);
            let mut buf = [0.0f64; 4];
            _mm256_storeu_pd(buf.as_mut_ptr(), total);
            let mut sum: f64 = buf.iter().sum();
            while idx < len {
                sum = (*ap.add(idx)).mul_add(*bp.add(idx), sum);
                idx += 1;
            }
            sum
        }
    }
}

// ============================================================================
// Zero-Cost Trait Specialization for f32, f64, i32, i64
// ============================================================================

impl Ring for f32 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0.0
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f32::mul_add(self, a, b)
    }

    #[cfg(target_arch = "x86_64")]
    const GEMM_MR: usize = 6;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_MR: usize = 8;

    #[cfg(target_arch = "x86_64")]
    const GEMM_NR: usize = 16;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_NR: usize = 12;

    #[cfg(target_arch = "x86_64")]
    const GEMM_MC: usize = 96;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_MC: usize = 128;

    #[cfg(target_arch = "aarch64")]
    const GEMM_KC: usize = 512;
    #[cfg(not(target_arch = "aarch64"))]
    const GEMM_KC: usize = 256;

    #[cfg(target_arch = "x86_64")]
    const GEMM_NC: usize = 256;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_NC: usize = 240;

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
        use std::cell::RefCell;
        thread_local! {
            static BUF_A: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        BUF_A.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < a_len {
                guard.resize(a_len, 0.0);
            }
            f(&mut guard[..a_len])
        })
    }

    #[inline]
    fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(b_len: usize, f: F) -> R {
        use std::cell::RefCell;
        thread_local! {
            static BUF_B: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        BUF_B.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < b_len {
                guard.resize(b_len, 0.0);
            }
            f(&mut guard[..b_len])
        })
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn pack_a_panel_row_major(
        kc: usize,
        src: *const Self,
        row_stride: usize,
        dst: *mut Self,
    ) {
        unsafe {
            neon::pack_a_8_row_major_f32(kc, src, row_stride, dst);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn pack_b_panel_col_major(
        kc: usize,
        src: *const Self,
        col_stride: usize,
        dst: *mut Self,
    ) {
        unsafe {
            neon::pack_b_12_col_major_f32(kc, src, col_stride, dst);
        }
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
        #[cfg(target_arch = "aarch64")]
        {
            neon::micro_f32_8x12(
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
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe {
                    avx2::micro_f32_6x16(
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
            } else {
                let mut acc = [[0.0f32; 16]; 6];
                let (a_chunks, _) = a_packed[..kc * 6].as_chunks::<6>();
                let (b_chunks, _) = b_packed[..kc * 16].as_chunks::<16>();
                for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
                    for (acc_row, &ar) in acc.iter_mut().zip(ap) {
                        for (acc_cell, &bv) in acc_row.iter_mut().zip(bp) {
                            *acc_cell = ar.mul_add(bv, *acc_cell);
                        }
                    }
                }
                for (r, acc_row) in acc.iter().take(mr_eff).enumerate() {
                    for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
                        let idx = r * c_row_stride + col * c_col_stride;
                        let prod = alpha * acc_cell;
                        c[idx] = if beta.is_zero() {
                            prod
                        } else {
                            beta.mul_add(c[idx], prod)
                        };
                    }
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            micro_f32_scalar_8x12(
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
    }

    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            neon::dot_f32(a, b)
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { avx2::dot_f32(a, b) };
            }
            a.iter()
                .zip(b.iter())
                .fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            a.iter()
                .zip(b.iter())
                .fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn matmul_4x4_flat(lhs: &[Self; 16], rhs: &[Self; 16]) -> [Self; 16] {
        neon::matmul_4x4_f32(lhs, rhs)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn scale_to_uninit(alpha: Self, src: &[Self], dst: *mut Self) {
        unsafe {
            neon::scale_to_uninit_f32(alpha, src, dst);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn apply_givens_8(a: *mut Self, b: *mut Self, c: Self, s: Self) {
        unsafe {
            neon::apply_givens_8_f32(a, b, c, s);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn apply_givens_8_batch(sp: *mut Self, rots: &[(u32, u32, Self, Self)]) {
        unsafe {
            neon::apply_givens_8_batch_f32(sp, rots);
        }
    }
}

impl Ring for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn one() -> Self {
        1.0
    }
    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0.0
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f64::mul_add(self, a, b)
    }

    #[cfg(target_arch = "x86_64")]
    const GEMM_MR: usize = 6;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_MR: usize = 8;

    #[cfg(target_arch = "x86_64")]
    const GEMM_NR: usize = 8;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_NR: usize = 6;

    #[cfg(target_arch = "x86_64")]
    const GEMM_MC: usize = 96;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_MC: usize = 128;

    const GEMM_KC: usize = 256;
    const GEMM_NC: usize = 192;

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
        use std::cell::RefCell;
        thread_local! {
            static BUF_A: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
        }
        BUF_A.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < a_len {
                guard.resize(a_len, 0.0);
            }
            f(&mut guard[..a_len])
        })
    }

    #[inline]
    fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(b_len: usize, f: F) -> R {
        use std::cell::RefCell;
        thread_local! {
            static BUF_B: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
        }
        BUF_B.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < b_len {
                guard.resize(b_len, 0.0);
            }
            f(&mut guard[..b_len])
        })
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn pack_a_panel_row_major(
        kc: usize,
        src: *const Self,
        row_stride: usize,
        dst: *mut Self,
    ) {
        unsafe {
            neon::pack_a_8_row_major_f64(kc, src, row_stride, dst);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn unpack_8_panel_row_major(
        cols: usize,
        src: *const Self,
        dst: *mut Self,
        row_stride: usize,
    ) {
        unsafe {
            neon::unpack_8_row_major_f64(cols, src, dst, row_stride);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn pack_b_panel_col_major(
        kc: usize,
        src: *const Self,
        col_stride: usize,
        dst: *mut Self,
    ) {
        unsafe {
            neon::pack_b_6_col_major_f64(kc, src, col_stride, dst);
        }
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
        #[cfg(target_arch = "aarch64")]
        {
            neon::micro_f64_8x6(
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
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe {
                    avx2::micro_f64_6x8(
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
            } else {
                let mut acc = [[0.0f64; 8]; 6];
                let (a_chunks, _) = a_packed[..kc * 6].as_chunks::<6>();
                let (b_chunks, _) = b_packed[..kc * 8].as_chunks::<8>();
                for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
                    for (acc_row, &ar) in acc.iter_mut().zip(ap) {
                        for (acc_cell, &bv) in acc_row.iter_mut().zip(bp) {
                            *acc_cell = ar.mul_add(bv, *acc_cell);
                        }
                    }
                }
                for (r, acc_row) in acc.iter().take(mr_eff).enumerate() {
                    for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
                        let idx = r * c_row_stride + col * c_col_stride;
                        let prod = alpha * acc_cell;
                        c[idx] = if beta.is_zero() {
                            prod
                        } else {
                            beta.mul_add(c[idx], prod)
                        };
                    }
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            micro_f64_scalar_8x6(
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
    }

    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            neon::dot_f64(a, b)
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return unsafe { avx2::dot_f64(a, b) };
            }
            a.iter()
                .zip(b.iter())
                .fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            a.iter()
                .zip(b.iter())
                .fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn matmul_4x4_flat(lhs: &[Self; 16], rhs: &[Self; 16]) -> [Self; 16] {
        neon::matmul_4x4_f64(lhs, rhs)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn scale_to_uninit(alpha: Self, src: &[Self], dst: *mut Self) {
        unsafe {
            neon::scale_to_uninit_f64(alpha, src, dst);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn symv_lower_row(row: &[Self], v: &[Self], y: &mut [Self], vr: Self) -> Self {
        neon::symv_lower_row_f64(row, v, y, vr)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn symv_lower_4rows(
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        v: &[Self],
        y: &mut [Self],
        vr: [Self; 4],
    ) -> [Self; 4] {
        neon::symv_lower_4rows_f64(r0, r1, r2, r3, v, y, vr)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn dot4_contiguous(
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        x: &[Self],
    ) -> [Self; 4] {
        neon::dot4_f64(r0, r1, r2, r3, x)
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn axpy4_contiguous(
        a: [Self; 4],
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        y: &mut [Self],
    ) {
        neon::axpy4_f64(a, r0, r1, r2, r3, y);
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    unsafe fn apply_givens_8(a: *mut Self, b: *mut Self, c: Self, s: Self) {
        unsafe {
            neon::apply_givens_8_f64(a, b, c, s);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn apply_givens_8_batch(sp: *mut Self, rots: &[(u32, u32, Self, Self)]) {
        unsafe {
            neon::apply_givens_8_batch_f64(sp, rots);
        }
    }

    #[cfg(target_arch = "aarch64")]
    const COMPLEX_GEMM_MR: usize = 4;
    #[cfg(target_arch = "aarch64")]
    const COMPLEX_GEMM_NR: usize = 6;
    #[cfg(target_arch = "aarch64")]
    const COMPLEX_GEMM_MC: usize = 64;
    #[cfg(target_arch = "aarch64")]
    const COMPLEX_GEMM_KC: usize = 256;
    #[cfg(target_arch = "aarch64")]
    const COMPLEX_GEMM_NC: usize = 192;

    #[inline]
    fn complex_with_gemm_a_scratch<R, F: FnOnce(&mut [Complex<Self>]) -> R>(
        a_len: usize,
        f: F,
    ) -> R {
        use std::cell::RefCell;
        thread_local! {
            static BUF_CA: RefCell<Vec<Complex<f64>>> = const { RefCell::new(Vec::new()) };
        }
        BUF_CA.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < a_len {
                guard.resize(a_len, Complex::new(0.0, 0.0));
            }
            f(&mut guard[..a_len])
        })
    }

    #[inline]
    fn complex_with_gemm_b_scratch<R, F: FnOnce(&mut [Complex<Self>]) -> R>(
        b_len: usize,
        f: F,
    ) -> R {
        use std::cell::RefCell;
        thread_local! {
            static BUF_CB: RefCell<Vec<Complex<f64>>> = const { RefCell::new(Vec::new()) };
        }
        BUF_CB.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < b_len {
                guard.resize(b_len, Complex::new(0.0, 0.0));
            }
            f(&mut guard[..b_len])
        })
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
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
        neon::micro_c64_4x6(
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
}

impl Ring for i32 {
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn one() -> Self {
        1
    }
    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    const GEMM_MR: usize = 8;
    #[cfg(target_arch = "aarch64")]
    const GEMM_NR: usize = 12;
    #[cfg(not(target_arch = "aarch64"))]
    const GEMM_NR: usize = 8;
    const GEMM_MC: usize = 128;
    #[cfg(target_arch = "aarch64")]
    const GEMM_KC: usize = 512;
    #[cfg(not(target_arch = "aarch64"))]
    const GEMM_KC: usize = 256;
    #[cfg(target_arch = "aarch64")]
    const GEMM_NC: usize = 240;
    #[cfg(not(target_arch = "aarch64"))]
    const GEMM_NC: usize = 256;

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
        use std::cell::RefCell;
        thread_local! {
            static BUF_A: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
        }
        BUF_A.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < a_len {
                guard.resize(a_len, 0);
            }
            f(&mut guard[..a_len])
        })
    }

    #[inline]
    fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(b_len: usize, f: F) -> R {
        use std::cell::RefCell;
        thread_local! {
            static BUF_B: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
        }
        BUF_B.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.len() < b_len {
                guard.resize(b_len, 0);
            }
            f(&mut guard[..b_len])
        })
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn pack_a_panel_row_major(
        kc: usize,
        src: *const Self,
        row_stride: usize,
        dst: *mut Self,
    ) {
        unsafe {
            neon::pack_a_8_row_major_i32(kc, src, row_stride, dst);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    unsafe fn pack_b_panel_col_major(
        kc: usize,
        src: *const Self,
        col_stride: usize,
        dst: *mut Self,
    ) {
        unsafe {
            neon::pack_b_12_col_major_i32(kc, src, col_stride, dst);
        }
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
        #[cfg(target_arch = "aarch64")]
        {
            neon::micro_i32_8x12(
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
        #[cfg(not(target_arch = "aarch64"))]
        {
            micro_i32_scalar_8x8(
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
    }
}

impl Ring for i64 {
    #[inline]
    fn zero() -> Self {
        0
    }
    #[inline]
    fn one() -> Self {
        1
    }
    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }
}

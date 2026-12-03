//! Architecture-specialized SIMD micro-kernels and dot products for primitive types.
//!
//! Only kernels empirically verified to outperform safe Rust are implemented with
//! `unsafe` SIMD intrinsics (GEMM micro-kernels for `f32`, `f64`, `i32`, and `dot`
//! products for `f32`, `f64`). Elementwise ops (`add`, `sub`, `mul`, `scale`, `axpy`)
//! use safe Rust defaults where LLVM auto-vectorization matches or beats intrinsics.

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
mod neon {
    use std::arch::aarch64::{
        vaddq_f32, vaddq_f64, vaddq_s32, vaddvq_f32, vaddvq_f64, vdupq_n_f32, vdupq_n_f64,
        vdupq_n_s32, vfmaq_f32, vfmaq_f64, vfmaq_laneq_f32, vfmaq_laneq_f64, vld1q_f32, vld1q_f64,
        vld1q_s32, vmlaq_laneq_s32, vmlaq_s32, vmulq_f32, vmulq_f64, vmulq_s32, vst1q_f32,
        vst1q_f64, vst1q_s32,
    };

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

            for _ in 0..kc {
                let a0 = vld1q_f32(ap);
                let a1 = vld1q_f32(ap.add(4));
                let b0 = vld1q_f32(bp);
                let b1 = vld1q_f32(bp.add(4));
                let b2 = vld1q_f32(bp.add(8));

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

                ap = ap.add(8);
                bp = bp.add(12);
            }

            let mut rows = [
                (c00, c01, c02),
                (c10, c11, c12),
                (c20, c21, c22),
                (c30, c31, c32),
                (c40, c41, c42),
                (c50, c51, c52),
                (c60, c61, c62),
                (c70, c71, c72),
            ];

            if alpha != 1.0 {
                let va = vdupq_n_f32(alpha);
                for row in &mut rows {
                    row.0 = vmulq_f32(row.0, va);
                    row.1 = vmulq_f32(row.1, va);
                    row.2 = vmulq_f32(row.2, va);
                }
            }

            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 8 && nr_eff == 12 {
                if beta == 0.0 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_f32(dst, row.0);
                        vst1q_f32(dst.add(4), row.1);
                        vst1q_f32(dst.add(8), row.2);
                    }
                } else if beta == 1.0 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), row.0));
                        vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), row.1));
                        vst1q_f32(dst.add(8), vaddq_f32(vld1q_f32(dst.add(8)), row.2));
                    }
                } else {
                    let vb = vdupq_n_f32(beta);
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_f32(dst, vfmaq_f32(row.0, vld1q_f32(dst), vb));
                        vst1q_f32(dst.add(4), vfmaq_f32(row.1, vld1q_f32(dst.add(4)), vb));
                        vst1q_f32(dst.add(8), vfmaq_f32(row.2, vld1q_f32(dst.add(8)), vb));
                    }
                }
            } else {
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

            for _ in 0..kc {
                let a0 = vld1q_f64(ap);
                let a1 = vld1q_f64(ap.add(2));
                let a2 = vld1q_f64(ap.add(4));
                let a3 = vld1q_f64(ap.add(6));
                let b0 = vld1q_f64(bp);
                let b1 = vld1q_f64(bp.add(2));
                let b2 = vld1q_f64(bp.add(4));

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

                ap = ap.add(8);
                bp = bp.add(6);
            }

            let mut rows = [
                (c00, c01, c02),
                (c10, c11, c12),
                (c20, c21, c22),
                (c30, c31, c32),
                (c40, c41, c42),
                (c50, c51, c52),
                (c60, c61, c62),
                (c70, c71, c72),
            ];

            if alpha != 1.0 {
                let va = vdupq_n_f64(alpha);
                for row in &mut rows {
                    row.0 = vmulq_f64(row.0, va);
                    row.1 = vmulq_f64(row.1, va);
                    row.2 = vmulq_f64(row.2, va);
                }
            }

            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 8 && nr_eff == 6 {
                if beta == 0.0 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_f64(dst, row.0);
                        vst1q_f64(dst.add(2), row.1);
                        vst1q_f64(dst.add(4), row.2);
                    }
                } else if beta == 1.0 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), row.0));
                        vst1q_f64(dst.add(2), vaddq_f64(vld1q_f64(dst.add(2)), row.1));
                        vst1q_f64(dst.add(4), vaddq_f64(vld1q_f64(dst.add(4)), row.2));
                    }
                } else {
                    let vb = vdupq_n_f64(beta);
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_f64(dst, vfmaq_f64(row.0, vld1q_f64(dst), vb));
                        vst1q_f64(dst.add(2), vfmaq_f64(row.1, vld1q_f64(dst.add(2)), vb));
                        vst1q_f64(dst.add(4), vfmaq_f64(row.2, vld1q_f64(dst.add(4)), vb));
                    }
                }
            } else {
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

    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn micro_i32_8x8(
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
        assert!(mr_eff <= 8 && nr_eff <= 8);
        assert!(a_packed.len() >= kc * 8 && b_packed.len() >= kc * 8);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_row_stride + (nr_eff - 1) * c_col_stride < out.len());
        }

        unsafe {
            let zero = vdupq_n_s32(0);
            let (mut c00, mut c01) = (zero, zero);
            let (mut c10, mut c11) = (zero, zero);
            let (mut c20, mut c21) = (zero, zero);
            let (mut c30, mut c31) = (zero, zero);
            let (mut c40, mut c41) = (zero, zero);
            let (mut c50, mut c51) = (zero, zero);
            let (mut c60, mut c61) = (zero, zero);
            let (mut c70, mut c71) = (zero, zero);

            let mut ap = a_packed.as_ptr();
            let mut bp = b_packed.as_ptr();
            for _ in 0..kc {
                let a0 = vld1q_s32(ap);
                let a1 = vld1q_s32(ap.add(4));
                let b0 = vld1q_s32(bp);
                let b1 = vld1q_s32(bp.add(4));

                c00 = vmlaq_laneq_s32::<0>(c00, b0, a0);
                c01 = vmlaq_laneq_s32::<0>(c01, b1, a0);
                c10 = vmlaq_laneq_s32::<1>(c10, b0, a0);
                c11 = vmlaq_laneq_s32::<1>(c11, b1, a0);
                c20 = vmlaq_laneq_s32::<2>(c20, b0, a0);
                c21 = vmlaq_laneq_s32::<2>(c21, b1, a0);
                c30 = vmlaq_laneq_s32::<3>(c30, b0, a0);
                c31 = vmlaq_laneq_s32::<3>(c31, b1, a0);

                c40 = vmlaq_laneq_s32::<0>(c40, b0, a1);
                c41 = vmlaq_laneq_s32::<0>(c41, b1, a1);
                c50 = vmlaq_laneq_s32::<1>(c50, b0, a1);
                c51 = vmlaq_laneq_s32::<1>(c51, b1, a1);
                c60 = vmlaq_laneq_s32::<2>(c60, b0, a1);
                c61 = vmlaq_laneq_s32::<2>(c61, b1, a1);
                c70 = vmlaq_laneq_s32::<3>(c70, b0, a1);
                c71 = vmlaq_laneq_s32::<3>(c71, b1, a1);

                ap = ap.add(8);
                bp = bp.add(8);
            }

            let mut rows = [
                (c00, c01),
                (c10, c11),
                (c20, c21),
                (c30, c31),
                (c40, c41),
                (c50, c51),
                (c60, c61),
                (c70, c71),
            ];
            if alpha != 1 {
                let va = vdupq_n_s32(alpha);
                for row in &mut rows {
                    row.0 = vmulq_s32(row.0, va);
                    row.1 = vmulq_s32(row.1, va);
                }
            }

            let cp = out.as_mut_ptr();
            if c_col_stride == 1 && mr_eff == 8 && nr_eff == 8 {
                if beta == 0 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_s32(dst, row.0);
                        vst1q_s32(dst.add(4), row.1);
                    }
                } else if beta == 1 {
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_s32(dst, vaddq_s32(vld1q_s32(dst), row.0));
                        vst1q_s32(dst.add(4), vaddq_s32(vld1q_s32(dst.add(4)), row.1));
                    }
                } else {
                    let vb = vdupq_n_s32(beta);
                    for (r, row) in rows.iter().enumerate() {
                        let dst = cp.add(r * c_row_stride);
                        vst1q_s32(dst, vmlaq_s32(row.0, vld1q_s32(dst), vb));
                        vst1q_s32(dst.add(4), vmlaq_s32(row.1, vld1q_s32(dst.add(4)), vb));
                    }
                }
            } else {
                let mut tmp = [0i32; 8];
                for (r, row) in rows.iter().take(mr_eff).enumerate() {
                    vst1q_s32(tmp.as_mut_ptr(), row.0);
                    vst1q_s32(tmp.as_mut_ptr().add(4), row.1);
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
        use std::cell::RefCell;
        thread_local! {
            static BUFS: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
        }
        BUFS.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.0.len() < a_len {
                guard.0.resize(a_len, 0.0);
            }
            if guard.1.len() < b_len {
                guard.1.resize(b_len, 0.0);
            }
            let (a, b) = &mut *guard;
            f(&mut a[..a_len], &mut b[..b_len])
        })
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
        use std::cell::RefCell;
        thread_local! {
            static BUFS: RefCell<(Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new())) };
        }
        BUFS.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.0.len() < a_len {
                guard.0.resize(a_len, 0.0);
            }
            if guard.1.len() < b_len {
                guard.1.resize(b_len, 0.0);
            }
            let (a, b) = &mut *guard;
            f(&mut a[..a_len], &mut b[..b_len])
        })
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
    const GEMM_NR: usize = 8;
    const GEMM_MC: usize = 128;
    const GEMM_KC: usize = 256;
    const GEMM_NC: usize = 256;

    #[inline]
    fn with_gemm_scratch<R, F: FnOnce(&mut [Self], &mut [Self]) -> R>(
        a_len: usize,
        b_len: usize,
        f: F,
    ) -> R {
        use std::cell::RefCell;
        thread_local! {
            static BUFS: RefCell<(Vec<i32>, Vec<i32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
        }
        BUFS.with(|cell| {
            let mut guard = cell.borrow_mut();
            if guard.0.len() < a_len {
                guard.0.resize(a_len, 0);
            }
            if guard.1.len() < b_len {
                guard.1.resize(b_len, 0);
            }
            let (a, b) = &mut *guard;
            f(&mut a[..a_len], &mut b[..b_len])
        })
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
            neon::micro_i32_8x8(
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

//! Architecture-specialized SIMD micro-kernels and fused multi-row primitives for primitive types.
//!
//! Only kernels empirically verified to outperform safe Rust use `unsafe` SIMD intrinsics
//! (GEMM micro-kernels for `f32`, `f64`, `i32`, `Complex<f64>`, and 32-bit 4×4 NEON packing).
//! Elementwise ops (`add`, `sub`, `mul`, `scale`, `axpy`, `axpy4`), `dot`, `symv_lower_row`,
//! `matmul_4x4_flat`, `apply_givens_8_batch`, and all `f64` packing / strip unpacking use
//! 100% portable safe Rust; `dot4_f64` and `symv_lower_4rows_f64` use pointer-free safe
//! `#[target_feature(enable = "neon")]` value intrinsics over slice chunks.

use crate::complex::Complex;
use crate::traits::{MicroTileMut, Ring, assert_packed_len};

/// 16-accumulator safe `f32` dot product (matches 4 × 4-lane SIMD FMA throughput).
#[inline]
fn dot_f32_safe_16(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut s = [0.0f32; 16];
    let (ca, ra) = a.as_chunks::<16>();
    let (cb, rb) = b.as_chunks::<16>();
    for (x, y) in ca.iter().zip(cb.iter()) {
        for i in 0..16 {
            s[i] = x[i].mul_add(y[i], s[i]);
        }
    }
    let mut sum = ((s[0] + s[4]) + (s[8] + s[12]))
        + ((s[1] + s[5]) + (s[9] + s[13]))
        + ((s[2] + s[6]) + (s[10] + s[14]))
        + ((s[3] + s[7]) + (s[11] + s[15]));
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        sum = x.mul_add(y, sum);
    }
    sum
}

// ============================================================================
// Portable Safe Micro-Kernel Fallbacks (used on non-NEON / non-AVX2 targets)
// ============================================================================

#[allow(dead_code)]
#[inline]
fn micro_f32_scalar_8x12(
    kc: usize,
    alpha: f32,
    a_packed: &[f32],
    b_packed: &[f32],
    beta: f32,
    mut c: MicroTileMut<'_, f32>,
) {
    let mr_eff = c.rows();
    let nr_eff = c.cols();
    assert!(mr_eff <= 8 && nr_eff <= 12);
    assert_packed_len(a_packed.len(), kc, 8);
    assert_packed_len(b_packed.len(), kc, 12);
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
        for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
            let prod = alpha * acc_cell;
            let cell = c.get_mut(r, col);
            *cell = if beta_zero {
                prod
            } else {
                beta.mul_add(*cell, prod)
            };
        }
    }
}

#[allow(dead_code)]
#[inline]
fn micro_f64_scalar_8x6(
    kc: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed: &[f64],
    beta: f64,
    mut c: MicroTileMut<'_, f64>,
) {
    let mr_eff = c.rows();
    let nr_eff = c.cols();
    assert!(mr_eff <= 8 && nr_eff <= 6);
    assert_packed_len(a_packed.len(), kc, 8);
    assert_packed_len(b_packed.len(), kc, 6);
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
        for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
            let prod = alpha * acc_cell;
            let cell = c.get_mut(r, col);
            *cell = if beta_zero {
                prod
            } else {
                beta.mul_add(*cell, prod)
            };
        }
    }
}

#[allow(dead_code)]
#[inline]
fn micro_i32_scalar_8x8(
    kc: usize,
    alpha: i32,
    a_packed: &[i32],
    b_packed: &[i32],
    beta: i32,
    mut c: MicroTileMut<'_, i32>,
) {
    let mr_eff = c.rows();
    let nr_eff = c.cols();
    assert!(mr_eff <= 8 && nr_eff <= 8);
    assert_packed_len(a_packed.len(), kc, 8);
    assert_packed_len(b_packed.len(), kc, 8);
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
        for (col, &acc_cell) in acc_row.iter().take(nr_eff).enumerate() {
            let prod = alpha.wrapping_mul(acc_cell);
            let cell = c.get_mut(r, col);
            *cell = if beta == 0 {
                prod
            } else {
                beta.wrapping_mul(*cell).wrapping_add(prod)
            };
        }
    }
}

// ============================================================================
// AArch64 NEON Micro-Kernels & Dot Products
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(clippy::inline_always)]
mod neon {
    use std::arch::aarch64::{
        float64x2_t, float64x2x2_t, vaddq_f32, vaddq_f64, vaddq_s32, vaddvq_f64, vcombine_f32,
        vcombine_s32, vdupq_n_f32, vdupq_n_f64, vdupq_n_s32, vfmaq_f32, vfmaq_f64, vfmaq_laneq_f32,
        vfmaq_laneq_f64, vfmsq_f64, vfmsq_laneq_f64, vget_high_f32, vget_high_s32, vget_low_f32,
        vget_low_s32, vgetq_lane_f64, vld1q_f32, vld1q_f64, vld1q_s32, vld2q_f64, vmlaq_laneq_s32,
        vmlaq_s32, vmulq_f32, vmulq_f64, vmulq_s32, vsetq_lane_f64, vst1q_f32, vst1q_f64,
        vst1q_s32, vst2q_f64, vtrn1q_f32, vtrn1q_s32, vtrn2q_f32, vtrn2q_s32,
    };

    use crate::complex::Complex;
    use crate::traits::assert_packed_len;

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
    pub fn pack_a_8_f32(rows: &[&[f32]], kc: usize, dst: &mut [f32]) {
        assert_eq!(rows.len(), 8);
        for row in rows {
            assert!(row.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 8);
        let vec_kc = kc & !3;
        // SAFETY: Upfront assertions verify every row has `>= kc` elements and `dst` has
        // `>= kc * 8` elements.
        unsafe {
            let r0 = rows[0].as_ptr();
            let r1 = rows[1].as_ptr();
            let r2 = rows[2].as_ptr();
            let r3 = rows[3].as_ptr();
            let r4 = rows[4].as_ptr();
            let r5 = rows[5].as_ptr();
            let r6 = rows[6].as_ptr();
            let r7 = rows[7].as_ptr();

            let mut p = 0;
            let mut d = dst.as_mut_ptr();
            while p < vec_kc {
                transpose_4x4_f32(r0.add(p), r1.add(p), r2.add(p), r3.add(p), d, 8);
                transpose_4x4_f32(r4.add(p), r5.add(p), r6.add(p), r7.add(p), d.add(4), 8);
                d = d.add(32);
                p += 4;
            }
        }
        for p in vec_kc..kc {
            let d = &mut dst[p * 8..(p + 1) * 8];
            for (slot, row) in d.iter_mut().zip(rows) {
                *slot = row[p];
            }
        }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[inline]
    pub fn pack_b_12_f32(cols: &[&[f32]], kc: usize, dst: &mut [f32]) {
        assert_eq!(cols.len(), 12);
        for col in cols {
            assert!(col.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 12);
        let vec_kc = kc & !3;
        // SAFETY: Upfront assertions verify every column has `>= kc` elements and `dst` has
        // `>= kc * 12` elements.
        unsafe {
            let c: [*const f32; 12] = std::array::from_fn(|i| cols[i].as_ptr());
            let mut p = 0;
            let mut d = dst.as_mut_ptr();
            while p < vec_kc {
                transpose_4x4_f32(c[0].add(p), c[1].add(p), c[2].add(p), c[3].add(p), d, 12);
                transpose_4x4_f32(
                    c[4].add(p),
                    c[5].add(p),
                    c[6].add(p),
                    c[7].add(p),
                    d.add(4),
                    12,
                );
                transpose_4x4_f32(
                    c[8].add(p),
                    c[9].add(p),
                    c[10].add(p),
                    c[11].add(p),
                    d.add(8),
                    12,
                );
                d = d.add(48);
                p += 4;
            }
        }
        for p in vec_kc..kc {
            let d = &mut dst[p * 12..(p + 1) * 12];
            for (slot, col) in d.iter_mut().zip(cols) {
                *slot = col[p];
            }
        }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub unsafe fn micro_f32_8x12(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        cp: *mut f32,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert_packed_len(a_packed.len(), kc, 8);
        assert_packed_len(b_packed.len(), kc, 12);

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

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub unsafe fn micro_f64_8x6(
        kc: usize,
        alpha: f64,
        a_packed: &[f64],
        b_packed: &[f64],
        beta: f64,
        cp: *mut f64,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 6);
        assert_packed_len(a_packed.len(), kc, 8);
        assert_packed_len(b_packed.len(), kc, 6);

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
    pub fn pack_a_8_i32(rows: &[&[i32]], kc: usize, dst: &mut [i32]) {
        assert_eq!(rows.len(), 8);
        for row in rows {
            assert!(row.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 8);
        let vec_kc = kc & !3;
        // SAFETY: Upfront assertions verify every row has `>= kc` elements and `dst` has
        // `>= kc * 8` elements.
        unsafe {
            let r0 = rows[0].as_ptr();
            let r1 = rows[1].as_ptr();
            let r2 = rows[2].as_ptr();
            let r3 = rows[3].as_ptr();
            let r4 = rows[4].as_ptr();
            let r5 = rows[5].as_ptr();
            let r6 = rows[6].as_ptr();
            let r7 = rows[7].as_ptr();

            let mut p = 0;
            let mut d = dst.as_mut_ptr();
            while p < vec_kc {
                transpose_4x4_s32(r0.add(p), r1.add(p), r2.add(p), r3.add(p), d, 8);
                transpose_4x4_s32(r4.add(p), r5.add(p), r6.add(p), r7.add(p), d.add(4), 8);
                d = d.add(32);
                p += 4;
            }
        }
        for p in vec_kc..kc {
            let d = &mut dst[p * 8..(p + 1) * 8];
            for (slot, row) in d.iter_mut().zip(rows) {
                *slot = row[p];
            }
        }
    }

    #[inline]
    pub fn pack_b_12_i32(cols: &[&[i32]], kc: usize, dst: &mut [i32]) {
        assert_eq!(cols.len(), 12);
        for col in cols {
            assert!(col.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 12);
        let vec_kc = kc & !3;
        // SAFETY: Upfront assertions verify every column has `>= kc` elements and `dst` has
        // `>= kc * 12` elements.
        unsafe {
            let c: [*const i32; 12] = std::array::from_fn(|i| cols[i].as_ptr());
            let mut p = 0;
            let mut d = dst.as_mut_ptr();
            while p < vec_kc {
                transpose_4x4_s32(c[0].add(p), c[1].add(p), c[2].add(p), c[3].add(p), d, 12);
                transpose_4x4_s32(
                    c[4].add(p),
                    c[5].add(p),
                    c[6].add(p),
                    c[7].add(p),
                    d.add(4),
                    12,
                );
                transpose_4x4_s32(
                    c[8].add(p),
                    c[9].add(p),
                    c[10].add(p),
                    c[11].add(p),
                    d.add(8),
                    12,
                );
                d = d.add(48);
                p += 4;
            }
        }
        for p in vec_kc..kc {
            let d = &mut dst[p * 12..(p + 1) * 12];
            for (slot, col) in d.iter_mut().zip(cols) {
                *slot = col[p];
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub unsafe fn micro_i32_8x12(
        kc: usize,
        alpha: i32,
        a_packed: &[i32],
        b_packed: &[i32],
        beta: i32,
        cp: *mut i32,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert_packed_len(a_packed.len(), kc, 8);
        assert_packed_len(b_packed.len(), kc, 12);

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

    /// NEON 4×6 `Complex<f64>` micro-kernel using `vld2q_f64`/`vst2q_f64` de-interleaving
    /// loads/stores and 24 accumulator registers (`4 rows × 3 col-pairs × {re, im}`).
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub unsafe fn micro_c64_4x6(
        kc: usize,
        alpha: Complex<f64>,
        a_packed: &[Complex<f64>],
        b_packed: &[Complex<f64>],
        beta: Complex<f64>,
        cp: *mut Complex<f64>,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 4 && nr_eff <= 6);
        assert_packed_len(a_packed.len(), kc, 4);
        assert_packed_len(b_packed.len(), kc, 6);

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

    #[target_feature(enable = "neon")]
    #[inline]
    fn load2_f64(a: [f64; 2]) -> float64x2_t {
        vsetq_lane_f64::<1>(a[1], vdupq_n_f64(a[0]))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn store2_f64(v: float64x2_t) -> [f64; 2] {
        [vgetq_lane_f64::<0>(v), vgetq_lane_f64::<1>(v)]
    }

    /// Four-row fused NEON symmetric lower-triangle matvec step for `f64`:
    /// loads `v` and loads/stores `y` once per 4 rows of `A`, with zero raw pointers
    /// or `unsafe` blocks inside the function body.
    #[target_feature(enable = "neon")]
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
        assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        assert_eq!(y.len(), len);

        let vr0 = vdupq_n_f64(vr[0]);
        let vr1 = vdupq_n_f64(vr[1]);
        let vr2 = vdupq_n_f64(vr[2]);
        let vr3 = vdupq_n_f64(vr[3]);

        let z = vdupq_n_f64(0.0);
        let (mut d0a, mut d0b) = (z, z);
        let (mut d1a, mut d1b) = (z, z);
        let (mut d2a, mut d2b) = (z, z);
        let (mut d3a, mut d3b) = (z, z);

        let (cv, tv) = v.as_chunks::<4>();
        let (cy, ty) = y.as_chunks_mut::<4>();
        let (c0, t0) = r0.as_chunks::<4>();
        let (c1, t1) = r1.as_chunks::<4>();
        let (c2, t2) = r2.as_chunks::<4>();
        let (c3, t3) = r3.as_chunks::<4>();

        for (((((vc, yc), a0), a1), a2), a3) in cv.iter().zip(cy).zip(c0).zip(c1).zip(c2).zip(c3) {
            let va = load2_f64([vc[0], vc[1]]);
            let vb = load2_f64([vc[2], vc[3]]);
            let mut ya = load2_f64([yc[0], yc[1]]);
            let mut yb = load2_f64([yc[2], yc[3]]);

            let a0a = load2_f64([a0[0], a0[1]]);
            let a0b = load2_f64([a0[2], a0[3]]);
            d0a = vfmaq_f64(d0a, a0a, va);
            d0b = vfmaq_f64(d0b, a0b, vb);
            ya = vfmaq_f64(ya, vr0, a0a);
            yb = vfmaq_f64(yb, vr0, a0b);

            let a1a = load2_f64([a1[0], a1[1]]);
            let a1b = load2_f64([a1[2], a1[3]]);
            d1a = vfmaq_f64(d1a, a1a, va);
            d1b = vfmaq_f64(d1b, a1b, vb);
            ya = vfmaq_f64(ya, vr1, a1a);
            yb = vfmaq_f64(yb, vr1, a1b);

            let a2a = load2_f64([a2[0], a2[1]]);
            let a2b = load2_f64([a2[2], a2[3]]);
            d2a = vfmaq_f64(d2a, a2a, va);
            d2b = vfmaq_f64(d2b, a2b, vb);
            ya = vfmaq_f64(ya, vr2, a2a);
            yb = vfmaq_f64(yb, vr2, a2b);

            let a3a = load2_f64([a3[0], a3[1]]);
            let a3b = load2_f64([a3[2], a3[3]]);
            d3a = vfmaq_f64(d3a, a3a, va);
            d3b = vfmaq_f64(d3b, a3b, vb);
            ya = vfmaq_f64(ya, vr3, a3a);
            yb = vfmaq_f64(yb, vr3, a3b);

            let [y0, y1] = store2_f64(ya);
            let [y2, y3] = store2_f64(yb);
            *yc = [y0, y1, y2, y3];
        }

        let mut s0 = vaddvq_f64(vaddq_f64(d0a, d0b));
        let mut s1 = vaddvq_f64(vaddq_f64(d1a, d1b));
        let mut s2 = vaddvq_f64(vaddq_f64(d2a, d2b));
        let mut s3 = vaddvq_f64(vaddq_f64(d3a, d3b));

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

    /// Four-row fused NEON dot product for `f64` (loads `x` once for 4 rows),
    /// with zero raw pointers or `unsafe` blocks inside the function body.
    #[target_feature(enable = "neon")]
    #[inline]
    pub fn dot4_f64(r0: &[f64], r1: &[f64], r2: &[f64], r3: &[f64], x: &[f64]) -> [f64; 4] {
        let len = x.len();
        assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);

        let z = vdupq_n_f64(0.0);
        let (mut d0a, mut d0b) = (z, z);
        let (mut d1a, mut d1b) = (z, z);
        let (mut d2a, mut d2b) = (z, z);
        let (mut d3a, mut d3b) = (z, z);

        let (cx, tx) = x.as_chunks::<4>();
        let (c0, t0) = r0.as_chunks::<4>();
        let (c1, t1) = r1.as_chunks::<4>();
        let (c2, t2) = r2.as_chunks::<4>();
        let (c3, t3) = r3.as_chunks::<4>();

        for ((((xc, a0), a1), a2), a3) in cx.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
            let xa = load2_f64([xc[0], xc[1]]);
            let xb = load2_f64([xc[2], xc[3]]);
            d0a = vfmaq_f64(d0a, load2_f64([a0[0], a0[1]]), xa);
            d0b = vfmaq_f64(d0b, load2_f64([a0[2], a0[3]]), xb);
            d1a = vfmaq_f64(d1a, load2_f64([a1[0], a1[1]]), xa);
            d1b = vfmaq_f64(d1b, load2_f64([a1[2], a1[3]]), xb);
            d2a = vfmaq_f64(d2a, load2_f64([a2[0], a2[1]]), xa);
            d2b = vfmaq_f64(d2b, load2_f64([a2[2], a2[3]]), xb);
            d3a = vfmaq_f64(d3a, load2_f64([a3[0], a3[1]]), xa);
            d3b = vfmaq_f64(d3b, load2_f64([a3[2], a3[3]]), xb);
        }

        let mut s0 = vaddvq_f64(vaddq_f64(d0a, d0b));
        let mut s1 = vaddvq_f64(vaddq_f64(d1a, d1b));
        let mut s2 = vaddvq_f64(vaddq_f64(d2a, d2b));
        let mut s3 = vaddvq_f64(vaddq_f64(d3a, d3b));

        for ((((&xj, &a0), &a1), &a2), &a3) in tx.iter().zip(t0).zip(t1).zip(t2).zip(t3) {
            s0 = a0.mul_add(xj, s0);
            s1 = a1.mul_add(xj, s1);
            s2 = a2.mul_add(xj, s2);
            s3 = a3.mul_add(xj, s3);
        }
        [s0, s1, s2, s3]
    }
}

// ============================================================================
// x86_64 AVX2 + FMA Micro-Kernels & Dot Products (runtime-dispatched)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        _mm256_broadcast_sd, _mm256_broadcast_ss, _mm256_fmadd_pd, _mm256_fmadd_ps,
        _mm256_loadu_pd, _mm256_loadu_ps, _mm256_mul_pd, _mm256_mul_ps, _mm256_set1_pd,
        _mm256_set1_ps, _mm256_setzero_pd, _mm256_setzero_ps, _mm256_storeu_pd, _mm256_storeu_ps,
    };

    use crate::traits::assert_packed_len;

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub unsafe fn micro_f32_6x16(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        cp: *mut f32,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 6 && nr_eff <= 16);
        assert_packed_len(a_packed.len(), kc, 6);
        assert_packed_len(b_packed.len(), kc, 16);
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
        cp: *mut f64,
        c_row_stride: usize,
        c_col_stride: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 6 && nr_eff <= 8);
        assert_packed_len(a_packed.len(), kc, 6);
        assert_packed_len(b_packed.len(), kc, 8);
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
    pub fn dot_f32(lhs: &[f32], rhs: &[f32]) -> f32 {
        super::dot_f32_safe_16(lhs, rhs)
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn dot_f64(lhs: &[f64], rhs: &[f64]) -> f64 {
        assert_eq!(lhs.len(), rhs.len());
        let mut s = [0.0f64; 8];
        let (ca, ra) = lhs.as_chunks::<8>();
        let (cb, rb) = rhs.as_chunks::<8>();
        for (x, y) in ca.iter().zip(cb.iter()) {
            for i in 0..8 {
                s[i] = x[i].mul_add(y[i], s[i]);
            }
        }
        let mut sum = ((s[0] + s[2]) + (s[4] + s[6])) + ((s[1] + s[3]) + (s[5] + s[7]));
        for (&x, &y) in ra.iter().zip(rb.iter()) {
            sum = x.mul_add(y, sum);
        }
        sum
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

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_MR: usize = 32;
    #[cfg(target_arch = "x86_64")]
    const GEMM_MR: usize = 6;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    )))]
    const GEMM_MR: usize = 8;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_NR: usize = 32;
    #[cfg(target_arch = "x86_64")]
    const GEMM_NR: usize = 16;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    )))]
    const GEMM_NR: usize = 12;

    #[cfg(target_arch = "x86_64")]
    const GEMM_MC: usize = 96;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_MC: usize = 128;

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const GEMM_KC: usize = 512;
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    const GEMM_KC: usize = 256;

    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    ))]
    const GEMM_NC: usize = 256;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    )))]
    const GEMM_NC: usize = 240;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_DIRECT_B: bool = true;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn with_gemm_kernel_ctx<R, F: FnOnce() -> R>(f: F) -> R {
        crate::amx::with_amx_ctx(f)
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn gemm_microkernel_tile_strided_b(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_slice: &[Self],
        b_row_stride: usize,
        beta: Self,
        mut c: MicroTileMut<'_, Self>,
    ) {
        assert_packed_len(a_packed.len(), kc, 32);
        if kc > 0 {
            let need = (kc - 1)
                .checked_mul(b_row_stride)
                .and_then(|o| o.checked_add(32))
                .expect("strided B offset overflow");
            assert!(b_slice.len() >= need, "strided B slice too short");
        }
        // SAFETY: Bounds checked above and `MicroTileMut` guarantees exclusive in-bounds access.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            crate::amx::micro_f32_32x32_strided_b(
                kc,
                alpha,
                a_packed.as_ptr(),
                b_slice.as_ptr(),
                b_row_stride,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
        }
    }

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
        #[repr(C, align(128))]
        #[derive(Copy, Clone)]
        struct Block([f32; 32]);
        thread_local! {
            static BUF_A: RefCell<Vec<Block>> = const { RefCell::new(Vec::new()) };
        }
        BUF_A.with(|cell| {
            let mut guard = cell.borrow_mut();
            let blocks = a_len.div_ceil(32);
            if guard.len() < blocks {
                guard.resize(blocks, Block([0.0; 32]));
            }
            // SAFETY: `Block` has size 128 and no padding (`[f32; 32]`), and `blocks * 32 >= a_len`.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(guard.as_mut_ptr().cast::<f32>(), a_len) };
            f(slice)
        })
    }

    #[inline]
    fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(b_len: usize, f: F) -> R {
        use std::cell::RefCell;
        #[repr(C, align(128))]
        #[derive(Copy, Clone)]
        struct Block([f32; 32]);
        thread_local! {
            static BUF_B: RefCell<Vec<Block>> = const { RefCell::new(Vec::new()) };
        }
        BUF_B.with(|cell| {
            let mut guard = cell.borrow_mut();
            let blocks = b_len.div_ceil(32);
            if guard.len() < blocks {
                guard.resize(blocks, Block([0.0; 32]));
            }
            // SAFETY: `Block` has size 128 and no padding (`[f32; 32]`), and `blocks * 32 >= b_len`.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(guard.as_mut_ptr().cast::<f32>(), b_len) };
            f(slice)
        })
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn pack_a_panel(rows: &[&[Self]], kc: usize, dst: &mut [Self]) {
        crate::amx::pack_32_f32(rows, kc, dst);
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_os = "macos")
    ))]
    #[inline]
    fn pack_a_panel(rows: &[&[Self]], kc: usize, dst: &mut [Self]) {
        neon::pack_a_8_f32(rows, kc, dst);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn pack_b_panel(cols: &[&[Self]], kc: usize, dst: &mut [Self]) {
        crate::amx::pack_32_f32(cols, kc, dst);
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_os = "macos")
    ))]
    #[inline]
    fn pack_b_panel(cols: &[&[Self]], kc: usize, dst: &mut [Self]) {
        neon::pack_b_12_f32(cols, kc, dst);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn pack_8_rows_to_strip(src: &[Self], cols: usize, strip: &mut [[Self; 8]]) {
        let total = cols
            .checked_mul(8)
            .expect("pack_8_rows_to_strip size overflow");
        assert!(src.len() >= total && strip.len() >= cols);
        let rows: [&[f32]; 8] = std::array::from_fn(|r| &src[r * cols..(r + 1) * cols]);
        neon::pack_a_8_f32(&rows, cols, strip[..cols].as_flattened_mut());
    }

    #[inline]
    fn gemm_microkernel_tile(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_packed: &[Self],
        beta: Self,
        mut c: MicroTileMut<'_, Self>,
    ) {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        // SAFETY: `MicroTileMut` guarantees exclusive in-bounds access to `0..rows × 0..cols`.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            crate::amx::micro_f32_32x32(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(target_os = "macos")
        ))]
        // SAFETY: `MicroTileMut` guarantees exclusive in-bounds access to `0..rows × 0..cols`.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            neon::micro_f32_8x12(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2+FMA verified above and `MicroTileMut` guarantees in-bounds access.
                unsafe {
                    let (rs, cs, mr_eff, nr_eff) =
                        (c.row_stride(), c.col_stride(), c.rows(), c.cols());
                    avx2::micro_f32_6x16(
                        kc,
                        alpha,
                        a_packed,
                        b_packed,
                        beta,
                        c.as_mut_ptr(),
                        rs,
                        cs,
                        mr_eff,
                        nr_eff,
                    );
                }
            } else {
                let mr_eff = c.rows();
                let nr_eff = c.cols();
                assert!(mr_eff <= 6 && nr_eff <= 16);
                assert_packed_len(a_packed.len(), kc, 6);
                assert_packed_len(b_packed.len(), kc, 16);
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
                        let prod = alpha * acc_cell;
                        let cell = c.get_mut(r, col);
                        *cell = if beta.is_zero() {
                            prod
                        } else {
                            beta.mul_add(*cell, prod)
                        };
                    }
                }
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            target_arch = "x86_64"
        )))]
        micro_f32_scalar_8x12(kc, alpha, a_packed, b_packed, beta, c);
    }

    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { avx2::dot_f32(a, b) };
        }
        dot_f32_safe_16(a, b)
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

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_MR: usize = 16;
    #[cfg(target_arch = "x86_64")]
    const GEMM_MR: usize = 6;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    )))]
    const GEMM_MR: usize = 8;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_NR: usize = 32;
    #[cfg(target_arch = "x86_64")]
    const GEMM_NR: usize = 8;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    )))]
    const GEMM_NR: usize = 6;

    #[cfg(target_arch = "x86_64")]
    const GEMM_MC: usize = 96;
    #[cfg(not(target_arch = "x86_64"))]
    const GEMM_MC: usize = 128;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_KC: usize = 512;
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    const GEMM_KC: usize = 256;
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_NC: usize = 256;
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    const GEMM_NC: usize = 192;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_DIRECT_B: bool = true;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn with_gemm_kernel_ctx<R, F: FnOnce() -> R>(f: F) -> R {
        crate::amx::with_amx_ctx(f)
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn gemm_microkernel_tile_strided_b(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_slice: &[Self],
        b_row_stride: usize,
        beta: Self,
        mut c: MicroTileMut<'_, Self>,
    ) {
        assert_packed_len(a_packed.len(), kc, 16);
        if kc > 0 {
            let need = (kc - 1)
                .checked_mul(b_row_stride)
                .and_then(|o| o.checked_add(32))
                .expect("strided B offset overflow");
            assert!(b_slice.len() >= need, "strided B slice too short");
        }
        // SAFETY: Bounds checked above and `MicroTileMut` guarantees exclusive in-bounds access.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            crate::amx::micro_f64_16x32_strided_b(
                kc,
                alpha,
                a_packed.as_ptr(),
                b_slice.as_ptr(),
                b_row_stride,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
        }
    }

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
        #[repr(C, align(128))]
        #[derive(Copy, Clone)]
        struct Block([f64; 16]);
        thread_local! {
            static BUF_A: RefCell<Vec<Block>> = const { RefCell::new(Vec::new()) };
        }
        BUF_A.with(|cell| {
            let mut guard = cell.borrow_mut();
            let blocks = a_len.div_ceil(16);
            if guard.len() < blocks {
                guard.resize(blocks, Block([0.0; 16]));
            }
            // SAFETY: `Block` has size 128 and no padding (`[f64; 16]`), and `blocks * 16 >= a_len`.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(guard.as_mut_ptr().cast::<f64>(), a_len) };
            f(slice)
        })
    }

    #[inline]
    fn with_gemm_b_scratch<R, F: FnOnce(&mut [Self]) -> R>(b_len: usize, f: F) -> R {
        use std::cell::RefCell;
        #[repr(C, align(128))]
        #[derive(Copy, Clone)]
        struct Block([f64; 16]);
        thread_local! {
            static BUF_B: RefCell<Vec<Block>> = const { RefCell::new(Vec::new()) };
        }
        BUF_B.with(|cell| {
            let mut guard = cell.borrow_mut();
            let blocks = b_len.div_ceil(16);
            if guard.len() < blocks {
                guard.resize(blocks, Block([0.0; 16]));
            }
            // SAFETY: `Block` has size 128 and no padding (`[f64; 16]`), and `blocks * 16 >= b_len`.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(guard.as_mut_ptr().cast::<f64>(), b_len) };
            f(slice)
        })
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn pack_a_panel(rows: &[&[Self]], kc: usize, dst: &mut [Self]) {
        crate::amx::pack_f64_panel::<16>(rows, kc, dst);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn pack_b_panel(cols: &[&[Self]], kc: usize, dst: &mut [Self]) {
        crate::amx::pack_f64_panel::<32>(cols, kc, dst);
    }

    #[inline]
    fn gemm_microkernel_tile(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_packed: &[Self],
        beta: Self,
        mut c: MicroTileMut<'_, Self>,
    ) {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        // SAFETY: `MicroTileMut` guarantees exclusive in-bounds access to `0..rows × 0..cols`.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            crate::amx::micro_f64_16x32(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(target_os = "macos")
        ))]
        // SAFETY: `MicroTileMut` guarantees exclusive in-bounds access to `0..rows × 0..cols`.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            neon::micro_f64_8x6(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2+FMA verified above and `MicroTileMut` guarantees in-bounds access.
                unsafe {
                    let (rs, cs, mr_eff, nr_eff) =
                        (c.row_stride(), c.col_stride(), c.rows(), c.cols());
                    avx2::micro_f64_6x8(
                        kc,
                        alpha,
                        a_packed,
                        b_packed,
                        beta,
                        c.as_mut_ptr(),
                        rs,
                        cs,
                        mr_eff,
                        nr_eff,
                    );
                }
            } else {
                let mr_eff = c.rows();
                let nr_eff = c.cols();
                assert!(mr_eff <= 6 && nr_eff <= 8);
                assert_packed_len(a_packed.len(), kc, 6);
                assert_packed_len(b_packed.len(), kc, 8);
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
                        let prod = alpha * acc_cell;
                        let cell = c.get_mut(r, col);
                        *cell = if beta.is_zero() {
                            prod
                        } else {
                            beta.mul_add(*cell, prod)
                        };
                    }
                }
            }
        }
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            target_arch = "x86_64"
        )))]
        micro_f64_scalar_8x6(kc, alpha, a_packed, b_packed, beta, c);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { avx2::dot_f64(a, b) };
        }
        assert_eq!(a.len(), b.len());
        let mut s = [0.0f64; 8];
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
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
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::symv_lower_4rows_f64(r0, r1, r2, r3, v, y, vr) }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn dot4_contiguous(
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        x: &[Self],
    ) -> [Self; 4] {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { neon::dot4_f64(r0, r1, r2, r3, x) }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const COMPLEX_GEMM_MR: usize = 4;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const COMPLEX_GEMM_NR: usize = 6;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const COMPLEX_GEMM_MC: usize = 64;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const COMPLEX_GEMM_KC: usize = 256;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn complex_gemm_microkernel_tile(
        kc: usize,
        alpha: Complex<Self>,
        a_packed: &[Complex<Self>],
        b_packed: &[Complex<Self>],
        beta: Complex<Self>,
        mut c: MicroTileMut<'_, Complex<Self>>,
    ) {
        // SAFETY: `MicroTileMut` guarantees exclusive in-bounds access to `0..rows × 0..cols`.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            neon::micro_c64_4x6(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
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
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const GEMM_NR: usize = 12;
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    const GEMM_NR: usize = 8;
    const GEMM_MC: usize = 128;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const GEMM_KC: usize = 512;
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    const GEMM_KC: usize = 256;
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    const GEMM_NC: usize = 240;
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    const GEMM_NC: usize = 256;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn with_gemm_kernel_ctx<R, F: FnOnce() -> R>(f: F) -> R {
        crate::amx::with_amx_ctx(f)
    }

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

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn pack_a_panel(rows: &[&[Self]], kc: usize, dst: &mut [Self]) {
        neon::pack_a_8_i32(rows, kc, dst);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn pack_b_panel(cols: &[&[Self]], kc: usize, dst: &mut [Self]) {
        neon::pack_b_12_i32(cols, kc, dst);
    }

    #[inline]
    fn gemm_microkernel_tile(
        kc: usize,
        alpha: Self,
        a_packed: &[Self],
        b_packed: &[Self],
        beta: Self,
        #[cfg_attr(
            not(all(target_arch = "aarch64", target_feature = "neon")),
            allow(unused_mut)
        )]
        mut c: MicroTileMut<'_, Self>,
    ) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        // SAFETY: `MicroTileMut` guarantees exclusive in-bounds access to `0..rows × 0..cols`.
        unsafe {
            let (rs, cs, mr_eff, nr_eff) = (c.row_stride(), c.col_stride(), c.rows(), c.cols());
            neon::micro_i32_8x12(
                kc,
                alpha,
                a_packed,
                b_packed,
                beta,
                c.as_mut_ptr(),
                rs,
                cs,
                mr_eff,
                nr_eff,
            );
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        micro_i32_scalar_8x8(kc, alpha, a_packed, b_packed, beta, c);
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

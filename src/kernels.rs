//! Architecture-specialized SIMD micro-kernels and fused multi-row primitives for primitive types.
//!
//! Only kernels empirically verified to outperform safe Rust use `unsafe` SIMD intrinsics
//! (`x86_64` AVX2 micro-kernels and `i32` NEON GEMM/pack kernels). Elementwise ops (`add`, `sub`,
//! `mul`, `scale`, `axpy`, `axpy4`), `dot`, `dot4`, `symv_lower_row`, `matmul_4x4_flat`,
//! `apply_givens_8_batch`, and all `f64` packing / strip unpacking use 100% portable safe Rust;
//! `AArch64` NEON `f32`/`f64`/`Complex<f64>` micro-kernels, `f32` 4×4 packing, and
//! `symv_lower_4rows_f64` use pointer-free safe `#[target_feature(enable = "neon")]` value
//! intrinsics over slice chunks with zero `unsafe` blocks inside their bodies.

use crate::complex::Complex;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
use crate::traits::MicroTileRef;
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
        float32x4_t, float64x2_t, int32x4_t, vaddq_f32, vaddq_f64, vaddq_s32, vaddvq_f64,
        vcombine_f32, vcombine_s32, vdup_n_f32, vdupq_n_f32, vdupq_n_f64, vdupq_n_s32, vdupq_n_u64,
        vfmaq_f32, vfmaq_f64, vfmaq_laneq_f32, vfmaq_laneq_f64, vfmsq_f64, vfmsq_laneq_f64,
        vget_high_f32, vget_high_s32, vget_low_f32, vget_low_s32, vgetq_lane_f32, vgetq_lane_f64,
        vgetq_lane_u64, vld1q_s32, vmlaq_laneq_s32, vmlaq_s32, vmulq_f32, vmulq_f64, vmulq_s32,
        vreinterpretq_s32_u64, vreinterpretq_u64_s32, vset_lane_f32, vsetq_lane_f64,
        vsetq_lane_u64, vst1q_s32, vtrn1q_f32, vtrn1q_s32, vtrn2q_f32, vtrn2q_s32, vuzp1q_f64,
        vuzp2q_f64,
    };

    use crate::complex::Complex;
    use crate::traits::{MicroTileMut, assert_packed_len};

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

    #[target_feature(enable = "neon")]
    #[inline]
    fn load4_f32(a: [f32; 4]) -> float32x4_t {
        let lo = vset_lane_f32::<1>(a[1], vdup_n_f32(a[0]));
        let hi = vset_lane_f32::<1>(a[3], vdup_n_f32(a[2]));
        vcombine_f32(lo, hi)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn store4_f32(v: float32x4_t) -> [f32; 4] {
        [
            vgetq_lane_f32::<0>(v),
            vgetq_lane_f32::<1>(v),
            vgetq_lane_f32::<2>(v),
            vgetq_lane_f32::<3>(v),
        ]
    }

    /// Pointer-free NEON 4×4 `f32` matrix transpose using safe value intrinsics.
    #[target_feature(enable = "neon")]
    #[inline]
    fn transpose_4x4_f32(a0: [f32; 4], a1: [f32; 4], a2: [f32; 4], a3: [f32; 4]) -> [[f32; 4]; 4] {
        let v0 = load4_f32(a0);
        let v1 = load4_f32(a1);
        let v2 = load4_f32(a2);
        let v3 = load4_f32(a3);

        let t0 = vtrn1q_f32(v0, v1);
        let t1 = vtrn2q_f32(v0, v1);
        let t2 = vtrn1q_f32(v2, v3);
        let t3 = vtrn2q_f32(v2, v3);

        let c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
        let c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
        let c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
        let c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));

        [
            store4_f32(c0),
            store4_f32(c1),
            store4_f32(c2),
            store4_f32(c3),
        ]
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn pack_a_8_f32_neon(rows: &[&[f32]], kc: usize, dst: &mut [f32]) {
        assert_eq!(rows.len(), 8);
        for row in rows {
            assert!(row.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 8);
        let (dst_quads, dst_rem) = dst[..kc * 8].as_chunks_mut::<8>().0.as_chunks_mut::<4>();
        let (r0_q, r0_rem) = rows[0][..kc].as_chunks::<4>();
        let (r1_q, r1_rem) = rows[1][..kc].as_chunks::<4>();
        let (r2_q, r2_rem) = rows[2][..kc].as_chunks::<4>();
        let (r3_q, r3_rem) = rows[3][..kc].as_chunks::<4>();
        let (r4_q, r4_rem) = rows[4][..kc].as_chunks::<4>();
        let (r5_q, r5_rem) = rows[5][..kc].as_chunks::<4>();
        let (r6_q, r6_rem) = rows[6][..kc].as_chunks::<4>();
        let (r7_q, r7_rem) = rows[7][..kc].as_chunks::<4>();

        for (d, ((((&a0, &a1), (&a2, &a3)), ((&a4, &a5), (&a6, &a7))),)) in
            dst_quads.iter_mut().zip(
                r0_q.iter()
                    .zip(r1_q)
                    .zip(r2_q.iter().zip(r3_q))
                    .zip(r4_q.iter().zip(r5_q).zip(r6_q.iter().zip(r7_q)))
                    .map(|x| (x,)),
            )
        {
            let [c0, c1, c2, c3] = transpose_4x4_f32(a0, a1, a2, a3);
            let [c4, c5, c6, c7] = transpose_4x4_f32(a4, a5, a6, a7);
            d[0][0..4].copy_from_slice(&c0);
            d[0][4..8].copy_from_slice(&c4);
            d[1][0..4].copy_from_slice(&c1);
            d[1][4..8].copy_from_slice(&c5);
            d[2][0..4].copy_from_slice(&c2);
            d[2][4..8].copy_from_slice(&c6);
            d[3][0..4].copy_from_slice(&c3);
            d[3][4..8].copy_from_slice(&c7);
        }
        for (i, d) in dst_rem.iter_mut().enumerate() {
            d[0] = r0_rem[i];
            d[1] = r1_rem[i];
            d[2] = r2_rem[i];
            d[3] = r3_rem[i];
            d[4] = r4_rem[i];
            d[5] = r5_rem[i];
            d[6] = r6_rem[i];
            d[7] = r7_rem[i];
        }
    }

    #[inline]
    pub fn pack_a_8_f32(rows: &[&[f32]], kc: usize, dst: &mut [f32]) {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { pack_a_8_f32_neon(rows, kc, dst) }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[target_feature(enable = "neon")]
    #[inline]
    fn pack_b_12_f32_neon(cols: &[&[f32]], kc: usize, dst: &mut [f32]) {
        assert_eq!(cols.len(), 12);
        for col in cols {
            assert!(col.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 12);
        let (dst_quads, dst_rem) = dst[..kc * 12].as_chunks_mut::<12>().0.as_chunks_mut::<4>();
        let q: [&[[f32; 4]]; 12] = std::array::from_fn(|i| cols[i][..kc].as_chunks::<4>().0);
        for (k, d) in dst_quads.iter_mut().enumerate() {
            let [c0, c1, c2, c3] = transpose_4x4_f32(q[0][k], q[1][k], q[2][k], q[3][k]);
            let [c4, c5, c6, c7] = transpose_4x4_f32(q[4][k], q[5][k], q[6][k], q[7][k]);
            let [c8, c9, c10, c11] = transpose_4x4_f32(q[8][k], q[9][k], q[10][k], q[11][k]);
            d[0][0..4].copy_from_slice(&c0);
            d[0][4..8].copy_from_slice(&c4);
            d[0][8..12].copy_from_slice(&c8);
            d[1][0..4].copy_from_slice(&c1);
            d[1][4..8].copy_from_slice(&c5);
            d[1][8..12].copy_from_slice(&c9);
            d[2][0..4].copy_from_slice(&c2);
            d[2][4..8].copy_from_slice(&c6);
            d[2][8..12].copy_from_slice(&c10);
            d[3][0..4].copy_from_slice(&c3);
            d[3][4..8].copy_from_slice(&c7);
            d[3][8..12].copy_from_slice(&c11);
        }
        let vec_kc = kc & !3;
        for (i, d) in dst_rem.iter_mut().enumerate() {
            let p = vec_kc + i;
            for (slot, col) in d.iter_mut().zip(cols) {
                *slot = col[p];
            }
        }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[inline]
    pub fn pack_b_12_f32(cols: &[&[f32]], kc: usize, dst: &mut [f32]) {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { pack_b_12_f32_neon(cols, kc, dst) }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[target_feature(enable = "neon")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    fn micro_f32_8x12_neon(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        mut c: MicroTileMut<'_, f32>,
    ) {
        let (c_col_stride, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert_packed_len(a_packed.len(), kc, 8);
        assert_packed_len(b_packed.len(), kc, 12);

        let zero = vdupq_n_f32(0.0);
        let (mut c00, mut c01, mut c02) = (zero, zero, zero);
        let (mut c10, mut c11, mut c12) = (zero, zero, zero);
        let (mut c20, mut c21, mut c22) = (zero, zero, zero);
        let (mut c30, mut c31, mut c32) = (zero, zero, zero);
        let (mut c40, mut c41, mut c42) = (zero, zero, zero);
        let (mut c50, mut c51, mut c52) = (zero, zero, zero);
        let (mut c60, mut c61, mut c62) = (zero, zero, zero);
        let (mut c70, mut c71, mut c72) = (zero, zero, zero);

        macro_rules! step_f32 {
            ($ap:expr, $bp:expr, $ao:expr, $bo:expr) => {
                let a0 = load4_f32([$ap[$ao], $ap[$ao + 1], $ap[$ao + 2], $ap[$ao + 3]]);
                let a1 = load4_f32([$ap[$ao + 4], $ap[$ao + 5], $ap[$ao + 6], $ap[$ao + 7]]);
                let b0 = load4_f32([$bp[$bo], $bp[$bo + 1], $bp[$bo + 2], $bp[$bo + 3]]);
                let b1 = load4_f32([$bp[$bo + 4], $bp[$bo + 5], $bp[$bo + 6], $bp[$bo + 7]]);
                let b2 = load4_f32([$bp[$bo + 8], $bp[$bo + 9], $bp[$bo + 10], $bp[$bo + 11]]);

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

        let (a4, a_rem) = a_packed[..kc * 8].as_chunks::<32>();
        let (b4, b_rem) = b_packed[..kc * 12].as_chunks::<48>();
        for (ap, bp) in a4.iter().zip(b4.iter()) {
            step_f32!(ap, bp, 0, 0);
            step_f32!(ap, bp, 8, 12);
            step_f32!(ap, bp, 16, 24);
            step_f32!(ap, bp, 24, 36);
        }
        for (ap, bp) in a_rem
            .as_chunks::<8>()
            .0
            .iter()
            .zip(b_rem.as_chunks::<12>().0.iter())
        {
            step_f32!(ap, bp, 0, 0);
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

        if c_col_stride == 1 && mr_eff == 8 && nr_eff == 12 {
            if beta == 0.0 {
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    dst[0..4].copy_from_slice(&store4_f32(r0));
                    dst[4..8].copy_from_slice(&store4_f32(r1));
                    dst[8..12].copy_from_slice(&store4_f32(r2));
                }
            } else if beta == 1.0 {
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let d0 = load4_f32([dst[0], dst[1], dst[2], dst[3]]);
                    let d1 = load4_f32([dst[4], dst[5], dst[6], dst[7]]);
                    let d2 = load4_f32([dst[8], dst[9], dst[10], dst[11]]);
                    dst[0..4].copy_from_slice(&store4_f32(vaddq_f32(d0, r0)));
                    dst[4..8].copy_from_slice(&store4_f32(vaddq_f32(d1, r1)));
                    dst[8..12].copy_from_slice(&store4_f32(vaddq_f32(d2, r2)));
                }
            } else {
                let vb = vdupq_n_f32(beta);
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let d0 = load4_f32([dst[0], dst[1], dst[2], dst[3]]);
                    let d1 = load4_f32([dst[4], dst[5], dst[6], dst[7]]);
                    let d2 = load4_f32([dst[8], dst[9], dst[10], dst[11]]);
                    dst[0..4].copy_from_slice(&store4_f32(vfmaq_f32(r0, d0, vb)));
                    dst[4..8].copy_from_slice(&store4_f32(vfmaq_f32(r1, d1, vb)));
                    dst[8..12].copy_from_slice(&store4_f32(vfmaq_f32(r2, d2, vb)));
                }
            }
        } else {
            let mut tmp = [0.0f32; 12];
            for (r, (r0, r1, r2)) in rows.into_iter().take(mr_eff).enumerate() {
                tmp[0..4].copy_from_slice(&store4_f32(r0));
                tmp[4..8].copy_from_slice(&store4_f32(r1));
                tmp[8..12].copy_from_slice(&store4_f32(r2));
                if beta == 0.0 {
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        *c.get_mut(r, col) = val;
                    }
                } else if beta == 1.0 {
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        *c.get_mut(r, col) += val;
                    }
                } else {
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        let cell = c.get_mut(r, col);
                        *cell = beta.mul_add(*cell, val);
                    }
                }
            }
        }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[inline]
    pub fn micro_f32_8x12(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        c: MicroTileMut<'_, f32>,
    ) {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { micro_f32_8x12_neon(kc, alpha, a_packed, b_packed, beta, c) }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[target_feature(enable = "neon")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    fn micro_f64_8x6_neon(
        kc: usize,
        alpha: f64,
        a_packed: &[f64],
        b_packed: &[f64],
        beta: f64,
        mut c: MicroTileMut<'_, f64>,
    ) {
        let (c_col_stride, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
        assert!(mr_eff <= 8 && nr_eff <= 6);
        assert_packed_len(a_packed.len(), kc, 8);
        assert_packed_len(b_packed.len(), kc, 6);

        let zero = vdupq_n_f64(0.0);
        let (mut c00, mut c01, mut c02) = (zero, zero, zero);
        let (mut c10, mut c11, mut c12) = (zero, zero, zero);
        let (mut c20, mut c21, mut c22) = (zero, zero, zero);
        let (mut c30, mut c31, mut c32) = (zero, zero, zero);
        let (mut c40, mut c41, mut c42) = (zero, zero, zero);
        let (mut c50, mut c51, mut c52) = (zero, zero, zero);
        let (mut c60, mut c61, mut c62) = (zero, zero, zero);
        let (mut c70, mut c71, mut c72) = (zero, zero, zero);

        macro_rules! step_f64 {
            ($ap:expr, $bp:expr, $ao:expr, $bo:expr) => {
                let b0 = load2_f64([$bp[$bo], $bp[$bo + 1]]);
                let b1 = load2_f64([$bp[$bo + 2], $bp[$bo + 3]]);
                let b2 = load2_f64([$bp[$bo + 4], $bp[$bo + 5]]);

                let a0 = load2_f64([$ap[$ao], $ap[$ao + 1]]);
                let a1 = load2_f64([$ap[$ao + 2], $ap[$ao + 3]]);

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

                let a2 = load2_f64([$ap[$ao + 4], $ap[$ao + 5]]);
                let a3 = load2_f64([$ap[$ao + 6], $ap[$ao + 7]]);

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

        let (a4, a_rem) = a_packed[..kc * 8].as_chunks::<32>();
        let (b4, b_rem) = b_packed[..kc * 6].as_chunks::<24>();
        for (ap, bp) in a4.iter().zip(b4.iter()) {
            step_f64!(ap, bp, 0, 0);
            step_f64!(ap, bp, 8, 6);
            step_f64!(ap, bp, 16, 12);
            step_f64!(ap, bp, 24, 18);
        }
        for (ap, bp) in a_rem
            .as_chunks::<8>()
            .0
            .iter()
            .zip(b_rem.as_chunks::<6>().0.iter())
        {
            step_f64!(ap, bp, 0, 0);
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

        if c_col_stride == 1 && mr_eff == 8 && nr_eff == 6 {
            if beta == 0.0 {
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    dst[0..2].copy_from_slice(&store2_f64(r0));
                    dst[2..4].copy_from_slice(&store2_f64(r1));
                    dst[4..6].copy_from_slice(&store2_f64(r2));
                }
            } else if beta == 1.0 {
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let d0 = load2_f64([dst[0], dst[1]]);
                    let d1 = load2_f64([dst[2], dst[3]]);
                    let d2 = load2_f64([dst[4], dst[5]]);
                    dst[0..2].copy_from_slice(&store2_f64(vaddq_f64(d0, r0)));
                    dst[2..4].copy_from_slice(&store2_f64(vaddq_f64(d1, r1)));
                    dst[4..6].copy_from_slice(&store2_f64(vaddq_f64(d2, r2)));
                }
            } else {
                let vb = vdupq_n_f64(beta);
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let d0 = load2_f64([dst[0], dst[1]]);
                    let d1 = load2_f64([dst[2], dst[3]]);
                    let d2 = load2_f64([dst[4], dst[5]]);
                    dst[0..2].copy_from_slice(&store2_f64(vfmaq_f64(r0, d0, vb)));
                    dst[2..4].copy_from_slice(&store2_f64(vfmaq_f64(r1, d1, vb)));
                    dst[4..6].copy_from_slice(&store2_f64(vfmaq_f64(r2, d2, vb)));
                }
            }
        } else {
            let mut tmp = [0.0f64; 6];
            for (r, (r0, r1, r2)) in rows.into_iter().take(mr_eff).enumerate() {
                tmp[0..2].copy_from_slice(&store2_f64(r0));
                tmp[2..4].copy_from_slice(&store2_f64(r1));
                tmp[4..6].copy_from_slice(&store2_f64(r2));
                if beta == 0.0 {
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        *c.get_mut(r, col) = val;
                    }
                } else if beta == 1.0 {
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        *c.get_mut(r, col) += val;
                    }
                } else {
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        let cell = c.get_mut(r, col);
                        *cell = beta.mul_add(*cell, val);
                    }
                }
            }
        }
    }

    #[cfg_attr(target_os = "macos", allow(dead_code))]
    #[inline]
    pub fn micro_f64_8x6(
        kc: usize,
        alpha: f64,
        a_packed: &[f64],
        b_packed: &[f64],
        beta: f64,
        c: MicroTileMut<'_, f64>,
    ) {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { micro_f64_8x6_neon(kc, alpha, a_packed, b_packed, beta, c) }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn load4_s32(a: [i32; 4]) -> int32x4_t {
        let lo = u64::from(a[0].cast_unsigned()) | (u64::from(a[1].cast_unsigned()) << 32);
        let hi = u64::from(a[2].cast_unsigned()) | (u64::from(a[3].cast_unsigned()) << 32);
        vreinterpretq_s32_u64(vsetq_lane_u64::<1>(hi, vdupq_n_u64(lo)))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn store4_s32(v: int32x4_t) -> [i32; 4] {
        let u = vreinterpretq_u64_s32(v);
        let lo = vgetq_lane_u64::<0>(u);
        let hi = vgetq_lane_u64::<1>(u);
        [
            (lo as u32).cast_signed(),
            ((lo >> 32) as u32).cast_signed(),
            (hi as u32).cast_signed(),
            ((hi >> 32) as u32).cast_signed(),
        ]
    }

    /// Pointer-free NEON 4×4 `i32` matrix transpose using safe value intrinsics.
    #[target_feature(enable = "neon")]
    #[inline]
    fn transpose_4x4_s32(a0: [i32; 4], a1: [i32; 4], a2: [i32; 4], a3: [i32; 4]) -> [[i32; 4]; 4] {
        let v0 = load4_s32(a0);
        let v1 = load4_s32(a1);
        let v2 = load4_s32(a2);
        let v3 = load4_s32(a3);

        let t0 = vtrn1q_s32(v0, v1);
        let t1 = vtrn2q_s32(v0, v1);
        let t2 = vtrn1q_s32(v2, v3);
        let t3 = vtrn2q_s32(v2, v3);

        let c0 = vcombine_s32(vget_low_s32(t0), vget_low_s32(t2));
        let c1 = vcombine_s32(vget_low_s32(t1), vget_low_s32(t3));
        let c2 = vcombine_s32(vget_high_s32(t0), vget_high_s32(t2));
        let c3 = vcombine_s32(vget_high_s32(t1), vget_high_s32(t3));

        [
            store4_s32(c0),
            store4_s32(c1),
            store4_s32(c2),
            store4_s32(c3),
        ]
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn pack_a_8_i32_neon(rows: &[&[i32]], kc: usize, dst: &mut [i32]) {
        assert_eq!(rows.len(), 8);
        for row in rows {
            assert!(row.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 8);
        let (dst_quads, dst_rem) = dst[..kc * 8].as_chunks_mut::<8>().0.as_chunks_mut::<4>();
        let (r0_q, r0_rem) = rows[0][..kc].as_chunks::<4>();
        let (r1_q, r1_rem) = rows[1][..kc].as_chunks::<4>();
        let (r2_q, r2_rem) = rows[2][..kc].as_chunks::<4>();
        let (r3_q, r3_rem) = rows[3][..kc].as_chunks::<4>();
        let (r4_q, r4_rem) = rows[4][..kc].as_chunks::<4>();
        let (r5_q, r5_rem) = rows[5][..kc].as_chunks::<4>();
        let (r6_q, r6_rem) = rows[6][..kc].as_chunks::<4>();
        let (r7_q, r7_rem) = rows[7][..kc].as_chunks::<4>();

        for (d, ((((&a0, &a1), (&a2, &a3)), ((&a4, &a5), (&a6, &a7))),)) in
            dst_quads.iter_mut().zip(
                r0_q.iter()
                    .zip(r1_q)
                    .zip(r2_q.iter().zip(r3_q))
                    .zip(r4_q.iter().zip(r5_q).zip(r6_q.iter().zip(r7_q)))
                    .map(|x| (x,)),
            )
        {
            let [c0, c1, c2, c3] = transpose_4x4_s32(a0, a1, a2, a3);
            let [c4, c5, c6, c7] = transpose_4x4_s32(a4, a5, a6, a7);
            d[0][0..4].copy_from_slice(&c0);
            d[0][4..8].copy_from_slice(&c4);
            d[1][0..4].copy_from_slice(&c1);
            d[1][4..8].copy_from_slice(&c5);
            d[2][0..4].copy_from_slice(&c2);
            d[2][4..8].copy_from_slice(&c6);
            d[3][0..4].copy_from_slice(&c3);
            d[3][4..8].copy_from_slice(&c7);
        }
        for (i, d) in dst_rem.iter_mut().enumerate() {
            d[0] = r0_rem[i];
            d[1] = r1_rem[i];
            d[2] = r2_rem[i];
            d[3] = r3_rem[i];
            d[4] = r4_rem[i];
            d[5] = r5_rem[i];
            d[6] = r6_rem[i];
            d[7] = r7_rem[i];
        }
    }

    #[inline]
    pub fn pack_a_8_i32(rows: &[&[i32]], kc: usize, dst: &mut [i32]) {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { pack_a_8_i32_neon(rows, kc, dst) }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn pack_b_12_i32_neon(cols: &[&[i32]], kc: usize, dst: &mut [i32]) {
        assert_eq!(cols.len(), 12);
        for col in cols {
            assert!(col.len() >= kc);
        }
        assert_packed_len(dst.len(), kc, 12);
        let (dst_quads, dst_rem) = dst[..kc * 12].as_chunks_mut::<12>().0.as_chunks_mut::<4>();
        let q: [&[[i32; 4]]; 12] = std::array::from_fn(|i| cols[i][..kc].as_chunks::<4>().0);
        for (k, d) in dst_quads.iter_mut().enumerate() {
            let [c0, c1, c2, c3] = transpose_4x4_s32(q[0][k], q[1][k], q[2][k], q[3][k]);
            let [c4, c5, c6, c7] = transpose_4x4_s32(q[4][k], q[5][k], q[6][k], q[7][k]);
            let [c8, c9, c10, c11] = transpose_4x4_s32(q[8][k], q[9][k], q[10][k], q[11][k]);
            d[0][0..4].copy_from_slice(&c0);
            d[0][4..8].copy_from_slice(&c4);
            d[0][8..12].copy_from_slice(&c8);
            d[1][0..4].copy_from_slice(&c1);
            d[1][4..8].copy_from_slice(&c5);
            d[1][8..12].copy_from_slice(&c9);
            d[2][0..4].copy_from_slice(&c2);
            d[2][4..8].copy_from_slice(&c6);
            d[2][8..12].copy_from_slice(&c10);
            d[3][0..4].copy_from_slice(&c3);
            d[3][4..8].copy_from_slice(&c7);
            d[3][8..12].copy_from_slice(&c11);
        }
        let vec_kc = kc & !3;
        for (i, d) in dst_rem.iter_mut().enumerate() {
            let p = vec_kc + i;
            for (slot, col) in d.iter_mut().zip(cols) {
                *slot = col[p];
            }
        }
    }

    #[inline]
    pub fn pack_b_12_i32(cols: &[&[i32]], kc: usize, dst: &mut [i32]) {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { pack_b_12_i32_neon(cols, kc, dst) }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn micro_i32_8x12(
        kc: usize,
        alpha: i32,
        a_packed: &[i32],
        b_packed: &[i32],
        beta: i32,
        mut c: MicroTileMut<'_, i32>,
    ) {
        let (c_row_stride, c_col_stride, mr_eff, nr_eff) =
            (c.row_stride(), c.col_stride(), c.rows(), c.cols());
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert_packed_len(a_packed.len(), kc, 8);
        assert_packed_len(b_packed.len(), kc, 12);
        let cp = c.as_mut_ptr();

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
                    for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                        let cell = c.get_mut(r, col);
                        *cell = if beta == 0 {
                            val
                        } else {
                            beta.wrapping_mul(*cell).wrapping_add(val)
                        };
                    }
                }
            }
        }
    }

    /// Pointer-free NEON 4×6 `Complex<f64>` micro-kernel using safe value intrinsics
    /// and 24 accumulator registers (`4 rows × 3 col-pairs × {re, im}`).
    #[target_feature(enable = "neon")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    fn micro_c64_4x6_neon(
        kc: usize,
        alpha: Complex<f64>,
        a_packed: &[Complex<f64>],
        b_packed: &[Complex<f64>],
        beta: Complex<f64>,
        mut c: MicroTileMut<'_, Complex<f64>>,
    ) {
        let (c_col_stride, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
        assert!(mr_eff <= 4 && nr_eff <= 6);
        assert_packed_len(a_packed.len(), kc, 4);
        assert_packed_len(b_packed.len(), kc, 6);

        let z = vdupq_n_f64(0.0);
        let (mut r00, mut i00, mut r01, mut i01, mut r02, mut i02) = (z, z, z, z, z, z);
        let (mut r10, mut i10, mut r11, mut i11, mut r12, mut i12) = (z, z, z, z, z, z);
        let (mut r20, mut i20, mut r21, mut i21, mut r22, mut i22) = (z, z, z, z, z, z);
        let (mut r30, mut i30, mut r31, mut i31, mut r32, mut i32) = (z, z, z, z, z, z);

        macro_rules! step_c64 {
            ($ap:expr, $bp:expr, $ao:expr, $bo:expr) => {
                let a0 = load2_f64([$ap[$ao].re, $ap[$ao].im]);
                let a1 = load2_f64([$ap[$ao + 1].re, $ap[$ao + 1].im]);
                let a2 = load2_f64([$ap[$ao + 2].re, $ap[$ao + 2].im]);
                let a3 = load2_f64([$ap[$ao + 3].re, $ap[$ao + 3].im]);

                // Group all lane-0 (`a.re`) FMAs before lane-1 (`a.im`) FMAs per col-pair
                // to put 8 independent vector FMAs between dependent updates of each accumulator.
                let b0_0 = load2_f64([$bp[$bo].re, $bp[$bo].im]);
                let b0_1 = load2_f64([$bp[$bo + 1].re, $bp[$bo + 1].im]);
                let b0r = vuzp1q_f64(b0_0, b0_1);
                let b0i = vuzp2q_f64(b0_0, b0_1);
                r00 = vfmaq_laneq_f64::<0>(r00, b0r, a0);
                i00 = vfmaq_laneq_f64::<0>(i00, b0i, a0);
                r10 = vfmaq_laneq_f64::<0>(r10, b0r, a1);
                i10 = vfmaq_laneq_f64::<0>(i10, b0i, a1);
                r20 = vfmaq_laneq_f64::<0>(r20, b0r, a2);
                i20 = vfmaq_laneq_f64::<0>(i20, b0i, a2);
                r30 = vfmaq_laneq_f64::<0>(r30, b0r, a3);
                i30 = vfmaq_laneq_f64::<0>(i30, b0i, a3);

                r00 = vfmsq_laneq_f64::<1>(r00, b0i, a0);
                i00 = vfmaq_laneq_f64::<1>(i00, b0r, a0);
                r10 = vfmsq_laneq_f64::<1>(r10, b0i, a1);
                i10 = vfmaq_laneq_f64::<1>(i10, b0r, a1);
                r20 = vfmsq_laneq_f64::<1>(r20, b0i, a2);
                i20 = vfmaq_laneq_f64::<1>(i20, b0r, a2);
                r30 = vfmsq_laneq_f64::<1>(r30, b0i, a3);
                i30 = vfmaq_laneq_f64::<1>(i30, b0r, a3);

                let b1_0 = load2_f64([$bp[$bo + 2].re, $bp[$bo + 2].im]);
                let b1_1 = load2_f64([$bp[$bo + 3].re, $bp[$bo + 3].im]);
                let b1r = vuzp1q_f64(b1_0, b1_1);
                let b1i = vuzp2q_f64(b1_0, b1_1);
                r01 = vfmaq_laneq_f64::<0>(r01, b1r, a0);
                i01 = vfmaq_laneq_f64::<0>(i01, b1i, a0);
                r11 = vfmaq_laneq_f64::<0>(r11, b1r, a1);
                i11 = vfmaq_laneq_f64::<0>(i11, b1i, a1);
                r21 = vfmaq_laneq_f64::<0>(r21, b1r, a2);
                i21 = vfmaq_laneq_f64::<0>(i21, b1i, a2);
                r31 = vfmaq_laneq_f64::<0>(r31, b1r, a3);
                i31 = vfmaq_laneq_f64::<0>(i31, b1i, a3);

                r01 = vfmsq_laneq_f64::<1>(r01, b1i, a0);
                i01 = vfmaq_laneq_f64::<1>(i01, b1r, a0);
                r11 = vfmsq_laneq_f64::<1>(r11, b1i, a1);
                i11 = vfmaq_laneq_f64::<1>(i11, b1r, a1);
                r21 = vfmsq_laneq_f64::<1>(r21, b1i, a2);
                i21 = vfmaq_laneq_f64::<1>(i21, b1r, a2);
                r31 = vfmsq_laneq_f64::<1>(r31, b1i, a3);
                i31 = vfmaq_laneq_f64::<1>(i31, b1r, a3);

                let b2_0 = load2_f64([$bp[$bo + 4].re, $bp[$bo + 4].im]);
                let b2_1 = load2_f64([$bp[$bo + 5].re, $bp[$bo + 5].im]);
                let b2r = vuzp1q_f64(b2_0, b2_1);
                let b2i = vuzp2q_f64(b2_0, b2_1);
                r02 = vfmaq_laneq_f64::<0>(r02, b2r, a0);
                i02 = vfmaq_laneq_f64::<0>(i02, b2i, a0);
                r12 = vfmaq_laneq_f64::<0>(r12, b2r, a1);
                i12 = vfmaq_laneq_f64::<0>(i12, b2i, a1);
                r22 = vfmaq_laneq_f64::<0>(r22, b2r, a2);
                i22 = vfmaq_laneq_f64::<0>(i22, b2i, a2);
                r32 = vfmaq_laneq_f64::<0>(r32, b2r, a3);
                i32 = vfmaq_laneq_f64::<0>(i32, b2i, a3);

                r02 = vfmsq_laneq_f64::<1>(r02, b2i, a0);
                i02 = vfmaq_laneq_f64::<1>(i02, b2r, a0);
                r12 = vfmsq_laneq_f64::<1>(r12, b2i, a1);
                i12 = vfmaq_laneq_f64::<1>(i12, b2r, a1);
                r22 = vfmsq_laneq_f64::<1>(r22, b2i, a2);
                i22 = vfmaq_laneq_f64::<1>(i22, b2r, a2);
                r32 = vfmsq_laneq_f64::<1>(r32, b2i, a3);
                i32 = vfmaq_laneq_f64::<1>(i32, b2r, a3);
            };
        }

        let (a2, a_rem) = a_packed[..kc * 4].as_chunks::<8>();
        let (b2, b_rem) = b_packed[..kc * 6].as_chunks::<12>();
        for (ap, bp) in a2.iter().zip(b2.iter()) {
            step_c64!(ap, bp, 0, 0);
            step_c64!(ap, bp, 4, 6);
        }
        for (ap, bp) in a_rem
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b_rem.as_chunks::<6>().0.iter())
        {
            step_c64!(ap, bp, 0, 0);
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

        let rows = [
            (r00, i00, r01, i01, r02, i02),
            (r10, i10, r11, i11, r12, i12),
            (r20, i20, r21, i21, r22, i22),
            (r30, i30, r31, i31, r32, i32),
        ];

        if c_col_stride == 1 && mr_eff == 4 && nr_eff == 6 {
            if beta.re == 0.0 && beta.im == 0.0 {
                for (r, row) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let [a0, a1] = store2_f64(row.0);
                    let [b0, b1] = store2_f64(row.1);
                    let [c0, c1] = store2_f64(row.2);
                    let [d0, d1] = store2_f64(row.3);
                    let [e0, e1] = store2_f64(row.4);
                    let [f0, f1] = store2_f64(row.5);
                    dst[0] = Complex::new(a0, b0);
                    dst[1] = Complex::new(a1, b1);
                    dst[2] = Complex::new(c0, d0);
                    dst[3] = Complex::new(c1, d1);
                    dst[4] = Complex::new(e0, f0);
                    dst[5] = Complex::new(e1, f1);
                }
            } else if beta.re == 1.0 && beta.im == 0.0 {
                for (r, row) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let [a0, a1] = store2_f64(vaddq_f64(load2_f64([dst[0].re, dst[1].re]), row.0));
                    let [b0, b1] = store2_f64(vaddq_f64(load2_f64([dst[0].im, dst[1].im]), row.1));
                    let [c0, c1] = store2_f64(vaddq_f64(load2_f64([dst[2].re, dst[3].re]), row.2));
                    let [d0, d1] = store2_f64(vaddq_f64(load2_f64([dst[2].im, dst[3].im]), row.3));
                    let [e0, e1] = store2_f64(vaddq_f64(load2_f64([dst[4].re, dst[5].re]), row.4));
                    let [f0, f1] = store2_f64(vaddq_f64(load2_f64([dst[4].im, dst[5].im]), row.5));
                    dst[0] = Complex::new(a0, b0);
                    dst[1] = Complex::new(a1, b1);
                    dst[2] = Complex::new(c0, d0);
                    dst[3] = Complex::new(c1, d1);
                    dst[4] = Complex::new(e0, f0);
                    dst[5] = Complex::new(e1, f1);
                }
            } else {
                let br = vdupq_n_f64(beta.re);
                let bi = vdupq_n_f64(beta.im);
                for (r, row) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let cr0 = load2_f64([dst[0].re, dst[1].re]);
                    let ci0 = load2_f64([dst[0].im, dst[1].im]);
                    let [a0, a1] = store2_f64(vfmsq_f64(vfmaq_f64(row.0, br, cr0), bi, ci0));
                    let [b0, b1] = store2_f64(vfmaq_f64(vfmaq_f64(row.1, br, ci0), bi, cr0));
                    let cr1 = load2_f64([dst[2].re, dst[3].re]);
                    let ci1 = load2_f64([dst[2].im, dst[3].im]);
                    let [c0, c1] = store2_f64(vfmsq_f64(vfmaq_f64(row.2, br, cr1), bi, ci1));
                    let [d0, d1] = store2_f64(vfmaq_f64(vfmaq_f64(row.3, br, ci1), bi, cr1));
                    let cr2 = load2_f64([dst[4].re, dst[5].re]);
                    let ci2 = load2_f64([dst[4].im, dst[5].im]);
                    let [e0, e1] = store2_f64(vfmsq_f64(vfmaq_f64(row.4, br, cr2), bi, ci2));
                    let [f0, f1] = store2_f64(vfmaq_f64(vfmaq_f64(row.5, br, ci2), bi, cr2));
                    dst[0] = Complex::new(a0, b0);
                    dst[1] = Complex::new(a1, b1);
                    dst[2] = Complex::new(c0, d0);
                    dst[3] = Complex::new(c1, d1);
                    dst[4] = Complex::new(e0, f0);
                    dst[5] = Complex::new(e1, f1);
                }
            }
        } else {
            let beta_zero = beta.re == 0.0 && beta.im == 0.0;
            for (r, row) in rows.into_iter().take(mr_eff).enumerate() {
                let [a0, a1] = store2_f64(row.0);
                let [b0, b1] = store2_f64(row.1);
                let [c0, c1] = store2_f64(row.2);
                let [d0, d1] = store2_f64(row.3);
                let [e0, e1] = store2_f64(row.4);
                let [f0, f1] = store2_f64(row.5);
                let tmp = [
                    Complex::new(a0, b0),
                    Complex::new(a1, b1),
                    Complex::new(c0, d0),
                    Complex::new(c1, d1),
                    Complex::new(e0, f0),
                    Complex::new(e1, f1),
                ];
                for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                    let cell = c.get_mut(r, col);
                    *cell = if beta_zero { val } else { beta * *cell + val };
                }
            }
        }
    }

    #[inline]
    pub fn micro_c64_4x6(
        kc: usize,
        alpha: Complex<f64>,
        a_packed: &[Complex<f64>],
        b_packed: &[Complex<f64>],
        beta: Complex<f64>,
        c: MicroTileMut<'_, Complex<f64>>,
    ) {
        // SAFETY: `target_feature = "neon"` is enabled at compile time.
        unsafe { micro_c64_4x6_neon(kc, alpha, a_packed, b_packed, beta, c) }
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
}

// ============================================================================
// x86_64 AVX2 + FMA Micro-Kernels & Dot Products (runtime-dispatched)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, __m256d, _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_loadu_pd, _mm256_loadu_ps,
        _mm256_mul_pd, _mm256_mul_ps, _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_pd,
        _mm256_setzero_ps, _mm256_storeu_pd, _mm256_storeu_ps,
    };

    use crate::traits::{MicroTileMut, assert_packed_len};

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load8_f32(src: &[f32; 8]) -> __m256 {
        // SAFETY: `src` is a valid reference to 8 contiguous `f32` elements.
        unsafe { _mm256_loadu_ps(src.as_ptr()) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store8_f32(dst: &mut [f32; 8], v: __m256) {
        // SAFETY: `dst` is a valid mutable reference to 8 contiguous `f32` elements.
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr(), v) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load4_f64(src: &[f64; 4]) -> __m256d {
        // SAFETY: `src` is a valid reference to 4 contiguous `f64` elements.
        unsafe { _mm256_loadu_pd(src.as_ptr()) }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store4_f64(dst: &mut [f64; 4], v: __m256d) {
        // SAFETY: `dst` is a valid mutable reference to 4 contiguous `f64` elements.
        unsafe { _mm256_storeu_pd(dst.as_mut_ptr(), v) }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub fn micro_f32_6x16(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        mut c: MicroTileMut<'_, f32>,
    ) {
        let (c_col_stride, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
        assert!(mr_eff <= 6 && nr_eff <= 16);
        assert_packed_len(a_packed.len(), kc, 6);
        assert_packed_len(b_packed.len(), kc, 16);

        let zero = _mm256_setzero_ps();
        let (mut c00, mut c01) = (zero, zero);
        let (mut c10, mut c11) = (zero, zero);
        let (mut c20, mut c21) = (zero, zero);
        let (mut c30, mut c31) = (zero, zero);
        let (mut c40, mut c41) = (zero, zero);
        let (mut c50, mut c51) = (zero, zero);

        let a_steps = a_packed[..kc * 6].as_chunks::<6>().0;
        let b_steps = b_packed[..kc * 16].as_chunks::<8>().0.as_chunks::<2>().0;
        for (ap, bp) in a_steps.iter().zip(b_steps) {
            let b0 = load8_f32(&bp[0]);
            let b1 = load8_f32(&bp[1]);
            let a0 = _mm256_set1_ps(ap[0]);
            let a1 = _mm256_set1_ps(ap[1]);
            let a2 = _mm256_set1_ps(ap[2]);
            let a3 = _mm256_set1_ps(ap[3]);
            let a4 = _mm256_set1_ps(ap[4]);
            let a5 = _mm256_set1_ps(ap[5]);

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
                    let dst = c.row_mut(r).as_chunks_mut::<8>().0;
                    store8_f32(&mut dst[0], row.0);
                    store8_f32(&mut dst[1], row.1);
                }
            } else {
                let vb = _mm256_set1_ps(beta);
                for (r, row) in rows.iter().enumerate() {
                    let dst = c.row_mut(r).as_chunks_mut::<8>().0;
                    let d0 = _mm256_fmadd_ps(load8_f32(&dst[0]), vb, row.0);
                    let d1 = _mm256_fmadd_ps(load8_f32(&dst[1]), vb, row.1);
                    store8_f32(&mut dst[0], d0);
                    store8_f32(&mut dst[1], d1);
                }
            }
        } else {
            let mut tmp = [[0.0f32; 8]; 2];
            for (r, row) in rows.iter().take(mr_eff).enumerate() {
                store8_f32(&mut tmp[0], row.0);
                store8_f32(&mut tmp[1], row.1);
                for (col, &val) in tmp.as_flattened().iter().take(nr_eff).enumerate() {
                    let cell = c.get_mut(r, col);
                    *cell = if beta == 0.0 {
                        val
                    } else {
                        beta.mul_add(*cell, val)
                    };
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    pub fn micro_f64_6x8(
        kc: usize,
        alpha: f64,
        a_packed: &[f64],
        b_packed: &[f64],
        beta: f64,
        mut c: MicroTileMut<'_, f64>,
    ) {
        let (c_col_stride, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
        assert!(mr_eff <= 6 && nr_eff <= 8);
        assert_packed_len(a_packed.len(), kc, 6);
        assert_packed_len(b_packed.len(), kc, 8);

        let zero = _mm256_setzero_pd();
        let (mut c00, mut c01) = (zero, zero);
        let (mut c10, mut c11) = (zero, zero);
        let (mut c20, mut c21) = (zero, zero);
        let (mut c30, mut c31) = (zero, zero);
        let (mut c40, mut c41) = (zero, zero);
        let (mut c50, mut c51) = (zero, zero);

        let a_steps = a_packed[..kc * 6].as_chunks::<6>().0;
        let b_steps = b_packed[..kc * 8].as_chunks::<4>().0.as_chunks::<2>().0;
        for (ap, bp) in a_steps.iter().zip(b_steps) {
            let b0 = load4_f64(&bp[0]);
            let b1 = load4_f64(&bp[1]);
            let a0 = _mm256_set1_pd(ap[0]);
            let a1 = _mm256_set1_pd(ap[1]);
            let a2 = _mm256_set1_pd(ap[2]);
            let a3 = _mm256_set1_pd(ap[3]);
            let a4 = _mm256_set1_pd(ap[4]);
            let a5 = _mm256_set1_pd(ap[5]);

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
                    let dst = c.row_mut(r).as_chunks_mut::<4>().0;
                    store4_f64(&mut dst[0], row.0);
                    store4_f64(&mut dst[1], row.1);
                }
            } else {
                let vb = _mm256_set1_pd(beta);
                for (r, row) in rows.iter().enumerate() {
                    let dst = c.row_mut(r).as_chunks_mut::<4>().0;
                    let d0 = _mm256_fmadd_pd(load4_f64(&dst[0]), vb, row.0);
                    let d1 = _mm256_fmadd_pd(load4_f64(&dst[1]), vb, row.1);
                    store4_f64(&mut dst[0], d0);
                    store4_f64(&mut dst[1], d1);
                }
            }
        } else {
            let mut tmp = [[0.0f64; 4]; 2];
            for (r, row) in rows.iter().take(mr_eff).enumerate() {
                store4_f64(&mut tmp[0], row.0);
                store4_f64(&mut tmp[1], row.1);
                for (col, &val) in tmp.as_flattened().iter().take(nr_eff).enumerate() {
                    let cell = c.get_mut(r, col);
                    *cell = if beta == 0.0 {
                        val
                    } else {
                        beta.mul_add(*cell, val)
                    };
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

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_MC: usize = 64;
    #[cfg(target_arch = "x86_64")]
    const GEMM_MC: usize = 96;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    )))]
    const GEMM_MC: usize = 128;

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_KC: usize = 1024;
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_os = "macos")
    ))]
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
        b: MicroTileRef<'_, Self>,
        beta: Self,
        c: MicroTileMut<'_, Self>,
    ) {
        crate::amx::micro_f32_32x32_strided_b(kc, alpha, a_packed, b, beta, c);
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
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))] mut c: MicroTileMut<'_, Self>,
    ) {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        crate::amx::micro_f32_32x32(kc, alpha, a_packed, b_packed, beta, c);
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(target_os = "macos")
        ))]
        neon::micro_f32_8x12(kc, alpha, a_packed, b_packed, beta, c);
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2+FMA verified above.
                unsafe {
                    avx2::micro_f32_6x16(kc, alpha, a_packed, b_packed, beta, c);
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

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    const GEMM_MC: usize = 64;
    #[cfg(target_arch = "x86_64")]
    const GEMM_MC: usize = 96;
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_os = "macos")
    )))]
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
        b: MicroTileRef<'_, Self>,
        beta: Self,
        c: MicroTileMut<'_, Self>,
    ) {
        crate::amx::micro_f64_16x32_strided_b(kc, alpha, a_packed, b, beta, c);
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
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))] mut c: MicroTileMut<'_, Self>,
    ) {
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        crate::amx::micro_f64_16x32(kc, alpha, a_packed, b_packed, beta, c);
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            not(target_os = "macos")
        ))]
        neon::micro_f64_8x6(kc, alpha, a_packed, b_packed, beta, c);
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: AVX2+FMA verified above.
                unsafe {
                    avx2::micro_f64_6x8(kc, alpha, a_packed, b_packed, beta, c);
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
        c: MicroTileMut<'_, Complex<Self>>,
    ) {
        neon::micro_c64_4x6(kc, alpha, a_packed, b_packed, beta, c);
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
        c: MicroTileMut<'_, Self>,
    ) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        neon::micro_i32_8x12(kc, alpha, a_packed, b_packed, beta, c);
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

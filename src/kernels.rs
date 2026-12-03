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
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0.0f32; 12]; 8];
    for (ap, bp) in a[..kc * 8].chunks_exact(8).zip(b[..kc * 12].chunks_exact(12)) {
        for r in 0..8 {
            let ar = ap[r];
            for col in 0..12 {
                acc[r][col] = ar.mul_add(bp[col], acc[r][col]);
            }
        }
    }
    let beta_zero = beta == 0.0;
    for r in 0..mr_eff {
        let row_off = r * c_rs;
        for col in 0..nr_eff {
            let idx = row_off + col * c_cs;
            let prod = alpha * acc[r][col];
            c[idx] = if beta_zero { prod } else { beta.mul_add(c[idx], prod) };
        }
    }
}

#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn micro_f64_scalar_8x6(
    kc: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0.0f64; 6]; 8];
    for (ap, bp) in a[..kc * 8].chunks_exact(8).zip(b[..kc * 6].chunks_exact(6)) {
        for r in 0..8 {
            let ar = ap[r];
            for col in 0..6 {
                acc[r][col] = ar.mul_add(bp[col], acc[r][col]);
            }
        }
    }
    let beta_zero = beta == 0.0;
    for r in 0..mr_eff {
        let row_off = r * c_rs;
        for col in 0..nr_eff {
            let idx = row_off + col * c_cs;
            let prod = alpha * acc[r][col];
            c[idx] = if beta_zero { prod } else { beta.mul_add(c[idx], prod) };
        }
    }
}

#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn micro_i32_scalar_8x8(
    kc: usize,
    alpha: i32,
    a: &[i32],
    b: &[i32],
    beta: i32,
    c: &mut [i32],
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0i32; 8]; 8];
    for (ap, bp) in a[..kc * 8].chunks_exact(8).zip(b[..kc * 8].chunks_exact(8)) {
        for r in 0..8 {
            let ar = ap[r];
            for col in 0..8 {
                acc[r][col] = acc[r][col].wrapping_add(ar.wrapping_mul(bp[col]));
            }
        }
    }
    for r in 0..mr_eff {
        let row_off = r * c_rs;
        for col in 0..nr_eff {
            let idx = row_off + col * c_cs;
            let prod = alpha.wrapping_mul(acc[r][col]);
            c[idx] = if beta == 0 {
                prod
            } else {
                beta.wrapping_mul(c[idx]).wrapping_add(prod)
            };
        }
    }
}

// ============================================================================
// AArch64 NEON Micro-Kernels & Dot Products
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn micro_f32_8x12(
        kc: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
        c_rs: usize,
        c_cs: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert!(a.len() >= kc * 8 && b.len() >= kc * 12);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_rs + (nr_eff - 1) * c_cs < c.len());
        }

        unsafe {
            let z = vdupq_n_f32(0.0);
            let (mut c00, mut c01, mut c02) = (z, z, z);
            let (mut c10, mut c11, mut c12) = (z, z, z);
            let (mut c20, mut c21, mut c22) = (z, z, z);
            let (mut c30, mut c31, mut c32) = (z, z, z);
            let (mut c40, mut c41, mut c42) = (z, z, z);
            let (mut c50, mut c51, mut c52) = (z, z, z);
            let (mut c60, mut c61, mut c62) = (z, z, z);
            let (mut c70, mut c71, mut c72) = (z, z, z);

            let mut ap = a.as_ptr();
            let mut bp = b.as_ptr();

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

            let cp = c.as_mut_ptr();
            if c_cs == 1 && mr_eff == 8 && nr_eff == 12 {
                if beta == 0.0 {
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_f32(dst, rows[r].0);
                        vst1q_f32(dst.add(4), rows[r].1);
                        vst1q_f32(dst.add(8), rows[r].2);
                    }
                } else if beta == 1.0 {
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), rows[r].0));
                        vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), rows[r].1));
                        vst1q_f32(dst.add(8), vaddq_f32(vld1q_f32(dst.add(8)), rows[r].2));
                    }
                } else {
                    let vb = vdupq_n_f32(beta);
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_f32(dst, vfmaq_f32(rows[r].0, vld1q_f32(dst), vb));
                        vst1q_f32(dst.add(4), vfmaq_f32(rows[r].1, vld1q_f32(dst.add(4)), vb));
                        vst1q_f32(dst.add(8), vfmaq_f32(rows[r].2, vld1q_f32(dst.add(8)), vb));
                    }
                }
            } else {
                let mut tmp = [0.0f32; 12];
                for r in 0..mr_eff {
                    vst1q_f32(tmp.as_mut_ptr(), rows[r].0);
                    vst1q_f32(tmp.as_mut_ptr().add(4), rows[r].1);
                    vst1q_f32(tmp.as_mut_ptr().add(8), rows[r].2);
                    let row_ptr = cp.add(r * c_rs);
                    if beta == 0.0 {
                        for col in 0..nr_eff {
                            *row_ptr.add(col * c_cs) = tmp[col];
                        }
                    } else if beta == 1.0 {
                        for col in 0..nr_eff {
                            let p = row_ptr.add(col * c_cs);
                            *p += tmp[col];
                        }
                    } else {
                        for col in 0..nr_eff {
                            let p = row_ptr.add(col * c_cs);
                            *p = beta.mul_add(*p, tmp[col]);
                        }
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn micro_f64_8x6(
        kc: usize,
        alpha: f64,
        a: &[f64],
        b: &[f64],
        beta: f64,
        c: &mut [f64],
        c_rs: usize,
        c_cs: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 6);
        assert!(a.len() >= kc * 8 && b.len() >= kc * 6);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_rs + (nr_eff - 1) * c_cs < c.len());
        }

        unsafe {
            let z = vdupq_n_f64(0.0);
            let (mut c00, mut c01, mut c02) = (z, z, z);
            let (mut c10, mut c11, mut c12) = (z, z, z);
            let (mut c20, mut c21, mut c22) = (z, z, z);
            let (mut c30, mut c31, mut c32) = (z, z, z);
            let (mut c40, mut c41, mut c42) = (z, z, z);
            let (mut c50, mut c51, mut c52) = (z, z, z);
            let (mut c60, mut c61, mut c62) = (z, z, z);
            let (mut c70, mut c71, mut c72) = (z, z, z);

            let mut ap = a.as_ptr();
            let mut bp = b.as_ptr();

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

            let cp = c.as_mut_ptr();
            if c_cs == 1 && mr_eff == 8 && nr_eff == 6 {
                if beta == 0.0 {
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_f64(dst, rows[r].0);
                        vst1q_f64(dst.add(2), rows[r].1);
                        vst1q_f64(dst.add(4), rows[r].2);
                    }
                } else if beta == 1.0 {
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), rows[r].0));
                        vst1q_f64(dst.add(2), vaddq_f64(vld1q_f64(dst.add(2)), rows[r].1));
                        vst1q_f64(dst.add(4), vaddq_f64(vld1q_f64(dst.add(4)), rows[r].2));
                    }
                } else {
                    let vb = vdupq_n_f64(beta);
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_f64(dst, vfmaq_f64(rows[r].0, vld1q_f64(dst), vb));
                        vst1q_f64(dst.add(2), vfmaq_f64(rows[r].1, vld1q_f64(dst.add(2)), vb));
                        vst1q_f64(dst.add(4), vfmaq_f64(rows[r].2, vld1q_f64(dst.add(4)), vb));
                    }
                }
            } else {
                let mut tmp = [0.0f64; 6];
                for r in 0..mr_eff {
                    vst1q_f64(tmp.as_mut_ptr(), rows[r].0);
                    vst1q_f64(tmp.as_mut_ptr().add(2), rows[r].1);
                    vst1q_f64(tmp.as_mut_ptr().add(4), rows[r].2);
                    let row_ptr = cp.add(r * c_rs);
                    if beta == 0.0 {
                        for col in 0..nr_eff {
                            *row_ptr.add(col * c_cs) = tmp[col];
                        }
                    } else if beta == 1.0 {
                        for col in 0..nr_eff {
                            let p = row_ptr.add(col * c_cs);
                            *p += tmp[col];
                        }
                    } else {
                        for col in 0..nr_eff {
                            let p = row_ptr.add(col * c_cs);
                            *p = beta.mul_add(*p, tmp[col]);
                        }
                    }
                }
            }
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn micro_i32_8x8(
        kc: usize,
        alpha: i32,
        a: &[i32],
        b: &[i32],
        beta: i32,
        c: &mut [i32],
        c_rs: usize,
        c_cs: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 8 && nr_eff <= 8);
        assert!(a.len() >= kc * 8 && b.len() >= kc * 8);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_rs + (nr_eff - 1) * c_cs < c.len());
        }

        unsafe {
            let z = vdupq_n_s32(0);
            let (mut c00, mut c01) = (z, z);
            let (mut c10, mut c11) = (z, z);
            let (mut c20, mut c21) = (z, z);
            let (mut c30, mut c31) = (z, z);
            let (mut c40, mut c41) = (z, z);
            let (mut c50, mut c51) = (z, z);
            let (mut c60, mut c61) = (z, z);
            let (mut c70, mut c71) = (z, z);

            let mut ap = a.as_ptr();
            let mut bp = b.as_ptr();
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
                (c00, c01), (c10, c11), (c20, c21), (c30, c31),
                (c40, c41), (c50, c51), (c60, c61), (c70, c71),
            ];
            if alpha != 1 {
                let va = vdupq_n_s32(alpha);
                for row in &mut rows {
                    row.0 = vmulq_s32(row.0, va);
                    row.1 = vmulq_s32(row.1, va);
                }
            }

            let cp = c.as_mut_ptr();
            if c_cs == 1 && mr_eff == 8 && nr_eff == 8 {
                if beta == 0 {
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_s32(dst, rows[r].0);
                        vst1q_s32(dst.add(4), rows[r].1);
                    }
                } else if beta == 1 {
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_s32(dst, vaddq_s32(vld1q_s32(dst), rows[r].0));
                        vst1q_s32(dst.add(4), vaddq_s32(vld1q_s32(dst.add(4)), rows[r].1));
                    }
                } else {
                    let vb = vdupq_n_s32(beta);
                    for r in 0..8 {
                        let dst = cp.add(r * c_rs);
                        vst1q_s32(dst, vmlaq_s32(rows[r].0, vld1q_s32(dst), vb));
                        vst1q_s32(dst.add(4), vmlaq_s32(rows[r].1, vld1q_s32(dst.add(4)), vb));
                    }
                }
            } else {
                let mut tmp = [0i32; 8];
                for r in 0..mr_eff {
                    vst1q_s32(tmp.as_mut_ptr(), rows[r].0);
                    vst1q_s32(tmp.as_mut_ptr().add(4), rows[r].1);
                    let row_ptr = cp.add(r * c_rs);
                    for col in 0..nr_eff {
                        let p = row_ptr.add(col * c_cs);
                        *p = if beta == 0 {
                            tmp[col]
                        } else {
                            beta.wrapping_mul(*p).wrapping_add(tmp[col])
                        };
                    }
                }
            }
        }
    }

    #[inline]
    pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        unsafe {
            let mut s0 = vdupq_n_f32(0.0);
            let mut s1 = vdupq_n_f32(0.0);
            let mut s2 = vdupq_n_f32(0.0);
            let mut s3 = vdupq_n_f32(0.0);
            let mut i = 0;
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            while i + 16 <= n {
                s0 = vfmaq_f32(s0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                s1 = vfmaq_f32(s1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                s2 = vfmaq_f32(s2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                s3 = vfmaq_f32(s3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
                i += 16;
            }
            let s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
            let mut sum = vaddvq_f32(s);
            while i < n {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
                i += 1;
            }
            sum
        }
    }

    #[inline]
    pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        let n = a.len();
        unsafe {
            let mut s0 = vdupq_n_f64(0.0);
            let mut s1 = vdupq_n_f64(0.0);
            let mut s2 = vdupq_n_f64(0.0);
            let mut s3 = vdupq_n_f64(0.0);
            let mut i = 0;
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            while i + 8 <= n {
                s0 = vfmaq_f64(s0, vld1q_f64(ap.add(i)), vld1q_f64(bp.add(i)));
                s1 = vfmaq_f64(s1, vld1q_f64(ap.add(i + 2)), vld1q_f64(bp.add(i + 2)));
                s2 = vfmaq_f64(s2, vld1q_f64(ap.add(i + 4)), vld1q_f64(bp.add(i + 4)));
                s3 = vfmaq_f64(s3, vld1q_f64(ap.add(i + 6)), vld1q_f64(bp.add(i + 6)));
                i += 8;
            }
            let s = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
            let mut sum = vaddvq_f64(s);
            while i < n {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
                i += 1;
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
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn micro_f32_6x16(
        kc: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
        c_rs: usize,
        c_cs: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 6 && nr_eff <= 16);
        assert!(a.len() >= kc * 6 && b.len() >= kc * 16);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_rs + (nr_eff - 1) * c_cs < c.len());
        }
        let z = _mm256_setzero_ps();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);

        let mut ap = a.as_ptr();
        let mut bp = b.as_ptr();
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
            (c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51),
        ];
        if alpha != 1.0 {
            let va = _mm256_set1_ps(alpha);
            for row in &mut rows {
                row.0 = _mm256_mul_ps(row.0, va);
                row.1 = _mm256_mul_ps(row.1, va);
            }
        }
        let cp = c.as_mut_ptr();
        if c_cs == 1 && mr_eff == 6 && nr_eff == 16 {
            if beta == 0.0 {
                for r in 0..6 {
                    let dst = cp.add(r * c_rs);
                    _mm256_storeu_ps(dst, rows[r].0);
                    _mm256_storeu_ps(dst.add(8), rows[r].1);
                }
            } else {
                let vb = _mm256_set1_ps(beta);
                for r in 0..6 {
                    let dst = cp.add(r * c_rs);
                    _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_loadu_ps(dst), vb, rows[r].0));
                    _mm256_storeu_ps(
                        dst.add(8),
                        _mm256_fmadd_ps(_mm256_loadu_ps(dst.add(8)), vb, rows[r].1),
                    );
                }
            }
        } else {
            let mut tmp = [0.0f32; 16];
            for r in 0..mr_eff {
                _mm256_storeu_ps(tmp.as_mut_ptr(), rows[r].0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), rows[r].1);
                let row_ptr = cp.add(r * c_rs);
                for col in 0..nr_eff {
                    let p = row_ptr.add(col * c_cs);
                    *p = if beta == 0.0 { tmp[col] } else { beta.mul_add(*p, tmp[col]) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn micro_f64_6x8(
        kc: usize,
        alpha: f64,
        a: &[f64],
        b: &[f64],
        beta: f64,
        c: &mut [f64],
        c_rs: usize,
        c_cs: usize,
        mr_eff: usize,
        nr_eff: usize,
    ) {
        assert!(mr_eff <= 6 && nr_eff <= 8);
        assert!(a.len() >= kc * 6 && b.len() >= kc * 8);
        if mr_eff > 0 && nr_eff > 0 {
            assert!((mr_eff - 1) * c_rs + (nr_eff - 1) * c_cs < c.len());
        }
        let z = _mm256_setzero_pd();
        let (mut c00, mut c01) = (z, z);
        let (mut c10, mut c11) = (z, z);
        let (mut c20, mut c21) = (z, z);
        let (mut c30, mut c31) = (z, z);
        let (mut c40, mut c41) = (z, z);
        let (mut c50, mut c51) = (z, z);

        let mut ap = a.as_ptr();
        let mut bp = b.as_ptr();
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
            (c00, c01), (c10, c11), (c20, c21), (c30, c31), (c40, c41), (c50, c51),
        ];
        if alpha != 1.0 {
            let va = _mm256_set1_pd(alpha);
            for row in &mut rows {
                row.0 = _mm256_mul_pd(row.0, va);
                row.1 = _mm256_mul_pd(row.1, va);
            }
        }
        let cp = c.as_mut_ptr();
        if c_cs == 1 && mr_eff == 6 && nr_eff == 8 {
            if beta == 0.0 {
                for r in 0..6 {
                    let dst = cp.add(r * c_rs);
                    _mm256_storeu_pd(dst, rows[r].0);
                    _mm256_storeu_pd(dst.add(4), rows[r].1);
                }
            } else {
                let vb = _mm256_set1_pd(beta);
                for r in 0..6 {
                    let dst = cp.add(r * c_rs);
                    _mm256_storeu_pd(dst, _mm256_fmadd_pd(_mm256_loadu_pd(dst), vb, rows[r].0));
                    _mm256_storeu_pd(
                        dst.add(4),
                        _mm256_fmadd_pd(_mm256_loadu_pd(dst.add(4)), vb, rows[r].1),
                    );
                }
            }
        } else {
            let mut tmp = [0.0f64; 8];
            for r in 0..mr_eff {
                _mm256_storeu_pd(tmp.as_mut_ptr(), rows[r].0);
                _mm256_storeu_pd(tmp.as_mut_ptr().add(4), rows[r].1);
                let row_ptr = cp.add(r * c_rs);
                for col in 0..nr_eff {
                    let p = row_ptr.add(col * c_cs);
                    *p = if beta == 0.0 { tmp[col] } else { beta.mul_add(*p, tmp[col]) };
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let mut s0 = _mm256_setzero_ps();
        let mut s1 = _mm256_setzero_ps();
        let mut i = 0;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 16 <= n {
            s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), s0);
            s1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                s1,
            );
            i += 16;
        }
        let s = _mm256_add_ps(s0, s1);
        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), s);
        let mut sum: f32 = buf.iter().sum();
        while i < n {
            sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len();
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut i = 0;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        while i + 8 <= n {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), s0);
            s1 = _mm256_fmadd_pd(
                _mm256_loadu_pd(ap.add(i + 4)),
                _mm256_loadu_pd(bp.add(i + 4)),
                s1,
            );
            i += 8;
        }
        let s = _mm256_add_pd(s0, s1);
        let mut buf = [0.0f64; 4];
        _mm256_storeu_pd(buf.as_mut_ptr(), s);
        let mut sum: f64 = buf.iter().sum();
        while i < n {
            sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            i += 1;
        }
        sum
    }
}

// ============================================================================
// Zero-Cost Trait Specialization for f32, f64, i32, i64
// ============================================================================

impl Ring for f32 {
    #[inline(always)] fn zero() -> Self { 0.0 }
    #[inline(always)] fn one() -> Self { 1.0 }
    #[inline(always)] fn is_zero(&self) -> bool { *self == 0.0 }
    #[inline(always)] fn mul_add(self, a: Self, b: Self) -> Self { f32::mul_add(self, a, b) }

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
                kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff, nr_eff,
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe {
                    avx2::micro_f32_6x16(
                        kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff,
                        nr_eff,
                    );
                }
            } else {
                // Scalar 6×16 fallback
                let mut acc = [[0.0f32; 16]; 6];
                for (ap, bp) in a_packed[..kc * 6]
                    .chunks_exact(6)
                    .zip(b_packed[..kc * 16].chunks_exact(16))
                {
                    for r in 0..6 {
                        let ar = ap[r];
                        for col in 0..16 {
                            acc[r][col] = ar.mul_add(bp[col], acc[r][col]);
                        }
                    }
                }
                for r in 0..mr_eff {
                    for col in 0..nr_eff {
                        let idx = r * c_row_stride + col * c_col_stride;
                        let prod = alpha * acc[r][col];
                        c[idx] = if beta == 0.0 { prod } else { beta.mul_add(c[idx], prod) };
                    }
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            micro_f32_scalar_8x12(
                kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff, nr_eff,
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
            a.iter().zip(b.iter()).fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            a.iter().zip(b.iter()).fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
    }
}

impl Ring for f64 {
    #[inline(always)] fn zero() -> Self { 0.0 }
    #[inline(always)] fn one() -> Self { 1.0 }
    #[inline(always)] fn is_zero(&self) -> bool { *self == 0.0 }
    #[inline(always)] fn mul_add(self, a: Self, b: Self) -> Self { f64::mul_add(self, a, b) }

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

    #[cfg(target_arch = "x86_64")]
    const GEMM_NC: usize = 192;
    #[cfg(not(target_arch = "x86_64"))]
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
                kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff, nr_eff,
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe {
                    avx2::micro_f64_6x8(
                        kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff,
                        nr_eff,
                    );
                }
            } else {
                let mut acc = [[0.0f64; 8]; 6];
                for (ap, bp) in a_packed[..kc * 6]
                    .chunks_exact(6)
                    .zip(b_packed[..kc * 8].chunks_exact(8))
                {
                    for r in 0..6 {
                        let ar = ap[r];
                        for col in 0..8 {
                            acc[r][col] = ar.mul_add(bp[col], acc[r][col]);
                        }
                    }
                }
                for r in 0..mr_eff {
                    for col in 0..nr_eff {
                        let idx = r * c_row_stride + col * c_col_stride;
                        let prod = alpha * acc[r][col];
                        c[idx] = if beta == 0.0 { prod } else { beta.mul_add(c[idx], prod) };
                    }
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            micro_f64_scalar_8x6(
                kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff, nr_eff,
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
            a.iter().zip(b.iter()).fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            a.iter().zip(b.iter()).fold(0.0, |acc, (&x, &y)| x.mul_add(y, acc))
        }
    }
}

impl Ring for i32 {
    #[inline(always)] fn zero() -> Self { 0 }
    #[inline(always)] fn one() -> Self { 1 }
    #[inline(always)] fn is_zero(&self) -> bool { *self == 0 }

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
                kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff, nr_eff,
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            micro_i32_scalar_8x8(
                kc, alpha, a_packed, b_packed, beta, c, c_row_stride, c_col_stride, mr_eff, nr_eff,
            );
        }
    }
}

impl Ring for i64 {
    #[inline(always)] fn zero() -> Self { 0 }
    #[inline(always)] fn one() -> Self { 1 }
    #[inline(always)] fn is_zero(&self) -> bool { *self == 0 }
}

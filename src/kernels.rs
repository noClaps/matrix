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

/// Portable 4-column unrolled safe panel packer for any `Copy` element type:
/// packs `N` rows × `kc` columns into `kc` contiguous columns of height `N`.
#[inline]
pub(crate) fn pack_panel_safe<T: Copy, const N: usize>(rows: &[&[T]], kc: usize, dst: &mut [T]) {
    assert_eq!(rows.len(), N);
    for row in rows {
        assert!(row.len() >= kc);
    }
    assert_packed_len(dst.len(), kc, N);
    let r_quads: [&[[T; 4]]; N] = std::array::from_fn(|i| rows[i][..kc].as_chunks::<4>().0);
    let (dst_quads, dst_rem) = dst[..kc * N].as_chunks_mut::<N>().0.as_chunks_mut::<4>();
    for (p, [d0, d1, d2, d3]) in dst_quads.iter_mut().enumerate() {
        for r in 0..N {
            let a = r_quads[r][p];
            d0[r] = a[0];
            d1[r] = a[1];
            d2[r] = a[2];
            d3[r] = a[3];
        }
    }
    let rem_start = dst_quads.len() * 4;
    for (k, d) in dst_rem.iter_mut().enumerate() {
        let col = rem_start + k;
        for r in 0..N {
            d[r] = rows[r][col];
        }
    }
}

/// Four-row fused symmetric lower-triangle matvec step for `f64`:
/// loads `v` and loads/stores `y` once per 4 rows of `A`, in 100% safe Rust.
#[inline]
#[allow(clippy::too_many_arguments)]
fn symv_lower_4rows_f64_safe(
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

    let (mut d0, mut d1, mut d2, mut d3) = ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
    let (cv, tv) = v.as_chunks::<4>();
    let (cy, ty) = y.as_chunks_mut::<4>();
    let (c0, t0) = r0.as_chunks::<4>();
    let (c1, t1) = r1.as_chunks::<4>();
    let (c2, t2) = r2.as_chunks::<4>();
    let (c3, t3) = r3.as_chunks::<4>();

    for (((((vc, yc), a0), a1), a2), a3) in cv.iter().zip(cy).zip(c0).zip(c1).zip(c2).zip(c3) {
        for i in 0..4 {
            d0[i] = a0[i].mul_add(vc[i], d0[i]);
            d1[i] = a1[i].mul_add(vc[i], d1[i]);
            d2[i] = a2[i].mul_add(vc[i], d2[i]);
            d3[i] = a3[i].mul_add(vc[i], d3[i]);
            let mut yv = yc[i];
            yv = vr[0].mul_add(a0[i], yv);
            yv = vr[1].mul_add(a1[i], yv);
            yv = vr[2].mul_add(a2[i], yv);
            yv = vr[3].mul_add(a3[i], yv);
            yc[i] = yv;
        }
    }

    let mut s0 = (d0[0] + d0[2]) + (d0[1] + d0[3]);
    let mut s1 = (d1[0] + d1[2]) + (d1[1] + d1[3]);
    let mut s2 = (d2[0] + d2[2]) + (d2[1] + d2[3]);
    let mut s3 = (d3[0] + d3[2]) + (d3[1] + d3[3]);

    for (((((&vj, yj), &a0), &a1), &a2), &a3) in tv.iter().zip(ty).zip(t0).zip(t1).zip(t2).zip(t3) {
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
    #[cfg(not(target_os = "macos"))]
    use std::arch::aarch64::{
        float32x4_t, vaddq_f32, vcombine_f32, vdup_n_f32, vdupq_n_f32, vfmaq_f32, vgetq_lane_f32,
        vmulq_f32, vset_lane_f32,
    };
    use std::arch::aarch64::{
        float64x2_t, int32x4_t, vaddq_f64, vaddq_s32, vcombine_s32, vdup_n_s32, vdupq_n_f64,
        vdupq_n_s32, vfmaq_f64, vfmaq_laneq_f32, vfmaq_laneq_f64, vfmsq_f64, vfmsq_laneq_f64,
        vgetq_lane_f64, vgetq_lane_s32, vld1q_f32, vmlaq_laneq_s32, vmlaq_s32, vmulq_f64,
        vmulq_laneq_f32, vmulq_s32, vset_lane_s32, vsetq_lane_f64, vst1q_f32, vuzp1q_f64,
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

    #[cfg(not(target_os = "macos"))]
    #[target_feature(enable = "neon")]
    #[inline]
    fn load4_f32(a: [f32; 4]) -> float32x4_t {
        let lo = vset_lane_f32::<1>(a[1], vdup_n_f32(a[0]));
        let hi = vset_lane_f32::<1>(a[3], vdup_n_f32(a[2]));
        vcombine_f32(lo, hi)
    }

    #[cfg(not(target_os = "macos"))]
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

    #[target_feature(enable = "neon")]
    #[inline]
    fn load4_s32(a: [i32; 4]) -> int32x4_t {
        let lo = vset_lane_s32::<1>(a[1], vdup_n_s32(a[0]));
        let hi = vset_lane_s32::<1>(a[3], vdup_n_s32(a[2]));
        vcombine_s32(lo, hi)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn store4_s32(v: int32x4_t) -> [i32; 4] {
        [
            vgetq_lane_s32::<0>(v),
            vgetq_lane_s32::<1>(v),
            vgetq_lane_s32::<2>(v),
            vgetq_lane_s32::<3>(v),
        ]
    }

    enum NeonOp<'a, 'c> {
        #[cfg(not(target_os = "macos"))]
        MicroF32(usize, f32, &'a [f32], &'a [f32], f32, MicroTileMut<'c, f32>),
        #[cfg(not(target_os = "macos"))]
        MicroF64(usize, f64, &'a [f64], &'a [f64], f64, MicroTileMut<'c, f64>),
        MicroI32(usize, i32, &'a [i32], &'a [i32], i32, MicroTileMut<'c, i32>),
        MicroC64(
            usize,
            Complex<f64>,
            &'a [Complex<f64>],
            &'a [Complex<f64>],
            Complex<f64>,
            MicroTileMut<'c, Complex<f64>>,
        ),
        Dot4F64(
            &'a [f64],
            &'a [f64],
            &'a [f64],
            &'a [f64],
            &'a [f64],
            &'c mut [f64; 4],
        ),
        MatvecSlabF64(&'a [f64], usize, &'a [f64], &'c mut [f64]),
        VecmatSlabF64(&'a [f64], &'a [f64], usize, &'c mut [f64], bool),
        SumSqF64(&'a [f64], &'c mut f64),
    }

    #[inline(always)]
    fn exec_neon(op: NeonOp<'_, '_>) {
        // SAFETY: `mod neon` is only compiled when `target_feature = "neon"` is enabled at compile time.
        unsafe { dispatch_neon(op) }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn dispatch_neon(op: NeonOp<'_, '_>) {
        match op {
            #[cfg(not(target_os = "macos"))]
            NeonOp::MicroF32(kc, alpha, a, b, beta, c) => {
                micro_f32_8x12_neon(kc, alpha, a, b, beta, c);
            }
            #[cfg(not(target_os = "macos"))]
            NeonOp::MicroF64(kc, alpha, a, b, beta, c) => {
                micro_f64_8x6_neon(kc, alpha, a, b, beta, c);
            }
            NeonOp::MicroI32(kc, alpha, a, b, beta, c) => {
                micro_i32_8x12_neon(kc, alpha, a, b, beta, c);
            }
            NeonOp::MicroC64(kc, alpha, a, b, beta, c) => {
                micro_c64_4x6_neon(kc, alpha, a, b, beta, c);
            }
            NeonOp::Dot4F64(r0, r1, r2, r3, x, out) => {
                *out = dot4_f64_neon(r0, r1, r2, r3, x);
            }
            NeonOp::MatvecSlabF64(mat, cols, x, dst) => {
                matvec_slab_f64_neon(mat, cols, x, dst);
            }
            NeonOp::VecmatSlabF64(x, mat, cols, dst, accumulate) => {
                vecmat_slab_f64_neon(x, mat, cols, dst, accumulate);
            }
            NeonOp::SumSqF64(a, out) => {
                *out = sum_sq_f64_neon(a);
            }
        }
    }

    #[inline]
    pub fn dot4_f64(r0: &[f64], r1: &[f64], r2: &[f64], r3: &[f64], x: &[f64]) -> [f64; 4] {
        let mut out = [0.0f64; 4];
        exec_neon(NeonOp::Dot4F64(r0, r1, r2, r3, x, &mut out));
        out
    }

    #[inline]
    pub fn matvec_slab_f64(mat: &[f64], cols: usize, x: &[f64], dst: &mut [f64]) {
        exec_neon(NeonOp::MatvecSlabF64(mat, cols, x, dst));
    }

    #[inline]
    pub fn vecmat_slab_f64(x: &[f64], mat: &[f64], cols: usize, dst: &mut [f64], accumulate: bool) {
        exec_neon(NeonOp::VecmatSlabF64(x, mat, cols, dst, accumulate));
    }

    #[inline]
    pub fn sum_sq_f64(a: &[f64]) -> f64 {
        let mut out = 0.0f64;
        exec_neon(NeonOp::SumSqF64(a, &mut out));
        out
    }

    /// 8-accumulator (16-wide) NEON sum-of-squares kernel with zero AMX contention,
    /// enabling full multi-core L2 bandwidth scaling on `norm_l2` / `norm_fro`.
    #[target_feature(enable = "neon")]
    #[inline]
    fn sum_sq_f64_neon(a: &[f64]) -> f64 {
        let (chunks, rem) = a.as_chunks::<16>();
        let zero = vdupq_n_f64(0.0);
        let (mut s0, mut s1, mut s2, mut s3) = (zero, zero, zero, zero);
        let (mut s4, mut s5, mut s6, mut s7) = (zero, zero, zero, zero);
        for c in chunks {
            let v0 = load2_f64([c[0], c[1]]);
            let v1 = load2_f64([c[2], c[3]]);
            let v2 = load2_f64([c[4], c[5]]);
            let v3 = load2_f64([c[6], c[7]]);
            let v4 = load2_f64([c[8], c[9]]);
            let v5 = load2_f64([c[10], c[11]]);
            let v6 = load2_f64([c[12], c[13]]);
            let v7 = load2_f64([c[14], c[15]]);
            s0 = vfmaq_f64(s0, v0, v0);
            s1 = vfmaq_f64(s1, v1, v1);
            s2 = vfmaq_f64(s2, v2, v2);
            s3 = vfmaq_f64(s3, v3, v3);
            s4 = vfmaq_f64(s4, v4, v4);
            s5 = vfmaq_f64(s5, v5, v5);
            s6 = vfmaq_f64(s6, v6, v6);
            s7 = vfmaq_f64(s7, v7, v7);
        }
        let a0 = vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3));
        let a1 = vaddq_f64(vaddq_f64(s4, s5), vaddq_f64(s6, s7));
        let t = vaddq_f64(a0, a1);
        let mut sum = vgetq_lane_f64::<0>(t) + vgetq_lane_f64::<1>(t);
        for &x in rem {
            sum = x.mul_add(x, sum);
        }
        sum
    }

    /// Fused 4-row × 8-wide NEON `matvec` slab: loads 1 full cache line (8 `f64`s) of `x`
    /// once per 4 rows of `mat` (only 5 memory streams, 16 NEON accumulators, zero spills).
    #[target_feature(enable = "neon")]
    #[inline]
    #[allow(clippy::too_many_lines)]
    fn matvec_slab_f64_neon(mat: &[f64], cols: usize, x: &[f64], dst: &mut [f64]) {
        let rows = dst.len();
        assert_eq!(x.len(), cols);
        assert!(mat.len() >= rows * cols);
        let zero = vdupq_n_f64(0.0);
        let (cx, tx) = x.as_chunks::<8>();
        let mut local = 0usize;

        while local + 4 <= rows {
            let (mut a0, mut b0, mut c0v, mut d0) = (zero, zero, zero, zero);
            let (mut a1, mut b1, mut c1v, mut d1) = (zero, zero, zero, zero);
            let (mut a2, mut b2, mut c2v, mut d2) = (zero, zero, zero, zero);
            let (mut a3, mut b3, mut c3v, mut d3) = (zero, zero, zero, zero);

            let (c0, t0) = mat[local * cols..(local + 1) * cols].as_chunks::<8>();
            let (c1, t1) = mat[(local + 1) * cols..(local + 2) * cols].as_chunks::<8>();
            let (c2, t2) = mat[(local + 2) * cols..(local + 3) * cols].as_chunks::<8>();
            let (c3, t3) = mat[(local + 3) * cols..(local + 4) * cols].as_chunks::<8>();

            for ((((xc, k0), k1), k2), k3) in cx.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
                let x0 = load2_f64([xc[0], xc[1]]);
                let x1 = load2_f64([xc[2], xc[3]]);
                let x2 = load2_f64([xc[4], xc[5]]);
                let x3 = load2_f64([xc[6], xc[7]]);
                a0 = vfmaq_f64(a0, load2_f64([k0[0], k0[1]]), x0);
                b0 = vfmaq_f64(b0, load2_f64([k0[2], k0[3]]), x1);
                c0v = vfmaq_f64(c0v, load2_f64([k0[4], k0[5]]), x2);
                d0 = vfmaq_f64(d0, load2_f64([k0[6], k0[7]]), x3);

                a1 = vfmaq_f64(a1, load2_f64([k1[0], k1[1]]), x0);
                b1 = vfmaq_f64(b1, load2_f64([k1[2], k1[3]]), x1);
                c1v = vfmaq_f64(c1v, load2_f64([k1[4], k1[5]]), x2);
                d1 = vfmaq_f64(d1, load2_f64([k1[6], k1[7]]), x3);

                a2 = vfmaq_f64(a2, load2_f64([k2[0], k2[1]]), x0);
                b2 = vfmaq_f64(b2, load2_f64([k2[2], k2[3]]), x1);
                c2v = vfmaq_f64(c2v, load2_f64([k2[4], k2[5]]), x2);
                d2 = vfmaq_f64(d2, load2_f64([k2[6], k2[7]]), x3);

                a3 = vfmaq_f64(a3, load2_f64([k3[0], k3[1]]), x0);
                b3 = vfmaq_f64(b3, load2_f64([k3[2], k3[3]]), x1);
                c3v = vfmaq_f64(c3v, load2_f64([k3[4], k3[5]]), x2);
                d3 = vfmaq_f64(d3, load2_f64([k3[6], k3[7]]), x3);
            }

            let v0 = vaddq_f64(vaddq_f64(a0, b0), vaddq_f64(c0v, d0));
            let v1 = vaddq_f64(vaddq_f64(a1, b1), vaddq_f64(c1v, d1));
            let v2 = vaddq_f64(vaddq_f64(a2, b2), vaddq_f64(c2v, d2));
            let v3 = vaddq_f64(vaddq_f64(a3, b3), vaddq_f64(c3v, d3));

            let mut s0 = vgetq_lane_f64::<0>(v0) + vgetq_lane_f64::<1>(v0);
            let mut s1 = vgetq_lane_f64::<0>(v1) + vgetq_lane_f64::<1>(v1);
            let mut s2 = vgetq_lane_f64::<0>(v2) + vgetq_lane_f64::<1>(v2);
            let mut s3 = vgetq_lane_f64::<0>(v3) + vgetq_lane_f64::<1>(v3);

            for ((((&xj, &k0), &k1), &k2), &k3) in tx.iter().zip(t0).zip(t1).zip(t2).zip(t3) {
                s0 = k0.mul_add(xj, s0);
                s1 = k1.mul_add(xj, s1);
                s2 = k2.mul_add(xj, s2);
                s3 = k3.mul_add(xj, s3);
            }
            dst[local] = s0;
            dst[local + 1] = s1;
            dst[local + 2] = s2;
            dst[local + 3] = s3;
            local += 4;
        }
        while local < rows {
            let r = &mat[local * cols..(local + 1) * cols];
            let (mut a0, mut b0, mut c0v, mut d0) = (zero, zero, zero, zero);
            let (c0, t0) = r.as_chunks::<8>();
            for (xc, k0) in cx.iter().zip(c0) {
                a0 = vfmaq_f64(a0, load2_f64([k0[0], k0[1]]), load2_f64([xc[0], xc[1]]));
                b0 = vfmaq_f64(b0, load2_f64([k0[2], k0[3]]), load2_f64([xc[2], xc[3]]));
                c0v = vfmaq_f64(c0v, load2_f64([k0[4], k0[5]]), load2_f64([xc[4], xc[5]]));
                d0 = vfmaq_f64(d0, load2_f64([k0[6], k0[7]]), load2_f64([xc[6], xc[7]]));
            }
            let v0 = vaddq_f64(vaddq_f64(a0, b0), vaddq_f64(c0v, d0));
            let mut s = vgetq_lane_f64::<0>(v0) + vgetq_lane_f64::<1>(v0);
            for (&xj, &k0) in tx.iter().zip(t0) {
                s = k0.mul_add(xj, s);
            }
            dst[local] = s;
            local += 1;
        }
    }

    /// Row-major 8-row × 8-wide NEON `vecmat` slab: cuts `dst` read/write traffic by 8×
    /// while streaming contiguous rows of `mat` for optimal L2 prefetching.
    #[target_feature(enable = "neon")]
    #[inline]
    #[allow(clippy::too_many_lines)]
    fn vecmat_slab_f64_neon(
        x: &[f64],
        mat: &[f64],
        cols: usize,
        dst: &mut [f64],
        accumulate: bool,
    ) {
        let rows = x.len();
        assert_eq!(dst.len(), cols);
        assert!(mat.len() >= rows * cols);
        let mut r = 0usize;
        let mut first = !accumulate;
        while r + 8 <= rows {
            let x0 = vdupq_n_f64(x[r]);
            let x1 = vdupq_n_f64(x[r + 1]);
            let x2 = vdupq_n_f64(x[r + 2]);
            let x3 = vdupq_n_f64(x[r + 3]);
            let x4 = vdupq_n_f64(x[r + 4]);
            let x5 = vdupq_n_f64(x[r + 5]);
            let x6 = vdupq_n_f64(x[r + 6]);
            let x7 = vdupq_n_f64(x[r + 7]);
            let (m0, m0r) = mat[r * cols..(r + 1) * cols].as_chunks::<8>();
            let (m1, m1r) = mat[(r + 1) * cols..(r + 2) * cols].as_chunks::<8>();
            let (m2, m2r) = mat[(r + 2) * cols..(r + 3) * cols].as_chunks::<8>();
            let (m3, m3r) = mat[(r + 3) * cols..(r + 4) * cols].as_chunks::<8>();
            let (m4, m4r) = mat[(r + 4) * cols..(r + 5) * cols].as_chunks::<8>();
            let (m5, m5r) = mat[(r + 5) * cols..(r + 6) * cols].as_chunks::<8>();
            let (m6, m6r) = mat[(r + 6) * cols..(r + 7) * cols].as_chunks::<8>();
            let (m7, m7r) = mat[(r + 7) * cols..(r + 8) * cols].as_chunks::<8>();
            let (dc, drem) = dst.as_chunks_mut::<8>();
            if first {
                for (c, d) in dc.iter_mut().enumerate() {
                    let a0 = m0[c];
                    let a1 = m1[c];
                    let a2 = m2[c];
                    let a3 = m3[c];
                    let a4 = m4[c];
                    let a5 = m5[c];
                    let a6 = m6[c];
                    let a7 = m7[c];
                    let mut y0 = vmulq_f64(x0, load2_f64([a0[0], a0[1]]));
                    let mut y1 = vmulq_f64(x0, load2_f64([a0[2], a0[3]]));
                    let mut y2 = vmulq_f64(x0, load2_f64([a0[4], a0[5]]));
                    let mut y3 = vmulq_f64(x0, load2_f64([a0[6], a0[7]]));
                    y0 = vfmaq_f64(y0, x1, load2_f64([a1[0], a1[1]]));
                    y1 = vfmaq_f64(y1, x1, load2_f64([a1[2], a1[3]]));
                    y2 = vfmaq_f64(y2, x1, load2_f64([a1[4], a1[5]]));
                    y3 = vfmaq_f64(y3, x1, load2_f64([a1[6], a1[7]]));
                    y0 = vfmaq_f64(y0, x2, load2_f64([a2[0], a2[1]]));
                    y1 = vfmaq_f64(y1, x2, load2_f64([a2[2], a2[3]]));
                    y2 = vfmaq_f64(y2, x2, load2_f64([a2[4], a2[5]]));
                    y3 = vfmaq_f64(y3, x2, load2_f64([a2[6], a2[7]]));
                    y0 = vfmaq_f64(y0, x3, load2_f64([a3[0], a3[1]]));
                    y1 = vfmaq_f64(y1, x3, load2_f64([a3[2], a3[3]]));
                    y2 = vfmaq_f64(y2, x3, load2_f64([a3[4], a3[5]]));
                    y3 = vfmaq_f64(y3, x3, load2_f64([a3[6], a3[7]]));
                    y0 = vfmaq_f64(y0, x4, load2_f64([a4[0], a4[1]]));
                    y1 = vfmaq_f64(y1, x4, load2_f64([a4[2], a4[3]]));
                    y2 = vfmaq_f64(y2, x4, load2_f64([a4[4], a4[5]]));
                    y3 = vfmaq_f64(y3, x4, load2_f64([a4[6], a4[7]]));
                    y0 = vfmaq_f64(y0, x5, load2_f64([a5[0], a5[1]]));
                    y1 = vfmaq_f64(y1, x5, load2_f64([a5[2], a5[3]]));
                    y2 = vfmaq_f64(y2, x5, load2_f64([a5[4], a5[5]]));
                    y3 = vfmaq_f64(y3, x5, load2_f64([a5[6], a5[7]]));
                    y0 = vfmaq_f64(y0, x6, load2_f64([a6[0], a6[1]]));
                    y1 = vfmaq_f64(y1, x6, load2_f64([a6[2], a6[3]]));
                    y2 = vfmaq_f64(y2, x6, load2_f64([a6[4], a6[5]]));
                    y3 = vfmaq_f64(y3, x6, load2_f64([a6[6], a6[7]]));
                    y0 = vfmaq_f64(y0, x7, load2_f64([a7[0], a7[1]]));
                    y1 = vfmaq_f64(y1, x7, load2_f64([a7[2], a7[3]]));
                    y2 = vfmaq_f64(y2, x7, load2_f64([a7[4], a7[5]]));
                    y3 = vfmaq_f64(y3, x7, load2_f64([a7[6], a7[7]]));
                    d[0..2].copy_from_slice(&store2_f64(y0));
                    d[2..4].copy_from_slice(&store2_f64(y1));
                    d[4..6].copy_from_slice(&store2_f64(y2));
                    d[6..8].copy_from_slice(&store2_f64(y3));
                }
                for i in 0..drem.len() {
                    let s0 = x[r].mul_add(
                        m0r[i],
                        x[r + 1].mul_add(m1r[i], x[r + 2].mul_add(m2r[i], x[r + 3] * m3r[i])),
                    );
                    let s1 = x[r + 4].mul_add(
                        m4r[i],
                        x[r + 5].mul_add(m5r[i], x[r + 6].mul_add(m6r[i], x[r + 7] * m7r[i])),
                    );
                    drem[i] = s0 + s1;
                }
                first = false;
            } else {
                for (c, d) in dc.iter_mut().enumerate() {
                    let a0 = m0[c];
                    let a1 = m1[c];
                    let a2 = m2[c];
                    let a3 = m3[c];
                    let a4 = m4[c];
                    let a5 = m5[c];
                    let a6 = m6[c];
                    let a7 = m7[c];
                    let mut y0 = load2_f64([d[0], d[1]]);
                    let mut y1 = load2_f64([d[2], d[3]]);
                    let mut y2 = load2_f64([d[4], d[5]]);
                    let mut y3 = load2_f64([d[6], d[7]]);
                    y0 = vfmaq_f64(y0, x0, load2_f64([a0[0], a0[1]]));
                    y1 = vfmaq_f64(y1, x0, load2_f64([a0[2], a0[3]]));
                    y2 = vfmaq_f64(y2, x0, load2_f64([a0[4], a0[5]]));
                    y3 = vfmaq_f64(y3, x0, load2_f64([a0[6], a0[7]]));
                    y0 = vfmaq_f64(y0, x1, load2_f64([a1[0], a1[1]]));
                    y1 = vfmaq_f64(y1, x1, load2_f64([a1[2], a1[3]]));
                    y2 = vfmaq_f64(y2, x1, load2_f64([a1[4], a1[5]]));
                    y3 = vfmaq_f64(y3, x1, load2_f64([a1[6], a1[7]]));
                    y0 = vfmaq_f64(y0, x2, load2_f64([a2[0], a2[1]]));
                    y1 = vfmaq_f64(y1, x2, load2_f64([a2[2], a2[3]]));
                    y2 = vfmaq_f64(y2, x2, load2_f64([a2[4], a2[5]]));
                    y3 = vfmaq_f64(y3, x2, load2_f64([a2[6], a2[7]]));
                    y0 = vfmaq_f64(y0, x3, load2_f64([a3[0], a3[1]]));
                    y1 = vfmaq_f64(y1, x3, load2_f64([a3[2], a3[3]]));
                    y2 = vfmaq_f64(y2, x3, load2_f64([a3[4], a3[5]]));
                    y3 = vfmaq_f64(y3, x3, load2_f64([a3[6], a3[7]]));
                    y0 = vfmaq_f64(y0, x4, load2_f64([a4[0], a4[1]]));
                    y1 = vfmaq_f64(y1, x4, load2_f64([a4[2], a4[3]]));
                    y2 = vfmaq_f64(y2, x4, load2_f64([a4[4], a4[5]]));
                    y3 = vfmaq_f64(y3, x4, load2_f64([a4[6], a4[7]]));
                    y0 = vfmaq_f64(y0, x5, load2_f64([a5[0], a5[1]]));
                    y1 = vfmaq_f64(y1, x5, load2_f64([a5[2], a5[3]]));
                    y2 = vfmaq_f64(y2, x5, load2_f64([a5[4], a5[5]]));
                    y3 = vfmaq_f64(y3, x5, load2_f64([a5[6], a5[7]]));
                    y0 = vfmaq_f64(y0, x6, load2_f64([a6[0], a6[1]]));
                    y1 = vfmaq_f64(y1, x6, load2_f64([a6[2], a6[3]]));
                    y2 = vfmaq_f64(y2, x6, load2_f64([a6[4], a6[5]]));
                    y3 = vfmaq_f64(y3, x6, load2_f64([a6[6], a6[7]]));
                    y0 = vfmaq_f64(y0, x7, load2_f64([a7[0], a7[1]]));
                    y1 = vfmaq_f64(y1, x7, load2_f64([a7[2], a7[3]]));
                    y2 = vfmaq_f64(y2, x7, load2_f64([a7[4], a7[5]]));
                    y3 = vfmaq_f64(y3, x7, load2_f64([a7[6], a7[7]]));
                    d[0..2].copy_from_slice(&store2_f64(y0));
                    d[2..4].copy_from_slice(&store2_f64(y1));
                    d[4..6].copy_from_slice(&store2_f64(y2));
                    d[6..8].copy_from_slice(&store2_f64(y3));
                }
                for i in 0..drem.len() {
                    let s0 = x[r].mul_add(
                        m0r[i],
                        x[r + 1].mul_add(m1r[i], x[r + 2].mul_add(m2r[i], x[r + 3] * m3r[i])),
                    );
                    let s1 = x[r + 4].mul_add(
                        m4r[i],
                        x[r + 5].mul_add(m5r[i], x[r + 6].mul_add(m6r[i], x[r + 7] * m7r[i])),
                    );
                    drem[i] += s0 + s1;
                }
            }
            r += 8;
        }
        if first {
            dst.fill(0.0);
        }
        while r < rows {
            let xr = x[r];
            if xr != 0.0 {
                let row = &mat[r * cols..(r + 1) * cols];
                for (d, &a) in dst.iter_mut().zip(row) {
                    *d = xr.mul_add(a, *d);
                }
            }
            r += 1;
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn dot4_f64_neon(r0: &[f64], r1: &[f64], r2: &[f64], r3: &[f64], x: &[f64]) -> [f64; 4] {
        let len = x.len();
        assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        let zero = vdupq_n_f64(0.0);
        let (mut a0, mut b0) = (zero, zero);
        let (mut a1, mut b1) = (zero, zero);
        let (mut a2, mut b2) = (zero, zero);
        let (mut a3, mut b3) = (zero, zero);

        let (cx, tx) = x.as_chunks::<4>();
        let (c0, t0) = r0.as_chunks::<4>();
        let (c1, t1) = r1.as_chunks::<4>();
        let (c2, t2) = r2.as_chunks::<4>();
        let (c3, t3) = r3.as_chunks::<4>();
        for ((((xc, k0), k1), k2), k3) in cx.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
            let x0 = load2_f64([xc[0], xc[1]]);
            let x1 = load2_f64([xc[2], xc[3]]);
            a0 = vfmaq_f64(a0, load2_f64([k0[0], k0[1]]), x0);
            b0 = vfmaq_f64(b0, load2_f64([k0[2], k0[3]]), x1);
            a1 = vfmaq_f64(a1, load2_f64([k1[0], k1[1]]), x0);
            b1 = vfmaq_f64(b1, load2_f64([k1[2], k1[3]]), x1);
            a2 = vfmaq_f64(a2, load2_f64([k2[0], k2[1]]), x0);
            b2 = vfmaq_f64(b2, load2_f64([k2[2], k2[3]]), x1);
            a3 = vfmaq_f64(a3, load2_f64([k3[0], k3[1]]), x0);
            b3 = vfmaq_f64(b3, load2_f64([k3[2], k3[3]]), x1);
        }

        let v0 = vaddq_f64(a0, b0);
        let v1 = vaddq_f64(a1, b1);
        let v2 = vaddq_f64(a2, b2);
        let v3 = vaddq_f64(a3, b3);
        let mut s0 = vgetq_lane_f64::<0>(v0) + vgetq_lane_f64::<1>(v0);
        let mut s1 = vgetq_lane_f64::<0>(v1) + vgetq_lane_f64::<1>(v1);
        let mut s2 = vgetq_lane_f64::<0>(v2) + vgetq_lane_f64::<1>(v2);
        let mut s3 = vgetq_lane_f64::<0>(v3) + vgetq_lane_f64::<1>(v3);

        for ((((&xj, &k0), &k1), &k2), &k3) in tx.iter().zip(t0).zip(t1).zip(t2).zip(t3) {
            s0 = k0.mul_add(xj, s0);
            s1 = k1.mul_add(xj, s1);
            s2 = k2.mul_add(xj, s2);
            s3 = k3.mul_add(xj, s3);
        }
        [s0, s1, s2, s3]
    }

    #[inline(always)]
    pub fn matmul_4x4_f32(lhs: &[f32; 16], rhs: &[f32; 16]) -> [f32; 16] {
        let mut out = [0.0f32; 16];
        // SAFETY: `mod neon` is compiled only with `target_feature = "neon"`, and
        // `lhs`, `rhs`, and `out` are valid 16-element `[f32; 16]` references.
        unsafe {
            let b0 = vld1q_f32(rhs.as_ptr());
            let b1 = vld1q_f32(rhs.as_ptr().add(4));
            let b2 = vld1q_f32(rhs.as_ptr().add(8));
            let b3 = vld1q_f32(rhs.as_ptr().add(12));

            let a0 = vld1q_f32(lhs.as_ptr());
            let a1 = vld1q_f32(lhs.as_ptr().add(4));
            let a2 = vld1q_f32(lhs.as_ptr().add(8));
            let a3 = vld1q_f32(lhs.as_ptr().add(12));

            let r0 = vfmaq_laneq_f32::<3>(
                vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a0), b1, a0),
                    b2,
                    a0,
                ),
                b3,
                a0,
            );
            let r1 = vfmaq_laneq_f32::<3>(
                vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a1), b1, a1),
                    b2,
                    a1,
                ),
                b3,
                a1,
            );
            let r2 = vfmaq_laneq_f32::<3>(
                vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a2), b1, a2),
                    b2,
                    a2,
                ),
                b3,
                a2,
            );
            let r3 = vfmaq_laneq_f32::<3>(
                vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<1>(vmulq_laneq_f32::<0>(b0, a3), b1, a3),
                    b2,
                    a3,
                ),
                b3,
                a3,
            );

            vst1q_f32(out.as_mut_ptr(), r0);
            vst1q_f32(out.as_mut_ptr().add(4), r1);
            vst1q_f32(out.as_mut_ptr().add(8), r2);
            vst1q_f32(out.as_mut_ptr().add(12), r3);
        }
        out
    }

    #[cfg(not(target_os = "macos"))]
    #[inline]
    pub fn micro_f32_8x12(
        kc: usize,
        alpha: f32,
        a_packed: &[f32],
        b_packed: &[f32],
        beta: f32,
        c: MicroTileMut<'_, f32>,
    ) {
        exec_neon(NeonOp::MicroF32(kc, alpha, a_packed, b_packed, beta, c));
    }

    #[cfg(not(target_os = "macos"))]
    #[inline]
    pub fn micro_f64_8x6(
        kc: usize,
        alpha: f64,
        a_packed: &[f64],
        b_packed: &[f64],
        beta: f64,
        c: MicroTileMut<'_, f64>,
    ) {
        exec_neon(NeonOp::MicroF64(kc, alpha, a_packed, b_packed, beta, c));
    }

    #[inline]
    pub fn micro_i32_8x12(
        kc: usize,
        alpha: i32,
        a_packed: &[i32],
        b_packed: &[i32],
        beta: i32,
        c: MicroTileMut<'_, i32>,
    ) {
        exec_neon(NeonOp::MicroI32(kc, alpha, a_packed, b_packed, beta, c));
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
        exec_neon(NeonOp::MicroC64(kc, alpha, a_packed, b_packed, beta, c));
    }

    #[cfg(not(target_os = "macos"))]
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

    #[cfg(not(target_os = "macos"))]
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

    #[target_feature(enable = "neon")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn micro_i32_8x12_neon(
        kc: usize,
        alpha: i32,
        a_packed: &[i32],
        b_packed: &[i32],
        beta: i32,
        mut c: MicroTileMut<'_, i32>,
    ) {
        let (c_col_stride, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
        assert!(mr_eff <= 8 && nr_eff <= 12);
        assert_packed_len(a_packed.len(), kc, 8);
        assert_packed_len(b_packed.len(), kc, 12);

        let (a4, a_rem) = a_packed[..kc * 8].as_chunks::<32>();
        let (b4, b_rem) = b_packed[..kc * 12].as_chunks::<48>();

        let zero = vdupq_n_s32(0);
        let (mut c00, mut c01, mut c02) = (zero, zero, zero);
        let (mut c10, mut c11, mut c12) = (zero, zero, zero);
        let (mut c20, mut c21, mut c22) = (zero, zero, zero);
        let (mut c30, mut c31, mut c32) = (zero, zero, zero);
        let (mut c40, mut c41, mut c42) = (zero, zero, zero);
        let (mut c50, mut c51, mut c52) = (zero, zero, zero);
        let (mut c60, mut c61, mut c62) = (zero, zero, zero);
        let (mut c70, mut c71, mut c72) = (zero, zero, zero);

        macro_rules! step_i32 {
            ($ap:expr, $bp:expr, $ao:expr, $bo:expr) => {
                let a0 = load4_s32([$ap[$ao], $ap[$ao + 1], $ap[$ao + 2], $ap[$ao + 3]]);
                let a1 = load4_s32([$ap[$ao + 4], $ap[$ao + 5], $ap[$ao + 6], $ap[$ao + 7]]);
                let b0 = load4_s32([$bp[$bo], $bp[$bo + 1], $bp[$bo + 2], $bp[$bo + 3]]);
                let b1 = load4_s32([$bp[$bo + 4], $bp[$bo + 5], $bp[$bo + 6], $bp[$bo + 7]]);
                let b2 = load4_s32([$bp[$bo + 8], $bp[$bo + 9], $bp[$bo + 10], $bp[$bo + 11]]);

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

        for (ap, bp) in a4.iter().zip(b4.iter()) {
            step_i32!(ap, bp, 0, 0);
            step_i32!(ap, bp, 8, 12);
            step_i32!(ap, bp, 16, 24);
            step_i32!(ap, bp, 24, 36);
        }
        for (ap, bp) in a_rem
            .as_chunks::<8>()
            .0
            .iter()
            .zip(b_rem.as_chunks::<12>().0.iter())
        {
            step_i32!(ap, bp, 0, 0);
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
            if beta == 0 {
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    dst[0..4].copy_from_slice(&store4_s32(r0));
                    dst[4..8].copy_from_slice(&store4_s32(r1));
                    dst[8..12].copy_from_slice(&store4_s32(r2));
                }
            } else if beta == 1 {
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let d0 = load4_s32([dst[0], dst[1], dst[2], dst[3]]);
                    let d1 = load4_s32([dst[4], dst[5], dst[6], dst[7]]);
                    let d2 = load4_s32([dst[8], dst[9], dst[10], dst[11]]);
                    dst[0..4].copy_from_slice(&store4_s32(vaddq_s32(d0, r0)));
                    dst[4..8].copy_from_slice(&store4_s32(vaddq_s32(d1, r1)));
                    dst[8..12].copy_from_slice(&store4_s32(vaddq_s32(d2, r2)));
                }
            } else {
                let vb = vdupq_n_s32(beta);
                for (r, (r0, r1, r2)) in rows.into_iter().enumerate() {
                    let dst = c.row_mut(r);
                    let d0 = load4_s32([dst[0], dst[1], dst[2], dst[3]]);
                    let d1 = load4_s32([dst[4], dst[5], dst[6], dst[7]]);
                    let d2 = load4_s32([dst[8], dst[9], dst[10], dst[11]]);
                    dst[0..4].copy_from_slice(&store4_s32(vmlaq_s32(r0, d0, vb)));
                    dst[4..8].copy_from_slice(&store4_s32(vmlaq_s32(r1, d1, vb)));
                    dst[8..12].copy_from_slice(&store4_s32(vmlaq_s32(r2, d2, vb)));
                }
            }
        } else {
            let mut tmp = [0i32; 12];
            for (r, (r0, r1, r2)) in rows.into_iter().take(mr_eff).enumerate() {
                tmp[0..4].copy_from_slice(&store4_s32(r0));
                tmp[4..8].copy_from_slice(&store4_s32(r1));
                tmp[8..12].copy_from_slice(&store4_s32(r2));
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
}

// ============================================================================
// x86_64 AVX2 + FMA Micro-Kernels (runtime-dispatched)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256, __m256d, _mm_castpd_si128, _mm_extract_epi64, _mm_extract_ps,
        _mm256_castpd256_pd128, _mm256_castps256_ps128, _mm256_extractf128_pd,
        _mm256_extractf128_ps, _mm256_fmadd_pd, _mm256_fmadd_ps, _mm256_mul_pd, _mm256_mul_ps,
        _mm256_set1_pd, _mm256_set1_ps, _mm256_setr_pd, _mm256_setr_ps, _mm256_setzero_pd,
        _mm256_setzero_ps,
    };

    use crate::traits::{MicroTileMut, assert_packed_len};

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load8_f32(src: &[f32; 8]) -> __m256 {
        _mm256_setr_ps(
            src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
        )
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store8_f32(dst: &mut [f32; 8], v: __m256) {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps::<1>(v);
        dst[0] = f32::from_bits(_mm_extract_ps::<0>(lo).cast_unsigned());
        dst[1] = f32::from_bits(_mm_extract_ps::<1>(lo).cast_unsigned());
        dst[2] = f32::from_bits(_mm_extract_ps::<2>(lo).cast_unsigned());
        dst[3] = f32::from_bits(_mm_extract_ps::<3>(lo).cast_unsigned());
        dst[4] = f32::from_bits(_mm_extract_ps::<0>(hi).cast_unsigned());
        dst[5] = f32::from_bits(_mm_extract_ps::<1>(hi).cast_unsigned());
        dst[6] = f32::from_bits(_mm_extract_ps::<2>(hi).cast_unsigned());
        dst[7] = f32::from_bits(_mm_extract_ps::<3>(hi).cast_unsigned());
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn load4_f64(src: &[f64; 4]) -> __m256d {
        _mm256_setr_pd(src[0], src[1], src[2], src[3])
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn store4_f64(dst: &mut [f64; 4], v: __m256d) {
        let lo = _mm_castpd_si128(_mm256_castpd256_pd128(v));
        let hi = _mm_castpd_si128(_mm256_extractf128_pd::<1>(v));
        dst[0] = f64::from_bits(_mm_extract_epi64::<0>(lo).cast_unsigned());
        dst[1] = f64::from_bits(_mm_extract_epi64::<1>(lo).cast_unsigned());
        dst[2] = f64::from_bits(_mm_extract_epi64::<0>(hi).cast_unsigned());
        dst[3] = f64::from_bits(_mm_extract_epi64::<1>(hi).cast_unsigned());
    }

    pub enum Avx2Op<'a, 'c> {
        MicroF32(usize, f32, &'a [f32], &'a [f32], f32, MicroTileMut<'c, f32>),
        MicroF64(usize, f64, &'a [f64], &'a [f64], f64, MicroTileMut<'c, f64>),
    }

    #[inline(always)]
    pub fn exec_or_fallback(op: Avx2Op<'_, '_>) {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA verified at runtime immediately above.
            unsafe {
                dispatch_avx2(op);
            }
            return;
        }
        match op {
            Avx2Op::MicroF32(kc, alpha, a_packed, b_packed, beta, mut c) => {
                let (mr_eff, nr_eff) = (c.rows(), c.cols());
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
                        *cell = if beta == 0.0 {
                            prod
                        } else {
                            beta.mul_add(*cell, prod)
                        };
                    }
                }
            }
            Avx2Op::MicroF64(kc, alpha, a_packed, b_packed, beta, mut c) => {
                let (mr_eff, nr_eff) = (c.rows(), c.cols());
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
                        *cell = if beta == 0.0 {
                            prod
                        } else {
                            beta.mul_add(*cell, prod)
                        };
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    fn dispatch_avx2(op: Avx2Op<'_, '_>) {
        match op {
            Avx2Op::MicroF32(kc, alpha, a, b, beta, c) => {
                micro_f32_6x16(kc, alpha, a, b, beta, c);
            }
            Avx2Op::MicroF64(kc, alpha, a, b, beta, c) => {
                micro_f64_6x8(kc, alpha, a, b, beta, c);
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::float_cmp)]
    fn micro_f32_6x16(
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
    fn micro_f64_6x8(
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
        pack_panel_safe::<f32, 8>(rows, kc, dst);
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
        pack_panel_safe::<f32, 12>(cols, kc, dst);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn pack_8_rows_to_strip(src: &[Self], cols: usize, strip: &mut [[Self; 8]]) {
        let total = cols
            .checked_mul(8)
            .expect("pack_8_rows_to_strip size overflow");
        assert!(src.len() >= total && strip.len() >= cols);
        let rows: [&[f32]; 8] = std::array::from_fn(|r| &src[r * cols..(r + 1) * cols]);
        pack_panel_safe::<f32, 8>(&rows, cols, strip[..cols].as_flattened_mut());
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
        avx2::exec_or_fallback(avx2::Avx2Op::MicroF32(
            kc, alpha, a_packed, b_packed, beta, c,
        ));
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            target_arch = "x86_64"
        )))]
        micro_f32_scalar_8x12(kc, alpha, a_packed, b_packed, beta, c);
    }

    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        dot_f32_safe_16(a, b)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    #[allow(clippy::inline_always)]
    fn matmul_4x4_flat(lhs: &[Self; 16], rhs: &[Self; 16]) -> [Self; 16] {
        neon::matmul_4x4_f32(lhs, rhs)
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
        avx2::exec_or_fallback(avx2::Avx2Op::MicroF64(
            kc, alpha, a_packed, b_packed, beta, c,
        ));
        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            target_arch = "x86_64"
        )))]
        micro_f64_scalar_8x6(kc, alpha, a_packed, b_packed, beta, c);
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[inline]
    fn dot_contiguous(a: &[Self], b: &[Self]) -> Self {
        if a.len() >= 512 {
            return crate::amx::dot_f64_amx(a, b);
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
    fn dot4_contiguous(
        r0: &[Self],
        r1: &[Self],
        r2: &[Self],
        r3: &[Self],
        x: &[Self],
    ) -> [Self; 4] {
        if x.len() >= 64 {
            return neon::dot4_f64(r0, r1, r2, r3, x);
        }
        let len = x.len();
        assert!(r0.len() == len && r1.len() == len && r2.len() == len && r3.len() == len);
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        for ((((&xj, &a0), &a1), &a2), &a3) in x.iter().zip(r0).zip(r1).zip(r2).zip(r3) {
            s0 = a0.mul_add(xj, s0);
            s1 = a1.mul_add(xj, s1);
            s2 = a2.mul_add(xj, s2);
            s3 = a3.mul_add(xj, s3);
        }
        [s0, s1, s2, s3]
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn sum_sq_contiguous(a: &[Self]) -> Self {
        neon::sum_sq_f64(a)
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn matvec_row_slab(mat: &[Self], cols: usize, x: &[Self], dst: &mut [Self]) {
        neon::matvec_slab_f64(mat, cols, x, dst);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[inline]
    fn vecmat_single_threaded_fast(rows: usize, cols: usize) -> bool {
        rows >= 64 && cols >= 512 && rows * cols <= 2_097_152 && crate::amx::has_vecfp_4x()
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn vecmat_row_slab(x: &[Self], mat: &[Self], cols: usize, dst: &mut [Self], accumulate: bool) {
        #[cfg(target_os = "macos")]
        if !accumulate && crate::amx::vecmat_f64_amx(x, mat, cols, dst) {
            return;
        }
        neon::vecmat_slab_f64(x, mat, cols, dst, accumulate);
    }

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
        symv_lower_4rows_f64_safe(r0, r1, r2, r3, v, y, vr)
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
        pack_panel_safe::<i32, 8>(rows, kc, dst);
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    fn pack_b_panel(cols: &[&[Self]], kc: usize, dst: &mut [Self]) {
        pack_panel_safe::<i32, 12>(cols, kc, dst);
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

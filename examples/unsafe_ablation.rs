//! Empirical A/B ablation benchmark: Safe Rust vs Unsafe optimizations on this CPU.
//!
//! Tests each candidate `unsafe` optimization against the best-effort safe Rust
//! implementation so we only keep `unsafe` where it provides a measurable speedup.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::too_many_arguments
)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::{
    vaddq_f32, vaddq_f64, vaddq_s32, vaddvq_f32, vdupq_n_f32, vdupq_n_f64, vdupq_n_s32, vfmaq_f32,
    vfmaq_laneq_f32, vfmaq_laneq_f64, vld1q_f32, vld1q_f64, vld1q_s32, vmlaq_laneq_s32, vst1q_f32,
    vst1q_f64, vst1q_s32,
};
use std::hint::black_box;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

type PackFn<T> = fn(usize, usize, &[T], usize, &mut [T]);
type MicroFn<T> = fn(usize, &[T], &[T], &mut [T], usize, usize, usize);

// ============================================================================
// Helper: timing harness
// ============================================================================

fn bench<F: FnMut()>(name: &str, iters: usize, flops: f64, mut f: F) -> Duration {
    // Warmup
    f();
    let mut best = Duration::MAX;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed();
        if dt < best {
            best = dt;
        }
    }
    let ms = best.as_secs_f64() * 1e3;
    if flops > 0.0 {
        let gflops = flops / best.as_secs_f64() / 1e9;
        println!("  {name:<46} {ms:8.3} ms  ({gflops:7.2} GFLOP/s)");
    } else {
        println!("  {name:<46} {ms:8.3} ms");
    }
    best
}

// ============================================================================
// Candidate 2: 64-byte aligned buffer vs Vec
// ============================================================================

struct AlignedBuf<T> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

impl<T: Copy> AlignedBuf<T> {
    fn zeroed(len: usize) -> Self {
        assert!(len > 0);
        let size = len * std::mem::size_of::<T>();
        let align = 64.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(size, align).unwrap();
        let raw = unsafe { alloc_zeroed(layout).cast::<T>() };
        let ptr = NonNull::new(raw).expect("OOM");
        Self { ptr, len, layout }
    }
    #[inline]
    fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout) };
    }
}

// ============================================================================
// Packing: Safe vs Unsafe
// ============================================================================

fn pack_a_safe<T: Copy + Default, const MR: usize>(
    mc: usize,
    kc: usize,
    a: &[T],
    a_rs: usize,
    out: &mut [T],
) {
    let mut dst = 0;
    let mut i = 0;
    while i < mc {
        let mr_eff = (mc - i).min(MR);
        for p in 0..kc {
            for r in 0..mr_eff {
                out[dst + r] = a[(i + r) * a_rs + p];
            }
            for r in mr_eff..MR {
                out[dst + r] = T::default();
            }
            dst += MR;
        }
        i += MR;
    }
}

fn pack_a_unsafe<T: Copy + Default, const MR: usize>(
    mc: usize,
    kc: usize,
    a: &[T],
    a_rs: usize,
    out: &mut [T],
) {
    let panels = mc.div_ceil(MR);
    assert!(out.len() >= panels * kc * MR);
    if mc > 0 && kc > 0 {
        assert!((mc - 1) * a_rs + (kc - 1) < a.len());
    }
    unsafe {
        let a_ptr = a.as_ptr();
        let mut dst = out.as_mut_ptr();
        let mut i = 0;
        while i + MR <= mc {
            for p in 0..kc {
                for r in 0..MR {
                    *dst.add(r) = *a_ptr.add((i + r) * a_rs + p);
                }
                dst = dst.add(MR);
            }
            i += MR;
        }
        if i < mc {
            let rem = mc - i;
            for p in 0..kc {
                for r in 0..rem {
                    *dst.add(r) = *a_ptr.add((i + r) * a_rs + p);
                }
                for r in rem..MR {
                    *dst.add(r) = T::default();
                }
                dst = dst.add(MR);
            }
        }
    }
}

fn pack_b_safe<T: Copy + Default, const NR: usize>(
    kc: usize,
    nc: usize,
    b: &[T],
    b_rs: usize,
    out: &mut [T],
) {
    let mut dst = 0;
    let mut j = 0;
    while j < nc {
        let nr_eff = (nc - j).min(NR);
        for p in 0..kc {
            let src_row = &b[p * b_rs + j..p * b_rs + j + nr_eff];
            out[dst..dst + nr_eff].copy_from_slice(src_row);
            for c in nr_eff..NR {
                out[dst + c] = T::default();
            }
            dst += NR;
        }
        j += NR;
    }
}

fn pack_b_unsafe<T: Copy + Default, const NR: usize>(
    kc: usize,
    nc: usize,
    b: &[T],
    b_rs: usize,
    out: &mut [T],
) {
    let panels = nc.div_ceil(NR);
    assert!(out.len() >= panels * kc * NR);
    if kc > 0 && nc > 0 {
        assert!((kc - 1) * b_rs + (nc - 1) < b.len());
    }
    unsafe {
        let b_ptr = b.as_ptr();
        let mut dst = out.as_mut_ptr();
        let mut j = 0;
        while j + NR <= nc {
            for p in 0..kc {
                std::ptr::copy_nonoverlapping(b_ptr.add(p * b_rs + j), dst, NR);
                dst = dst.add(NR);
            }
            j += NR;
        }
        if j < nc {
            let rem = nc - j;
            for p in 0..kc {
                std::ptr::copy_nonoverlapping(b_ptr.add(p * b_rs + j), dst, rem);
                for c in rem..NR {
                    *dst.add(c) = T::default();
                }
                dst = dst.add(NR);
            }
        }
    }
}

// ============================================================================
// Candidate 1: GEMM Micro-kernels (Safe auto-vec vs Unsafe NEON)
// ============================================================================

#[inline(never)]
fn micro_f32_safe_8x12(
    kc: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    c_rs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0.0f32; 12]; 8];
    let (a_chunks, _) = a[..kc * 8].as_chunks::<8>();
    let (b_chunks, _) = b[..kc * 12].as_chunks::<12>();
    for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
        let b0 = bp[0];
        let b1 = bp[1];
        let b2 = bp[2];
        let b3 = bp[3];
        let b4 = bp[4];
        let b5 = bp[5];
        let b6 = bp[6];
        let b7 = bp[7];
        let b8 = bp[8];
        let b9 = bp[9];
        let b10 = bp[10];
        let b11 = bp[11];
        for r in 0..8 {
            let ar = ap[r];
            acc[r][0] = ar.mul_add(b0, acc[r][0]);
            acc[r][1] = ar.mul_add(b1, acc[r][1]);
            acc[r][2] = ar.mul_add(b2, acc[r][2]);
            acc[r][3] = ar.mul_add(b3, acc[r][3]);
            acc[r][4] = ar.mul_add(b4, acc[r][4]);
            acc[r][5] = ar.mul_add(b5, acc[r][5]);
            acc[r][6] = ar.mul_add(b6, acc[r][6]);
            acc[r][7] = ar.mul_add(b7, acc[r][7]);
            acc[r][8] = ar.mul_add(b8, acc[r][8]);
            acc[r][9] = ar.mul_add(b9, acc[r][9]);
            acc[r][10] = ar.mul_add(b10, acc[r][10]);
            acc[r][11] = ar.mul_add(b11, acc[r][11]);
        }
    }
    for r in 0..mr_eff {
        let row = &mut c[r * c_rs..r * c_rs + nr_eff];
        for col in 0..nr_eff {
            row[col] += acc[r][col];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn micro_f32_neon_8x12(
    kc: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    c_rs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    assert!(a.len() >= kc * 8 && b.len() >= kc * 12);
    if mr_eff > 0 && nr_eff > 0 {
        assert!((mr_eff - 1) * c_rs + nr_eff <= c.len());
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
        let cp = c.as_mut_ptr();
        if mr_eff == 8 && nr_eff == 12 {
            for (r, row_vec) in rows.iter().enumerate() {
                let row = cp.add(r * c_rs);
                vst1q_f32(row, vaddq_f32(vld1q_f32(row), row_vec.0));
                vst1q_f32(row.add(4), vaddq_f32(vld1q_f32(row.add(4)), row_vec.1));
                vst1q_f32(row.add(8), vaddq_f32(vld1q_f32(row.add(8)), row_vec.2));
            }
        } else {
            let mut tmp = [0.0f32; 12];
            for (r, row_vec) in rows.iter().take(mr_eff).enumerate() {
                vst1q_f32(tmp.as_mut_ptr(), row_vec.0);
                vst1q_f32(tmp.as_mut_ptr().add(4), row_vec.1);
                vst1q_f32(tmp.as_mut_ptr().add(8), row_vec.2);
                let row = cp.add(r * c_rs);
                for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                    *row.add(col) += val;
                }
            }
        }
    }
}

#[inline(never)]
fn micro_f64_safe_8x6(
    kc: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    c_rs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0.0f64; 6]; 8];
    let (a_chunks, _) = a[..kc * 8].as_chunks::<8>();
    let (b_chunks, _) = b[..kc * 6].as_chunks::<6>();
    for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
        let b0 = bp[0];
        let b1 = bp[1];
        let b2 = bp[2];
        let b3 = bp[3];
        let b4 = bp[4];
        let b5 = bp[5];
        for r in 0..8 {
            let ar = ap[r];
            acc[r][0] = ar.mul_add(b0, acc[r][0]);
            acc[r][1] = ar.mul_add(b1, acc[r][1]);
            acc[r][2] = ar.mul_add(b2, acc[r][2]);
            acc[r][3] = ar.mul_add(b3, acc[r][3]);
            acc[r][4] = ar.mul_add(b4, acc[r][4]);
            acc[r][5] = ar.mul_add(b5, acc[r][5]);
        }
    }
    for r in 0..mr_eff {
        let row = &mut c[r * c_rs..r * c_rs + nr_eff];
        for col in 0..nr_eff {
            row[col] += acc[r][col];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn micro_f64_neon_8x6(
    kc: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    c_rs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    assert!(a.len() >= kc * 8 && b.len() >= kc * 6);
    if mr_eff > 0 && nr_eff > 0 {
        assert!((mr_eff - 1) * c_rs + nr_eff <= c.len());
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
        let cp = c.as_mut_ptr();
        if mr_eff == 8 && nr_eff == 6 {
            for (r, row_vec) in rows.iter().enumerate() {
                let row = cp.add(r * c_rs);
                vst1q_f64(row, vaddq_f64(vld1q_f64(row), row_vec.0));
                vst1q_f64(row.add(2), vaddq_f64(vld1q_f64(row.add(2)), row_vec.1));
                vst1q_f64(row.add(4), vaddq_f64(vld1q_f64(row.add(4)), row_vec.2));
            }
        } else {
            let mut tmp = [0.0f64; 6];
            for (r, row_vec) in rows.iter().take(mr_eff).enumerate() {
                vst1q_f64(tmp.as_mut_ptr(), row_vec.0);
                vst1q_f64(tmp.as_mut_ptr().add(2), row_vec.1);
                vst1q_f64(tmp.as_mut_ptr().add(4), row_vec.2);
                let row = cp.add(r * c_rs);
                for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                    *row.add(col) += val;
                }
            }
        }
    }
}

#[inline(never)]
fn micro_i32_safe_8x8(
    kc: usize,
    a: &[i32],
    b: &[i32],
    c: &mut [i32],
    c_rs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    let mut acc = [[0i32; 8]; 8];
    let (a_chunks, _) = a[..kc * 8].as_chunks::<8>();
    let (b_chunks, _) = b[..kc * 8].as_chunks::<8>();
    for (ap, bp) in a_chunks.iter().zip(b_chunks.iter()) {
        for r in 0..8 {
            let ar = ap[r];
            for col in 0..8 {
                acc[r][col] = acc[r][col].wrapping_add(ar.wrapping_mul(bp[col]));
            }
        }
    }
    for r in 0..mr_eff {
        let row = &mut c[r * c_rs..r * c_rs + nr_eff];
        for col in 0..nr_eff {
            row[col] = row[col].wrapping_add(acc[r][col]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn micro_i32_neon_8x8(
    kc: usize,
    a: &[i32],
    b: &[i32],
    c: &mut [i32],
    c_rs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    assert!(a.len() >= kc * 8 && b.len() >= kc * 8);
    if mr_eff > 0 && nr_eff > 0 {
        assert!((mr_eff - 1) * c_rs + nr_eff <= c.len());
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
        let rows = [
            (c00, c01),
            (c10, c11),
            (c20, c21),
            (c30, c31),
            (c40, c41),
            (c50, c51),
            (c60, c61),
            (c70, c71),
        ];
        let cp = c.as_mut_ptr();
        if mr_eff == 8 && nr_eff == 8 {
            for (r, row_vec) in rows.iter().enumerate() {
                let row = cp.add(r * c_rs);
                vst1q_s32(row, vaddq_s32(vld1q_s32(row), row_vec.0));
                vst1q_s32(row.add(4), vaddq_s32(vld1q_s32(row.add(4)), row_vec.1));
            }
        } else {
            let mut tmp = [0i32; 8];
            for (r, row_vec) in rows.iter().take(mr_eff).enumerate() {
                vst1q_s32(tmp.as_mut_ptr(), row_vec.0);
                vst1q_s32(tmp.as_mut_ptr().add(4), row_vec.1);
                let row = cp.add(r * c_rs);
                for (col, &val) in tmp.iter().take(nr_eff).enumerate() {
                    *row.add(col) = (*row.add(col)).wrapping_add(val);
                }
            }
        }
    }
}

// Generic single-threaded BLIS driver parameterized by packing & microkernel
fn gemm_driver<T: Copy + Default, const MR: usize, const NR: usize>(
    m: usize,
    n: usize,
    k: usize,
    mc_max: usize,
    kc_max: usize,
    nc_max: usize,
    a: &[T],
    b: &[T],
    c: &mut [T],
    a_pack: &mut [T],
    b_pack: &mut [T],
    pack_a: PackFn<T>,
    pack_b: PackFn<T>,
    micro: MicroFn<T>,
) {
    let mut jc = 0;
    while jc < n {
        let nc = (n - jc).min(nc_max);
        let mut pc = 0;
        while pc < k {
            let kc = (k - pc).min(kc_max);
            pack_b(kc, nc, &b[pc * n + jc..], n, b_pack);

            let mut ic = 0;
            while ic < m {
                let mc = (m - ic).min(mc_max);
                pack_a(mc, kc, &a[ic * k + pc..], k, a_pack);

                let mut jr = 0;
                let mut b_idx = 0;
                while jr < nc {
                    let nr_eff = (nc - jr).min(NR);
                    let b_panel = &b_pack[b_idx..b_idx + kc * NR];
                    let mut ir = 0;
                    let mut a_idx = 0;
                    while ir < mc {
                        let mr_eff = (mc - ir).min(MR);
                        let a_panel = &a_pack[a_idx..a_idx + kc * MR];
                        let c_off = (ic + ir) * n + (jc + jr);
                        micro(kc, a_panel, b_panel, &mut c[c_off..], n, mr_eff, nr_eff);
                        ir += MR;
                        a_idx += kc * MR;
                    }
                    jr += NR;
                    b_idx += kc * NR;
                }
                ic += mc_max;
            }
            pc += kc_max;
        }
        jc += nc_max;
    }
}

// ============================================================================
// Candidate 3: Elementwise / Dot / Transpose (Safe vs Unsafe)
// ============================================================================

#[inline(never)]
fn dot_f32_safe(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (x, y) in ca.iter().zip(cb.iter()) {
        for i in 0..8 {
            s[i] = x[i].mul_add(y[i], s[i]);
        }
    }
    let mut sum = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
    for (&x, &y) in ra.iter().zip(rb.iter()) {
        sum = x.mul_add(y, sum);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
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

#[inline(never)]
fn add_f32_safe(a: &[f32], b: &[f32], out: &mut [f32]) {
    for ((o, &x), &y) in out.iter_mut().zip(a.iter()).zip(b.iter()) {
        *o = x + y;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn add_f32_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), out.len());
    let n = a.len();
    unsafe {
        let mut i = 0;
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let op = out.as_mut_ptr();
        while i + 16 <= n {
            vst1q_f32(
                op.add(i),
                vaddq_f32(vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i))),
            );
            vst1q_f32(
                op.add(i + 4),
                vaddq_f32(vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4))),
            );
            vst1q_f32(
                op.add(i + 8),
                vaddq_f32(vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8))),
            );
            vst1q_f32(
                op.add(i + 12),
                vaddq_f32(vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12))),
            );
            i += 16;
        }
        while i < n {
            *op.add(i) = *ap.add(i) + *bp.add(i);
            i += 1;
        }
    }
}

#[inline(never)]
fn transpose_f64_safe(rows: usize, cols: usize, src: &[f64], dst: &mut [f64]) {
    const B: usize = 32;
    let mut i0 = 0;
    while i0 < rows {
        let i_end = (i0 + B).min(rows);
        let mut j0 = 0;
        while j0 < cols {
            let j_end = (j0 + B).min(cols);
            for i in i0..i_end {
                let srow = &src[i * cols..i * cols + cols];
                for j in j0..j_end {
                    dst[j * rows + i] = srow[j];
                }
            }
            j0 += B;
        }
        i0 += B;
    }
}

#[inline(never)]
fn transpose_f64_unsafe(rows: usize, cols: usize, src: &[f64], dst: &mut [f64]) {
    const B: usize = 32;
    assert_eq!(src.len(), rows * cols);
    assert_eq!(dst.len(), rows * cols);
    unsafe {
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i0 = 0;
        while i0 < rows {
            let i_end = (i0 + B).min(rows);
            let mut j0 = 0;
            while j0 < cols {
                let j_end = (j0 + B).min(cols);
                for i in i0..i_end {
                    let srow = sp.add(i * cols);
                    for j in j0..j_end {
                        *dp.add(j * rows + i) = *srow.add(j);
                    }
                }
                j0 += B;
            }
            i0 += B;
        }
    }
}

// ============================================================================
// Candidate 4: Persistent Thread Pool (unsafe scoped) vs Safe std::thread::scope
// ============================================================================

struct PoolJob {
    func: *const (dyn Fn(usize) + Sync),
    num_tasks: usize,
    next_task: AtomicUsize,
    remaining_workers: AtomicUsize,
}
unsafe impl Send for PoolJob {}
unsafe impl Sync for PoolJob {}

struct PoolState {
    job: Option<PoolJob>,
    generation: usize,
    shutdown: bool,
}

struct ReusablePool {
    num_threads: usize,
    shared: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    handles: Vec<std::thread::JoinHandle<()>>,
    running: AtomicBool,
}

impl ReusablePool {
    fn new(num_threads: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(PoolState {
                job: None,
                generation: 0,
                shutdown: false,
            }),
            Condvar::new(),
            Condvar::new(),
        ));
        let mut handles = Vec::with_capacity(num_threads.saturating_sub(1));
        for _ in 0..num_threads.saturating_sub(1) {
            let sh = Arc::clone(&shared);
            handles.push(std::thread::spawn(move || {
                let mut seen_gen = 0usize;
                loop {
                    let (func_ptr, num_tasks, job_ptr) = {
                        let mut st = sh.0.lock().unwrap();
                        while !st.shutdown && st.generation == seen_gen {
                            st = sh.1.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.generation;
                        let job = st.job.as_ref().unwrap();
                        (job.func, job.num_tasks, std::ptr::from_ref(job))
                    };
                    // Execute tasks until exhausted
                    loop {
                        let task_id =
                            unsafe { (*job_ptr).next_task.fetch_add(1, Ordering::Relaxed) };
                        if task_id >= num_tasks {
                            break;
                        }
                        unsafe { (*func_ptr)(task_id) };
                    }
                    let prev =
                        unsafe { (*job_ptr).remaining_workers.fetch_sub(1, Ordering::AcqRel) };
                    if prev == 1 {
                        let _g = sh.0.lock().unwrap();
                        sh.2.notify_one();
                    }
                }
            }));
        }
        Self {
            num_threads,
            shared,
            handles,
            running: AtomicBool::new(false),
        }
    }

    fn parallel_for<F: Fn(usize) + Sync>(&self, num_tasks: usize, f: F) {
        if num_tasks <= 1 || self.num_threads <= 1 {
            for t in 0..num_tasks {
                f(t);
            }
            return;
        }
        // Prevent re-entrancy deadlock
        if self.running.swap(true, Ordering::AcqRel) {
            for t in 0..num_tasks {
                f(t);
            }
            return;
        }
        let workers = self.num_threads - 1;
        let trait_obj: &(dyn Fn(usize) + Sync) = &f;
        let func_ptr: *const (dyn Fn(usize) + Sync) = unsafe {
            std::mem::transmute::<&(dyn Fn(usize) + Sync), *const (dyn Fn(usize) + Sync)>(trait_obj)
        };

        let job_ptr = {
            let mut st = self.shared.0.lock().unwrap();
            st.generation += 1;
            st.job = Some(PoolJob {
                func: func_ptr,
                num_tasks,
                next_task: AtomicUsize::new(0),
                remaining_workers: AtomicUsize::new(workers),
            });
            let ptr = std::ptr::from_ref(st.job.as_ref().unwrap());
            self.shared.1.notify_all();
            ptr
        };

        // Main thread participates too!
        loop {
            let task_id = unsafe { (*job_ptr).next_task.fetch_add(1, Ordering::Relaxed) };
            if task_id >= num_tasks {
                break;
            }
            f(task_id);
        }

        // Wait for all workers before `f` can be dropped
        {
            let mut st = self.shared.0.lock().unwrap();
            while st
                .job
                .as_ref()
                .unwrap()
                .remaining_workers
                .load(Ordering::Acquire)
                > 0
            {
                st = self.shared.2.wait(st).unwrap();
            }
            st.job = None;
        }
        self.running.store(false, Ordering::Release);
    }
}

impl Drop for ReusablePool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.0.lock().unwrap();
            st.shutdown = true;
            self.shared.1.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

// Parallel GEMM using safe std::thread::scope + safe chunks_mut
fn gemm_parallel_scope_f32(
    n_threads: usize,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    let mc_max = 128;
    let kc_max = 256;
    let nc_max = 240;
    let rows_per_chunk = m.div_ceil(n_threads).div_ceil(8) * 8;
    std::thread::scope(|s| {
        for (idx, c_chunk) in c.chunks_mut(rows_per_chunk * n).enumerate() {
            let r0 = idx * rows_per_chunk;
            let rm = c_chunk.len() / n;
            let a_sub = &a[r0 * k..(r0 + rm) * k];
            s.spawn(move || {
                let mut ap = vec![0.0f32; mc_max * kc_max];
                let mut bp = vec![0.0f32; kc_max * nc_max];
                gemm_driver::<f32, 8, 12>(
                    rm,
                    n,
                    k,
                    mc_max,
                    kc_max,
                    nc_max,
                    a_sub,
                    b,
                    c_chunk,
                    &mut ap,
                    &mut bp,
                    pack_a_unsafe::<f32, 8>,
                    pack_b_unsafe::<f32, 12>,
                    #[cfg(target_arch = "aarch64")]
                    micro_f32_neon_8x12,
                    #[cfg(not(target_arch = "aarch64"))]
                    micro_f32_safe_8x12,
                );
            });
        }
    });
}

// Parallel GEMM using reusable thread pool + thread-local pack buffers
fn gemm_parallel_pool_f32(
    pool: &ReusablePool,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    use std::cell::RefCell;
    thread_local! {
        static PACK_BUFS: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
    }
    let mc_max = 128;
    let kc_max = 256;
    let nc_max = 240;
    let tile_m = if m <= 256 { 32 } else { 64 };
    let num_tiles = m.div_ceil(tile_m);
    let c_ptr = c.as_mut_ptr() as usize;
    pool.parallel_for(num_tiles, |t| {
        let r0 = t * tile_m;
        let rm = (m - r0).min(tile_m);
        let a_sub = &a[r0 * k..(r0 + rm) * k];
        let c_chunk =
            unsafe { std::slice::from_raw_parts_mut((c_ptr as *mut f32).add(r0 * n), rm * n) };
        PACK_BUFS.with(|bufs| {
            let mut bufs = bufs.borrow_mut();
            if bufs.0.len() < mc_max * kc_max {
                bufs.0.resize(mc_max * kc_max, 0.0);
            }
            if bufs.1.len() < kc_max * nc_max {
                bufs.1.resize(kc_max * nc_max, 0.0);
            }
            let (ap, bp) = &mut *bufs;
            gemm_driver::<f32, 8, 12>(
                rm,
                n,
                k,
                mc_max,
                kc_max,
                nc_max,
                a_sub,
                b,
                c_chunk,
                ap,
                bp,
                pack_a_unsafe::<f32, 8>,
                pack_b_unsafe::<f32, 12>,
                #[cfg(target_arch = "aarch64")]
                micro_f32_neon_8x12,
                #[cfg(not(target_arch = "aarch64"))]
                micro_f32_safe_8x12,
            );
        });
    });
}

fn main() {
    let n_cpus = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
    println!("=== Unsafe vs Safe Empirical Ablation Benchmark ===");
    println!("Available CPU parallelism: {n_cpus} threads\n");

    // ------------------------------------------------------------------------
    // 1. GEMM Micro-kernel + Packing (f32, f64, i32)
    // ------------------------------------------------------------------------
    println!("[1] GEMM 512x512 Single-Threaded: Safe Auto-Vec vs Unsafe NEON & Packing");
    {
        let n = 512usize;
        let flops = 2.0 * (n as f64).powi(3);
        let a: Vec<f32> = (0..n * n).map(|i| ((i % 17) as f32) * 0.1).collect();
        let b: Vec<f32> = (0..n * n).map(|i| ((i % 13) as f32) * 0.1).collect();
        let mut c1 = vec![0.0f32; n * n];
        let mut ap = vec![0.0f32; 128 * 256];
        let mut bp = vec![0.0f32; 256 * 240];

        bench("f32: Safe pack + Safe 8x12 microkernel", 5, flops, || {
            c1.fill(0.0);
            gemm_driver::<f32, 8, 12>(
                n,
                n,
                n,
                128,
                256,
                240,
                &a,
                &b,
                &mut c1,
                &mut ap,
                &mut bp,
                pack_a_safe::<f32, 8>,
                pack_b_safe::<f32, 12>,
                micro_f32_safe_8x12,
            );
            black_box(&c1);
        });

        #[cfg(target_arch = "aarch64")]
        {
            let mut c2 = vec![0.0f32; n * n];
            bench("f32: Safe pack + Unsafe NEON 8x12", 5, flops, || {
                c2.fill(0.0);
                gemm_driver::<f32, 8, 12>(
                    n,
                    n,
                    n,
                    128,
                    256,
                    240,
                    &a,
                    &b,
                    &mut c2,
                    &mut ap,
                    &mut bp,
                    pack_a_safe::<f32, 8>,
                    pack_b_safe::<f32, 12>,
                    micro_f32_neon_8x12,
                );
                black_box(&c2);
            });
            let max_diff = c1
                .iter()
                .zip(c2.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "f32 mismatch: {max_diff}");

            bench("f32: Unsafe pack + Unsafe NEON 8x12", 5, flops, || {
                c2.fill(0.0);
                gemm_driver::<f32, 8, 12>(
                    n,
                    n,
                    n,
                    128,
                    256,
                    240,
                    &a,
                    &b,
                    &mut c2,
                    &mut ap,
                    &mut bp,
                    pack_a_unsafe::<f32, 8>,
                    pack_b_unsafe::<f32, 12>,
                    micro_f32_neon_8x12,
                );
                black_box(&c2);
            });
        }
    }

    {
        let n = 512usize;
        let flops = 2.0 * (n as f64).powi(3);
        let a: Vec<f64> = (0..n * n).map(|i| ((i % 17) as f64) * 0.1).collect();
        let b: Vec<f64> = (0..n * n).map(|i| ((i % 13) as f64) * 0.1).collect();
        let mut c1 = vec![0.0f64; n * n];
        let mut ap = vec![0.0f64; 128 * 256];
        let mut bp = vec![0.0f64; 256 * 192];

        bench("f64: Safe pack + Safe 8x6 microkernel", 5, flops, || {
            c1.fill(0.0);
            gemm_driver::<f64, 8, 6>(
                n,
                n,
                n,
                128,
                256,
                192,
                &a,
                &b,
                &mut c1,
                &mut ap,
                &mut bp,
                pack_a_safe::<f64, 8>,
                pack_b_safe::<f64, 6>,
                micro_f64_safe_8x6,
            );
            black_box(&c1);
        });

        #[cfg(target_arch = "aarch64")]
        {
            let mut c2 = vec![0.0f64; n * n];
            bench("f64: Safe pack + Unsafe NEON 8x6", 5, flops, || {
                c2.fill(0.0);
                gemm_driver::<f64, 8, 6>(
                    n,
                    n,
                    n,
                    128,
                    256,
                    192,
                    &a,
                    &b,
                    &mut c2,
                    &mut ap,
                    &mut bp,
                    pack_a_safe::<f64, 8>,
                    pack_b_safe::<f64, 6>,
                    micro_f64_neon_8x6,
                );
                black_box(&c2);
            });
            let max_diff = c1
                .iter()
                .zip(c2.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            assert!(max_diff < 1e-9, "f64 mismatch: {max_diff}");

            bench("f64: Unsafe pack + Unsafe NEON 8x6", 5, flops, || {
                c2.fill(0.0);
                gemm_driver::<f64, 8, 6>(
                    n,
                    n,
                    n,
                    128,
                    256,
                    192,
                    &a,
                    &b,
                    &mut c2,
                    &mut ap,
                    &mut bp,
                    pack_a_unsafe::<f64, 8>,
                    pack_b_unsafe::<f64, 6>,
                    micro_f64_neon_8x6,
                );
                black_box(&c2);
            });
        }
    }

    {
        let n = 512usize;
        let flops = 2.0 * (n as f64).powi(3);
        let a: Vec<i32> = (0..n * n).map(|i| (i % 17) as i32).collect();
        let b: Vec<i32> = (0..n * n).map(|i| (i % 13) as i32).collect();
        let mut c1 = vec![0i32; n * n];
        let mut ap = vec![0i32; 128 * 256];
        let mut bp = vec![0i32; 256 * 256];

        bench("i32: Safe pack + Safe 8x8 microkernel", 5, flops, || {
            c1.fill(0);
            gemm_driver::<i32, 8, 8>(
                n,
                n,
                n,
                128,
                256,
                256,
                &a,
                &b,
                &mut c1,
                &mut ap,
                &mut bp,
                pack_a_safe::<i32, 8>,
                pack_b_safe::<i32, 8>,
                micro_i32_safe_8x8,
            );
            black_box(&c1);
        });

        #[cfg(target_arch = "aarch64")]
        {
            let mut c2 = vec![0i32; n * n];
            bench("i32: Safe pack + Unsafe NEON 8x8", 5, flops, || {
                c2.fill(0);
                gemm_driver::<i32, 8, 8>(
                    n,
                    n,
                    n,
                    128,
                    256,
                    256,
                    &a,
                    &b,
                    &mut c2,
                    &mut ap,
                    &mut bp,
                    pack_a_safe::<i32, 8>,
                    pack_b_safe::<i32, 8>,
                    micro_i32_neon_8x8,
                );
                black_box(&c2);
            });
            assert_eq!(c1, c2, "i32 mismatch");
        }
    }

    // ------------------------------------------------------------------------
    // 2. 64-byte AlignedBuf vs Vec
    // ------------------------------------------------------------------------
    println!(
        "\n[2] Storage Alignment: Safe Vec<T> vs Unsafe 64-byte AlignedBuf<T> (GEMM 1024x1024 f32)"
    );
    {
        let n = 1024usize;
        let flops = 2.0 * (n as f64).powi(3);
        let a_vec: Vec<f32> = (0..n * n).map(|i| ((i % 17) as f32) * 0.1).collect();
        let b_vec: Vec<f32> = (0..n * n).map(|i| ((i % 13) as f32) * 0.1).collect();
        let mut c_vec = vec![0.0f32; n * n];
        let mut ap_vec = vec![0.0f32; 128 * 256];
        let mut bp_vec = vec![0.0f32; 256 * 240];

        let mut a_aln = AlignedBuf::<f32>::zeroed(n * n);
        let mut b_aln = AlignedBuf::<f32>::zeroed(n * n);
        a_aln.as_mut_slice().copy_from_slice(&a_vec);
        b_aln.as_mut_slice().copy_from_slice(&b_vec);
        let mut c_aln = AlignedBuf::<f32>::zeroed(n * n);
        let mut ap_aln = AlignedBuf::<f32>::zeroed(128 * 256);
        let mut bp_aln = AlignedBuf::<f32>::zeroed(256 * 240);

        #[cfg(target_arch = "aarch64")]
        let micro = micro_f32_neon_8x12;
        #[cfg(not(target_arch = "aarch64"))]
        let micro = micro_f32_safe_8x12;

        bench("Vec<f32> (safe standard allocation)", 3, flops, || {
            c_vec.fill(0.0);
            gemm_driver::<f32, 8, 12>(
                n,
                n,
                n,
                128,
                256,
                240,
                &a_vec,
                &b_vec,
                &mut c_vec,
                &mut ap_vec,
                &mut bp_vec,
                pack_a_safe::<f32, 8>,
                pack_b_safe::<f32, 12>,
                micro,
            );
            black_box(&c_vec);
        });

        bench("AlignedBuf<f32> (unsafe 64-byte alloc)", 3, flops, || {
            c_aln.as_mut_slice().fill(0.0);
            gemm_driver::<f32, 8, 12>(
                n,
                n,
                n,
                128,
                256,
                240,
                a_aln.as_slice(),
                b_aln.as_slice(),
                c_aln.as_mut_slice(),
                ap_aln.as_mut_slice(),
                bp_aln.as_mut_slice(),
                pack_a_safe::<f32, 8>,
                pack_b_safe::<f32, 12>,
                micro,
            );
            black_box(c_aln.as_slice());
        });
    }

    // ------------------------------------------------------------------------
    // 3. Elementwise, Dot, Transpose (Safe vs Unsafe)
    // ------------------------------------------------------------------------
    println!("\n[3] Elementwise, Dot (4M f32) & Transpose (1024x1024 f64): Safe vs Unsafe");
    {
        let len = 4_000_000usize;
        let a: Vec<f32> = (0..len).map(|i| (i % 100) as f32 * 0.01).collect();
        let b: Vec<f32> = (0..len).map(|i| (i % 97) as f32 * 0.01).collect();
        let mut out = vec![0.0f32; len];

        let mut r1 = 0.0f32;
        bench(
            "dot_f32 (4M): Safe 8-way unrolled",
            10,
            (2 * len) as f64,
            || {
                r1 = black_box(dot_f32_safe(black_box(&a), black_box(&b)));
            },
        );
        black_box(r1);
        #[cfg(target_arch = "aarch64")]
        {
            let mut r2 = 0.0f32;
            bench(
                "dot_f32 (4M): Unsafe NEON 16-wide",
                10,
                (2 * len) as f64,
                || {
                    r2 = black_box(dot_f32_neon(black_box(&a), black_box(&b)));
                },
            );
            assert!(
                (r1 - r2).abs() / r1.abs() < 1e-4,
                "dot mismatch: {r1} vs {r2}"
            );
        }

        bench("add_f32 (4M): Safe iterator", 10, len as f64, || {
            add_f32_safe(&a, &b, &mut out);
            black_box(&out);
        });
        #[cfg(target_arch = "aarch64")]
        bench("add_f32 (4M): Unsafe NEON", 10, len as f64, || {
            add_f32_neon(&a, &b, &mut out);
            black_box(&out);
        });

        let tn = 1024usize;
        let src: Vec<f64> = (0..tn * tn).map(|i| i as f64).collect();
        let mut dst1 = vec![0.0f64; tn * tn];
        let mut dst2 = vec![0.0f64; tn * tn];
        bench("transpose_f64 (1024x1024): Safe blocked", 10, 0.0, || {
            transpose_f64_safe(tn, tn, &src, &mut dst1);
            black_box(&dst1);
        });
        bench("transpose_f64 (1024x1024): Unsafe ptr", 10, 0.0, || {
            transpose_f64_unsafe(tn, tn, &src, &mut dst2);
            black_box(&dst2);
        });
        assert_eq!(dst1, dst2);
    }

    // ------------------------------------------------------------------------
    // 4. Parallelism: Safe std::thread::scope vs Unsafe Reusable Thread Pool
    // ------------------------------------------------------------------------
    println!("\n[4] Multithreading: Safe std::thread::scope vs Unsafe ReusablePool (GEMM f32)");
    {
        let pool = ReusablePool::new(n_cpus);
        for &n in &[128usize, 256, 512, 1024] {
            let flops = 2.0 * (n as f64).powi(3);
            let a: Vec<f32> = (0..n * n).map(|i| ((i % 17) as f32) * 0.1).collect();
            let b: Vec<f32> = (0..n * n).map(|i| ((i % 13) as f32) * 0.1).collect();
            let mut c1 = vec![0.0f32; n * n];
            let mut c2 = vec![0.0f32; n * n];

            let iters = if n <= 256 {
                20
            } else if n <= 512 {
                10
            } else {
                5
            };
            println!("  -- Size {n}x{n} --");
            bench(
                &format!("{n}x{n}: Safe std::thread::scope"),
                iters,
                flops,
                || {
                    c1.fill(0.0);
                    gemm_parallel_scope_f32(n_cpus, n, n, n, &a, &b, &mut c1);
                    black_box(&c1);
                },
            );
            bench(
                &format!("{n}x{n}: Unsafe ReusablePool"),
                iters,
                flops,
                || {
                    c2.fill(0.0);
                    gemm_parallel_pool_f32(&pool, n, n, n, &a, &b, &mut c2);
                    black_box(&c2);
                },
            );
            let max_diff = c1
                .iter()
                .zip(c2.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "parallel mismatch: {max_diff}");
        }
    }
}

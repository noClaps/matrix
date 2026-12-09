//! Apple Silicon AMX (Apple Matrix Coprocessor) micro-kernels, NEON panel packers,
//! and zero-pack-B direct GEMM engine for `f32` (`32×32`) and `f64` (`16×32`) on
//! `aarch64-apple-darwin`.
//!
//! Uses zero external dependencies: AMX instructions are emitted directly via inline
//! `AArch64` `asm!` and guarded by an RAII [`AmxGuard`] that guarantees `AMX_CLR` runs
//! even on unwind.

#![allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::float_cmp
)]

use std::arch::aarch64::{
    vld1q_f32, vld1q_f64, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1q_f32, vst1q_f64,
    vtrn1q_f32, vtrn1q_f64, vtrn2q_f32, vtrn2q_f64, vzip1q_f64, vzip2q_f64,
};
use std::arch::asm;
use std::cell::Cell;

use crate::traits::assert_packed_len;

/// Mask for the 56-bit virtual address field in AMX memory operands.
const PTR_MASK: u64 = (1u64 << 56) - 1;

thread_local! {
    static AMX_ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// RAII guard that enables AMX state on entry (`AMX_SET`) and clears it on drop (`AMX_CLR`)
/// only when not already inside an outer [`with_amx_ctx`] scope on the current thread.
struct AmxGuard {
    owned: bool,
}

impl AmxGuard {
    #[inline(always)]
    unsafe fn enter() -> Self {
        let already = AMX_ACTIVE.with(|c| {
            if c.get() {
                true
            } else {
                c.set(true);
                false
            }
        });
        if !already {
            // SAFETY: Caller is on `aarch64-apple-darwin` where EL0 AMX is supported.
            unsafe {
                asm!(
                    "nop",
                    "nop",
                    "nop",
                    ".word 0x00201220", // AMX_SET
                    options(nostack, preserves_flags)
                );
            }
        }
        Self { owned: !already }
    }
}

impl Drop for AmxGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: Pairs with `AmxGuard::enter`.
            unsafe {
                asm!(
                    "nop",
                    "nop",
                    "nop",
                    ".word 0x00201221", // AMX_CLR
                    options(nostack, preserves_flags)
                );
            }
            AMX_ACTIVE.with(|c| c.set(false));
        }
    }
}

/// Runs `f` with AMX enabled once for the entire scope (amortizing `AMX_SET`/`AMX_CLR`
/// across all micro-kernel invocations in a thread's tile loop).
#[inline]
pub(crate) fn with_amx_ctx<R, F: FnOnce() -> R>(f: F) -> R {
    // SAFETY: `src/amx.rs` is compiled only on `aarch64-apple-darwin`.
    let _guard = unsafe { AmxGuard::enter() };
    f()
}

#[inline(always)]
unsafe fn amx_ldx(operand: u64) {
    unsafe {
        asm!(".word 0x00201000", in("x0") operand, options(nostack, preserves_flags));
    }
}

#[inline(always)]
unsafe fn amx_ldy(operand: u64) {
    unsafe {
        asm!(".word 0x00201020", in("x0") operand, options(nostack, preserves_flags));
    }
}

#[inline(always)]
unsafe fn amx_ldz(operand: u64) {
    unsafe {
        asm!(".word 0x00201080", in("x0") operand, options(nostack, preserves_flags));
    }
}

#[inline(always)]
unsafe fn amx_stz(operand: u64) {
    unsafe {
        asm!(".word 0x002010a0", in("x0") operand, options(nostack, preserves_flags));
    }
}

#[inline(always)]
unsafe fn amx_fma32(operand: u64) {
    unsafe {
        asm!(".word 0x00201180", in("x0") operand, options(nostack, preserves_flags));
    }
}

#[inline(always)]
unsafe fn amx_fma64(operand: u64) {
    unsafe {
        asm!(".word 0x00201140", in("x0") operand, options(nostack, preserves_flags));
    }
}

#[inline(always)]
const fn fma_op(y_off_bytes: u64, x_off_bytes: u64, z_row: u64, z_skip: bool) -> u64 {
    y_off_bytes | (x_off_bytes << 10) | (z_row << 20) | if z_skip { 1u64 << 27 } else { 0 }
}

/// 4×4 `f32` NEON transpose helper: loads 4 elements from `r0..r3` at offset `p`
/// and writes them as 4 columns at `dst[0..4]`, `dst[stride..stride+4]`, etc.
#[inline(always)]
unsafe fn transpose_4x4_f32_to_strided(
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

        let c0 = vreinterpretq_f32_f64(vzip1q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let c1 = vreinterpretq_f32_f64(vzip1q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));
        let c2 = vreinterpretq_f32_f64(vzip2q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let c3 = vreinterpretq_f32_f64(vzip2q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));

        vst1q_f32(dst, c0);
        vst1q_f32(dst.add(dst_stride), c1);
        vst1q_f32(dst.add(2 * dst_stride), c2);
        vst1q_f32(dst.add(3 * dst_stride), c3);
    }
}

/// Packs 32 rows × `kc` columns of `f32` into `kc` contiguous columns of height 32.
/// L1-blocks `p` in chunks of 32 columns (4 KiB of destination cache lines) and processes 4 rows
/// at a time so both source streams (4 rows) and destination cache lines (32 lines) stay L1d-hot.
#[inline]
pub(crate) fn pack_32_f32(rows: &[&[f32]], kc: usize, dst: &mut [f32]) {
    assert!(rows.len() == 32 && dst.len() >= kc * 32);
    for r in rows {
        assert!(r.len() >= kc);
    }
    let dst_ptr = dst.as_mut_ptr();
    let mut p_blk = 0;
    while p_blk + 32 <= kc {
        for g in 0..8 {
            let r = g * 4;
            let r0 = rows[r].as_ptr();
            let r1 = rows[r + 1].as_ptr();
            let r2 = rows[r + 2].as_ptr();
            let r3 = rows[r + 3].as_ptr();
            let mut p = p_blk;
            while p < p_blk + 32 {
                // SAFETY: All 4 row slices have length >= kc >= p + 4, and dst has >= kc * 32 elements.
                unsafe {
                    transpose_4x4_f32_to_strided(
                        r0.add(p),
                        r1.add(p),
                        r2.add(p),
                        r3.add(p),
                        dst_ptr.add(p * 32 + r),
                        32,
                    );
                }
                p += 4;
            }
        }
        p_blk += 32;
    }
    if p_blk < kc {
        for g in 0..8 {
            let r = g * 4;
            let r0 = rows[r].as_ptr();
            let r1 = rows[r + 1].as_ptr();
            let r2 = rows[r + 2].as_ptr();
            let r3 = rows[r + 3].as_ptr();
            let mut p = p_blk;
            while p + 4 <= kc {
                // SAFETY: All 4 row slices have length >= kc >= p + 4, and dst has >= kc * 32 elements.
                unsafe {
                    transpose_4x4_f32_to_strided(
                        r0.add(p),
                        r1.add(p),
                        r2.add(p),
                        r3.add(p),
                        dst_ptr.add(p * 32 + r),
                        32,
                    );
                }
                p += 4;
            }
            while p < kc {
                dst[p * 32 + r] = rows[r][p];
                dst[p * 32 + r + 1] = rows[r + 1][p];
                dst[p * 32 + r + 2] = rows[r + 2][p];
                dst[p * 32 + r + 3] = rows[r + 3][p];
                p += 1;
            }
        }
    }
}

/// Packs `N` rows (multiple of 2) × `kc` columns of `f64` into `kc` contiguous columns of height `N`.
/// L1-blocks `p` in chunks of 16 columns so both source streams and destination cache lines stay L1d-hot.
#[inline]
pub(crate) fn pack_f64_panel<const N: usize>(rows: &[&[f64]], kc: usize, dst: &mut [f64]) {
    assert!(rows.len() == N && dst.len() >= kc * N);
    for r in rows {
        assert!(r.len() >= kc);
    }
    let dst_ptr = dst.as_mut_ptr();
    let mut p_blk = 0;
    while p_blk + 16 <= kc {
        let mut r = 0;
        while r + 2 <= N {
            let r0 = rows[r].as_ptr();
            let r1 = rows[r + 1].as_ptr();
            let mut p = p_blk;
            while p < p_blk + 16 {
                // SAFETY: Both row slices have length >= kc >= p + 4, and dst has >= kc * N elements.
                unsafe {
                    let v0a = vld1q_f64(r0.add(p));
                    let v1a = vld1q_f64(r1.add(p));
                    let v0b = vld1q_f64(r0.add(p + 2));
                    let v1b = vld1q_f64(r1.add(p + 2));
                    vst1q_f64(dst_ptr.add(p * N + r), vtrn1q_f64(v0a, v1a));
                    vst1q_f64(dst_ptr.add((p + 1) * N + r), vtrn2q_f64(v0a, v1a));
                    vst1q_f64(dst_ptr.add((p + 2) * N + r), vtrn1q_f64(v0b, v1b));
                    vst1q_f64(dst_ptr.add((p + 3) * N + r), vtrn2q_f64(v0b, v1b));
                }
                p += 4;
            }
            r += 2;
        }
        p_blk += 16;
    }
    if p_blk < kc {
        let mut r = 0;
        while r + 2 <= N {
            let r0 = rows[r].as_ptr();
            let r1 = rows[r + 1].as_ptr();
            let mut p = p_blk;
            while p + 2 <= kc {
                // SAFETY: Both row slices have length >= kc >= p + 2, and dst has >= kc * N elements.
                unsafe {
                    let v0 = vld1q_f64(r0.add(p));
                    let v1 = vld1q_f64(r1.add(p));
                    vst1q_f64(dst_ptr.add(p * N + r), vtrn1q_f64(v0, v1));
                    vst1q_f64(dst_ptr.add((p + 1) * N + r), vtrn2q_f64(v0, v1));
                }
                p += 2;
            }
            while p < kc {
                dst[p * N + r] = rows[r][p];
                dst[p * N + r + 1] = rows[r + 1][p];
                p += 1;
            }
            r += 2;
        }
    }
}

#[cold]
#[inline(never)]
unsafe fn epilogue_f32_general(
    alpha: f32,
    beta: f32,
    c: *mut f32,
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    #[repr(align(64))]
    struct Aligned32([f32; 32 * 32]);
    let mut tmp = Aligned32([0.0; 32 * 32]);
    let tp = tmp.0.as_mut_ptr();
    unsafe {
        for i in 0..16usize {
            let r_top = tp.add(i * 32);
            let r_bot = tp.add((i + 16) * 32);
            let base = (i as u64) * 4;
            amx_stz((1u64 << 62) | (base << 56) | ((r_top as u64) & PTR_MASK));
            amx_stz((1u64 << 62) | ((base + 2) << 56) | ((r_bot as u64) & PTR_MASK));
        }
        if c_cs == 1 {
            if beta == 0.0 {
                if alpha == 1.0 {
                    for r in 0..mr_eff {
                        std::ptr::copy_nonoverlapping(tp.add(r * 32), c.add(r * c_rs), nr_eff);
                    }
                } else {
                    for r in 0..mr_eff {
                        let src = tp.add(r * 32);
                        let dst = c.add(r * c_rs);
                        for j in 0..nr_eff {
                            *dst.add(j) = alpha * *src.add(j);
                        }
                    }
                }
            } else if beta == 1.0 {
                for r in 0..mr_eff {
                    let src = tp.add(r * 32);
                    let dst = c.add(r * c_rs);
                    for j in 0..nr_eff {
                        *dst.add(j) = alpha.mul_add(*src.add(j), *dst.add(j));
                    }
                }
            } else {
                for r in 0..mr_eff {
                    let src = tp.add(r * 32);
                    let dst = c.add(r * c_rs);
                    for j in 0..nr_eff {
                        *dst.add(j) = alpha.mul_add(*src.add(j), beta * *dst.add(j));
                    }
                }
            }
        } else {
            for r in 0..mr_eff {
                let src = tp.add(r * 32);
                for j in 0..nr_eff {
                    let cell = c.add(r * c_rs + j * c_cs);
                    let val = alpha * *src.add(j);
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

#[cold]
#[inline(never)]
unsafe fn epilogue_f64_general(
    alpha: f64,
    beta: f64,
    c: *mut f64,
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    #[repr(align(64))]
    struct Aligned64([f64; 16 * 32]);
    let mut tmp = Aligned64([0.0; 16 * 32]);
    let tp = tmp.0.as_mut_ptr();
    unsafe {
        for i in 0..8usize {
            let r_top = tp.add(i * 32);
            let r_bot = tp.add((i + 8) * 32);
            let base = (i as u64) * 8;
            amx_stz((1u64 << 62) | (base << 56) | ((r_top as u64) & PTR_MASK));
            amx_stz((1u64 << 62) | ((base + 2) << 56) | ((r_top.add(16) as u64) & PTR_MASK));
            amx_stz((1u64 << 62) | ((base + 4) << 56) | ((r_bot as u64) & PTR_MASK));
            amx_stz((1u64 << 62) | ((base + 6) << 56) | ((r_bot.add(16) as u64) & PTR_MASK));
        }
        if c_cs == 1 {
            if beta == 0.0 {
                if alpha == 1.0 {
                    for r in 0..mr_eff {
                        std::ptr::copy_nonoverlapping(tp.add(r * 32), c.add(r * c_rs), nr_eff);
                    }
                } else {
                    for r in 0..mr_eff {
                        let src = tp.add(r * 32);
                        let dst = c.add(r * c_rs);
                        for j in 0..nr_eff {
                            *dst.add(j) = alpha * *src.add(j);
                        }
                    }
                }
            } else if beta == 1.0 {
                for r in 0..mr_eff {
                    let src = tp.add(r * 32);
                    let dst = c.add(r * c_rs);
                    for j in 0..nr_eff {
                        *dst.add(j) = alpha.mul_add(*src.add(j), *dst.add(j));
                    }
                }
            } else {
                for r in 0..mr_eff {
                    let src = tp.add(r * 32);
                    let dst = c.add(r * c_rs);
                    for j in 0..nr_eff {
                        *dst.add(j) = alpha.mul_add(*src.add(j), beta * *dst.add(j));
                    }
                }
            }
        } else {
            for r in 0..mr_eff {
                let src = tp.add(r * 32);
                for j in 0..nr_eff {
                    let cell = c.add(r * c_rs + j * c_cs);
                    let val = alpha * *src.add(j);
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

/// `32×32` Apple AMX `f32` GEMM micro-kernel accepting an arbitrary row stride `b_rs`
/// for row-contiguous `B` (so row-major `B` needs zero packing when `nr_eff == 32`).
#[allow(clippy::too_many_lines)]
pub(crate) unsafe fn micro_f32_32x32_strided_b(
    kc: usize,
    alpha: f32,
    a_ptr: *const f32,
    b_ptr: *const f32,
    b_rs: usize,
    beta: f32,
    c: *mut f32,
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    if kc == 0 || mr_eff == 0 || nr_eff == 0 {
        return;
    }

    let _amx = unsafe { AmxGuard::enter() };

    let full_row_major = mr_eff == 32 && nr_eff == 32 && c_cs == 1;
    let direct_overwrite = full_row_major && alpha == 1.0 && beta == 0.0;
    let direct_accum = full_row_major && alpha == 1.0 && beta == 1.0;
    let b_stride_bytes = (b_rs * std::mem::size_of::<f32>()) as u64;

    unsafe {
        if direct_accum {
            for i in 0..16usize {
                let r_top = c.add(i * c_rs);
                let r_bot = c.add((i + 16) * c_rs);
                let base = (i as u64) * 4;
                amx_ldz((1u64 << 62) | (base << 56) | ((r_top as u64) & PTR_MASK));
                amx_ldz((1u64 << 62) | ((base + 2) << 56) | ((r_bot as u64) & PTR_MASK));
            }
        }

        let mut ap = a_ptr;
        let mut bp = b_ptr;
        let mut rem = kc;

        // First k-step
        {
            amx_ldy((1u64 << 62) | ((ap as u64) & PTR_MASK));
            amx_ldx((1u64 << 62) | ((bp as u64) & PTR_MASK));
            let skip = !direct_accum;
            amx_fma32(fma_op(0, 0, 0, skip));
            amx_fma32(fma_op(0, 64, 1, skip));
            amx_fma32(fma_op(64, 0, 2, skip));
            amx_fma32(fma_op(64, 64, 3, skip));
            ap = ap.add(32);
            bp = bp.add(b_rs);
            rem -= 1;
        }

        // Main k-loop: 4x unrolled quad-buffered across all Y0..Y7 and X0..X7 registers
        let quads = rem / 4;
        if quads > 0 {
            const F00: u64 = fma_op(0, 0, 0, false);
            const F01: u64 = fma_op(0, 64, 1, false);
            const F02: u64 = fma_op(64, 0, 2, false);
            const F03: u64 = fma_op(64, 64, 3, false);
            const F10: u64 = fma_op(128, 128, 0, false);
            const F11: u64 = fma_op(128, 192, 1, false);
            const F12: u64 = fma_op(192, 128, 2, false);
            const F13: u64 = fma_op(192, 192, 3, false);
            const F20: u64 = fma_op(256, 256, 0, false);
            const F21: u64 = fma_op(256, 320, 1, false);
            const F22: u64 = fma_op(320, 256, 2, false);
            const F23: u64 = fma_op(320, 320, 3, false);
            const F30: u64 = fma_op(384, 384, 0, false);
            const F31: u64 = fma_op(384, 448, 1, false);
            const F32: u64 = fma_op(448, 384, 2, false);
            const F33: u64 = fma_op(448, 448, 3, false);
            const PAIR0: u64 = 1u64 << 62;
            const PAIR2: u64 = (1u64 << 62) | (2u64 << 56);
            const PAIR4: u64 = (1u64 << 62) | (4u64 << 56);
            const PAIR6: u64 = (1u64 << 62) | (6u64 << 56);

            asm!(
                "1:",
                "orr x0, {ap}, {pair0}",
                "orr x1, {bp}, {pair0}",
                ".word 0x00201020", // ldy Y0..Y1
                ".word 0x00201001", // ldx X0..X1
                "add {ap}, {ap}, #128",
                "add {bp}, {bp}, {b_stride}",
                "orr x0, {ap}, {pair2}",
                "orr x1, {bp}, {pair2}",
                ".word 0x00201020", // ldy Y2..Y3
                ".word 0x00201001", // ldx X2..X3
                "add {ap}, {ap}, #128",
                "add {bp}, {bp}, {b_stride}",
                ".word 0x00201182", // fma32 step 0
                ".word 0x00201183",
                ".word 0x00201184",
                ".word 0x00201185",
                "orr x0, {ap}, {pair4}",
                "orr x1, {bp}, {pair4}",
                ".word 0x00201020", // ldy Y4..Y5
                ".word 0x00201001", // ldx X4..X5
                "add {ap}, {ap}, #128",
                "add {bp}, {bp}, {b_stride}",
                ".word 0x00201186", // fma32 step 1
                ".word 0x00201187",
                ".word 0x00201188",
                ".word 0x00201189",
                "orr x0, {ap}, {pair6}",
                "orr x1, {bp}, {pair6}",
                ".word 0x00201020", // ldy Y6..Y7
                ".word 0x00201001", // ldx X6..X7
                "add {ap}, {ap}, #128",
                "add {bp}, {bp}, {b_stride}",
                ".word 0x0020118a", // fma32 step 2
                ".word 0x0020118b",
                ".word 0x0020118c",
                ".word 0x0020118d",
                ".word 0x0020118e", // fma32 step 3
                ".word 0x0020118f",
                ".word 0x00201190",
                ".word 0x00201191",
                "subs {cnt}, {cnt}, #1",
                "b.ne 1b",
                ap = inout(reg) ap,
                bp = inout(reg) bp,
                cnt = inout(reg) quads => _,
                b_stride = in(reg) b_stride_bytes,
                pair0 = in(reg) PAIR0,
                pair2 = in(reg) PAIR2,
                pair4 = in(reg) PAIR4,
                pair6 = in(reg) PAIR6,
                out("x0") _,
                out("x1") _,
                in("x2") F00,
                in("x3") F01,
                in("x4") F02,
                in("x5") F03,
                in("x6") F10,
                in("x7") F11,
                in("x8") F12,
                in("x9") F13,
                in("x10") F20,
                in("x11") F21,
                in("x12") F22,
                in("x13") F23,
                in("x14") F30,
                in("x15") F31,
                in("x16") F32,
                in("x17") F33,
                options(nostack)
            );
            rem -= quads * 4;
        }

        while rem != 0 {
            amx_ldy((1u64 << 62) | ((ap as u64) & PTR_MASK));
            amx_ldx((1u64 << 62) | ((bp as u64) & PTR_MASK));
            amx_fma32(fma_op(0, 0, 0, false));
            amx_fma32(fma_op(0, 64, 1, false));
            amx_fma32(fma_op(64, 0, 2, false));
            amx_fma32(fma_op(64, 64, 3, false));
            ap = ap.add(32);
            bp = bp.add(b_rs);
            rem -= 1;
        }

        // Epilogue
        if direct_overwrite || direct_accum {
            for i in 0..16usize {
                let r_top = c.add(i * c_rs);
                let r_bot = c.add((i + 16) * c_rs);
                let base = (i as u64) * 4;
                amx_stz((1u64 << 62) | (base << 56) | ((r_top as u64) & PTR_MASK));
                amx_stz((1u64 << 62) | ((base + 2) << 56) | ((r_bot as u64) & PTR_MASK));
            }
        } else {
            epilogue_f32_general(alpha, beta, c, c_rs, c_cs, mr_eff, nr_eff);
        }
    }
}

/// `32×32` Apple AMX `f32` GEMM micro-kernel for packed `A` and packed `B`.
#[inline]
pub(crate) unsafe fn micro_f32_32x32(
    kc: usize,
    alpha: f32,
    a_packed: &[f32],
    b_packed: &[f32],
    beta: f32,
    c: *mut f32,
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    assert!(mr_eff <= 32 && nr_eff <= 32);
    assert_packed_len(a_packed.len(), kc, 32);
    assert_packed_len(b_packed.len(), kc, 32);
    unsafe {
        micro_f32_32x32_strided_b(
            kc,
            alpha,
            a_packed.as_ptr(),
            b_packed.as_ptr(),
            32,
            beta,
            c,
            c_rs,
            c_cs,
            mr_eff,
            nr_eff,
        );
    }
}

/// `16×32` Apple AMX `f64` GEMM micro-kernel accepting an arbitrary row stride `b_rs`
/// for row-contiguous `B`.
#[allow(clippy::too_many_lines)]
pub(crate) unsafe fn micro_f64_16x32_strided_b(
    kc: usize,
    alpha: f64,
    a_ptr: *const f64,
    b_ptr: *const f64,
    b_rs: usize,
    beta: f64,
    c: *mut f64,
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    if kc == 0 || mr_eff == 0 || nr_eff == 0 {
        return;
    }

    let _amx = unsafe { AmxGuard::enter() };

    let full_row_major = mr_eff == 16 && nr_eff == 32 && c_cs == 1;
    let direct_overwrite = full_row_major && alpha == 1.0 && beta == 0.0;
    let direct_accum = full_row_major && alpha == 1.0 && beta == 1.0;
    let b_stride_bytes = (b_rs * std::mem::size_of::<f64>()) as u64;

    unsafe {
        if direct_accum {
            for i in 0..8usize {
                let r_top = c.add(i * c_rs);
                let r_bot = c.add((i + 8) * c_rs);
                let base = (i as u64) * 8;
                amx_ldz((1u64 << 62) | (base << 56) | ((r_top as u64) & PTR_MASK));
                amx_ldz((1u64 << 62) | ((base + 2) << 56) | ((r_top.add(16) as u64) & PTR_MASK));
                amx_ldz((1u64 << 62) | ((base + 4) << 56) | ((r_bot as u64) & PTR_MASK));
                amx_ldz((1u64 << 62) | ((base + 6) << 56) | ((r_bot.add(16) as u64) & PTR_MASK));
            }
        }

        let mut ap = a_ptr;
        let mut bp = b_ptr;
        let mut rem = kc;

        // First k-step
        {
            amx_ldy((1u64 << 62) | ((ap as u64) & PTR_MASK));
            amx_ldx((1u64 << 62) | ((bp as u64) & PTR_MASK));
            amx_ldx((1u64 << 62) | (2u64 << 56) | ((bp.add(16) as u64) & PTR_MASK));
            let skip = !direct_accum;
            amx_fma64(fma_op(0, 0, 0, skip));
            amx_fma64(fma_op(0, 64, 1, skip));
            amx_fma64(fma_op(0, 128, 2, skip));
            amx_fma64(fma_op(0, 192, 3, skip));
            amx_fma64(fma_op(64, 0, 4, skip));
            amx_fma64(fma_op(64, 64, 5, skip));
            amx_fma64(fma_op(64, 128, 6, skip));
            amx_fma64(fma_op(64, 192, 7, skip));
            ap = ap.add(16);
            bp = bp.add(b_rs);
            rem -= 1;
        }

        // Main k-loop: 2x unrolled double-buffered across Y0..Y3 and X0..X7
        let pairs = rem / 2;
        if pairs > 0 {
            const F00: u64 = fma_op(0, 0, 0, false);
            const F01: u64 = fma_op(0, 64, 1, false);
            const F02: u64 = fma_op(0, 128, 2, false);
            const F03: u64 = fma_op(0, 192, 3, false);
            const F04: u64 = fma_op(64, 0, 4, false);
            const F05: u64 = fma_op(64, 64, 5, false);
            const F06: u64 = fma_op(64, 128, 6, false);
            const F07: u64 = fma_op(64, 192, 7, false);
            const F10: u64 = fma_op(128, 256, 0, false);
            const F11: u64 = fma_op(128, 320, 1, false);
            const F12: u64 = fma_op(128, 384, 2, false);
            const F13: u64 = fma_op(128, 448, 3, false);
            const F14: u64 = fma_op(192, 256, 4, false);
            const F15: u64 = fma_op(192, 320, 5, false);
            const F16: u64 = fma_op(192, 384, 6, false);
            const F17: u64 = fma_op(192, 448, 7, false);
            const PAIR0: u64 = 1u64 << 62;
            const PAIR2: u64 = (1u64 << 62) | (2u64 << 56);
            const PAIR4: u64 = (1u64 << 62) | (4u64 << 56);
            const PAIR6: u64 = (1u64 << 62) | (6u64 << 56);

            asm!(
                "1:",
                "orr x0, {ap}, {pair0}",
                "orr x1, {bp}, {pair0}",
                ".word 0x00201020", // ldy x0 (Y0, Y1)
                ".word 0x00201001", // ldx x1 (X0, X1)
                "add x1, {bp}, #128",
                "orr x1, x1, {pair2}",
                ".word 0x00201001", // ldx x1 (X2, X3)
                "add {ap}, {ap}, #128",
                "add {bp}, {bp}, {b_stride}",
                ".word 0x00201142", // fma64 x2
                ".word 0x00201143", // fma64 x3
                ".word 0x00201144", // fma64 x4
                ".word 0x00201145", // fma64 x5
                "orr x0, {ap}, {pair2}",
                "orr x1, {bp}, {pair4}",
                ".word 0x00201020", // ldy x0 (Y2, Y3)
                ".word 0x00201001", // ldx x1 (X4, X5)
                "add x1, {bp}, #128",
                "orr x1, x1, {pair6}",
                ".word 0x00201001", // ldx x1 (X6, X7)
                "add {ap}, {ap}, #128",
                "add {bp}, {bp}, {b_stride}",
                ".word 0x00201146", // fma64 x6
                ".word 0x00201147", // fma64 x7
                ".word 0x00201148", // fma64 x8
                ".word 0x00201149", // fma64 x9
                ".word 0x0020114a", // fma64 x10
                ".word 0x0020114b", // fma64 x11
                ".word 0x0020114c", // fma64 x12
                ".word 0x0020114d", // fma64 x13
                ".word 0x0020114e", // fma64 x14
                ".word 0x0020114f", // fma64 x15
                ".word 0x00201150", // fma64 x16
                ".word 0x00201151", // fma64 x17
                "subs {cnt}, {cnt}, #1",
                "b.ne 1b",
                ap = inout(reg) ap,
                bp = inout(reg) bp,
                cnt = inout(reg) pairs => _,
                b_stride = in(reg) b_stride_bytes,
                pair0 = in(reg) PAIR0,
                pair2 = in(reg) PAIR2,
                pair4 = in(reg) PAIR4,
                pair6 = in(reg) PAIR6,
                out("x0") _,
                out("x1") _,
                in("x2") F00,
                in("x3") F01,
                in("x4") F02,
                in("x5") F03,
                in("x6") F04,
                in("x7") F05,
                in("x8") F06,
                in("x9") F07,
                in("x10") F10,
                in("x11") F11,
                in("x12") F12,
                in("x13") F13,
                in("x14") F14,
                in("x15") F15,
                in("x16") F16,
                in("x17") F17,
                options(nostack)
            );
            rem -= pairs * 2;
        }

        if rem != 0 {
            amx_ldy((1u64 << 62) | ((ap as u64) & PTR_MASK));
            amx_ldx((1u64 << 62) | ((bp as u64) & PTR_MASK));
            amx_ldx((1u64 << 62) | (2u64 << 56) | ((bp.add(16) as u64) & PTR_MASK));
            amx_fma64(fma_op(0, 0, 0, false));
            amx_fma64(fma_op(0, 64, 1, false));
            amx_fma64(fma_op(0, 128, 2, false));
            amx_fma64(fma_op(0, 192, 3, false));
            amx_fma64(fma_op(64, 0, 4, false));
            amx_fma64(fma_op(64, 64, 5, false));
            amx_fma64(fma_op(64, 128, 6, false));
            amx_fma64(fma_op(64, 192, 7, false));
        }

        // Epilogue
        if direct_overwrite || direct_accum {
            for i in 0..8usize {
                let r_top = c.add(i * c_rs);
                let r_bot = c.add((i + 8) * c_rs);
                let base = (i as u64) * 8;
                amx_stz((1u64 << 62) | (base << 56) | ((r_top as u64) & PTR_MASK));
                amx_stz((1u64 << 62) | ((base + 2) << 56) | ((r_top.add(16) as u64) & PTR_MASK));
                amx_stz((1u64 << 62) | ((base + 4) << 56) | ((r_bot as u64) & PTR_MASK));
                amx_stz((1u64 << 62) | ((base + 6) << 56) | ((r_bot.add(16) as u64) & PTR_MASK));
            }
        } else {
            epilogue_f64_general(alpha, beta, c, c_rs, c_cs, mr_eff, nr_eff);
        }
    }
}

/// `16×32` Apple AMX `f64` GEMM micro-kernel for packed `A` and packed `B`.
#[inline]
pub(crate) unsafe fn micro_f64_16x32(
    kc: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed: &[f64],
    beta: f64,
    c: *mut f64,
    c_rs: usize,
    c_cs: usize,
    mr_eff: usize,
    nr_eff: usize,
) {
    assert!(mr_eff <= 16 && nr_eff <= 32);
    assert_packed_len(a_packed.len(), kc, 16);
    assert_packed_len(b_packed.len(), kc, 32);
    unsafe {
        micro_f64_16x32_strided_b(
            kc,
            alpha,
            a_packed.as_ptr(),
            b_packed.as_ptr(),
            32,
            beta,
            c,
            c_rs,
            c_cs,
            mr_eff,
            nr_eff,
        );
    }
}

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
    clippy::float_cmp,
    clippy::unused_self
)]

use std::arch::asm;
use std::cell::Cell;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::kernels::pack_panel_safe;
use crate::traits::{MicroTileMut, MicroTileRef, assert_packed_len};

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

const OP_SET: u32 = 0x0020_1220;
const OP_CLR: u32 = 0x0020_1221;
const OP_LDX: u32 = 0x0020_1000;
const OP_LDY: u32 = 0x0020_1020;
const OP_STY: u32 = 0x0020_1060;
const OP_EXTRY: u32 = 0x0020_1120;
const OP_LDZ: u32 = 0x0020_1080;
const OP_STZ: u32 = 0x0020_10a0;
const OP_FMA32: u32 = 0x0020_1180;
const OP_FMA64: u32 = 0x0020_1140;
const OP_VECFP: u32 = 0x0020_1260;

impl AmxGuard {
    #[inline(always)]
    fn exec_raw<const OP: u32, const CTRL: bool>(operand: u64) {
        // SAFETY: `src/amx.rs` is compiled only on `aarch64-apple-darwin` where EL0 AMX
        // instructions are supported; `AMX_SET`/`AMX_CLR` (`CTRL == true`) ignore `x0`,
        // and all data ops (`CTRL == false`) are invoked via `&self` with valid operands.
        unsafe {
            if CTRL {
                asm!(
                    "nop",
                    "nop",
                    "nop",
                    ".word {op}",
                    op = const OP,
                    options(nostack, preserves_flags)
                );
            } else {
                asm!(
                    ".word {op}",
                    op = const OP,
                    in("x0") operand,
                    options(nostack, preserves_flags)
                );
            }
        }
    }

    #[inline(always)]
    fn ctrl<const OP: u32>() {
        Self::exec_raw::<OP, true>(0);
    }

    #[inline(always)]
    fn enter() -> Self {
        let already = AMX_ACTIVE.with(|c| {
            if c.get() {
                true
            } else {
                c.set(true);
                false
            }
        });
        if !already {
            Self::ctrl::<OP_SET>();
        }
        Self { owned: !already }
    }

    #[inline(always)]
    fn exec_op<const OP: u32>(&self, operand: u64) {
        Self::exec_raw::<OP, false>(operand);
    }

    #[inline(always)]
    fn load_pair<const OP: u32, T, const N: usize>(&self, reg_slot: u64, src: &[T; N]) {
        const { assert!(std::mem::size_of::<[T; N]>() == 128) };
        let ptr = src.as_ptr() as u64;
        debug_assert_eq!(ptr & !PTR_MASK, 0);
        let op = (1u64 << 62) | (reg_slot << 56) | ptr;
        self.exec_op::<OP>(op);
    }

    #[inline(always)]
    fn store_pair<const OP: u32, T, const N: usize>(&self, reg_slot: u64, dst: &mut [T; N]) {
        const { assert!(std::mem::size_of::<[T; N]>() == 128) };
        let ptr = dst.as_mut_ptr() as u64;
        debug_assert_eq!(ptr & !PTR_MASK, 0);
        let op = (1u64 << 62) | (reg_slot << 56) | ptr;
        self.exec_op::<OP>(op);
    }

    #[inline(always)]
    fn ldx_pair<T, const N: usize>(&self, reg_slot: u64, src: &[T; N]) {
        self.load_pair::<OP_LDX, T, N>(reg_slot, src);
    }

    #[inline(always)]
    fn ldy_pair<T, const N: usize>(&self, reg_slot: u64, src: &[T; N]) {
        self.load_pair::<OP_LDY, T, N>(reg_slot, src);
    }

    #[inline(always)]
    fn ldz_pair<T, const N: usize>(&self, z_row: u64, src: &[T; N]) {
        self.load_pair::<OP_LDZ, T, N>(z_row, src);
    }

    #[inline(always)]
    fn sty_pair<T, const N: usize>(&self, reg_slot: u64, dst: &mut [T; N]) {
        self.store_pair::<OP_STY, T, N>(reg_slot, dst);
    }

    #[inline(always)]
    fn stz_pair<T, const N: usize>(&self, z_row: u64, dst: &mut [T; N]) {
        self.store_pair::<OP_STZ, T, N>(z_row, dst);
    }

    #[inline(always)]
    fn stz_single<T, const N: usize>(&self, z_row: u64, dst: &mut [T; N]) {
        const { assert!(std::mem::size_of::<[T; N]>() == 64) };
        let op = (z_row << 56) | ((dst.as_mut_ptr() as u64) & PTR_MASK);
        self.exec_op::<OP_STZ>(op);
    }

    #[inline(always)]
    fn extry(&self, operand: u64) {
        self.exec_op::<OP_EXTRY>(operand);
    }

    #[inline(always)]
    fn fma32(&self, operand: u64) {
        self.exec_op::<OP_FMA32>(operand);
    }

    #[inline(always)]
    fn fma64(&self, operand: u64) {
        self.exec_op::<OP_FMA64>(operand);
    }

    #[inline(always)]
    fn vecfp(&self, operand: u64) {
        self.exec_op::<OP_VECFP>(operand);
    }
}

impl Drop for AmxGuard {
    #[inline(always)]
    fn drop(&mut self) {
        if self.owned {
            Self::ctrl::<OP_CLR>();
            AMX_ACTIVE.with(|c| c.set(false));
        }
    }
}

/// Runs `f` with AMX enabled once for the entire scope (amortizing `AMX_SET`/`AMX_CLR`
/// across all micro-kernel invocations in a thread's tile loop).
#[inline]
pub(crate) fn with_amx_ctx<R, F: FnOnce() -> R>(f: F) -> R {
    let _guard = AmxGuard::enter();
    f()
}

#[inline(always)]
const fn fma_op(y_off_bytes: u64, x_off_bytes: u64, z_row: u64, z_skip: bool) -> u64 {
    y_off_bytes | (x_off_bytes << 10) | (z_row << 20) | if z_skip { 1u64 << 27 } else { 0 }
}

/// Packs 32 rows × `kc` columns of `f32` into `kc` contiguous columns of height 32
/// using Apple AMX `LDZ` + `EXTRY` + `STY` hardware 32×32 transpose for small full 32-column
/// blocks and 100% safe Rust for remainders and large `kc`.
#[inline]
pub(crate) fn pack_32_f32(rows: &[&[f32]], kc: usize, dst: &mut [f32]) {
    assert!(rows.len() == 32 && dst.len() >= kc * 32);
    for r in rows {
        assert!(r.len() >= kc);
    }
    let full_blks = if kc <= 256 { kc / 32 } else { 0 };
    if full_blks > 0 {
        let amx = AmxGuard::enter();
        let (dst_cols, _) = dst[..full_blks * 32 * 32].as_chunks_mut::<32>();
        for blk in 0..full_blks {
            let p_off = blk * 32;
            let d_cols = &mut dst_cols[p_off..p_off + 32];
            for (r, row) in rows.iter().enumerate().take(16) {
                let chunk: &[f32; 32] = row[p_off..p_off + 32].try_into().unwrap();
                amx.ldz_pair((r as u64) * 4, chunk);
            }
            for (r, row) in rows[16..32].iter().enumerate() {
                let chunk: &[f32; 32] = row[p_off..p_off + 32].try_into().unwrap();
                amx.ldz_pair((r as u64) * 4 + 2, chunk);
            }
            let (d_lo, d_hi) = d_cols.split_at_mut(16);
            for (c, (col0, col1)) in d_lo.iter_mut().zip(d_hi.iter_mut()).enumerate() {
                let base = (1u64 << 28) | (((c as u64) << 2) << 20);
                amx.extry(base);
                amx.extry(base | (2u64 << 20) | 0x40);
                amx.extry(base | (1u64 << 20) | 0x80);
                amx.extry(base | (3u64 << 20) | 0xc0);
                amx.sty_pair(0, col0);
                amx.sty_pair(2, col1);
            }
        }
    }
    let done = full_blks * 32;
    if done < kc {
        let tail_rows: [&[f32]; 32] = std::array::from_fn(|i| &rows[i][done..kc]);
        pack_panel_safe::<f32, 32>(&tail_rows, kc - done, &mut dst[done * 32..]);
    }
}

/// Packs `N` rows (multiple of 2) × `kc` columns of `f64` into `kc` contiguous columns of height `N`.
/// Uses Apple AMX `LDZ` + `EXTRY` + `STY` hardware 16×16 transpose for `N == 16` full blocks,
/// and 100% safe single-pass Rust for remainders and other widths.
#[inline]
pub(crate) fn pack_f64_panel<const N: usize>(rows: &[&[f64]], kc: usize, dst: &mut [f64]) {
    assert!(rows.len() == N && dst.len() >= kc * N);
    for r in rows {
        assert!(r.len() >= kc);
    }
    let mut done = 0usize;
    if N == 16 && kc >= 16 {
        let full_blks = kc / 16;
        let amx = AmxGuard::enter();
        let (dst_cols, _) = dst[..full_blks * 16 * 16].as_chunks_mut::<16>();
        for blk in 0..full_blks {
            let p_off = blk * 16;
            let d_cols = &mut dst_cols[p_off..p_off + 16];
            for (r, row) in rows.iter().enumerate().take(8) {
                let chunk: &[f64; 16] = row[p_off..p_off + 16].try_into().unwrap();
                amx.ldz_pair((r as u64) * 8, chunk);
            }
            for (r, row) in rows[8..16].iter().enumerate() {
                let chunk: &[f64; 16] = row[p_off..p_off + 16].try_into().unwrap();
                amx.ldz_pair((r as u64) * 8 + 2, chunk);
            }
            let (d_lo, d_hi) = d_cols.split_at_mut(8);
            for (c, (col0, col1)) in d_lo.iter_mut().zip(d_hi.iter_mut()).enumerate() {
                let base = ((c as u64) << 3) << 20;
                amx.extry(base);
                amx.extry(base | (2u64 << 20) | 0x40);
                amx.extry(base | (1u64 << 20) | 0x80);
                amx.extry(base | (3u64 << 20) | 0xc0);
                amx.sty_pair(0, col0);
                amx.sty_pair(2, col1);
            }
        }
        done = full_blks * 16;
    }
    if done == kc {
        return;
    }
    let rem_kc = kc - done;
    let r_quads: [&[[f64; 4]]; N] = std::array::from_fn(|i| rows[i][done..kc].as_chunks::<4>().0);
    let (dst_quads, dst_rem) = dst[done * N..kc * N]
        .as_chunks_mut::<N>()
        .0
        .as_chunks_mut::<4>();
    for (p, [d0, d1, d2, d3]) in dst_quads.iter_mut().enumerate() {
        let d0c = d0.as_chunks_mut::<2>().0;
        let d1c = d1.as_chunks_mut::<2>().0;
        let d2c = d2.as_chunks_mut::<2>().0;
        let d3c = d3.as_chunks_mut::<2>().0;
        for g in 0..N / 2 {
            let a = r_quads[g * 2][p];
            let b = r_quads[g * 2 + 1][p];
            d0c[g] = [a[0], b[0]];
            d1c[g] = [a[1], b[1]];
            d2c[g] = [a[2], b[2]];
            d3c[g] = [a[3], b[3]];
        }
    }
    let rem_start = done + dst_quads.len() * 4;
    debug_assert_eq!(rem_start + dst_rem.len(), done + rem_kc);
    for (k, d) in dst_rem.iter_mut().enumerate() {
        let col = rem_start + k;
        for r in 0..N {
            d[r] = rows[r][col];
        }
    }
}

#[cold]
#[inline(never)]
fn epilogue_f32_general(amx: &AmxGuard, alpha: f32, beta: f32, mut c: MicroTileMut<'_, f32>) {
    #[repr(align(64))]
    struct Aligned32([f32; 32 * 32]);
    let mut tmp = Aligned32([0.0; 32 * 32]);
    let (top_rows, bot_rows) = tmp.0.as_chunks_mut::<32>().0.split_at_mut(16);
    for (i, (r_top, r_bot)) in top_rows.iter_mut().zip(bot_rows.iter_mut()).enumerate() {
        let base = (i as u64) * 4;
        amx.stz_pair(base, r_top);
        amx.stz_pair(base + 2, r_bot);
    }
    let mr_eff = c.rows();
    let nr_eff = c.cols();
    if beta == 0.0 {
        if alpha == 1.0 {
            for r in 0..mr_eff {
                let src = &tmp.0[r * 32..r * 32 + nr_eff];
                for (j, &val) in src.iter().enumerate() {
                    *c.get_mut(r, j) = val;
                }
            }
        } else {
            for r in 0..mr_eff {
                let src = &tmp.0[r * 32..r * 32 + nr_eff];
                for (j, &val) in src.iter().enumerate() {
                    *c.get_mut(r, j) = alpha * val;
                }
            }
        }
    } else if beta == 1.0 {
        for r in 0..mr_eff {
            let src = &tmp.0[r * 32..r * 32 + nr_eff];
            for (j, &val) in src.iter().enumerate() {
                let cell = c.get_mut(r, j);
                *cell = alpha.mul_add(val, *cell);
            }
        }
    } else {
        for r in 0..mr_eff {
            let src = &tmp.0[r * 32..r * 32 + nr_eff];
            for (j, &val) in src.iter().enumerate() {
                let cell = c.get_mut(r, j);
                *cell = alpha.mul_add(val, beta * *cell);
            }
        }
    }
}

#[cold]
#[inline(never)]
fn epilogue_f64_general(amx: &AmxGuard, alpha: f64, beta: f64, mut c: MicroTileMut<'_, f64>) {
    #[repr(align(64))]
    struct Aligned64([f64; 16 * 32]);
    let mut tmp = Aligned64([0.0; 16 * 32]);
    let (top_rows, bot_rows) = tmp.0.as_chunks_mut::<16>().0.split_at_mut(16);
    for i in 0..8usize {
        let base = (i as u64) * 8;
        amx.stz_pair(base, &mut top_rows[i * 2]);
        amx.stz_pair(base + 2, &mut top_rows[i * 2 + 1]);
        amx.stz_pair(base + 4, &mut bot_rows[i * 2]);
        amx.stz_pair(base + 6, &mut bot_rows[i * 2 + 1]);
    }
    let mr_eff = c.rows();
    let nr_eff = c.cols();
    if beta == 0.0 {
        if alpha == 1.0 {
            for r in 0..mr_eff {
                let src = &tmp.0[r * 32..r * 32 + nr_eff];
                for (j, &val) in src.iter().enumerate() {
                    *c.get_mut(r, j) = val;
                }
            }
        } else {
            for r in 0..mr_eff {
                let src = &tmp.0[r * 32..r * 32 + nr_eff];
                for (j, &val) in src.iter().enumerate() {
                    *c.get_mut(r, j) = alpha * val;
                }
            }
        }
    } else if beta == 1.0 {
        for r in 0..mr_eff {
            let src = &tmp.0[r * 32..r * 32 + nr_eff];
            for (j, &val) in src.iter().enumerate() {
                let cell = c.get_mut(r, j);
                *cell = alpha.mul_add(val, *cell);
            }
        }
    } else {
        for r in 0..mr_eff {
            let src = &tmp.0[r * 32..r * 32 + nr_eff];
            for (j, &val) in src.iter().enumerate() {
                let cell = c.get_mut(r, j);
                *cell = alpha.mul_add(val, beta * *cell);
            }
        }
    }
}

/// `32×32` Apple AMX `f32` GEMM micro-kernel accepting an arbitrary row stride
/// for row-contiguous `B` (so row-major `B` needs zero packing when `nr_eff == 32`).
#[allow(clippy::too_many_lines)]
pub(crate) fn micro_f32_32x32_strided_b(
    kc: usize,
    alpha: f32,
    a_packed: &[f32],
    b: MicroTileRef<'_, f32>,
    beta: f32,
    mut c: MicroTileMut<'_, f32>,
) {
    let (c_cs, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
    let b_rs = b.row_stride();
    assert!(mr_eff <= 32 && nr_eff <= 32);
    assert_packed_len(a_packed.len(), kc, 32);
    if kc > 0 {
        assert!(
            b.col_stride() == 1 && b.rows() >= kc && b.cols() >= 32,
            "strided B tile must be row-contiguous with at least kc×32 elements"
        );
    }
    if kc == 0 || mr_eff == 0 || nr_eff == 0 {
        return;
    }

    let amx = AmxGuard::enter();

    let full_row_major = mr_eff == 32 && nr_eff == 32 && c_cs == 1;
    let direct_overwrite = full_row_major && alpha == 1.0 && beta == 0.0;
    let direct_accum = full_row_major && alpha == 1.0 && beta == 1.0;
    let b_stride_bytes = (b_rs * std::mem::size_of::<f32>()) as u64;
    let (a_steps, _) = a_packed[..kc * 32].as_chunks::<32>();

    if direct_accum {
        for i in 0..16usize {
            let base = (i as u64) * 4;
            let r_top: &[f32; 32] = c.row_mut(i)[..32].try_into().unwrap();
            amx.ldz_pair(base, r_top);
            let r_bot: &[f32; 32] = c.row_mut(i + 16)[..32].try_into().unwrap();
            amx.ldz_pair(base + 2, r_bot);
        }
    }

    // First k-step
    {
        let b0: &[f32; 32] = b.row(0)[..32].try_into().unwrap();
        amx.ldy_pair(0, &a_steps[0]);
        amx.ldx_pair(0, b0);
        let skip = !direct_accum;
        amx.fma32(fma_op(0, 0, 0, skip));
        amx.fma32(fma_op(0, 64, 1, skip));
        amx.fma32(fma_op(64, 0, 2, skip));
        amx.fma32(fma_op(64, 64, 3, skip));
    }

    let mut k_idx = 1usize;
    let rem = kc - 1;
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

        let ap = a_steps[1].as_ptr();
        let bp = b.row(1).as_ptr();
        // SAFETY: `amx` proves AMX is active; `a_steps` has `kc >= 1 + quads * 4` 32-element
        // chunks and `b` has `>= kc` row-contiguous rows of `>= 32` elements at stride `b_rs`.
        unsafe {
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
                ap = inout(reg) ap => _,
                bp = inout(reg) bp => _,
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
        }
        k_idx += quads * 4;
    }

    while k_idx < kc {
        let bk: &[f32; 32] = b.row(k_idx)[..32].try_into().unwrap();
        amx.ldy_pair(0, &a_steps[k_idx]);
        amx.ldx_pair(0, bk);
        amx.fma32(fma_op(0, 0, 0, false));
        amx.fma32(fma_op(0, 64, 1, false));
        amx.fma32(fma_op(64, 0, 2, false));
        amx.fma32(fma_op(64, 64, 3, false));
        k_idx += 1;
    }

    // Epilogue
    if direct_overwrite || direct_accum {
        for i in 0..16usize {
            let base = (i as u64) * 4;
            let r_top: &mut [f32; 32] = (&mut c.row_mut(i)[..32]).try_into().unwrap();
            amx.stz_pair(base, r_top);
            let r_bot: &mut [f32; 32] = (&mut c.row_mut(i + 16)[..32]).try_into().unwrap();
            amx.stz_pair(base + 2, r_bot);
        }
    } else {
        epilogue_f32_general(&amx, alpha, beta, c);
    }
}

/// `32×32` Apple AMX `f32` GEMM micro-kernel for packed `A` and packed `B`.
#[inline]
pub(crate) fn micro_f32_32x32(
    kc: usize,
    alpha: f32,
    a_packed: &[f32],
    b_packed: &[f32],
    beta: f32,
    c: MicroTileMut<'_, f32>,
) {
    micro_f32_32x32_strided_b(
        kc,
        alpha,
        a_packed,
        MicroTileRef::from_row_major_slice(b_packed, kc, 32, 32),
        beta,
        c,
    );
}

/// `16×32` Apple AMX `f64` GEMM micro-kernel accepting an arbitrary row stride
/// for row-contiguous `B`.
#[allow(clippy::too_many_lines)]
pub(crate) fn micro_f64_16x32_strided_b(
    kc: usize,
    alpha: f64,
    a_packed: &[f64],
    b: MicroTileRef<'_, f64>,
    beta: f64,
    mut c: MicroTileMut<'_, f64>,
) {
    let (c_cs, mr_eff, nr_eff) = (c.col_stride(), c.rows(), c.cols());
    let b_rs = b.row_stride();
    assert!(mr_eff <= 16 && nr_eff <= 32);
    assert_packed_len(a_packed.len(), kc, 16);
    if kc > 0 {
        assert!(
            b.col_stride() == 1 && b.rows() >= kc && b.cols() >= 32,
            "strided B tile must be row-contiguous with at least kc×32 elements"
        );
    }
    if kc == 0 || mr_eff == 0 || nr_eff == 0 {
        return;
    }

    let amx = AmxGuard::enter();

    let full_row_major = mr_eff == 16 && nr_eff == 32 && c_cs == 1;
    let direct_overwrite = full_row_major && alpha == 1.0 && beta == 0.0;
    let direct_accum = full_row_major && alpha == 1.0 && beta == 1.0;
    let b_stride_bytes = (b_rs * std::mem::size_of::<f64>()) as u64;
    let (a_steps, _) = a_packed[..kc * 16].as_chunks::<16>();

    if direct_accum {
        for i in 0..8usize {
            let base = (i as u64) * 8;
            let r_top = c.row_mut(i);
            let (t_lo, t_hi) = r_top[..32].split_at(16);
            amx.ldz_pair(base, <&[f64; 16]>::try_from(t_lo).unwrap());
            amx.ldz_pair(base + 2, <&[f64; 16]>::try_from(t_hi).unwrap());
            let r_bot = c.row_mut(i + 8);
            let (b_lo, b_hi) = r_bot[..32].split_at(16);
            amx.ldz_pair(base + 4, <&[f64; 16]>::try_from(b_lo).unwrap());
            amx.ldz_pair(base + 6, <&[f64; 16]>::try_from(b_hi).unwrap());
        }
    }

    // First k-step
    {
        let (b_lo, b_hi) = b.row(0)[..32].split_at(16);
        amx.ldy_pair(0, &a_steps[0]);
        amx.ldx_pair(0, <&[f64; 16]>::try_from(b_lo).unwrap());
        amx.ldx_pair(2, <&[f64; 16]>::try_from(b_hi).unwrap());
        let skip = !direct_accum;
        amx.fma64(fma_op(0, 0, 0, skip));
        amx.fma64(fma_op(0, 64, 1, skip));
        amx.fma64(fma_op(0, 128, 2, skip));
        amx.fma64(fma_op(0, 192, 3, skip));
        amx.fma64(fma_op(64, 0, 4, skip));
        amx.fma64(fma_op(64, 64, 5, skip));
        amx.fma64(fma_op(64, 128, 6, skip));
        amx.fma64(fma_op(64, 192, 7, skip));
    }

    // Main k-loop: 2x unrolled double-buffered across Y0..Y3 and X0..X7
    let mut k_idx = 1usize;
    let rem = kc - 1;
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

        let ap = a_steps[1].as_ptr();
        let bp = b.row(1).as_ptr();
        // SAFETY: `amx` proves AMX is active; `a_steps` has `kc >= 1 + pairs * 2` 16-element
        // chunks and `b` has `>= kc` row-contiguous rows of `>= 32` elements at stride `b_rs`.
        unsafe {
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
                ap = inout(reg) ap => _,
                bp = inout(reg) bp => _,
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
        }
        k_idx += pairs * 2;
    }

    if k_idx < kc {
        let (b_lo, b_hi) = b.row(k_idx)[..32].split_at(16);
        amx.ldy_pair(0, &a_steps[k_idx]);
        amx.ldx_pair(0, <&[f64; 16]>::try_from(b_lo).unwrap());
        amx.ldx_pair(2, <&[f64; 16]>::try_from(b_hi).unwrap());
        amx.fma64(fma_op(0, 0, 0, false));
        amx.fma64(fma_op(0, 64, 1, false));
        amx.fma64(fma_op(0, 128, 2, false));
        amx.fma64(fma_op(0, 192, 3, false));
        amx.fma64(fma_op(64, 0, 4, false));
        amx.fma64(fma_op(64, 64, 5, false));
        amx.fma64(fma_op(64, 128, 6, false));
        amx.fma64(fma_op(64, 192, 7, false));
    }

    // Epilogue
    if direct_overwrite || direct_accum {
        for i in 0..8usize {
            let base = (i as u64) * 8;
            let r_top = c.row_mut(i);
            let (t_lo, t_hi) = r_top[..32].split_at_mut(16);
            amx.stz_pair(base, <&mut [f64; 16]>::try_from(t_lo).unwrap());
            amx.stz_pair(base + 2, <&mut [f64; 16]>::try_from(t_hi).unwrap());
            let r_bot = c.row_mut(i + 8);
            let (b_lo, b_hi) = r_bot[..32].split_at_mut(16);
            amx.stz_pair(base + 4, <&mut [f64; 16]>::try_from(b_lo).unwrap());
            amx.stz_pair(base + 6, <&mut [f64; 16]>::try_from(b_hi).unwrap());
        }
    } else {
        epilogue_f64_general(&amx, alpha, beta, c);
    }
}

/// Encodes an AMX vector-mode `fma64` operand (`Z[z_row][i] += X[i] * Y[i]`).
#[inline(always)]
const fn vec_fma64_op(y_off_bytes: u64, x_off_bytes: u64, z_row: u64, z_skip: bool) -> u64 {
    (1u64 << 63)
        | y_off_bytes
        | (x_off_bytes << 10)
        | (z_row << 20)
        | if z_skip { 1u64 << 27 } else { 0 }
}

/// Builds an AMX `vecfp` 4×-repeated `f64` FMA operand (Apple M2+):
/// accumulates `X[reg..reg+4] * Y[reg..reg+4]` into `Z[z_base], Z[z_base+16], Z[z_base+32], Z[z_base+48]`.
#[inline(always)]
const fn vecfp_f64_4x_op(reg_base: u64, z_base: u64) -> u64 {
    let off = reg_base * 64;
    (7u64 << 42) | (1u64 << 31) | (1u64 << 25) | (z_base << 20) | (off << 10) | off
}

/// Probes once whether the current Apple Silicon CPU supports M2+ `vecfp` 4× repetition.
#[inline(always)]
pub(crate) fn has_vecfp_4x() -> bool {
    static STATE: AtomicU8 = AtomicU8::new(0);
    let s = STATE.load(Ordering::Relaxed);
    if s != 0 {
        return s == 2;
    }
    has_vecfp_4x_slow(&STATE)
}

#[cold]
#[inline(never)]
fn has_vecfp_4x_slow(state: &AtomicU8) -> bool {
    let ones = [1.0f64; 16];
    let mut out = [0.0f64; 16];
    let amx = AmxGuard::enter();
    if !amx.owned {
        return false;
    }
    amx.ldx_pair(0, &ones);
    amx.ldy_pair(0, &ones);
    amx.ldx_pair(2, &ones);
    amx.ldy_pair(2, &ones);
    amx.vecfp(vecfp_f64_4x_op(0, 0));
    amx.stz_pair(16, &mut out);
    let supported = out[0] == 1.0 && out[7] == 1.0;
    state.store(if supported { 2 } else { 1 }, Ordering::Relaxed);
    supported
}

/// Cold M1 / nested-AMX fallback for `dot_f64_amx` using safe `AmxGuard` wrappers.
#[cold]
#[inline(never)]
fn dot_f64_amx_fallback(ca64: &[[f64; 64]], cb64: &[[f64; 64]]) -> f64 {
    #[repr(align(128))]
    struct AlignedZ([[f64; 16]; 4]);

    const F0: u64 = vec_fma64_op(0, 0, 0, false);
    const F1: u64 = vec_fma64_op(64, 64, 1, false);
    const F2: u64 = vec_fma64_op(128, 128, 2, false);
    const F3: u64 = vec_fma64_op(192, 192, 3, false);
    const F4: u64 = vec_fma64_op(256, 256, 4, false);
    const F5: u64 = vec_fma64_op(320, 320, 5, false);
    const F6: u64 = vec_fma64_op(384, 384, 6, false);
    const F7: u64 = vec_fma64_op(448, 448, 7, false);

    let amx = AmxGuard::enter();
    let mut first = !amx.owned;
    for (a64, b64) in ca64.iter().zip(cb64.iter()) {
        let a4 = a64.as_chunks::<16>().0;
        let b4 = b64.as_chunks::<16>().0;
        amx.ldx_pair(0, &a4[0]);
        amx.ldy_pair(0, &b4[0]);
        amx.ldx_pair(2, &a4[1]);
        amx.ldy_pair(2, &b4[1]);
        if first {
            amx.fma64(vec_fma64_op(0, 0, 0, true));
            amx.fma64(vec_fma64_op(64, 64, 1, true));
            amx.ldx_pair(4, &a4[2]);
            amx.ldy_pair(4, &b4[2]);
            amx.fma64(vec_fma64_op(128, 128, 2, true));
            amx.fma64(vec_fma64_op(192, 192, 3, true));
            amx.ldx_pair(6, &a4[3]);
            amx.ldy_pair(6, &b4[3]);
            amx.fma64(vec_fma64_op(256, 256, 4, true));
            amx.fma64(vec_fma64_op(320, 320, 5, true));
            amx.fma64(vec_fma64_op(384, 384, 6, true));
            amx.fma64(vec_fma64_op(448, 448, 7, true));
            first = false;
        } else {
            amx.fma64(F0);
            amx.fma64(F1);
            amx.ldx_pair(4, &a4[2]);
            amx.ldy_pair(4, &b4[2]);
            amx.fma64(F2);
            amx.fma64(F3);
            amx.ldx_pair(6, &a4[3]);
            amx.ldy_pair(6, &b4[3]);
            amx.fma64(F4);
            amx.fma64(F5);
            amx.fma64(F6);
            amx.fma64(F7);
        }
    }

    let mut z = AlignedZ([[0.0; 16]; 4]);
    amx.stz_pair(0, &mut z.0[0]);
    amx.stz_pair(2, &mut z.0[1]);
    amx.stz_pair(4, &mut z.0[2]);
    amx.stz_pair(6, &mut z.0[3]);

    let mut s = [0.0f64; 8];
    for i in 0..8 {
        s[i] = (z.0[0][i] + z.0[0][i + 8])
            + (z.0[1][i] + z.0[1][i + 8])
            + (z.0[2][i] + z.0[2][i + 8])
            + (z.0[3][i] + z.0[3][i + 8]);
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]))
}

/// Apple AMX `f64` dot product using 128-byte paired `LDX`/`LDY` loads and M2+ 4×-repeated
/// `VECFP` (with M1 `FMA64` vector-mode fallback), processing 64 `f64` elements per iteration.
#[inline(never)]
#[allow(clippy::too_many_lines)]
pub(crate) fn dot_f64_amx(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (ca64, ra64) = a.as_chunks::<64>();
    let (cb64, rb64) = b.as_chunks::<64>();
    let mut sum = 0.0f64;

    if !ca64.is_empty() {
        if has_vecfp_4x() && !AMX_ACTIVE.get() {
            #[repr(align(128))]
            struct AlignedZ(std::mem::MaybeUninit<[[f64; 16]; 4]>);

            const V0: u64 = vecfp_f64_4x_op(0, 0);
            const V1: u64 = vecfp_f64_4x_op(4, 1);
            const P0: u64 = 1u64 << 62;
            const P2: u64 = (1u64 << 62) | (2u64 << 56);
            const P4: u64 = (1u64 << 62) | (4u64 << 56);
            const P6: u64 = (1u64 << 62) | (6u64 << 56);

            let ap = ca64.as_ptr() as u64;
            let bp = cb64.as_ptr() as u64;
            let mut z = AlignedZ(std::mem::MaybeUninit::uninit());

            // SAFETY: `AMX_ACTIVE` is false and `has_vecfp_4x()` verified M2+ `vecfp` 4×;
            // `ca64` and `cb64` each contain `ca64.len()` contiguous 512-byte chunks, and
            // `z` is a 128-byte aligned 512-byte buffer completely initialized by the 4 `stz`
            // pair stores. `AMX_SET` is paired with `AmxGuard::ctrl::<OP_CLR>()` immediately
            // after reading `z`.
            let z = unsafe {
                asm!(
                    "nop", "nop", "nop", ".word 0x00201220", // AMX_SET
                    // Prologue: load X0..X3, Y0..Y3 from pre-tagged pointers x0..x1, x4..x5
                    ".word 0x00201000", // ldx x0 (ap0 -> X0..X1)
                    ".word 0x00201024", // ldy x4 (bp0 -> Y0..Y1)
                    ".word 0x00201001", // ldx x1 (ap2 -> X2..X3)
                    ".word 0x00201025", // ldy x5 (bp2 -> Y2..Y3)
                    "add x0, x0, #512",
                    "add x4, x4, #512",
                    "add x1, x1, #512",
                    "add x5, x5, #512",
                    "subs x10, x10, #1",
                    "b.eq 3f",
                    "1:",
                    ".word 0x00201002", // ldx x2 (ap4 -> X4..X5)
                    ".word 0x00201026", // ldy x6 (bp4 -> Y4..Y5)
                    ".word 0x00201268", // vecfp x8 (V0 -> Z0,16,32,48)
                    ".word 0x00201003", // ldx x3 (ap6 -> X6..X7)
                    ".word 0x00201027", // ldy x7 (bp6 -> Y6..Y7)
                    "add x2, x2, #512",
                    "add x6, x6, #512",
                    "add x3, x3, #512",
                    "add x7, x7, #512",
                    ".word 0x00201000", // ldx x0 (ap0 -> X0..X1)
                    ".word 0x00201024", // ldy x4 (bp0 -> Y0..Y1)
                    ".word 0x00201269", // vecfp x9 (V1 -> Z1,17,33,49)
                    ".word 0x00201001", // ldx x1 (ap2 -> X2..X3)
                    ".word 0x00201025", // ldy x5 (bp2 -> Y2..Y3)
                    "add x0, x0, #512",
                    "add x4, x4, #512",
                    "add x1, x1, #512",
                    "add x5, x5, #512",
                    "subs x10, x10, #1",
                    "b.ne 1b",
                    "3:",
                    ".word 0x00201002", // ldx x2 (ap4 -> X4..X5)
                    ".word 0x00201026", // ldy x6 (bp4 -> Y4..Y5)
                    ".word 0x00201268", // vecfp x8 (V0)
                    ".word 0x00201003", // ldx x3 (ap6 -> X6..X7)
                    ".word 0x00201027", // ldy x7 (bp6 -> Y6..Y7)
                    ".word 0x00201269", // vecfp x9 (V1)
                    // Store Z0..1, Z16..17, Z32..33, Z48..49
                    "movk x11, #0x4000, lsl #48", ".word 0x002010ab",
                    "add x11, x11, #128",
                    "movk x11, #0x5000, lsl #48", ".word 0x002010ab",
                    "add x11, x11, #128",
                    "movk x11, #0x6000, lsl #48", ".word 0x002010ab",
                    "add x11, x11, #128",
                    "movk x11, #0x7000, lsl #48", ".word 0x002010ab",
                    inout("x0") (ap | P0) => _,
                    inout("x1") ((ap + 128) | P2) => _,
                    inout("x2") ((ap + 256) | P4) => _,
                    inout("x3") ((ap + 384) | P6) => _,
                    inout("x4") (bp | P0) => _,
                    inout("x5") ((bp + 128) | P2) => _,
                    inout("x6") ((bp + 256) | P4) => _,
                    inout("x7") ((bp + 384) | P6) => _,
                    in("x8") V0,
                    in("x9") V1,
                    inout("x10") ca64.len() => _,
                    inout("x11") z.0.as_mut_ptr() => _,
                    options(nostack)
                );
                z.0.assume_init()
            };

            // Read `z` BEFORE `AMX_CLR` (`AMX_CLR` before CPU reads `z` stalls ~220 ns on M2).
            let mut s = [0.0f64; 8];
            for i in 0..8 {
                s[i] = (z[0][i] + z[0][i + 8])
                    + (z[1][i] + z[1][i + 8])
                    + (z[2][i] + z[2][i + 8])
                    + (z[3][i] + z[3][i + 8]);
            }
            sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
            AmxGuard::ctrl::<OP_CLR>();
        } else {
            sum = dot_f64_amx_fallback(ca64, cb64);
        }
    }

    if !ra64.is_empty() {
        let (ca16, ra16) = ra64.as_chunks::<16>();
        let (cb16, rb16) = rb64.as_chunks::<16>();
        for (xa, xb) in ca16.iter().zip(cb16.iter()) {
            for i in 0..16 {
                sum = xa[i].mul_add(xb[i], sum);
            }
        }
        for (&x, &y) in ra16.iter().zip(rb16.iter()) {
            sum = x.mul_add(y, sum);
        }
    }
    sum
}

/// Apple AMX `f64` vector-matrix product (`out = x * mat`) using M2+ 4×-repeated `VECFP`
/// with Mode 7 (`Y` lane #0 broadcast), holding 512 output `f64`s (64 Z-rows) in `Z` across
/// all rows with zero intermediate `out` traffic and zero new `unsafe` blocks.
///
/// Returns `true` if handled via AMX, or `false` if the caller should fall back to NEON.
#[inline]
#[allow(clippy::too_many_lines)]
pub(crate) fn vecmat_f64_amx(x: &[f64], mat: &[f64], cols: usize, dst: &mut [f64]) -> bool {
    const fn op4_bcast(x_reg: u64, z_base: u64) -> u64 {
        (7u64 << 42)
            | (7u64 << 32)
            | (1u64 << 31)
            | (1u64 << 25)
            | (z_base << 20)
            | ((x_reg * 64) << 10)
    }
    const O0: u64 = op4_bcast(0, 0);
    const O1: u64 = op4_bcast(4, 1);
    const O2: u64 = op4_bcast(0, 2);
    const O3: u64 = op4_bcast(4, 3);
    const O4: u64 = op4_bcast(0, 4);
    const O5: u64 = op4_bcast(4, 5);
    const O6: u64 = op4_bcast(0, 6);
    const O7: u64 = op4_bcast(4, 7);
    const O8: u64 = op4_bcast(0, 8);
    const O9: u64 = op4_bcast(4, 9);
    const O10: u64 = op4_bcast(0, 10);
    const O11: u64 = op4_bcast(4, 11);
    const O12: u64 = op4_bcast(0, 12);
    const O13: u64 = op4_bcast(4, 13);
    const O14: u64 = op4_bcast(0, 14);
    const O15: u64 = op4_bcast(4, 15);

    #[inline(always)]
    fn accum_row_512(amx: &AmxGuard, row512: &[f64; 512], y_off: u64) {
        let c = row512.as_chunks::<16>().0;
        amx.ldx_pair(0, &c[0]);
        amx.ldx_pair(2, &c[1]);
        amx.ldx_pair(4, &c[2]);
        amx.vecfp(O0 | y_off);
        amx.ldx_pair(6, &c[3]);
        amx.ldx_pair(0, &c[4]);
        amx.vecfp(O1 | y_off);
        amx.ldx_pair(2, &c[5]);
        amx.ldx_pair(4, &c[6]);
        amx.vecfp(O2 | y_off);
        amx.ldx_pair(6, &c[7]);
        amx.ldx_pair(0, &c[8]);
        amx.vecfp(O3 | y_off);
        amx.ldx_pair(2, &c[9]);
        amx.ldx_pair(4, &c[10]);
        amx.vecfp(O4 | y_off);
        amx.ldx_pair(6, &c[11]);
        amx.ldx_pair(0, &c[12]);
        amx.vecfp(O5 | y_off);
        amx.ldx_pair(2, &c[13]);
        amx.ldx_pair(4, &c[14]);
        amx.vecfp(O6 | y_off);
        amx.ldx_pair(6, &c[15]);
        amx.ldx_pair(0, &c[16]);
        amx.vecfp(O7 | y_off);
        amx.ldx_pair(2, &c[17]);
        amx.ldx_pair(4, &c[18]);
        amx.vecfp(O8 | y_off);
        amx.ldx_pair(6, &c[19]);
        amx.ldx_pair(0, &c[20]);
        amx.vecfp(O9 | y_off);
        amx.ldx_pair(2, &c[21]);
        amx.ldx_pair(4, &c[22]);
        amx.vecfp(O10 | y_off);
        amx.ldx_pair(6, &c[23]);
        amx.ldx_pair(0, &c[24]);
        amx.vecfp(O11 | y_off);
        amx.ldx_pair(2, &c[25]);
        amx.ldx_pair(4, &c[26]);
        amx.vecfp(O12 | y_off);
        amx.ldx_pair(6, &c[27]);
        amx.ldx_pair(0, &c[28]);
        amx.vecfp(O13 | y_off);
        amx.ldx_pair(2, &c[29]);
        amx.ldx_pair(4, &c[30]);
        amx.vecfp(O14 | y_off);
        amx.ldx_pair(6, &c[31]);
        amx.vecfp(O15 | y_off);
    }

    let rows = x.len();
    if rows < 64 || cols < 512 || !has_vecfp_4x() || AMX_ACTIVE.get() {
        return false;
    }
    assert_eq!(dst.len(), cols);
    assert!(mat.len() >= rows * cols);

    let (x64s, x_rem) = x.as_chunks::<64>();
    let mut c0 = 0usize;
    while c0 + 512 <= cols {
        let amx = AmxGuard::enter();
        for (blk, x64) in x64s.iter().enumerate() {
            let x4 = x64.as_chunks::<16>().0;
            amx.ldy_pair(0, &x4[0]);
            amx.ldy_pair(2, &x4[1]);
            amx.ldy_pair(4, &x4[2]);
            amx.ldy_pair(6, &x4[3]);
            let r_base = blk * 64;
            for (ri, row) in mat[r_base * cols..(r_base + 64) * cols]
                .chunks_exact(cols)
                .enumerate()
            {
                let row512: &[f64; 512] = row[c0..c0 + 512].try_into().unwrap();
                accum_row_512(&amx, row512, (ri as u64) * 8);
            }
        }
        if !x_rem.is_empty() {
            let mut x_tail = [0.0f64; 64];
            x_tail[..x_rem.len()].copy_from_slice(x_rem);
            let x4 = x_tail.as_chunks::<16>().0;
            amx.ldy_pair(0, &x4[0]);
            amx.ldy_pair(2, &x4[1]);
            amx.ldy_pair(4, &x4[2]);
            amx.ldy_pair(6, &x4[3]);
            let r_base = x64s.len() * 64;
            for ri in 0..x_rem.len() {
                let off = (r_base + ri) * cols + c0;
                let row512: &[f64; 512] = mat[off..off + 512].try_into().unwrap();
                accum_row_512(&amx, row512, (ri as u64) * 8);
            }
        }
        let dst_groups = dst[c0..c0 + 512].as_chunks_mut::<32>().0;
        for (i, grp) in dst_groups.iter_mut().enumerate() {
            let g8 = grp.as_chunks_mut::<8>().0;
            let zi = i as u64;
            amx.stz_single(zi, &mut g8[0]);
            amx.stz_single(zi + 16, &mut g8[1]);
            amx.stz_single(zi + 32, &mut g8[2]);
            amx.stz_single(zi + 48, &mut g8[3]);
        }
        drop(amx);
        c0 += 512;
    }

    if c0 < cols {
        let rem_dst = &mut dst[c0..cols];
        rem_dst.fill(0.0);
        for (r, &xr) in x.iter().enumerate() {
            if xr != 0.0 {
                let row = &mat[r * cols + c0..r * cols + cols];
                for (d, &a) in rem_dst.iter_mut().zip(row) {
                    *d = xr.mul_add(a, *d);
                }
            }
        }
    }
    true
}

/// `16×32` Apple AMX `f64` GEMM micro-kernel for packed `A` and packed `B`.
#[inline]
pub(crate) fn micro_f64_16x32(
    kc: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed: &[f64],
    beta: f64,
    c: MicroTileMut<'_, f64>,
) {
    micro_f64_16x32_strided_b(
        kc,
        alpha,
        a_packed,
        MicroTileRef::from_row_major_slice(b_packed, kc, 32, 32),
        beta,
        c,
    );
}

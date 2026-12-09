//! High-performance BLIS-style cache-blocked, multi-threaded generic GEMM engine.
//!
//! Computes `C = alpha * A * B + beta * C` for arbitrary strided [`MatrixView`] / [`MatrixViewMut`]
//! over any `T: Ring`, automatically dispatching to zero-cost specialized SIMD micro-kernels
//! for `f32`, `f64`, and `i32`, and scaling across all cores via [`crate::ThreadPool`].

use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
use crate::submat::{SubMatMut, SubMatRef};
use crate::thread_pool::global_pool;
use crate::traits::Ring;
use crate::view::{MatrixView, MatrixViewMut};

/// Matrix multiplication `lhs * rhs` returning a newly allocated row-major `Matrix<T>`.
///
/// # Errors
/// Returns [`MatrixError::DimensionMismatch`] if `lhs.cols() != rhs.rows()`.
pub fn matmul_views<T: Ring>(lhs: MatrixView<'_, T>, rhs: MatrixView<'_, T>) -> Result<Matrix<T>> {
    let (rows, inner) = lhs.shape();
    let (rhs_rows, cols) = rhs.shape();
    if inner != rhs_rows {
        return Err(MatrixError::DimensionMismatch {
            expected: (inner, cols),
            actual: (rhs_rows, cols),
        });
    }
    let mut out = Matrix::zeros(rows, cols);
    if rows == 0 || cols == 0 || inner == 0 {
        return Ok(out);
    }
    gemm_views(T::one(), lhs, rhs, T::zero(), out.as_view_mut())?;
    Ok(out)
}

/// General matrix multiplication: `out = alpha * lhs * rhs + beta * out`.
///
/// Works seamlessly on transposed views (`a.t()`), submatrix slices, and `SMatrix` views.
///
/// # Errors
/// Returns [`MatrixError::DimensionMismatch`] if `lhs.cols() != rhs.rows()` or
/// `out.shape() != (lhs.rows(), rhs.cols())`.
#[allow(clippy::similar_names)]
pub fn gemm_views<T: Ring>(
    alpha: T,
    lhs: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    beta: T,
    mut out: MatrixViewMut<'_, T>,
) -> Result<()> {
    let (rows, inner) = lhs.shape();
    let (rhs_rows, cols) = rhs.shape();
    if inner != rhs_rows {
        return Err(MatrixError::DimensionMismatch {
            expected: (inner, cols),
            actual: (rhs_rows, cols),
        });
    }
    if out.shape() != (rows, cols) {
        return Err(MatrixError::DimensionMismatch {
            expected: (rows, cols),
            actual: out.shape(),
        });
    }
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if inner == 0 || alpha.is_zero() {
        scale_view_mut(beta, &mut out);
        return Ok(());
    }

    // Small-matrix fast path: avoids packing & thread-dispatch overhead
    let ops = (rows as u128) * (cols as u128) * (inner as u128);
    if ops <= 16_384 || rows < 4 || cols < 4 || inner < 4 {
        gemm_small(alpha, lhs, rhs, beta, out);
        return Ok(());
    }

    // O(1)-probed diagonal fast paths: converts O(n³) D*B or A*D into O(n²) row/column scaling
    // with ~1 ns overhead (4 corner probes) on dense or triangular matrices.
    if rows == inner && is_diagonal_view(&lhs) {
        gemm_diag_left(alpha, lhs, rhs, beta, out);
        return Ok(());
    }
    if inner == cols && is_diagonal_view(&rhs) {
        gemm_diag_right(alpha, lhs, rhs, beta, out);
        return Ok(());
    }

    if let Some(c_sub) = SubMatMut::try_from_view_mut(&mut out) {
        gemm_sub(
            alpha,
            SubMatRef::from_view(&lhs),
            SubMatRef::from_view(&rhs),
            beta,
            c_sub,
        );
    } else {
        // Aliasing output strides (e.g. stride 0) must execute sequentially via safe indexing.
        gemm_small(alpha, lhs, rhs, beta, out);
    }
    Ok(())
}

/// Safe zero-copy GEMM operating on disjoint non-aliasing 2D submatrices:
/// `c = alpha * a * b + beta * c`.
#[allow(clippy::similar_names)]
pub(crate) fn gemm_sub<T: Ring>(
    alpha: T,
    a: SubMatRef<'_, T>,
    b: SubMatRef<'_, T>,
    beta: T,
    mut c: SubMatMut<'_, T>,
) {
    let rows = a.rows();
    let inner = a.cols();
    let cols = b.cols();
    assert_eq!(inner, b.rows());
    assert_eq!((rows, cols), (c.rows(), c.cols()));

    if rows == 0 || cols == 0 {
        return;
    }
    if inner == 0 || alpha.is_zero() {
        scale_sub_mut(beta, &mut c);
        return;
    }

    let ops = (rows as u128) * (cols as u128) * (inner as u128);
    if ops <= 16_384 || rows < 4 || cols < 4 || inner < 4 {
        gemm_small_sub(alpha, a, b, beta, c);
        return;
    }

    let pool = global_pool();
    // On Apple Silicon AMX (`T::GEMM_DIRECT_B`), a single P-core reaches ~500-1150 GF/s f32 /
    // ~300+ GF/s f64, so 128×128 runs fastest single-threaded and 256×256+ runs on 4-8 cores.
    // Non-AMX types (i32, Complex<f64>, other architectures) keep the 64³ threshold.
    let par_thresh: u128 = if T::GEMM_DIRECT_B {
        200 * 200 * 200
    } else {
        64 * 64 * 64
    };
    if pool.num_threads() > 1 && ops >= par_thresh {
        gemm_blis_parallel_shared_b(alpha, a, b, beta, c);
    } else {
        gemm_blis_single_sub(alpha, a, b, beta, c);
    }
}

/// Safe zero-copy lower-triangular symmetric rank-k update:
/// `C_lower = beta * C_lower + alpha * A * A^T` where `A` is `n × k` (row-major `cs == 1`)
/// and `C` is `n × n` (row-major `cs == 1`).
///
/// Only updates tiles intersecting the lower triangle (`row_tile + MR > col_tile`), cutting
/// compute in half vs full GEMM. Diagonal `MR × NR` tiles may also write above the diagonal
/// within their micro-tile; caller zeroes the strict upper triangle once if needed.
#[allow(clippy::too_many_lines, clippy::many_single_char_names)]
pub(crate) fn syrk_lower_sub<T: Ring>(
    alpha: T,
    a: SubMatRef<'_, T>,
    beta: T,
    mut c: SubMatMut<'_, T>,
) {
    let n = a.rows();
    let k = a.cols();
    assert_eq!((n, n), (c.rows(), c.cols()));
    assert_eq!(a.col_stride(), 1);
    assert_eq!(c.col_stride(), 1);

    if n == 0 || k == 0 || alpha.is_zero() {
        if n > 0 && beta != T::one() {
            let beta_zero = beta.is_zero();
            for i in 0..n {
                let row = &mut c.row_mut(i)[..=i];
                if beta_zero {
                    row.fill(T::zero());
                } else {
                    for cell in row {
                        *cell *= beta;
                    }
                }
            }
        }
        return;
    }

    // Small fallback: direct dot-product lower triangle
    let ops = (n as u128) * (n as u128) * (k as u128) / 2;
    if ops <= 16_384 || n < 8 || k < 4 {
        let beta_zero = beta.is_zero();
        let beta_one = beta == T::one();
        for i in 0..n {
            let a_i = a.row(i);
            let c_row = &mut c.row_mut(i)[..=i];
            for (j, cell) in c_row.iter_mut().enumerate() {
                let a_j = a.row(j);
                let dot = T::dot_contiguous(a_i, a_j);
                let prod = alpha * dot;
                *cell = if beta_zero {
                    prod
                } else if beta_one {
                    *cell + prod
                } else {
                    beta.mul_add(*cell, prod)
                };
            }
        }
        return;
    }

    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    let kc_max = T::GEMM_KC;
    let nc_max = 516usize.div_ceil(nr) * nr;
    let pool = global_pool();
    let use_parallel = pool.num_threads() > 1 && ops >= 48 * 48 * 48;

    let kc_alloc = k.min(kc_max);
    let nc_alloc = n.min(nc_max).div_ceil(nr) * nr;

    T::with_gemm_b_scratch(kc_alloc * nc_alloc, |b_pack| {
        let mut jc = 0;
        while jc < n {
            let nc = (n - jc).min(nc_max);
            let b_panels = nc.div_ceil(nr);
            // Only rows `jc..n` can have any entries in columns `jc..jc+nc` in the lower triangle!
            let row_start_global = jc;
            let active_rows = n - row_start_global;
            let row_panels = active_rows.div_ceil(mr);

            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(kc_max);
                let beta_eff = if pc == 0 { beta } else { T::one() };

                // Pack B = A[jc..jc+nc, pc..pc+kc]^T (kc × nc, col-major: rs = 1, cs = a_rs)
                let b_sub = a.submatrix(jc, pc, nc, kc).t();
                let b_pack_used = &mut b_pack[..b_panels * kc * nr];
                if use_parallel && b_panels >= 8 && kc * nc >= 16_384 {
                    let pack_chunks = pool.num_threads().min(b_panels);
                    let panels_per_chunk = b_panels.div_ceil(pack_chunks);
                    let chunk_elems = panels_per_chunk * kc * nr;
                    pool.parallel_for_chunks_mut(
                        b_pack_used,
                        chunk_elems,
                        |chunk_id, dst_slice| {
                            let p0 = chunk_id * panels_per_chunk;
                            let p1 = (p0 + panels_per_chunk).min(b_panels);
                            let j0 = p0 * nr;
                            let sub_nc = (nc - j0).min((p1 - p0) * nr);
                            pack_b(b_sub.submatrix(0, j0, kc, sub_nc), dst_slice);
                        },
                    );
                } else {
                    pack_b(b_sub, b_pack_used);
                }

                let b_pack_ro: &[T] = &b_pack[..b_panels * kc * nr];

                if use_parallel && row_panels >= 2 {
                    // Fine-grained 1-panel (`MR` rows) tasks dynamically stolen across all cores:
                    // automatically load-balances triangular row widths across P and E cores!
                    let a_alloc = mr * kc;
                    let mut c_slab =
                        c.rb_mut()
                            .submatrix_mut(row_start_global, jc, active_rows, nc);
                    c_slab.par_for_row_chunks_rev_mut(mr, |rp, mut c_row| {
                        let r0 = row_start_global + rp * mr;
                        let mr_eff = c_row.rows();
                        let max_col_in_tile = r0 + mr_eff - 1;
                        let max_jr_end = (max_col_in_tile + 1).saturating_sub(jc).min(nc);
                        let active_b_panels = max_jr_end.div_ceil(nr);
                        if active_b_panels == 0 {
                            return;
                        }

                        T::with_gemm_a_scratch(a_alloc, |a_pack| {
                            pack_a(a.submatrix(r0, pc, mr_eff, kc), a_pack);
                            let a_panel = &a_pack[..kc * mr];
                            T::with_gemm_kernel_ctx(|| {
                                for bp_idx in 0..active_b_panels {
                                    let jr = bp_idx * nr;
                                    let nr_eff = (nc - jr).min(nr);
                                    let b_off = bp_idx * kc * nr;
                                    let b_panel = &b_pack_ro[b_off..b_off + kc * nr];
                                    c_row.gemm_microkernel_at(
                                        0, jr, kc, alpha, a_panel, b_panel, beta_eff, mr_eff,
                                        nr_eff,
                                    );
                                }
                            });
                        });
                    });
                } else {
                    let a_alloc = mr * kc;
                    T::with_gemm_a_scratch(a_alloc, |a_pack| {
                        T::with_gemm_kernel_ctx(|| {
                            for rp in 0..row_panels {
                                let r0 = row_start_global + rp * mr;
                                let mr_eff = (n - r0).min(mr);
                                let max_col_in_tile = r0 + mr_eff - 1;
                                let max_jr_end = (max_col_in_tile + 1).saturating_sub(jc).min(nc);
                                let active_b_panels = max_jr_end.div_ceil(nr);
                                if active_b_panels == 0 {
                                    continue;
                                }
                                pack_a(a.submatrix(r0, pc, mr_eff, kc), a_pack);
                                let a_panel = &a_pack[..kc * mr];
                                for bp_idx in 0..active_b_panels {
                                    let jr = bp_idx * nr;
                                    let nr_eff = (nc - jr).min(nr);
                                    let b_off = bp_idx * kc * nr;
                                    let b_panel = &b_pack_ro[b_off..b_off + kc * nr];
                                    c.gemm_microkernel_at(
                                        r0,
                                        jc + jr,
                                        kc,
                                        alpha,
                                        a_panel,
                                        b_panel,
                                        beta_eff,
                                        mr_eff,
                                        nr_eff,
                                    );
                                }
                            }
                        });
                    });
                }

                pc += kc_max;
            }
            jc += nc_max;
        }
    });
}

/// Safe zero-copy lower-triangular symmetric rank-2k update:
/// `C_lower += alpha * (A * B^T + B * A^T)` where `A` and `B` are `n × k` (strided)
/// and `C` is `n × n` (row-major `cs == 1`).
///
/// Only updates micro-tiles intersecting the lower triangle (`row_tile + MR > col_tile`),
/// cutting trailing `DSYTRD` GEMM FLOPs in half vs two full GEMM calls.
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names
)]
pub(crate) fn syr2k_lower_sub<T: Ring>(
    alpha: T,
    a: SubMatRef<'_, T>,
    b: SubMatRef<'_, T>,
    mut c: SubMatMut<'_, T>,
) {
    let n = a.rows();
    let k = a.cols();
    assert_eq!((n, k), (b.rows(), b.cols()));
    assert_eq!((n, n), (c.rows(), c.cols()));
    assert_eq!(c.col_stride(), 1);

    if n == 0 || k == 0 || alpha.is_zero() {
        return;
    }

    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    // Fuse A*B^T + B*A^T = [A, B] * [B^T; A^T] into ONE pass over C_lower and ONE barrier
    // by interleaving `kc` columns of A and B into inner depth `2 * kc <= GEMM_KC`.
    let kc_max = (T::GEMM_KC / 2).max(1);
    let nc_max = 516usize.div_ceil(nr) * nr;
    let ops = (n as u128) * (n as u128) * (k as u128);
    let pool = global_pool();
    let use_parallel = pool.num_threads() > 1 && ops >= 48 * 48 * 48;

    let kc_alloc = k.min(kc_max);
    let nc_alloc = n.min(nc_max).div_ceil(nr) * nr;

    T::with_gemm_b_scratch(2 * kc_alloc * nc_alloc, |b_pack| {
        let mut jc = 0;
        while jc < n {
            let nc = (n - jc).min(nc_max);
            let b_panels = nc.div_ceil(nr);
            let row_start_global = jc;
            let active_rows = n - row_start_global;
            let row_panels = active_rows.div_ceil(mr);

            let mut pc = 0;
            while pc < k {
                let kc = (k - pc).min(kc_max);
                let kc2 = 2 * kc;
                let b_panel_stride = kc2 * nr;

                // Pack `[B^T; A^T]` into each panel's `2 * kc * nr` contiguous slot:
                // first `kc * nr` from `b`, next `kc * nr` from `a`.
                for bp_idx in 0..b_panels {
                    let jr = bp_idx * nr;
                    let nr_eff = (nc - jr).min(nr);
                    let dst = &mut b_pack[bp_idx * b_panel_stride..(bp_idx + 1) * b_panel_stride];
                    pack_b(
                        b.submatrix(jc + jr, pc, nr_eff, kc).t(),
                        &mut dst[..kc * nr],
                    );
                    pack_b(
                        a.submatrix(jc + jr, pc, nr_eff, kc).t(),
                        &mut dst[kc * nr..],
                    );
                }

                let b_pack_ro: &[T] = &b_pack[..b_panels * b_panel_stride];
                let a_alloc = mr * kc2;

                if use_parallel && row_panels >= 2 {
                    let mut c_slab =
                        c.rb_mut()
                            .submatrix_mut(row_start_global, jc, active_rows, nc);
                    c_slab.par_for_row_chunks_rev_mut(mr, |rp, mut c_row| {
                        let r0 = row_start_global + rp * mr;
                        let mr_eff = c_row.rows();
                        let max_col = r0 + mr_eff - 1;
                        let max_jr_end = (max_col + 1).saturating_sub(jc).min(nc);
                        let active_b_panels = max_jr_end.div_ceil(nr);
                        if active_b_panels == 0 {
                            return;
                        }
                        T::with_gemm_a_scratch(a_alloc, |a_pack| {
                            pack_a(a.submatrix(r0, pc, mr_eff, kc), &mut a_pack[..kc * mr]);
                            pack_a(
                                b.submatrix(r0, pc, mr_eff, kc),
                                &mut a_pack[kc * mr..kc2 * mr],
                            );
                            let a_panel = &a_pack[..kc2 * mr];
                            T::with_gemm_kernel_ctx(|| {
                                for bp_idx in 0..active_b_panels {
                                    let jr = bp_idx * nr;
                                    let nr_eff = (nc - jr).min(nr);
                                    let b_off = bp_idx * b_panel_stride;
                                    let b_panel = &b_pack_ro[b_off..b_off + b_panel_stride];
                                    c_row.gemm_microkernel_at(
                                        0,
                                        jr,
                                        kc2,
                                        alpha,
                                        a_panel,
                                        b_panel,
                                        T::one(),
                                        mr_eff,
                                        nr_eff,
                                    );
                                }
                            });
                        });
                    });
                } else {
                    T::with_gemm_a_scratch(a_alloc, |a_pack| {
                        T::with_gemm_kernel_ctx(|| {
                            for rp in 0..row_panels {
                                let r0 = row_start_global + rp * mr;
                                let mr_eff = (n - r0).min(mr);
                                let max_col = r0 + mr_eff - 1;
                                let max_jr_end = (max_col + 1).saturating_sub(jc).min(nc);
                                let active_b_panels = max_jr_end.div_ceil(nr);
                                if active_b_panels == 0 {
                                    continue;
                                }
                                pack_a(a.submatrix(r0, pc, mr_eff, kc), &mut a_pack[..kc * mr]);
                                pack_a(
                                    b.submatrix(r0, pc, mr_eff, kc),
                                    &mut a_pack[kc * mr..kc2 * mr],
                                );
                                let a_panel = &a_pack[..kc2 * mr];
                                for bp_idx in 0..active_b_panels {
                                    let jr = bp_idx * nr;
                                    let nr_eff = (nc - jr).min(nr);
                                    let b_off = bp_idx * b_panel_stride;
                                    let b_panel = &b_pack_ro[b_off..b_off + b_panel_stride];
                                    c.gemm_microkernel_at(
                                        r0,
                                        jc + jr,
                                        kc2,
                                        alpha,
                                        a_panel,
                                        b_panel,
                                        T::one(),
                                        mr_eff,
                                        nr_eff,
                                    );
                                }
                            }
                        });
                    });
                }
                pc += kc_max;
            }
            jc += nc_max;
        }
    });
}

/// O(1)-probed check for whether a square `MatrixView` has all off-diagonal entries equal to zero.
#[inline]
fn is_diagonal_view<T: Ring>(view: &MatrixView<'_, T>) -> bool {
    let (rows, cols) = view.shape();
    if rows != cols {
        return false;
    }
    if rows <= 1 {
        return true;
    }
    // 4-corner probe rejects dense, upper-triangular, lower-triangular, and anti-diagonal matrices in O(1)
    if !view[(0, 1)].is_zero()
        || !view[(1, 0)].is_zero()
        || !view[(0, rows - 1)].is_zero()
        || !view[(rows - 1, 0)].is_zero()
    {
        return false;
    }
    let data = view.data_from_offset();
    let rs = view.row_stride();
    let cs = view.col_stride();
    if cs == 1 {
        for r in 0..rows {
            let row = &data[r * rs..r * rs + rows];
            if !row[..r].iter().all(Ring::is_zero) || !row[r + 1..].iter().all(Ring::is_zero) {
                return false;
            }
        }
    } else {
        for r in 0..rows {
            let r_off = r * rs;
            for c in 0..rows {
                if c != r && !data[r_off + c * cs].is_zero() {
                    return false;
                }
            }
        }
    }
    true
}

/// Fast O(m * n) GEMM when `lhs` is diagonal: `out[i, j] = alpha * lhs[i, i] * rhs[i, j] + beta * out[i, j]`.
fn gemm_diag_left<T: Ring>(
    alpha: T,
    lhs: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    beta: T,
    mut out: MatrixViewMut<'_, T>,
) {
    let (rows, cols) = out.shape();
    let beta_zero = beta.is_zero();
    let beta_one = beta == T::one();

    if rhs.col_stride() == 1 && out.col_stride() == 1 {
        let b_data = rhs.data_from_offset();
        let b_rs = rhs.row_stride();
        let c_rs = out.row_stride();
        let c_data = out.data_from_offset_mut();
        for i in 0..rows {
            let s = alpha * lhs[(i, i)];
            let b_row = &b_data[i * b_rs..i * b_rs + cols];
            let c_row = &mut c_data[i * c_rs..i * c_rs + cols];
            if beta_zero {
                if s.is_zero() {
                    c_row.fill(T::zero());
                } else {
                    T::scale_contiguous(s, b_row, c_row);
                }
            } else if beta_one {
                if !s.is_zero() {
                    T::axpy_contiguous(s, b_row, c_row);
                }
            } else {
                for (c_cell, &b_cell) in c_row.iter_mut().zip(b_row.iter()) {
                    *c_cell = s.mul_add(b_cell, beta * *c_cell);
                }
            }
        }
    } else {
        for i in 0..rows {
            let s = alpha * lhs[(i, i)];
            for j in 0..cols {
                let prod = s * rhs[(i, j)];
                out[(i, j)] = if beta_zero {
                    prod
                } else if beta_one {
                    out[(i, j)] + prod
                } else {
                    beta.mul_add(out[(i, j)], prod)
                };
            }
        }
    }
}

/// Fast O(m * n) GEMM when `rhs` is diagonal: `out[i, j] = alpha * lhs[i, j] * rhs[j, j] + beta * out[i, j]`.
fn gemm_diag_right<T: Ring>(
    alpha: T,
    lhs: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    beta: T,
    mut out: MatrixViewMut<'_, T>,
) {
    let (rows, cols) = out.shape();
    let beta_zero = beta.is_zero();
    let beta_one = beta == T::one();
    let diag: Vec<T> = (0..cols).map(|j| alpha * rhs[(j, j)]).collect();

    if lhs.col_stride() == 1 && out.col_stride() == 1 {
        let a_data = lhs.data_from_offset();
        let a_rs = lhs.row_stride();
        let c_rs = out.row_stride();
        let c_data = out.data_from_offset_mut();
        for i in 0..rows {
            let a_row = &a_data[i * a_rs..i * a_rs + cols];
            let c_row = &mut c_data[i * c_rs..i * c_rs + cols];
            if beta_zero {
                T::mul_contiguous(a_row, &diag, c_row);
            } else if beta_one {
                for ((c_cell, &a_cell), &dj) in c_row.iter_mut().zip(a_row.iter()).zip(diag.iter())
                {
                    *c_cell = a_cell.mul_add(dj, *c_cell);
                }
            } else {
                for ((c_cell, &a_cell), &dj) in c_row.iter_mut().zip(a_row.iter()).zip(diag.iter())
                {
                    *c_cell = a_cell.mul_add(dj, beta * *c_cell);
                }
            }
        }
    } else {
        for i in 0..rows {
            for (j, &dj) in diag.iter().enumerate() {
                let prod = lhs[(i, j)] * dj;
                out[(i, j)] = if beta_zero {
                    prod
                } else if beta_one {
                    out[(i, j)] + prod
                } else {
                    beta.mul_add(out[(i, j)], prod)
                };
            }
        }
    }
}

fn scale_view_mut<T: Ring>(beta: T, out: &mut MatrixViewMut<'_, T>) {
    if beta == T::one() {
        return;
    }
    if beta.is_zero() {
        out.fill(T::zero());
        return;
    }
    let (rows, cols) = out.shape();
    for r in 0..rows {
        for col in 0..cols {
            out[(r, col)] *= beta;
        }
    }
}

fn scale_sub_mut<T: Ring>(beta: T, out: &mut SubMatMut<'_, T>) {
    if beta == T::one() {
        return;
    }
    let rows = out.rows();
    let cols = out.cols();
    let beta_zero = beta.is_zero();
    if out.col_stride() == 1 {
        for r in 0..rows {
            let row = out.row_mut(r);
            if beta_zero {
                row.fill(T::zero());
            } else {
                for cell in row {
                    *cell *= beta;
                }
            }
        }
    } else {
        for r in 0..rows {
            for c in 0..cols {
                let cell = out.get_mut(r, c);
                if beta_zero {
                    *cell = T::zero();
                } else {
                    *cell *= beta;
                }
            }
        }
    }
}

/// Fast direct IKJ loop for small matrices (no packing allocation).
fn gemm_small<T: Ring>(
    alpha: T,
    lhs: MatrixView<'_, T>,
    rhs: MatrixView<'_, T>,
    beta: T,
    mut out: MatrixViewMut<'_, T>,
) {
    let (rows, inner) = lhs.shape();
    let cols = rhs.cols();

    // Fast path when A, B, C are all row-contiguous (`col_stride == 1`)
    if lhs.col_stride() == 1 && rhs.col_stride() == 1 && out.col_stride() == 1 {
        let a_data = lhs.data_from_offset();
        let a_row_stride = lhs.row_stride();
        let b_data = rhs.data_from_offset();
        let b_row_stride = rhs.row_stride();
        let c_row_stride = out.row_stride();
        let c_data = out.data_from_offset_mut();
        let beta_zero = beta.is_zero();
        let beta_one = beta == T::one();
        for i in 0..rows {
            let c_row = &mut c_data[i * c_row_stride..i * c_row_stride + cols];
            if beta_zero {
                c_row.fill(T::zero());
            } else if !beta_one {
                for x in c_row.iter_mut() {
                    *x *= beta;
                }
            }
            let a_row = &a_data[i * a_row_stride..i * a_row_stride + inner];
            for (p, &a_val) in a_row.iter().enumerate() {
                let aip = alpha * a_val;
                if !aip.is_zero() {
                    let b_row = &b_data[p * b_row_stride..p * b_row_stride + cols];
                    for (c_cell, &b_cell) in c_row.iter_mut().zip(b_row) {
                        *c_cell = aip.mul_add(b_cell, *c_cell);
                    }
                }
            }
        }
        return;
    }

    // General strided small path
    scale_view_mut(beta, &mut out);
    for i in 0..rows {
        for p in 0..inner {
            let aip = alpha * lhs[(i, p)];
            if !aip.is_zero() {
                for j in 0..cols {
                    let prev = out[(i, j)];
                    out[(i, j)] = aip.mul_add(rhs[(p, j)], prev);
                }
            }
        }
    }
}

/// Fast direct IKJ loop for small `SubMatRef`/`SubMatMut` submatrices (100% safe).
fn gemm_small_sub<T: Ring>(
    alpha: T,
    a: SubMatRef<'_, T>,
    b: SubMatRef<'_, T>,
    beta: T,
    mut c: SubMatMut<'_, T>,
) {
    let rows = a.rows();
    let inner = a.cols();
    let cols = b.cols();

    if a.col_stride() == 1 && b.col_stride() == 1 && c.col_stride() == 1 {
        let beta_zero = beta.is_zero();
        let beta_one = beta == T::one();
        for i in 0..rows {
            let c_row = c.row_mut(i);
            if beta_zero {
                c_row.fill(T::zero());
            } else if !beta_one {
                for x in c_row.iter_mut() {
                    *x *= beta;
                }
            }
            let a_row = a.row(i);
            for (p, &a_val) in a_row.iter().enumerate() {
                let aip = alpha * a_val;
                if !aip.is_zero() {
                    let b_row = b.row(p);
                    for (c_cell, &b_cell) in c_row.iter_mut().zip(b_row) {
                        *c_cell = aip.mul_add(b_cell, *c_cell);
                    }
                }
            }
        }
        return;
    }

    scale_sub_mut(beta, &mut c);
    for i in 0..rows {
        for p in 0..inner {
            let aip = alpha * a.get(i, p);
            if !aip.is_zero() {
                for j in 0..cols {
                    let prev = c.get(i, j);
                    c.set(i, j, aip.mul_add(b.get(p, j), prev));
                }
            }
        }
    }
}

// ============================================================================
// High-Performance SIMD-Accelerated Packing
// ============================================================================

/// Largest micro-panel width (`GEMM_MR` / `GEMM_NR`) routed through the slice-based
/// fast packing hooks; wider custom panels fall back to the generic strided path.
const MAX_PANEL: usize = 32;

/// Packs an `mc × kc` block of `A` into contiguous `MR`-tall micro-panels:
/// panel `ir / MR` stores `kc` columns of height `MR`, zero-padded at the bottom edge.
#[inline]
fn pack_a<T: Ring>(a: SubMatRef<'_, T>, out: &mut [T]) {
    let mc = a.rows();
    let kc = a.cols();
    let a_row_stride = a.row_stride();
    let a_col_stride = a.col_stride();
    let mr = T::GEMM_MR;
    let panels = mc.div_ceil(mr);
    assert!(out.len() >= panels * kc * mr);
    if mc == 0 || kc == 0 {
        return;
    }
    let zero = T::zero();
    let mut dst_off = 0;
    let mut i = 0;

    if a_row_stride == 1 {
        // Fast path when A is transposed / column-major (`a_row_stride == 1`): contiguous slices!
        let a_t = a.t();
        while i + mr <= mc {
            for p in 0..kc {
                let col = a_t.row(p);
                out[dst_off..dst_off + mr].copy_from_slice(&col[i..i + mr]);
                dst_off += mr;
            }
            i += mr;
        }
        if i < mc {
            let rem = mc - i;
            for p in 0..kc {
                let col = a_t.row(p);
                out[dst_off..dst_off + rem].copy_from_slice(&col[i..i + rem]);
                out[dst_off + rem..dst_off + mr].fill(zero);
                dst_off += mr;
            }
        }
    } else if a_col_stride == 1 && mr <= MAX_PANEL {
        // Fast transposed path when A is row-major (`a_col_stride == 1`): hand the kernel
        // `mr` disjoint row slices (never a slice spanning across rows).
        let mut rows: [&[T]; MAX_PANEL] = [&[]; MAX_PANEL];
        while i + mr <= mc {
            for (r, slot) in rows[..mr].iter_mut().enumerate() {
                *slot = a.row(i + r);
            }
            T::pack_a_panel(&rows[..mr], kc, &mut out[dst_off..dst_off + kc * mr]);
            dst_off += kc * mr;
            i += mr;
        }
        if i < mc {
            let rem = mc - i;
            for p in 0..kc {
                for r in 0..rem {
                    out[dst_off + r] = a.row(i + r)[p];
                }
                out[dst_off + rem..dst_off + mr].fill(zero);
                dst_off += mr;
            }
        }
    } else {
        while i + mr <= mc {
            for p in 0..kc {
                for r in 0..mr {
                    out[dst_off + r] = a.get(i + r, p);
                }
                dst_off += mr;
            }
            i += mr;
        }
        if i < mc {
            let rem = mc - i;
            for p in 0..kc {
                for r in 0..rem {
                    out[dst_off + r] = a.get(i + r, p);
                }
                out[dst_off + rem..dst_off + mr].fill(zero);
                dst_off += mr;
            }
        }
    }
}

/// Packs a `kc × nc` block of `B` into contiguous `NR`-wide micro-panels:
/// panel `jr / NR` stores `kc` rows of width `NR`, zero-padded at the right edge.
#[inline]
fn pack_b<T: Ring>(b: SubMatRef<'_, T>, out: &mut [T]) {
    let kc = b.rows();
    let nc = b.cols();
    let b_row_stride = b.row_stride();
    let b_col_stride = b.col_stride();
    let nr = T::GEMM_NR;
    let panels = nc.div_ceil(nr);
    assert!(out.len() >= panels * kc * nr);
    if kc == 0 || nc == 0 {
        return;
    }
    let zero = T::zero();

    if b_col_stride == 1 {
        const STRIP: usize = 4;
        // Fast path when B is row-major (`b_col_stride == 1`):
        // Stream sequentially across each row `p` in strips of up to 8 panels so every
        // 64-byte cache line of `B` is consumed contiguously (avoids L1/TLB thrashing
        // when `b_row_stride` is a large power-of-2 multiple like 16 KiB).
        let full_panels = nc / nr;
        let mut p_blk = 0;
        while p_blk < full_panels {
            let p_cnt = (full_panels - p_blk).min(STRIP);
            let j_base = p_blk * nr;
            let out_strip = &mut out[p_blk * kc * nr..(p_blk + p_cnt) * kc * nr];
            for p in 0..kc {
                let src_row = &b.row(p)[j_base..j_base + p_cnt * nr];
                for q in 0..p_cnt {
                    let d_off = q * kc * nr + p * nr;
                    out_strip[d_off..d_off + nr].copy_from_slice(&src_row[q * nr..q * nr + nr]);
                }
            }
            p_blk += p_cnt;
        }
        let j = full_panels * nr;
        if j < nc {
            let rem = nc - j;
            let out_rem = &mut out[full_panels * kc * nr..(full_panels + 1) * kc * nr];
            for p in 0..kc {
                let dst = &mut out_rem[p * nr..(p + 1) * nr];
                dst[..rem].copy_from_slice(&b.row(p)[j..j + rem]);
                dst[rem..].fill(zero);
            }
        }
    } else if b_row_stride == 1 && nr <= MAX_PANEL {
        // Fast transposed path when B is transposed / column-major (`b_row_stride == 1`):
        // columns of `B` are contiguous rows of `B^T`.
        let b_t = b.t();
        let mut cols: [&[T]; MAX_PANEL] = [&[]; MAX_PANEL];
        let mut dst_off = 0;
        let mut j = 0;
        while j + nr <= nc {
            for (c, slot) in cols[..nr].iter_mut().enumerate() {
                *slot = b_t.row(j + c);
            }
            T::pack_b_panel(&cols[..nr], kc, &mut out[dst_off..dst_off + kc * nr]);
            dst_off += kc * nr;
            j += nr;
        }
        if j < nc {
            let rem = nc - j;
            for p in 0..kc {
                for col in 0..rem {
                    out[dst_off + col] = b_t.row(j + col)[p];
                }
                out[dst_off + rem..dst_off + nr].fill(zero);
                dst_off += nr;
            }
        }
    } else {
        let mut dst_off = 0;
        let mut j = 0;
        while j + nr <= nc {
            for p in 0..kc {
                for col in 0..nr {
                    out[dst_off + col] = b.get(p, j + col);
                }
                dst_off += nr;
            }
            j += nr;
        }
        if j < nc {
            let rem = nc - j;
            for p in 0..kc {
                for col in 0..rem {
                    out[dst_off + col] = b.get(p, j + col);
                }
                out[dst_off + rem..dst_off + nr].fill(zero);
                dst_off += nr;
            }
        }
    }
}

// ============================================================================
// Single-Threaded BLIS Macro-Kernel (Zero-Allocation via Thread-Local Scratch)
// ============================================================================

fn gemm_blis_block<T: Ring>(
    alpha: T,
    a: SubMatRef<'_, T>,
    b: SubMatRef<'_, T>,
    beta: T,
    mut c: SubMatMut<'_, T>,
    a_pack: &mut [T],
    b_pack: &mut [T],
) {
    let rows = a.rows();
    let inner = a.cols();
    let cols = b.cols();

    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    let mc_max = T::GEMM_MC;
    let kc_max = T::GEMM_KC;
    let nc_max = T::GEMM_NC;

    let direct_b = T::GEMM_DIRECT_B && b.col_stride() == 1 && cols.is_multiple_of(nr);

    let mut jc = 0;
    while jc < cols {
        let nc = (cols - jc).min(nc_max);
        let mut pc = 0;
        while pc < inner {
            let kc = (inner - pc).min(kc_max);
            let beta_eff = if pc == 0 { beta } else { T::one() };
            let b_block = b.submatrix(pc, jc, kc, nc);

            if !direct_b {
                pack_b(b_block, b_pack);
            }

            let mut ic = 0;
            while ic < rows {
                let mc = (rows - ic).min(mc_max);
                pack_a(a.submatrix(ic, pc, mc, kc), a_pack);

                let mut jr = 0;
                let mut b_off = 0;
                while jr < nc {
                    let nr_eff = (nc - jr).min(nr);
                    let mut ir = 0;
                    let mut a_off = 0;
                    if direct_b {
                        while ir < mc {
                            let mr_eff = (mc - ir).min(mr);
                            let a_panel = &a_pack[a_off..a_off + kc * mr];
                            c.gemm_microkernel_strided_b_at(
                                ic + ir,
                                jc + jr,
                                kc,
                                alpha,
                                a_panel,
                                b_block,
                                jr,
                                beta_eff,
                                mr_eff,
                                nr_eff,
                            );
                            ir += mr;
                            a_off += kc * mr;
                        }
                    } else {
                        let b_panel = &b_pack[b_off..b_off + kc * nr];
                        while ir < mc {
                            let mr_eff = (mc - ir).min(mr);
                            let a_panel = &a_pack[a_off..a_off + kc * mr];
                            c.gemm_microkernel_at(
                                ic + ir,
                                jc + jr,
                                kc,
                                alpha,
                                a_panel,
                                b_panel,
                                beta_eff,
                                mr_eff,
                                nr_eff,
                            );
                            ir += mr;
                            a_off += kc * mr;
                        }
                    }
                    jr += nr;
                    b_off += kc * nr;
                }
                ic += mc_max;
            }
            pc += kc_max;
        }
        jc += nc_max;
    }
}

fn gemm_blis_single_sub<T: Ring>(
    alpha: T,
    a: SubMatRef<'_, T>,
    b: SubMatRef<'_, T>,
    beta: T,
    c: SubMatMut<'_, T>,
) {
    let rows = a.rows();
    let inner = a.cols();
    let cols = b.cols();
    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    let mc_alloc = rows.min(T::GEMM_MC).div_ceil(mr) * mr;
    let kc_alloc = inner.min(T::GEMM_KC);
    let nc_alloc = cols.min(T::GEMM_NC).div_ceil(nr) * nr;

    let direct_b = T::GEMM_DIRECT_B && b.col_stride() == 1 && cols.is_multiple_of(nr);
    let b_len = if direct_b { 0 } else { kc_alloc * nc_alloc };

    T::with_gemm_scratch(mc_alloc * kc_alloc, b_len, |a_pack, b_pack| {
        T::with_gemm_kernel_ctx(|| {
            gemm_blis_block(alpha, a, b, beta, c, a_pack, b_pack);
        });
    });
}

// ============================================================================
// Multi-Threaded BLIS Macro-Kernel (Shared L2 B-Pack + Dynamic M/N Tile Stealing)
// ============================================================================

#[allow(clippy::too_many_lines)]
fn gemm_blis_parallel_shared_b<T: Ring>(
    alpha: T,
    a: SubMatRef<'_, T>,
    b: SubMatRef<'_, T>,
    beta: T,
    mut c: SubMatMut<'_, T>,
) {
    let rows = a.rows();
    let inner = a.cols();
    let cols = b.cols();

    let pool = global_pool();
    let n_threads = pool.num_threads();
    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    let kc_max = T::GEMM_KC;

    let elem_bytes = std::mem::size_of::<T>().max(1);
    let direct_b = T::GEMM_DIRECT_B
        && b.col_stride() == 1
        && cols.is_multiple_of(nr)
        && !(elem_bytes == 4 && b.row_stride() * elem_bytes >= 8192);
    let ops = (rows as u128) * (cols as u128) * (inner as u128);
    // On heterogeneous Apple Silicon AMX, cap small f32 GEMMs (<= 256^3, 4-8 row panels)
    // to 4 threads so E-cores don't stall tiny barriers; f64 uses all cores (P+E AMX clusters)
    // with 2x column splitting on 128x128 to saturate both clusters.
    let active_threads = if T::GEMM_DIRECT_B && elem_bytes == 4 && ops <= 256 * 256 * 256 {
        n_threads.min(4)
    } else {
        n_threads
    };

    // Pick balanced `nc_max` so `rows * nc_max * sizeof(T)` fits in L2
    // and column slabs are evenly sized (avoids tiny trailing remainder slabs on square matrices).
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    let (l2_budget_bytes, max_nc_cap) = (8 * 1024 * 1024, 1024usize);
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    let (l2_budget_bytes, max_nc_cap) = (6 * 1024 * 1024, 516usize);
    let l2_budget_cols = l2_budget_bytes / (rows.max(1) * elem_bytes);
    let raw_nc_max = l2_budget_cols.clamp(T::GEMM_NC, max_nc_cap).div_ceil(nr) * nr;
    let num_slabs = cols.div_ceil(raw_nc_max).max(1);
    let nc_max = cols.div_ceil(num_slabs).div_ceil(nr) * nr;

    let kc_alloc = inner.min(kc_max);
    let nc_alloc = cols.min(nc_max).div_ceil(nr) * nr;

    let b_scratch_len = if direct_b { 0 } else { kc_alloc * nc_alloc };

    // Borrow caller's B-pack TLS once; inside `parallel_for`, workers use guided self-scheduling:
    // bulk tasks pack `big_p` (`2..=3`) A-panels into L1d (2-3x L1d reuse of `b_panel`, cutting
    // L2 traffic), while the final tail shrinks to 1-panel (and half-width) tasks so E-cores
    // finish without stalling P-cores at the barrier.
    T::with_gemm_b_scratch(b_scratch_len, |b_pack| {
        let mut jc = 0;
        while jc < cols {
            let nc = (cols - jc).min(nc_max);
            let b_panels = nc.div_ceil(nr);
            let row_panels = rows.div_ceil(mr);

            // Max A-panels that keep `a_pack` L1d-hot (128 KiB P-core L1d on Apple Silicon).
            let l1_budget = if T::GEMM_DIRECT_B {
                128 * 1024
            } else {
                48 * 1024
            };
            let max_p_l1 = (l1_budget / (kc_alloc.max(1) * mr * elem_bytes)).clamp(1, 4);
            let (big_p, big_tasks, tail_panels, tail_col_splits) =
                if row_panels >= active_threads * 6 && max_p_l1 >= 2 {
                    let bp = if row_panels >= active_threads * 16 {
                        max_p_l1.min(3)
                    } else {
                        2
                    };
                    // Reserve ~25% of row panels (at least 2 * active_threads panels) for fine-grained tail
                    let reserve = (row_panels / 4).max(active_threads * 2).min(row_panels);
                    let bulk_p = row_panels - reserve;
                    let bt = bulk_p / bp;
                    let tp = row_panels - bt * bp;
                    let tcs = if b_panels >= 16 {
                        4
                    } else if b_panels >= 8 {
                        2
                    } else {
                        1
                    };
                    (bp, bt, tp, tcs)
                } else if active_threads > 4 && row_panels >= active_threads * 2 && b_panels >= 8 {
                    // Guided tail splitting even when `big_p == 1`: prevents E-core tail stalls
                    // on 512×512 and 1024×1024 f32 (16–32 row panels) without re-packing A for
                    // the bulk 75%.
                    let reserve = (row_panels / 4).max(active_threads / 2).min(row_panels);
                    let bt = row_panels - reserve;
                    let tcs = if b_panels >= 16 { 4 } else { 2 };
                    (1, bt, reserve, tcs)
                } else if row_panels >= active_threads {
                    // On small Apple Silicon f64 AMX GEMMs (e.g. 128×128 on 8 threads), split
                    // columns in 2 so E-cores take tiny tiles and both P+E AMX clusters finish
                    // together without tail stalls.
                    let tcs = if T::GEMM_DIRECT_B
                        && active_threads > 4
                        && ops <= 256 * 256 * 256
                        && b_panels >= 4
                    {
                        2
                    } else {
                        1
                    };
                    (1, 0, row_panels, tcs)
                } else {
                    let cs = active_threads
                        .div_ceil(row_panels.max(1))
                        .min(b_panels)
                        .max(1);
                    (1, 0, row_panels, cs)
                };

            let tail_bp_per_tile = b_panels.div_ceil(tail_col_splits).max(1);
            let tail_col_tiles = b_panels.div_ceil(tail_bp_per_tile);
            let bulk_row_panels = big_tasks * big_p;

            let mut pc = 0;
            while pc < inner {
                let kc = (inner - pc).min(kc_max);
                let beta_eff = if pc == 0 { beta } else { T::one() };
                let b_block = b.submatrix(pc, jc, kc, nc);

                // Step 1: Pack `B[pc..pc+kc, jc..jc+nc]` ONCE unless reading row-major `B` directly
                if !direct_b {
                    let b_pack_used = &mut b_pack[..b_panels * kc * nr];
                    if b_panels >= 8 && kc * nc * elem_bytes >= 256 * 1024 {
                        let pack_chunks = n_threads.min(b_panels);
                        let panels_per_chunk = b_panels.div_ceil(pack_chunks);
                        let chunk_elems = panels_per_chunk * kc * nr;
                        pool.parallel_for_chunks_mut(
                            b_pack_used,
                            chunk_elems,
                            |chunk_id, dst_slice| {
                                let p0 = chunk_id * panels_per_chunk;
                                let p1 = (p0 + panels_per_chunk).min(b_panels);
                                let j0 = p0 * nr;
                                let sub_nc = (nc - j0).min((p1 - p0) * nr);
                                pack_b(b_block.submatrix(0, j0, kc, sub_nc), dst_slice);
                            },
                        );
                    } else {
                        pack_b(b_block, b_pack_used);
                    }
                }

                // Freeze `b_pack` as shared read-only slice for all worker threads
                let b_pack_ro: &[T] = if direct_b {
                    &[]
                } else {
                    &b_pack[..b_panels * kc * nr]
                };
                let a_alloc = big_p * mr * kc;

                // Step 2: Guided self-scheduling over bulk multi-panel tasks + fine-grained tail
                let mut c_slab = c.rb_mut().submatrix_mut(0, jc, rows, nc);
                c_slab.par_for_guided_tiles_capped_mut::<[T], _, _>(
                    active_threads,
                    big_tasks,
                    big_p * mr,
                    tail_panels,
                    mr,
                    tail_col_tiles,
                    tail_bp_per_tile * nr,
                    |body| {
                        T::with_gemm_a_scratch(a_alloc, |a_pack| {
                            T::with_gemm_kernel_ctx(|| body(a_pack));
                        });
                    },
                    |a_pack, tile_id, mut c_tile| {
                        let (r0, sub_rows, p0, p1) = if tile_id < big_tasks {
                            let r0 = tile_id * big_p * mr;
                            let sub_rows = c_tile.rows();
                            (r0, sub_rows, 0, b_panels)
                        } else {
                            let rem = tile_id - big_tasks;
                            let rp = bulk_row_panels + rem / tail_col_tiles;
                            let ct = rem % tail_col_tiles;
                            let r0 = rp * mr;
                            let sub_rows = c_tile.rows();
                            let p0 = ct * tail_bp_per_tile;
                            let p1 = (p0 + tail_bp_per_tile).min(b_panels);
                            (r0, sub_rows, p0, p1)
                        };

                        pack_a(a.submatrix(r0, pc, sub_rows, kc), a_pack);

                        for bp_idx in p0..p1 {
                            let jr_local = (bp_idx - p0) * nr;
                            let nr_eff = (c_tile.cols() - jr_local).min(nr);
                            let mut ir = 0;
                            let mut a_off = 0;
                            if direct_b {
                                while ir < sub_rows {
                                    let mr_eff = (sub_rows - ir).min(mr);
                                    let a_panel = &a_pack[a_off..a_off + kc * mr];
                                    c_tile.gemm_microkernel_strided_b_at(
                                        ir,
                                        jr_local,
                                        kc,
                                        alpha,
                                        a_panel,
                                        b_block,
                                        bp_idx * nr,
                                        beta_eff,
                                        mr_eff,
                                        nr_eff,
                                    );
                                    ir += mr;
                                    a_off += kc * mr;
                                }
                            } else {
                                let b_off = bp_idx * kc * nr;
                                let b_panel = &b_pack_ro[b_off..b_off + kc * nr];
                                while ir < sub_rows {
                                    let mr_eff = (sub_rows - ir).min(mr);
                                    let a_panel = &a_pack[a_off..a_off + kc * mr];
                                    c_tile.gemm_microkernel_at(
                                        ir, jr_local, kc, alpha, a_panel, b_panel, beta_eff,
                                        mr_eff, nr_eff,
                                    );
                                    ir += mr;
                                    a_off += kc * mr;
                                }
                            }
                        }
                    },
                );

                pc += kc_max;
            }
            jc += nc_max;
        }
    });
}

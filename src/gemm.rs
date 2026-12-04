//! High-performance BLIS-style cache-blocked, multi-threaded generic GEMM engine.
//!
//! Computes `C = alpha * A * B + beta * C` for arbitrary strided [`MatrixView`] / [`MatrixViewMut`]
//! over any `T: Ring`, automatically dispatching to zero-cost specialized SIMD micro-kernels
//! for `f32`, `f64`, and `i32`, and scaling across all cores via [`crate::ThreadPool`].

use crate::error::{MatrixError, Result};
use crate::matrix::Matrix;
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

    let pool = global_pool();
    let can_parallel = pool.num_threads() > 1 && ops >= 64 * 64 * 64 && is_non_aliasing_view(&out);

    let a_data = lhs.data_from_offset();
    let a_rs = lhs.row_stride();
    let a_cs = lhs.col_stride();
    let b_data = rhs.data_from_offset();
    let b_rs = rhs.row_stride();
    let b_cs = rhs.col_stride();
    let c_rs = out.row_stride();
    let c_cs = out.col_stride();
    let c_data = out.data_from_offset_mut();

    if can_parallel {
        gemm_blis_parallel_slices(
            rows, cols, inner, alpha, a_data, a_rs, a_cs, b_data, b_rs, b_cs, beta, c_data, c_rs,
            c_cs,
        );
    } else {
        gemm_blis_single_slices(
            rows, cols, inner, alpha, a_data, a_rs, a_cs, b_data, b_rs, b_cs, beta, c_data, c_rs,
            c_cs,
        );
    }
    Ok(())
}

/// Internal zero-copy GEMM operating on raw pointers to disjoint submatrices of a buffer.
///
/// # Safety
/// - `a_ptr` must be valid for reads up to `(rows - 1) * a_rs + (inner - 1) * a_cs + 1` elements.
/// - `b_ptr` must be valid for reads up to `(inner - 1) * b_rs + (cols - 1) * b_cs + 1` elements.
/// - `c_ptr` must be valid for non-aliasing reads/writes up to `(rows - 1) * c_rs + (cols - 1) * c_cs + 1` elements,
///   and the elements of `C` must be strictly disjoint from the elements read in `A` and `B`.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) unsafe fn gemm_raw<T: Ring>(
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: T,
    a_ptr: *const T,
    a_rs: usize,
    a_cs: usize,
    b_ptr: *const T,
    b_rs: usize,
    b_cs: usize,
    beta: T,
    c_ptr: *mut T,
    c_rs: usize,
    c_cs: usize,
) {
    if rows == 0 || cols == 0 || inner == 0 || alpha.is_zero() {
        if rows > 0 && cols > 0 && beta != T::one() {
            let beta_zero = beta.is_zero();
            for r in 0..rows {
                for c in 0..cols {
                    let p = unsafe { c_ptr.add(r * c_rs + c * c_cs) };
                    unsafe {
                        if beta_zero {
                            *p = T::zero();
                        } else {
                            *p *= beta;
                        }
                    }
                }
            }
        }
        return;
    }

    let a_span = (rows - 1) * a_rs + (inner - 1) * a_cs + 1;
    let b_span = (inner - 1) * b_rs + (cols - 1) * b_cs + 1;
    let c_span = (rows - 1) * c_rs + (cols - 1) * c_cs + 1;

    let a_data = unsafe { std::slice::from_raw_parts(a_ptr, a_span) };
    let b_data = unsafe { std::slice::from_raw_parts(b_ptr, b_span) };
    let c_data = unsafe { std::slice::from_raw_parts_mut(c_ptr, c_span) };

    let ops = (rows as u128) * (cols as u128) * (inner as u128);
    if ops <= 16_384 || rows < 4 || cols < 4 || inner < 4 {
        let lhs = MatrixView {
            data: a_data,
            offset: 0,
            rows,
            cols: inner,
            row_stride: a_rs,
            col_stride: a_cs,
        };
        let rhs = MatrixView {
            data: b_data,
            offset: 0,
            rows: inner,
            cols,
            row_stride: b_rs,
            col_stride: b_cs,
        };
        let out = MatrixViewMut {
            data: c_data,
            offset: 0,
            rows,
            cols,
            row_stride: c_rs,
            col_stride: c_cs,
        };
        gemm_small(alpha, lhs, rhs, beta, out);
        return;
    }

    let pool = global_pool();
    let can_parallel = pool.num_threads() > 1 && ops >= 64 * 64 * 64;
    if can_parallel {
        gemm_blis_parallel_slices(
            rows, cols, inner, alpha, a_data, a_rs, a_cs, b_data, b_rs, b_cs, beta, c_data, c_rs,
            c_cs,
        );
    } else {
        gemm_blis_single_slices(
            rows, cols, inner, alpha, a_data, a_rs, a_cs, b_data, b_rs, b_cs, beta, c_data, c_rs,
            c_cs,
        );
    }
}

/// Internal zero-copy lower-triangular symmetric rank-k update:
/// `C_lower = beta * C_lower + alpha * A * A^T` where `A` is `n × k` and `C` is `n × n`.
///
/// Only updates tiles intersecting the lower triangle (`row_tile + MR > col_tile`), cutting
/// compute in half vs full GEMM. Diagonal `MR × NR` tiles may also write above the diagonal
/// within their micro-tile; caller zeroes the strict upper triangle once if needed.
///
/// # Safety
/// - `a_ptr` must be valid for reads up to `(n - 1) * a_rs + (k - 1) + 1` elements (row-major `a_cs == 1`).
/// - `c_ptr` must be valid for non-aliasing reads/writes up to `(n - 1) * c_rs + (n - 1) + 1` elements
///   (row-major `c_cs == 1`), strictly disjoint from `A`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) unsafe fn syrk_lower_raw<T: Ring>(
    n: usize,
    k: usize,
    alpha: T,
    a_ptr: *const T,
    a_rs: usize,
    beta: T,
    c_ptr: *mut T,
    c_rs: usize,
) {
    if n == 0 || k == 0 || alpha.is_zero() {
        if n > 0 && beta != T::one() {
            let beta_zero = beta.is_zero();
            for i in 0..n {
                for j in 0..=i {
                    let p = unsafe { c_ptr.add(i * c_rs + j) };
                    unsafe {
                        if beta_zero {
                            *p = T::zero();
                        } else {
                            *p *= beta;
                        }
                    }
                }
            }
        }
        return;
    }

    let a_span = (n - 1) * a_rs + k;
    let c_span = (n - 1) * c_rs + n;
    let a_data = unsafe { std::slice::from_raw_parts(a_ptr, a_span) };
    let c_slice = unsafe { std::slice::from_raw_parts_mut(c_ptr, c_span) };

    // Small fallback: direct dot-product lower triangle
    let ops = (n as u128) * (n as u128) * (k as u128) / 2;
    if ops <= 16_384 || n < 8 || k < 4 {
        let beta_zero = beta.is_zero();
        let beta_one = beta == T::one();
        for i in 0..n {
            let a_i = &a_data[i * a_rs..i * a_rs + k];
            let c_row = &mut c_slice[i * c_rs..=(i * c_rs + i)];
            for (j, cell) in c_row.iter_mut().enumerate() {
                let a_j = &a_data[j * a_rs..j * a_rs + k];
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
    let c_len = c_slice.len();
    let c_base = SyncMutPtr(c_slice.as_mut_ptr());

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

                // Pack B = A[jc..jc+nc, pc..pc+kc]^T (column-major: b_row_stride = 1, b_col_stride = a_rs)
                let b_block = &a_data[jc * a_rs + pc..];
                if use_parallel && b_panels >= 8 && kc * nc >= 16_384 {
                    let pack_chunks = pool.num_threads().min(b_panels);
                    let panels_per_chunk = b_panels.div_ceil(pack_chunks);
                    let b_pack_base = SyncMutPtr(b_pack.as_mut_ptr());
                    pool.parallel_for(pack_chunks, |chunk_id| {
                        let p0 = chunk_id * panels_per_chunk;
                        if p0 >= b_panels {
                            return;
                        }
                        let p1 = (p0 + panels_per_chunk).min(b_panels);
                        let j0 = p0 * nr;
                        let sub_nc = (nc - j0).min((p1 - p0) * nr);
                        let dst_off = p0 * kc * nr;
                        let dst_len = (p1 - p0) * kc * nr;
                        let dst_slice = unsafe {
                            let p = b_pack_base;
                            std::slice::from_raw_parts_mut(p.0.add(dst_off), dst_len)
                        };
                        pack_b(kc, sub_nc, &b_block[j0 * a_rs..], 1, a_rs, dst_slice);
                    });
                } else {
                    pack_b(kc, nc, b_block, 1, a_rs, b_pack);
                }

                let b_pack_ro: &[T] = &b_pack[..b_panels * kc * nr];
                let a_pc_base = &a_data[pc..];

                if use_parallel && row_panels >= 2 {
                    // Fine-grained 1-panel (`MR` rows) tasks dynamically stolen across all cores:
                    // automatically load-balances triangular row widths across P and E cores!
                    let a_alloc = mr * kc;
                    pool.parallel_for(row_panels, |task_id| {
                        // Longest-processing-time-first (widest bottom rows first) eliminates tail stalls
                        let rp = row_panels - 1 - task_id;
                        let r0 = row_start_global + rp * mr;
                        let mr_eff = (n - r0).min(mr);
                        let max_col_in_tile = r0 + mr_eff - 1;
                        let max_jr_end = (max_col_in_tile + 1).saturating_sub(jc).min(nc);
                        let active_b_panels = max_jr_end.div_ceil(nr);
                        if active_b_panels == 0 {
                            return;
                        }

                        T::with_gemm_a_scratch(a_alloc, |a_pack| {
                            pack_a(mr_eff, kc, &a_pc_base[r0 * a_rs..], a_rs, 1, a_pack);
                            let a_panel = &a_pack[..kc * mr];
                            for bp_idx in 0..active_b_panels {
                                let jr = bp_idx * nr;
                                let nr_eff = (nc - jr).min(nr);
                                let b_off = bp_idx * kc * nr;
                                let b_panel = &b_pack_ro[b_off..b_off + kc * nr];
                                let c_off = r0 * c_rs + (jc + jr);
                                // SAFETY: Distinct `rp` tasks own disjoint rows `[r0..r0+mr_eff)`.
                                let c_sub = unsafe {
                                    let p = c_base;
                                    std::slice::from_raw_parts_mut(p.0.add(c_off), c_len - c_off)
                                };
                                T::gemm_microkernel(
                                    kc, alpha, a_panel, b_panel, beta_eff, c_sub, c_rs, 1, mr_eff,
                                    nr_eff,
                                );
                            }
                        });
                    });
                } else {
                    let a_alloc = mr * kc;
                    T::with_gemm_a_scratch(a_alloc, |a_pack| {
                        for rp in 0..row_panels {
                            let r0 = row_start_global + rp * mr;
                            let mr_eff = (n - r0).min(mr);
                            let max_col_in_tile = r0 + mr_eff - 1;
                            let max_jr_end = (max_col_in_tile + 1).saturating_sub(jc).min(nc);
                            let active_b_panels = max_jr_end.div_ceil(nr);
                            if active_b_panels == 0 {
                                continue;
                            }
                            pack_a(mr_eff, kc, &a_pc_base[r0 * a_rs..], a_rs, 1, a_pack);
                            let a_panel = &a_pack[..kc * mr];
                            for bp_idx in 0..active_b_panels {
                                let jr = bp_idx * nr;
                                let nr_eff = (nc - jr).min(nr);
                                let b_off = bp_idx * kc * nr;
                                let b_panel = &b_pack_ro[b_off..b_off + kc * nr];
                                let c_off = r0 * c_rs + (jc + jr);
                                let c_sub = unsafe {
                                    let p = c_base;
                                    std::slice::from_raw_parts_mut(p.0.add(c_off), c_len - c_off)
                                };
                                T::gemm_microkernel(
                                    kc, alpha, a_panel, b_panel, beta_eff, c_sub, c_rs, 1, mr_eff,
                                    nr_eff,
                                );
                            }
                        }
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

/// Internal zero-copy lower-triangular symmetric rank-2k update:
/// `C_lower += alpha * (A * B^T + B * A^T)` where `A` and `B` are `n × k` (strided) and `C` is `n × n`.
///
/// Only updates micro-tiles intersecting the lower triangle (`row_tile + MR > col_tile`),
/// cutting trailing `DSYTRD` GEMM FLOPs in half vs two full `gemm_raw` calls.
///
/// # Safety
/// - `a_ptr`, `b_ptr` must be valid for reads of `n × k` with strides `(ab_rs, ab_cs)`.
/// - `c_ptr` must be valid for non-aliasing reads/writes of `n × n` (row-major, stride `c_rs`),
///   strictly disjoint from `A` and `B`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names
)]
pub(crate) unsafe fn syr2k_lower_raw<T: Ring>(
    n: usize,
    k: usize,
    alpha: T,
    a_ptr: *const T,
    b_ptr: *const T,
    ab_rs: usize,
    ab_cs: usize,
    c_ptr: *mut T,
    c_rs: usize,
) {
    if n == 0 || k == 0 || alpha.is_zero() {
        return;
    }

    let ab_span = (n - 1) * ab_rs + (k - 1) * ab_cs + 1;
    let c_span = (n - 1) * c_rs + n;
    let a_data = unsafe { std::slice::from_raw_parts(a_ptr, ab_span) };
    let b_data = unsafe { std::slice::from_raw_parts(b_ptr, ab_span) };
    let c_slice = unsafe { std::slice::from_raw_parts_mut(c_ptr, c_span) };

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
    let c_len = c_slice.len();
    let c_base = SyncMutPtr(c_slice.as_mut_ptr());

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
                // first `kc * nr` from `b_data`, next `kc * nr` from `a_data`.
                let b_right = &b_data[jc * ab_rs + pc * ab_cs..];
                let a_right = &a_data[jc * ab_rs + pc * ab_cs..];
                for bp_idx in 0..b_panels {
                    let jr = bp_idx * nr;
                    let nr_eff = (nc - jr).min(nr);
                    let dst = &mut b_pack[bp_idx * b_panel_stride..(bp_idx + 1) * b_panel_stride];
                    pack_b(
                        kc,
                        nr_eff,
                        &b_right[jr * ab_rs..],
                        ab_cs,
                        ab_rs,
                        &mut dst[..kc * nr],
                    );
                    pack_b(
                        kc,
                        nr_eff,
                        &a_right[jr * ab_rs..],
                        ab_cs,
                        ab_rs,
                        &mut dst[kc * nr..],
                    );
                }

                let b_pack_ro: &[T] = &b_pack[..b_panels * b_panel_stride];
                let a_pc_base = &a_data[pc * ab_cs..];
                let b_pc_base = &b_data[pc * ab_cs..];
                let a_alloc = mr * kc2;

                if use_parallel && row_panels >= 2 {
                    pool.parallel_for(row_panels, |task_id| {
                        let rp = row_panels - 1 - task_id;
                        let r0 = row_start_global + rp * mr;
                        let mr_eff = (n - r0).min(mr);
                        let max_col = r0 + mr_eff - 1;
                        let max_jr_end = (max_col + 1).saturating_sub(jc).min(nc);
                        let active_b_panels = max_jr_end.div_ceil(nr);
                        if active_b_panels == 0 {
                            return;
                        }
                        T::with_gemm_a_scratch(a_alloc, |a_pack| {
                            pack_a(
                                mr_eff,
                                kc,
                                &a_pc_base[r0 * ab_rs..],
                                ab_rs,
                                ab_cs,
                                &mut a_pack[..kc * mr],
                            );
                            pack_a(
                                mr_eff,
                                kc,
                                &b_pc_base[r0 * ab_rs..],
                                ab_rs,
                                ab_cs,
                                &mut a_pack[kc * mr..kc2 * mr],
                            );
                            let a_panel = &a_pack[..kc2 * mr];
                            for bp_idx in 0..active_b_panels {
                                let jr = bp_idx * nr;
                                let nr_eff = (nc - jr).min(nr);
                                let b_off = bp_idx * b_panel_stride;
                                let b_panel = &b_pack_ro[b_off..b_off + b_panel_stride];
                                let c_off = r0 * c_rs + (jc + jr);
                                let c_sub = unsafe {
                                    let p = c_base;
                                    std::slice::from_raw_parts_mut(p.0.add(c_off), c_len - c_off)
                                };
                                T::gemm_microkernel(
                                    kc2,
                                    alpha,
                                    a_panel,
                                    b_panel,
                                    T::one(),
                                    c_sub,
                                    c_rs,
                                    1,
                                    mr_eff,
                                    nr_eff,
                                );
                            }
                        });
                    });
                } else {
                    T::with_gemm_a_scratch(a_alloc, |a_pack| {
                        for rp in 0..row_panels {
                            let r0 = row_start_global + rp * mr;
                            let mr_eff = (n - r0).min(mr);
                            let max_col = r0 + mr_eff - 1;
                            let max_jr_end = (max_col + 1).saturating_sub(jc).min(nc);
                            let active_b_panels = max_jr_end.div_ceil(nr);
                            if active_b_panels == 0 {
                                continue;
                            }
                            pack_a(
                                mr_eff,
                                kc,
                                &a_pc_base[r0 * ab_rs..],
                                ab_rs,
                                ab_cs,
                                &mut a_pack[..kc * mr],
                            );
                            pack_a(
                                mr_eff,
                                kc,
                                &b_pc_base[r0 * ab_rs..],
                                ab_rs,
                                ab_cs,
                                &mut a_pack[kc * mr..kc2 * mr],
                            );
                            let a_panel = &a_pack[..kc2 * mr];
                            for bp_idx in 0..active_b_panels {
                                let jr = bp_idx * nr;
                                let nr_eff = (nc - jr).min(nr);
                                let b_off = bp_idx * b_panel_stride;
                                let b_panel = &b_pack_ro[b_off..b_off + b_panel_stride];
                                let c_off = r0 * c_rs + (jc + jr);
                                let c_sub = unsafe {
                                    let p = c_base;
                                    std::slice::from_raw_parts_mut(p.0.add(c_off), c_len - c_off)
                                };
                                T::gemm_microkernel(
                                    kc2,
                                    alpha,
                                    a_panel,
                                    b_panel,
                                    T::one(),
                                    c_sub,
                                    c_rs,
                                    1,
                                    mr_eff,
                                    nr_eff,
                                );
                            }
                        }
                    });
                }
                pc += kc_max;
            }
            jc += nc_max;
        }
    });
}

/// Verifies that every `(r, c)` coordinate in `view` maps to a strictly distinct element
/// of its backing slice (so disjoint row/column tiles can safely be mutated in parallel).
#[inline]
fn is_non_aliasing_view<T>(view: &MatrixViewMut<'_, T>) -> bool {
    let (rows, cols) = view.shape();
    if rows <= 1 && cols <= 1 {
        return true;
    }
    let row_stride = view.row_stride();
    let col_stride = view.col_stride();
    if row_stride == 0 || col_stride == 0 {
        return false;
    }
    let row_major_ok = col_stride >= 1 && row_stride >= cols.saturating_mul(col_stride);
    let col_major_ok = row_stride >= 1 && col_stride >= rows.saturating_mul(row_stride);
    row_major_ok || col_major_ok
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

// ============================================================================
// High-Performance SIMD-Accelerated Packing
// ============================================================================

/// Packs an `mc × kc` block of `A` into contiguous `MR`-tall micro-panels:
/// panel `ir / MR` stores `kc` columns of height `MR`, zero-padded at the bottom edge.
#[inline]
pub(crate) fn pack_a<T: Ring>(
    mc: usize,
    kc: usize,
    a_data: &[T],
    a_row_stride: usize,
    a_col_stride: usize,
    out: &mut [T],
) {
    let mr = T::GEMM_MR;
    let panels = mc.div_ceil(mr);
    assert!(out.len() >= panels * kc * mr);
    if mc > 0 && kc > 0 {
        assert!((mc - 1) * a_row_stride + (kc - 1) * a_col_stride < a_data.len());
    }
    let zero = T::zero();
    // SAFETY: All source indices `(i + r) * a_row_stride + p * a_col_stride` and destination
    // offsets `< panels * kc * mr` are verified by the upfront assertions above.
    unsafe {
        let a_ptr = a_data.as_ptr();
        let mut dst = out.as_mut_ptr();
        let mut i = 0;
        if a_row_stride == 1 {
            // Fast path when A is transposed / column-major (`a_row_stride == 1`): contiguous copy!
            while i + mr <= mc {
                for p in 0..kc {
                    std::ptr::copy_nonoverlapping(a_ptr.add(i + p * a_col_stride), dst, mr);
                    dst = dst.add(mr);
                }
                i += mr;
            }
            if i < mc {
                let rem = mc - i;
                for p in 0..kc {
                    std::ptr::copy_nonoverlapping(a_ptr.add(i + p * a_col_stride), dst, rem);
                    for r in rem..mr {
                        *dst.add(r) = zero;
                    }
                    dst = dst.add(mr);
                }
            }
        } else if a_col_stride == 1 {
            // Fast SIMD-transposed path when A is row-major (`a_col_stride == 1`)
            while i + mr <= mc {
                let base = a_ptr.add(i * a_row_stride);
                T::pack_a_panel_row_major(kc, base, a_row_stride, dst);
                dst = dst.add(kc * mr);
                i += mr;
            }
            if i < mc {
                let rem = mc - i;
                let base = a_ptr.add(i * a_row_stride);
                for p in 0..kc {
                    let col_ptr = base.add(p);
                    for r in 0..rem {
                        *dst.add(r) = *col_ptr.add(r * a_row_stride);
                    }
                    for r in rem..mr {
                        *dst.add(r) = zero;
                    }
                    dst = dst.add(mr);
                }
            }
        } else {
            while i + mr <= mc {
                for p in 0..kc {
                    let col_off = p * a_col_stride;
                    for r in 0..mr {
                        *dst.add(r) = *a_ptr.add((i + r) * a_row_stride + col_off);
                    }
                    dst = dst.add(mr);
                }
                i += mr;
            }
            if i < mc {
                let rem = mc - i;
                for p in 0..kc {
                    let col_off = p * a_col_stride;
                    for r in 0..rem {
                        *dst.add(r) = *a_ptr.add((i + r) * a_row_stride + col_off);
                    }
                    for r in rem..mr {
                        *dst.add(r) = zero;
                    }
                    dst = dst.add(mr);
                }
            }
        }
    }
}

/// Packs a `kc × nc` block of `B` into contiguous `NR`-wide micro-panels:
/// panel `jr / NR` stores `kc` rows of width `NR`, zero-padded at the right edge.
#[inline]
pub(crate) fn pack_b<T: Ring>(
    kc: usize,
    nc: usize,
    b_data: &[T],
    b_row_stride: usize,
    b_col_stride: usize,
    out: &mut [T],
) {
    let nr = T::GEMM_NR;
    let panels = nc.div_ceil(nr);
    assert!(out.len() >= panels * kc * nr);
    if kc > 0 && nc > 0 {
        assert!((kc - 1) * b_row_stride + (nc - 1) * b_col_stride < b_data.len());
    }
    let zero = T::zero();
    // SAFETY: All source indices `p * b_row_stride + (j + c) * b_col_stride` and destination
    // offsets `< panels * kc * nr` are verified by the upfront assertions above.
    unsafe {
        let b_ptr = b_data.as_ptr();
        let mut dst = out.as_mut_ptr();
        let mut j = 0;
        if b_col_stride == 1 {
            const STRIP: usize = 8;
            // Fast path when B is row-major (`b_col_stride == 1`):
            // Stream sequentially across each row `p` in strips of up to 8 panels so every
            // 64-byte cache line of `B` is consumed contiguously (avoids L1/TLB thrashing
            // when `b_row_stride` is a large power-of-2 multiple like 16 KiB).
            let full_panels = nc / nr;
            let mut p_blk = 0;
            while p_blk < full_panels {
                let p_cnt = (full_panels - p_blk).min(STRIP);
                let j_base = p_blk * nr;
                let dst_base = dst.add(p_blk * kc * nr);
                for p in 0..kc {
                    let src_row = b_ptr.add(p * b_row_stride + j_base);
                    let dst_p = dst_base.add(p * nr);
                    for q in 0..p_cnt {
                        std::ptr::copy_nonoverlapping(
                            src_row.add(q * nr),
                            dst_p.add(q * kc * nr),
                            nr,
                        );
                    }
                }
                p_blk += p_cnt;
            }
            j = full_panels * nr;
            dst = dst.add(full_panels * kc * nr);
            if j < nc {
                let rem = nc - j;
                for p in 0..kc {
                    std::ptr::copy_nonoverlapping(b_ptr.add(p * b_row_stride + j), dst, rem);
                    for col in rem..nr {
                        *dst.add(col) = zero;
                    }
                    dst = dst.add(nr);
                }
            }
        } else if b_row_stride == 1 {
            // Fast SIMD-transposed path when B is transposed / column-major (`b_row_stride == 1`)
            while j + nr <= nc {
                let base = b_ptr.add(j * b_col_stride);
                T::pack_b_panel_col_major(kc, base, b_col_stride, dst);
                dst = dst.add(kc * nr);
                j += nr;
            }
            if j < nc {
                let rem = nc - j;
                let base = b_ptr.add(j * b_col_stride);
                for p in 0..kc {
                    let row_ptr = base.add(p);
                    for col in 0..rem {
                        *dst.add(col) = *row_ptr.add(col * b_col_stride);
                    }
                    for col in rem..nr {
                        *dst.add(col) = zero;
                    }
                    dst = dst.add(nr);
                }
            }
        } else {
            while j + nr <= nc {
                for p in 0..kc {
                    let row_off = p * b_row_stride;
                    for col in 0..nr {
                        *dst.add(col) = *b_ptr.add(row_off + (j + col) * b_col_stride);
                    }
                    dst = dst.add(nr);
                }
                j += nr;
            }
            if j < nc {
                let rem = nc - j;
                for p in 0..kc {
                    let row_off = p * b_row_stride;
                    for col in 0..rem {
                        *dst.add(col) = *b_ptr.add(row_off + (j + col) * b_col_stride);
                    }
                    for col in rem..nr {
                        *dst.add(col) = zero;
                    }
                    dst = dst.add(nr);
                }
            }
        }
    }
}

// ============================================================================
// Single-Threaded BLIS Macro-Kernel (Zero-Allocation via Thread-Local Scratch)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn gemm_blis_block<T: Ring>(
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: T,
    a_data: &[T],
    a_row_stride: usize,
    a_col_stride: usize,
    b_data: &[T],
    b_row_stride: usize,
    b_col_stride: usize,
    beta: T,
    c_data: &mut [T],
    c_row_stride: usize,
    c_col_stride: usize,
    a_pack: &mut [T],
    b_pack: &mut [T],
) {
    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    let mc_max = T::GEMM_MC;
    let kc_max = T::GEMM_KC;
    let nc_max = T::GEMM_NC;

    let mut jc = 0;
    while jc < cols {
        let nc = (cols - jc).min(nc_max);
        let mut pc = 0;
        while pc < inner {
            let kc = (inner - pc).min(kc_max);
            let beta_eff = if pc == 0 { beta } else { T::one() };

            pack_b(
                kc,
                nc,
                &b_data[pc * b_row_stride + jc * b_col_stride..],
                b_row_stride,
                b_col_stride,
                b_pack,
            );

            let mut ic = 0;
            while ic < rows {
                let mc = (rows - ic).min(mc_max);
                pack_a(
                    mc,
                    kc,
                    &a_data[ic * a_row_stride + pc * a_col_stride..],
                    a_row_stride,
                    a_col_stride,
                    a_pack,
                );

                let mut jr = 0;
                let mut b_off = 0;
                while jr < nc {
                    let nr_eff = (nc - jr).min(nr);
                    let b_panel = &b_pack[b_off..b_off + kc * nr];

                    let mut ir = 0;
                    let mut a_off = 0;
                    while ir < mc {
                        let mr_eff = (mc - ir).min(mr);
                        let a_panel = &a_pack[a_off..a_off + kc * mr];
                        let c_off = (ic + ir) * c_row_stride + (jc + jr) * c_col_stride;
                        T::gemm_microkernel(
                            kc,
                            alpha,
                            a_panel,
                            b_panel,
                            beta_eff,
                            &mut c_data[c_off..],
                            c_row_stride,
                            c_col_stride,
                            mr_eff,
                            nr_eff,
                        );
                        ir += mr;
                        a_off += kc * mr;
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

#[allow(clippy::too_many_arguments)]
fn gemm_blis_single_slices<T: Ring>(
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: T,
    a_data: &[T],
    a_row_stride: usize,
    a_col_stride: usize,
    b_data: &[T],
    b_row_stride: usize,
    b_col_stride: usize,
    beta: T,
    c_data: &mut [T],
    c_row_stride: usize,
    c_col_stride: usize,
) {
    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    let mc_alloc = rows.min(T::GEMM_MC).div_ceil(mr) * mr;
    let kc_alloc = inner.min(T::GEMM_KC);
    let nc_alloc = cols.min(T::GEMM_NC).div_ceil(nr) * nr;

    T::with_gemm_scratch(
        mc_alloc * kc_alloc,
        kc_alloc * nc_alloc,
        |a_pack, b_pack| {
            gemm_blis_block(
                rows,
                cols,
                inner,
                alpha,
                a_data,
                a_row_stride,
                a_col_stride,
                b_data,
                b_row_stride,
                b_col_stride,
                beta,
                c_data,
                c_row_stride,
                c_col_stride,
                a_pack,
                b_pack,
            );
        },
    );
}

// ============================================================================
// Multi-Threaded BLIS Macro-Kernel (Shared L2 B-Pack + Dynamic M/N Tile Stealing)
// ============================================================================

#[derive(Copy, Clone)]
pub(crate) struct SyncMutPtr<T>(pub(crate) *mut T);
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn gemm_blis_parallel_slices<T: Ring>(
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: T,
    a_data: &[T],
    a_row_stride: usize,
    a_col_stride: usize,
    b_data: &[T],
    b_row_stride: usize,
    b_col_stride: usize,
    beta: T,
    c_slice: &mut [T],
    c_row_stride: usize,
    c_col_stride: usize,
) {
    // Shared-B parallel BLIS with L2-aware `nc_max`:
    // Pack `B[pc..pc+kc, jc..jc+nc]` ONCE per (jc, pc) block and share it read-only across
    // all worker threads. Choose `nc_max` so the active C column-slab (`rows * nc * sizeof(T)`)
    // plus `b_pack` stay resident in shared L2 (~6 MiB budget), while fine-grained `tile_rows`
    // strips keep each thread's `a_pack` inside L1d (<= 64 KiB) and eliminate E-core tail latency.
    gemm_blis_parallel_shared_b(
        rows,
        cols,
        inner,
        alpha,
        a_data,
        a_row_stride,
        a_col_stride,
        b_data,
        b_row_stride,
        b_col_stride,
        beta,
        c_slice,
        c_row_stride,
        c_col_stride,
    );
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn gemm_blis_parallel_shared_b<T: Ring>(
    rows: usize,
    cols: usize,
    inner: usize,
    alpha: T,
    a_data: &[T],
    a_row_stride: usize,
    a_col_stride: usize,
    b_data: &[T],
    b_row_stride: usize,
    b_col_stride: usize,
    beta: T,
    c_slice: &mut [T],
    c_row_stride: usize,
    c_col_stride: usize,
) {
    let pool = global_pool();
    let n_threads = pool.num_threads();
    let mr = T::GEMM_MR;
    let nr = T::GEMM_NR;
    let kc_max = T::GEMM_KC;

    // Pick balanced `nc_max` so `rows * nc_max * sizeof(T) <= 6 MiB` (keeps C slab + b_pack in L2)
    // and column slabs are evenly sized (avoids tiny trailing remainder slabs on square matrices).
    let elem_bytes = std::mem::size_of::<T>().max(1);
    let l2_budget_cols = (6 * 1024 * 1024) / (rows.max(1) * elem_bytes);
    let raw_nc_max = l2_budget_cols.clamp(T::GEMM_NC, 516).div_ceil(nr) * nr;
    let num_slabs = cols.div_ceil(raw_nc_max).max(1);
    let nc_max = cols.div_ceil(num_slabs).div_ceil(nr) * nr;

    let c_len = c_slice.len();
    let c_base = SyncMutPtr(c_slice.as_mut_ptr());

    let kc_alloc = inner.min(kc_max);
    let nc_alloc = cols.min(nc_max).div_ceil(nr) * nr;

    // Borrow caller's B-pack TLS once; inside `parallel_for`, workers use guided self-scheduling:
    // bulk tasks pack `big_p` (`2..=3`) A-panels into L1d (2-3x L1d reuse of `b_panel`, cutting
    // L2 traffic), while the final tail shrinks to 1-panel (and half-width) tasks so E-cores
    // finish without stalling P-cores at the barrier.
    T::with_gemm_b_scratch(kc_alloc * nc_alloc, |b_pack| {
        let mut jc = 0;
        while jc < cols {
            let nc = (cols - jc).min(nc_max);
            let b_panels = nc.div_ceil(nr);
            let row_panels = rows.div_ceil(mr);

            // Max A-panels that keep `a_pack` <= 48 KiB (L1d-hot on both P- and E-cores).
            let max_p_l1 = ((48 * 1024) / (kc_alloc.max(1) * mr * elem_bytes)).clamp(1, 4);
            let (big_p, big_tasks, tail_panels, tail_col_splits) =
                if row_panels >= n_threads * 6 && max_p_l1 >= 2 {
                    let bp = if row_panels >= n_threads * 16 {
                        max_p_l1.min(3)
                    } else {
                        2
                    };
                    // Reserve ~25% of row panels (at least 2 * n_threads panels) for fine-grained tail
                    let reserve = (row_panels / 4).max(n_threads * 2).min(row_panels);
                    let bulk_p = row_panels - reserve;
                    let bt = bulk_p / bp;
                    let tp = row_panels - bt * bp;
                    let tcs = if b_panels >= 16 { 2 } else { 1 };
                    (bp, bt, tp, tcs)
                } else if row_panels >= n_threads * 2 {
                    (1, 0, row_panels, 1)
                } else {
                    let cs = (n_threads * 4)
                        .div_ceil(row_panels.max(1))
                        .min(b_panels)
                        .max(1);
                    (1, 0, row_panels, cs)
                };

            let tail_bp_per_tile = b_panels.div_ceil(tail_col_splits).max(1);
            let tail_col_tiles = b_panels.div_ceil(tail_bp_per_tile);
            let total_tiles = big_tasks + tail_panels * tail_col_tiles;
            let bulk_row_panels = big_tasks * big_p;

            let mut pc = 0;
            while pc < inner {
                let kc = (inner - pc).min(kc_max);
                let beta_eff = if pc == 0 { beta } else { T::one() };
                let b_block = &b_data[pc * b_row_stride + jc * b_col_stride..];

                // Step 1: Pack `B[pc..pc+kc, jc..jc+nc]` ONCE (parallel when worthwhile)
                if b_panels >= 8 && kc * nc >= 16_384 {
                    let pack_chunks = n_threads.min(b_panels);
                    let panels_per_chunk = b_panels.div_ceil(pack_chunks);
                    let actual_chunks = b_panels.div_ceil(panels_per_chunk);
                    let b_pack_base = SyncMutPtr(b_pack.as_mut_ptr());
                    let b_pack_total = b_panels * kc * nr;
                    pool.parallel_for(actual_chunks, |chunk_id| {
                        let p0 = chunk_id * panels_per_chunk;
                        let p1 = (p0 + panels_per_chunk).min(b_panels);
                        let j0 = p0 * nr;
                        let sub_nc = (nc - j0).min((p1 - p0) * nr);
                        let dst_off = p0 * kc * nr;
                        let dst_len = (p1 - p0) * kc * nr;
                        debug_assert!(dst_off + dst_len <= b_pack_total);
                        let dst_slice = unsafe {
                            let p = b_pack_base;
                            std::slice::from_raw_parts_mut(p.0.add(dst_off), dst_len)
                        };
                        pack_b(
                            kc,
                            sub_nc,
                            &b_block[j0 * b_col_stride..],
                            b_row_stride,
                            b_col_stride,
                            dst_slice,
                        );
                    });
                } else {
                    pack_b(kc, nc, b_block, b_row_stride, b_col_stride, b_pack);
                }

                // Freeze `b_pack` as shared read-only slice for all worker threads
                let b_pack_ro: &[T] = &b_pack[..b_panels * kc * nr];
                let a_pc_base = &a_data[pc * a_col_stride..];
                let a_alloc = big_p * mr * kc;

                // Step 2: Guided self-scheduling over bulk multi-panel tasks + fine-grained tail
                pool.parallel_for(total_tiles, |tile_id| {
                    let (r0, sub_rows, p0, p1) = if tile_id < big_tasks {
                        let r0 = tile_id * big_p * mr;
                        let sub_rows = (rows - r0).min(big_p * mr);
                        (r0, sub_rows, 0, b_panels)
                    } else {
                        let rem = tile_id - big_tasks;
                        let rp = bulk_row_panels + rem / tail_col_tiles;
                        let ct = rem % tail_col_tiles;
                        let r0 = rp * mr;
                        let sub_rows = (rows - r0).min(mr);
                        let p0 = ct * tail_bp_per_tile;
                        let p1 = (p0 + tail_bp_per_tile).min(b_panels);
                        (r0, sub_rows, p0, p1)
                    };

                    T::with_gemm_a_scratch(a_alloc, |a_pack| {
                        pack_a(
                            sub_rows,
                            kc,
                            &a_pc_base[r0 * a_row_stride..],
                            a_row_stride,
                            a_col_stride,
                            a_pack,
                        );

                        for bp_idx in p0..p1 {
                            let jr = bp_idx * nr;
                            let nr_eff = (nc - jr).min(nr);
                            let b_off = bp_idx * kc * nr;
                            let b_panel = &b_pack_ro[b_off..b_off + kc * nr];

                            let mut ir = 0;
                            let mut a_off = 0;
                            while ir < sub_rows {
                                let mr_eff = (sub_rows - ir).min(mr);
                                let a_panel = &a_pack[a_off..a_off + kc * mr];
                                let c_off = (r0 + ir) * c_row_stride + (jc + jr) * c_col_stride;
                                // SAFETY: Distinct tiles map to strictly disjoint elements of `C`.
                                let c_sub = unsafe {
                                    let p = c_base;
                                    std::slice::from_raw_parts_mut(p.0.add(c_off), c_len - c_off)
                                };
                                T::gemm_microkernel(
                                    kc,
                                    alpha,
                                    a_panel,
                                    b_panel,
                                    beta_eff,
                                    c_sub,
                                    c_row_stride,
                                    c_col_stride,
                                    mr_eff,
                                    nr_eff,
                                );
                                ir += mr;
                                a_off += kc * mr;
                            }
                        }
                    });
                });

                pc += kc_max;
            }
            jc += nc_max;
        }
    });
}

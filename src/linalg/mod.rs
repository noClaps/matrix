//! Numerical linear algebra decompositions and solvers.
//!
//! | Decomposition | Factorization | Matrix Requirements | Highlights |
//! |---|---|---|---|
//! | [`Lu`] | `P A = L U` | Square (`PivotNorm`: `f32`, `f64`, `Complex`) | Recursive Level-3 GEMM updates, `det`, `solve`, `inverse` |
//! | [`Cholesky`] | `A = L L^T` | Symmetric positive definite (`Float`) | Recursive Level-3 TRSM + lower-only SYRK, `solve`, `det`, `inverse` |
//! | [`Qr`] | `A = Q R` | Tall or square `m >= n` (`Float`) | Blocked Compact WY Householder, `apply_qt`, least squares |
//! | [`SymmetricEigen`] | `A = V D V^T` | Real symmetric (`Float`) | Blocked `DSYTRD` + Compact WY `DORGTR` + parallel Givens replay |
//! | [`Svd`] | `A = U Σ V^T` | Arbitrary `m × n` (`Float`) | Blocked `DGEBRD` + Compact WY `DORGBR` + Golub-Kahan QR |

/// Blocked Cholesky decomposition (`A = L L^T`) for symmetric positive definite matrices.
pub mod cholesky;
/// Symmetric eigendecomposition (`A = V D V^T`) via blocked Householder tridiagonalization and implicit QR.
pub mod eigen;
/// Recursive partial-pivoted LU decomposition (`P A = L U`) over any [`crate::PivotNorm`] field.
pub mod lu;
/// Blocked Householder QR decomposition (`A = Q R`) and linear least-squares solver.
pub mod qr;
/// Golub-Kahan-Reinsch thin Singular Value Decomposition (`A = U Σ V^T`) and pseudoinverse.
pub mod svd;

pub use cholesky::Cholesky;
pub use eigen::SymmetricEigen;
pub use lu::Lu;
pub use qr::Qr;
pub use svd::Svd;

use crate::gemm::{SyncMutPtr, gemm_raw};
use crate::matrix::Matrix;
use crate::thread_pool::global_pool;
use crate::traits::Float;

/// Inline overflow/underflow-safe Euclidean hypotenuse `sqrt(a^2 + b^2)`.
/// Avoids libm `hypot` call overhead inside tight tridiagonal/bidiagonal QR loops.
#[inline(always)]
#[allow(clippy::inline_always)]
pub(crate) fn fast_hypot<T: Float>(a: T, b: T) -> T {
    let aa = a.abs();
    let bb = b.abs();
    let (hi, lo) = if aa >= bb { (aa, bb) } else { (bb, aa) };
    if hi == T::zero() {
        return T::zero();
    }
    let r = lo / hi;
    hi * (T::one() + r * r).sqrt()
}

/// Builds the `nb × nb` upper-triangular Compact WY factor `T` (`DLARFT`) for a
/// column-major unit-lower-trapezoidal Householder block `v_col` (`m_rem × nb`,
/// column `j` at `v_col[j * m_rem .. (j + 1) * m_rem]`) and scaling factors `taus[0..nb]`.
pub(crate) fn build_wy_t<T: Float>(
    v_col: &[T],
    m_rem: usize,
    nb: usize,
    taus: &[T],
    t_mat: &mut [T],
    z_vec: &mut [T],
) {
    t_mat[..nb * nb].fill(T::zero());
    for j in 0..nb {
        let tau_j = taus[j];
        if tau_j.is_zero() {
            continue;
        }
        let neg_tau = -tau_j;
        let vj = &v_col[j * m_rem + j..(j + 1) * m_rem];
        let mut i = 0;
        while i + 4 <= j {
            let dots = T::dot4_contiguous(
                &v_col[i * m_rem + j..(i + 1) * m_rem],
                &v_col[(i + 1) * m_rem + j..(i + 2) * m_rem],
                &v_col[(i + 2) * m_rem + j..(i + 3) * m_rem],
                &v_col[(i + 3) * m_rem + j..(i + 4) * m_rem],
                vj,
            );
            z_vec[i] = neg_tau * dots[0];
            z_vec[i + 1] = neg_tau * dots[1];
            z_vec[i + 2] = neg_tau * dots[2];
            z_vec[i + 3] = neg_tau * dots[3];
            i += 4;
        }
        while i < j {
            let vi = &v_col[i * m_rem + j..(i + 1) * m_rem];
            z_vec[i] = neg_tau * T::dot_contiguous(vi, vj);
            i += 1;
        }
        for i in 0..j {
            let t_row = &t_mat[i * nb + i..i * nb + j];
            t_mat[i * nb + j] = T::dot_contiguous(t_row, &z_vec[i..j]);
        }
        t_mat[j * nb + j] = tau_j;
    }
}

/// Applies a Compact WY block reflector `Q_block = I - V * T * V^T` from the left to
/// a submatrix `Q_sub` (`m_rem × q_cols`, row stride `q_ld`) whose first `nb` columns
/// are zero (implicitly `[I_nb; 0]` added at the end) and whose top `nb` rows of the
/// remaining `q_cols - nb` columns are zero.
///
/// Fuses the left (`Q_left = I_nb - V * T * V_top^T`) and right (`Q_right -= V * T * V_bot^T * Q22`)
/// updates into a single `[V_top^T, W]` multiplication and single `Q_sub -= V * W2` GEMM
/// (3 GEMMs total instead of 5).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) unsafe fn apply_wy_block_to_identity_panel<T: Float>(
    v_col: &[T],
    t_mat: &[T],
    m_rem: usize,
    nb: usize,
    q_sub: *mut T,
    q_ld: usize,
    q_cols: usize,
    w_buf: &mut [T],
    w2_buf: &mut [T],
    _tv_buf: &mut [T],
) {
    let n_right = q_cols.saturating_sub(nb);

    // 1. Assemble `w_buf` (`nb × q_cols`, row stride `q_cols`) = `[V_top^T, V_bot^T * Q22]`:
    //    Left `nb` columns: `V_top^T[j, 0..nb] = v_col[j * m_rem .. j * m_rem + nb]` (contiguous copy!)
    for j in 0..nb {
        w_buf[j * q_cols..j * q_cols + nb].copy_from_slice(&v_col[j * m_rem..j * m_rem + nb]);
    }

    //    Right `n_right` columns: `W_right = V_bot^T * Q22` (`nb × n_right`, stride `q_cols`)
    if n_right > 0 && m_rem > nb {
        let q22 = unsafe { q_sub.add(nb * q_ld + nb) };
        let m_bot = m_rem - nb;
        unsafe {
            gemm_raw(
                nb,
                n_right,
                m_bot,
                T::one(),
                v_col.as_ptr().add(nb),
                m_rem,
                1,
                q22.cast_const(),
                q_ld,
                1,
                T::zero(),
                w_buf.as_mut_ptr().add(nb),
                q_cols,
                1,
            );
        }
    } else if n_right > 0 {
        for j in 0..nb {
            w_buf[j * q_cols + nb..(j + 1) * q_cols].fill(T::zero());
        }
    }

    // 2. Single fused `W2 = T * [V_top^T, W_right]` (`nb × q_cols`)
    unsafe {
        gemm_raw(
            nb,
            q_cols,
            nb,
            T::one(),
            t_mat.as_ptr(),
            nb,
            1,
            w_buf.as_ptr(),
            q_cols,
            1,
            T::zero(),
            w2_buf.as_mut_ptr(),
            q_cols,
            1,
        );
    }

    // 3. Single fused `Q_sub -= V * W2` (`m_rem × q_cols`, `beta = 1.0` since `Q_sub[:, 0..nb] == 0`)
    unsafe {
        gemm_raw(
            m_rem,
            q_cols,
            nb,
            -T::one(),
            v_col.as_ptr(),
            1,
            m_rem,
            w2_buf.as_ptr(),
            q_cols,
            1,
            T::one(),
            q_sub,
            q_ld,
            1,
        );
    }

    for j in 0..nb {
        unsafe {
            *q_sub.add(j * q_ld + j) += T::one();
        }
    }
}

/// Applies a sequence of column plane Givens rotations `(i1, i2, c, s)` to `mat` (`rows × cols`)
/// in parallel across L1-resident 8-row strips using SIMD `T::apply_givens_8`:
///
/// For every row `r` and each rotation `(i1, i2, c, s)`:
/// - `mat[r, i1]_new = c * mat[r, i1] + s * mat[r, i2]`
/// - `mat[r, i2]_new = c * mat[r, i2] - s * mat[r, i1]`
#[allow(clippy::many_single_char_names, clippy::similar_names)]
pub(crate) fn apply_givens_parallel<T: Float>(mat: &mut Matrix<T>, rots: &[(u32, u32, T, T)]) {
    if rots.is_empty() || mat.rows() == 0 || mat.cols() == 0 {
        return;
    }
    let (rows, cols) = mat.shape();
    let num_strips = rows.div_ceil(8);
    let mat_ptr = SyncMutPtr(mat.as_mut_slice().as_mut_ptr());

    let run_strip = |strip_id: usize| {
        let r0 = strip_id * 8;
        let cnt = (rows - r0).min(8);
        let mp = mat_ptr;
        let base = mp.0;

        // Keep strip L1-resident (uninitialized stack buffer for cols <= 512, heap fallback otherwise)
        let mut stack_buf = [std::mem::MaybeUninit::<T>::uninit(); 512 * 8];
        let mut heap_buf = Vec::new();
        let sp: *mut T = if cols <= 512 {
            stack_buf.as_mut_ptr().cast::<T>()
        } else {
            heap_buf.resize(cols * 8, T::zero());
            heap_buf.as_mut_ptr()
        };

        // Transpose cnt × cols rows into strip[col * 8 + lane]
        if cnt == 8 {
            if T::GEMM_MR == 8 {
                unsafe {
                    T::pack_a_panel_row_major(cols, base.add(r0 * cols), cols, sp);
                }
            } else {
                for lane in 0..8 {
                    let row =
                        unsafe { std::slice::from_raw_parts(base.add((r0 + lane) * cols), cols) };
                    for (c, &val) in row.iter().enumerate() {
                        unsafe {
                            sp.add(c * 8 + lane).write(val);
                        }
                    }
                }
            }
        } else {
            for c in 0..cols {
                for lane in cnt..8 {
                    unsafe {
                        sp.add(c * 8 + lane).write(T::zero());
                    }
                }
            }
            for lane in 0..cnt {
                let row = unsafe { std::slice::from_raw_parts(base.add((r0 + lane) * cols), cols) };
                for (c, &val) in row.iter().enumerate() {
                    unsafe {
                        sp.add(c * 8 + lane).write(val);
                    }
                }
            }
        }

        // Replay all Givens rotations in L1d using register-chained 8-wide SIMD sweeps
        unsafe {
            T::apply_givens_8_batch(sp, rots);
        }

        // Transpose strip back into mat[r0..r0+cnt, 0..cols]
        if cnt == 8 {
            unsafe {
                T::unpack_8_panel_row_major(cols, sp.cast_const(), base.add(r0 * cols), cols);
            }
        } else {
            for lane in 0..cnt {
                let row =
                    unsafe { std::slice::from_raw_parts_mut(base.add((r0 + lane) * cols), cols) };
                for (c, dst) in row.iter_mut().enumerate() {
                    *dst = unsafe { *sp.add(c * 8 + lane) };
                }
            }
        }
    };

    let pool = global_pool();
    if num_strips >= 2 && rots.len() * rows >= 8192 && pool.num_threads() > 1 {
        pool.parallel_for(num_strips, run_strip);
    } else {
        for s in 0..num_strips {
            run_strip(s);
        }
    }
}

/// Applies independent Givens rotation batches to two matrices `(u, u_rots)` and `(v, v_rots)`
/// in a single `parallel_for` barrier (halving thread-sync overhead in SVD).
#[allow(
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines
)]
pub(crate) fn apply_givens_pair_parallel<T: Float>(
    u: &mut Matrix<T>,
    u_rots: &[(u32, u32, T, T)],
    v: &mut Matrix<T>,
    v_rots: &[(u32, u32, T, T)],
) {
    if u_rots.is_empty() {
        apply_givens_parallel(v, v_rots);
        return;
    }
    if v_rots.is_empty() {
        apply_givens_parallel(u, u_rots);
        return;
    }

    let (u_rows, u_cols) = u.shape();
    let (v_rows, v_cols) = v.shape();
    let u_strips = u_rows.div_ceil(8);
    let v_strips = v_rows.div_ceil(8);
    let total_strips = u_strips + v_strips;
    let u_ptr = SyncMutPtr(u.as_mut_slice().as_mut_ptr());
    let v_ptr = SyncMutPtr(v.as_mut_slice().as_mut_ptr());

    let run_one = |base: *mut T,
                   rows: usize,
                   cols: usize,
                   strip_id: usize,
                   rots: &[(u32, u32, T, T)]| {
        let r0 = strip_id * 8;
        let cnt = (rows - r0).min(8);
        let mut stack_buf = [std::mem::MaybeUninit::<T>::uninit(); 512 * 8];
        let mut heap_buf = Vec::new();
        let sp: *mut T = if cols <= 512 {
            stack_buf.as_mut_ptr().cast::<T>()
        } else {
            heap_buf.resize(cols * 8, T::zero());
            heap_buf.as_mut_ptr()
        };

        if cnt == 8 {
            if T::GEMM_MR == 8 {
                unsafe {
                    T::pack_a_panel_row_major(cols, base.add(r0 * cols), cols, sp);
                }
            } else {
                for lane in 0..8 {
                    let row =
                        unsafe { std::slice::from_raw_parts(base.add((r0 + lane) * cols), cols) };
                    for (c, &val) in row.iter().enumerate() {
                        unsafe {
                            sp.add(c * 8 + lane).write(val);
                        }
                    }
                }
            }
        } else {
            for c in 0..cols {
                for lane in cnt..8 {
                    unsafe {
                        sp.add(c * 8 + lane).write(T::zero());
                    }
                }
            }
            for lane in 0..cnt {
                let row = unsafe { std::slice::from_raw_parts(base.add((r0 + lane) * cols), cols) };
                for (c, &val) in row.iter().enumerate() {
                    unsafe {
                        sp.add(c * 8 + lane).write(val);
                    }
                }
            }
        }

        unsafe {
            T::apply_givens_8_batch(sp, rots);
        }

        if cnt == 8 {
            unsafe {
                T::unpack_8_panel_row_major(cols, sp.cast_const(), base.add(r0 * cols), cols);
            }
        } else {
            for lane in 0..cnt {
                let row =
                    unsafe { std::slice::from_raw_parts_mut(base.add((r0 + lane) * cols), cols) };
                for (c, dst) in row.iter_mut().enumerate() {
                    *dst = unsafe { *sp.add(c * 8 + lane) };
                }
            }
        }
    };

    let pool = global_pool();
    let total_work = u_rots.len() * u_rows + v_rots.len() * v_rows;
    if total_strips >= 2 && total_work >= 8192 && pool.num_threads() > 1 {
        pool.parallel_for(total_strips, |task_id| {
            if task_id < u_strips {
                let up = u_ptr;
                run_one(up.0, u_rows, u_cols, task_id, u_rots);
            } else {
                let vp = v_ptr;
                run_one(vp.0, v_rows, v_cols, task_id - u_strips, v_rots);
            }
        });
    } else {
        for s in 0..u_strips {
            let up = u_ptr;
            run_one(up.0, u_rows, u_cols, s, u_rots);
        }
        for s in 0..v_strips {
            let vp = v_ptr;
            run_one(vp.0, v_rows, v_cols, s, v_rots);
        }
    }
}

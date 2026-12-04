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

use crate::gemm::gemm_sub;
use crate::matrix::Matrix;
use crate::submat::{SubMatMut, SubMatRef};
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
/// a submatrix `q_sub` (`m_rem × q_cols`) whose first `nb` columns are zero (implicitly
/// `[I_nb; 0]` added at the end) and whose top `nb` rows of the remaining `q_cols - nb`
/// columns are zero.
///
/// Fuses the left (`Q_left = I_nb - V * T * V_top^T`) and right (`Q_right -= V * T * V_bot^T * Q22`)
/// updates into a single `[V_top^T, W]` multiplication and single `Q_sub -= V * W2` GEMM
/// (3 GEMMs total instead of 5).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub(crate) fn apply_wy_block_to_identity_panel<T: Float>(
    v_col: &[T],
    t_mat: &[T],
    m_rem: usize,
    nb: usize,
    mut q_sub: SubMatMut<'_, T>,
    w_buf: &mut [T],
    w2_buf: &mut [T],
) {
    let q_cols = q_sub.cols();
    assert_eq!(q_sub.rows(), m_rem);
    let n_right = q_cols.saturating_sub(nb);

    // 1. Assemble `w_buf` (`nb × q_cols`, row stride `q_cols`) = `[V_top^T, V_bot^T * Q22]`:
    //    Left `nb` columns: `V_top^T[j, 0..nb] = v_col[j * m_rem .. j * m_rem + nb]` (contiguous copy!)
    for j in 0..nb {
        w_buf[j * q_cols..j * q_cols + nb].copy_from_slice(&v_col[j * m_rem..j * m_rem + nb]);
    }

    //    Right `n_right` columns: `W_right = V_bot^T * Q22` (`nb × n_right`, stride `q_cols`)
    if n_right > 0 && m_rem > nb {
        let m_bot = m_rem - nb;
        let v_bot_t = SubMatRef::from_slice(&v_col[nb..], nb, m_bot, m_rem, 1);
        let q22 = q_sub.as_ref().submatrix(nb, nb, m_bot, n_right);
        let w_right = SubMatMut::from_row_major(&mut w_buf[nb..], nb, n_right, q_cols);
        gemm_sub(T::one(), v_bot_t, q22, T::zero(), w_right);
    } else if n_right > 0 {
        for j in 0..nb {
            w_buf[j * q_cols + nb..(j + 1) * q_cols].fill(T::zero());
        }
    }

    // 2. Single fused `W2 = T * [V_top^T, W_right]` (`nb × q_cols`)
    gemm_sub(
        T::one(),
        SubMatRef::from_row_major(t_mat, nb, nb, nb),
        SubMatRef::from_row_major(w_buf, nb, q_cols, q_cols),
        T::zero(),
        SubMatMut::from_row_major(w2_buf, nb, q_cols, q_cols),
    );

    // 3. Single fused `Q_sub -= V * W2` (`m_rem × q_cols`, `beta = 1.0` since `Q_sub[:, 0..nb] == 0`)
    let v_ref = SubMatRef::from_slice(v_col, m_rem, nb, 1, m_rem);
    let w2_ref = SubMatRef::from_row_major(w2_buf, nb, q_cols, q_cols);
    gemm_sub(-T::one(), v_ref, w2_ref, T::one(), q_sub.rb_mut());

    for j in 0..nb {
        *q_sub.get_mut(j, j) += T::one();
    }
}

/// Applies `rots` to a contiguous slab of `cnt <= 8` rows (`strip_rows.len() == cnt * cols`)
/// using an L1-resident transposed 8-lane buffer and SIMD `T::apply_givens_8_batch`.
#[inline]
fn apply_givens_strip<T: Float>(strip_rows: &mut [T], cols: usize, rots: &[(u32, u32, T, T)]) {
    let cnt = strip_rows.len() / cols;
    debug_assert_eq!(cnt * cols, strip_rows.len());
    debug_assert!(cnt <= 8);

    let mut stack_buf = [[T::zero(); 8]; 512];
    let mut heap_buf = Vec::new();
    let strip: &mut [[T; 8]] = if cols <= 512 {
        &mut stack_buf[..cols]
    } else {
        heap_buf.resize(cols, [T::zero(); 8]);
        &mut heap_buf
    };

    // Transpose cnt × cols rows into strip[col][lane]
    if cnt == 8 {
        T::pack_8_rows_to_strip(strip_rows, cols, strip);
    } else {
        for lane in 0..cnt {
            let row = &strip_rows[lane * cols..(lane + 1) * cols];
            for (c, &val) in row.iter().enumerate() {
                strip[c][lane] = val;
            }
        }
    }

    // Replay all Givens rotations in L1d using register-chained 8-wide SIMD sweeps
    T::apply_givens_8_batch(strip, rots);

    // Transpose strip back into strip_rows
    if cnt == 8 {
        T::unpack_8_rows_from_strip(strip, strip_rows, cols);
    } else {
        for lane in 0..cnt {
            let row = &mut strip_rows[lane * cols..(lane + 1) * cols];
            for (c, dst) in row.iter_mut().enumerate() {
                *dst = strip[c][lane];
            }
        }
    }
}

/// Applies a sequence of column plane Givens rotations `(i1, i2, c, s)` to `mat` (`rows × cols`)
/// in parallel across L1-resident 8-row strips using SIMD `T::apply_givens_8_batch`:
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
    let chunk_elems = 8 * cols;

    let pool = global_pool();
    if num_strips >= 2 && rots.len() * rows >= 8192 && pool.num_threads() > 1 {
        pool.parallel_for_chunks_mut(mat.as_mut_slice(), chunk_elems, |_, strip_rows| {
            apply_givens_strip(strip_rows, cols, rots);
        });
    } else {
        for strip_rows in mat.as_mut_slice().chunks_mut(chunk_elems) {
            apply_givens_strip(strip_rows, cols, rots);
        }
    }
}

/// Applies independent Givens rotation batches to two matrices `(u, u_rots)` and `(v, v_rots)`
/// in a single `parallel_for` barrier (halving thread-sync overhead in SVD).
#[allow(clippy::many_single_char_names, clippy::similar_names)]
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

    let pool = global_pool();
    let total_work = u_rots.len() * u_rows + v_rots.len() * v_rows;
    if total_strips >= 2 && total_work >= 8192 && pool.num_threads() > 1 {
        pool.parallel_for_two_chunks_mut(
            u.as_mut_slice(),
            8 * u_cols,
            |_, strip_rows| apply_givens_strip(strip_rows, u_cols, u_rots),
            v.as_mut_slice(),
            8 * v_cols,
            |_, strip_rows| apply_givens_strip(strip_rows, v_cols, v_rots),
        );
    } else {
        for strip_rows in u.as_mut_slice().chunks_mut(8 * u_cols) {
            apply_givens_strip(strip_rows, u_cols, u_rots);
        }
        for strip_rows in v.as_mut_slice().chunks_mut(8 * v_cols) {
            apply_givens_strip(strip_rows, v_cols, v_rots);
        }
    }
}

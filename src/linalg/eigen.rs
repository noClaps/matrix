use crate::error::{MatrixError, Result};
use crate::gemm::syr2k_lower_raw;
use crate::linalg::{
    apply_givens_parallel, apply_wy_block_to_identity_panel, build_wy_t, fast_hypot,
};
use crate::matrix::Matrix;
use crate::traits::Float;

/// Symmetric eigendecomposition `A = V * diag(eigenvalues) * V^T`.
///
/// Eigenvalues are sorted in ascending order, and the `i`-th column of [`Self::eigenvectors`]
/// is the unit-length eigenvector corresponding to `eigenvalues[i]`.
///
/// Algorithm: Blocked Householder reduction to symmetric tridiagonal form (`DSYTRD`/`DLATRD`),
/// Compact WY orthogonal accumulation (`DORGTR`), and implicit Wilkinson-shift tridiagonal QL
/// with single-barrier parallel L1-blocked SIMD Givens replay.
///
/// # Example
///
/// ```
/// use matrix::{Matrix, SymmetricEigen};
///
/// let a = Matrix::from_rows(&[
///     &[2.0f64, 1.0],
///     &[1.0, 2.0],
/// ])?;
/// let eig = SymmetricEigen::decompose(&a)?;
/// assert!((eig.eigenvalues[0] - 1.0).abs() < 1e-12);
/// assert!((eig.eigenvalues[1] - 3.0).abs() < 1e-12);
/// # Ok::<(), matrix::MatrixError>(())
/// ```
#[derive(Clone, Debug)]
pub struct SymmetricEigen<T> {
    /// Real eigenvalues sorted in ascending order.
    pub eigenvalues: Vec<T>,
    /// Orthogonal matrix `V` (`n × n`) whose columns are unit eigenvectors.
    pub eigenvectors: Matrix<T>,
}

impl<T: Float> SymmetricEigen<T> {
    /// Computes the eigendecomposition of a real symmetric matrix (reads the lower triangle).
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] if `a` is not square, or
    /// [`MatrixError::ConvergenceFailure`] if implicit QR fails to converge.
    pub fn decompose(a: &Matrix<T>) -> Result<Self> {
        if !a.is_square() {
            return Err(MatrixError::NotSquare {
                rows: a.rows(),
                cols: a.cols(),
            });
        }
        let n = a.rows();
        if n == 0 {
            return Ok(Self {
                eigenvalues: Vec::new(),
                eigenvectors: Matrix::zeros(0, 0),
            });
        }
        if n == 1 {
            return Ok(Self {
                eigenvalues: vec![a[(0, 0)]],
                eigenvectors: Matrix::eye(1),
            });
        }

        // O(1)-probed diagonal fast path: eigenvalues are sorted diagonal entries, V is permutation
        if a.is_diagonal() {
            let mut perm: Vec<usize> = (0..n).collect();
            perm.sort_by(|&i, &j| {
                a[(i, i)]
                    .partial_cmp(&a[(j, j)])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let eigenvalues: Vec<T> = perm.iter().map(|&p| a[(p, p)]).collect();
            let mut eigenvectors = Matrix::zeros(n, n);
            for (col, &row) in perm.iter().enumerate() {
                eigenvectors[(row, col)] = T::one();
            }
            return Ok(Self {
                eigenvalues,
                eigenvectors,
            });
        }

        let mut work = a.clone();
        let mut diag = vec![T::zero(); n];
        let mut off_diag = vec![T::zero(); n];
        let mut taus = vec![T::zero(); n.saturating_sub(1)];

        // Phase 1: Blocked Householder tridiagonalization (reads lower triangle of `work`)
        sytrd_lower_blocked(&mut work, &mut diag, &mut off_diag, &mut taus);

        // Phase 2: Blocked Compact WY accumulation of orthogonal matrix Q (`DORGTR`)
        let mut eigvecs = orgtr_lower_blocked(&work, &taus);

        // Phase 3: Implicit tridiagonal QL with Wilkinson shift + parallel L1-blocked Givens replay
        tql2_batched(&mut eigvecs, &mut diag, &mut off_diag)?;

        // Phase 4: Sort eigenpairs ascending in one row-sequential pass
        sort_eigenpairs(&mut diag, &mut eigvecs);

        Ok(Self {
            eigenvalues: diag,
            eigenvectors: eigvecs,
        })
    }
}

/// Computes `y[0..m] = A_sym_lower * v[0..m]` reading ONLY the lower triangle of row-major `a`
/// (with row stride `ld`), fusing 4 rows per pass over `v` and `y` (`T::symv_lower_4rows`).
#[inline]
unsafe fn symv_lower<T: Float>(a_base: *const T, ld: usize, m: usize, v: &[T], y: &mut [T]) {
    y[..m].fill(T::zero());
    let mut r = 0;
    while r + 4 <= m {
        let vr0 = v[r];
        let vr1 = v[r + 1];
        let vr2 = v[r + 2];
        let vr3 = v[r + 3];
        let [d0, d1, d2, d3] = if r > 0 {
            let row0 = unsafe { std::slice::from_raw_parts(a_base.add(r * ld), r) };
            let row1 = unsafe { std::slice::from_raw_parts(a_base.add((r + 1) * ld), r) };
            let row2 = unsafe { std::slice::from_raw_parts(a_base.add((r + 2) * ld), r) };
            let row3 = unsafe { std::slice::from_raw_parts(a_base.add((r + 3) * ld), r) };
            T::symv_lower_4rows(
                row0,
                row1,
                row2,
                row3,
                &v[..r],
                &mut y[..r],
                [vr0, vr1, vr2, vr3],
            )
        } else {
            [T::zero(); 4]
        };

        // 4×4 lower-triangular corner block at (r..r+4, r..r+4)
        unsafe {
            let a00 = *a_base.add(r * ld + r);
            let a10 = *a_base.add((r + 1) * ld + r);
            let a11 = *a_base.add((r + 1) * ld + r + 1);
            let a20 = *a_base.add((r + 2) * ld + r);
            let a21 = *a_base.add((r + 2) * ld + r + 1);
            let a22 = *a_base.add((r + 2) * ld + r + 2);
            let a30 = *a_base.add((r + 3) * ld + r);
            let a31 = *a_base.add((r + 3) * ld + r + 1);
            let a32 = *a_base.add((r + 3) * ld + r + 2);
            let a33 = *a_base.add((r + 3) * ld + r + 3);

            y[r] = a30.mul_add(
                vr3,
                a20.mul_add(vr2, a10.mul_add(vr1, a00.mul_add(vr0, d0))),
            );
            y[r + 1] = a31.mul_add(
                vr3,
                a21.mul_add(vr2, a11.mul_add(vr1, a10.mul_add(vr0, d1))),
            );
            y[r + 2] = a32.mul_add(
                vr3,
                a22.mul_add(vr2, a21.mul_add(vr1, a20.mul_add(vr0, d2))),
            );
            y[r + 3] = a33.mul_add(
                vr3,
                a32.mul_add(vr2, a31.mul_add(vr1, a30.mul_add(vr0, d3))),
            );
        }
        r += 4;
    }
    while r < m {
        let row = unsafe { std::slice::from_raw_parts(a_base.add(r * ld), r) };
        let vr = v[r];
        let dot = T::symv_lower_row(row, &v[..r], &mut y[..r], vr);
        let diag = unsafe { *a_base.add(r * ld + r) };
        y[r] = diag.mul_add(vr, dot);
        r += 1;
    }
}

/// Generates Householder reflector `H = I - tau * v * v^T` annihilating `x[1..]`:
/// `H * x = [alpha, 0, ..., 0]^T`. Normalizes `x[0] = 1` and returns `(alpha, tau)`.
#[inline]
fn householder_vec<T: Float>(x: &mut [T]) -> (T, T) {
    let len = x.len();
    if len == 0 {
        return (T::zero(), T::zero());
    }
    let x0 = x[0];
    if len == 1 {
        x[0] = T::one();
        return (x0, T::zero());
    }
    let tail_sq = T::dot_contiguous(&x[1..], &x[1..]);
    if tail_sq <= T::min_positive() * T::min_positive() {
        x[0] = T::one();
        return (x0, T::zero());
    }
    let norm = (x0 * x0 + tail_sq).sqrt();
    let alpha = if x0 >= T::zero() { -norm } else { norm };
    let v0 = x0 - alpha;
    let inv_v0 = v0.inv();
    for val in &mut x[1..] {
        *val *= inv_v0;
    }
    x[0] = T::one();
    let tau = (alpha - x0) / alpha;
    (alpha, tau)
}

/// Phase 1: Blocked Householder reduction of symmetric matrix `a` (lower triangle) to
/// tridiagonal form `(d[0..n], e[0..n-1])`. Stores Householder vectors below the subdiagonal
/// of `a` (column `k`, rows `k+2..n`, implicit 1 at `(k+1, k)`) and scaling factors in `taus[0..n-1]`.
#[allow(
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names
)]
fn sytrd_lower_blocked<T: Float>(a: &mut Matrix<T>, d: &mut [T], e: &mut [T], taus: &mut [T]) {
    const NB: usize = 32;
    let n = a.rows();
    let a_ptr = a.as_mut_slice().as_mut_ptr();
    let half = T::from_f64(0.5);

    let mut v_col = vec![T::zero(); NB * n];
    let mut w_col = vec![T::zero(); NB * n];
    let mut y_buf = vec![T::zero(); n];

    let mut k = 0;
    while k + NB < n {
        let m = n - k;
        let nb = NB.min(m - 1);
        let a_sub = unsafe { a_ptr.add(k * n + k) };

        // DLATRD: factor `nb` columns of `A_sub` (`m × m`), accumulating V and W (`m × nb`, col-major)
        for j in 0..nb {
            let vj_off = j * m;
            // 1. Copy column `j` (rows `j..m`) of `A_sub` into `v_col[vj_off + j .. vj_off + m]`
            for r in j..m {
                v_col[vj_off + r] = unsafe { *a_sub.add(r * n + j) };
            }
            // Apply pending updates from previous `0..j` reflectors in this block:
            // col_j[j..m] -= sum_{p=0..j} (W[j, p] * V[j..m, p] + V[j, p] * W[j..m, p])
            for p in 0..j {
                let wp_j = w_col[p * m + j];
                let vp_j = v_col[p * m + j];
                if !wp_j.is_zero() {
                    let (left, right) = v_col.split_at_mut(vj_off);
                    T::axpy_contiguous(-wp_j, &left[p * m + j..p * m + m], &mut right[j..m]);
                }
                if !vp_j.is_zero() {
                    T::axpy_contiguous(
                        -vp_j,
                        &w_col[p * m + j..p * m + m],
                        &mut v_col[vj_off + j..vj_off + m],
                    );
                }
            }

            // Record diagonal entry `d[k + j]` and generate Householder reflector on `j+1..m`
            d[k + j] = v_col[vj_off + j];
            v_col[vj_off..=vj_off + j].fill(T::zero());

            let (alpha, tau) = householder_vec(&mut v_col[vj_off + j + 1..vj_off + m]);
            e[k + j] = alpha;
            taus[k + j] = tau;

            // Write Householder vector tail back to `A_sub[j+2..m, j]`
            for r in (j + 2)..m {
                unsafe {
                    *a_sub.add(r * n + j) = v_col[vj_off + r];
                }
            }

            // Compute w_j = tau * (A_cur * v_j) - 0.5 * tau * (v_j^T * (tau * A_cur * v_j)) * v_j
            let wj_off = j * m;
            w_col[wj_off..=wj_off + j].fill(T::zero());
            if tau.is_zero() {
                w_col[wj_off + j + 1..wj_off + m].fill(T::zero());
            } else {
                let tail_len = m - (j + 1);
                let vj_tail = &v_col[vj_off + j + 1..vj_off + m];
                let a_tail = unsafe { a_sub.add((j + 1) * n + (j + 1)) };

                // y[0..tail_len] = A_sub_lower[j+1..m, j+1..m] * vj_tail
                unsafe {
                    symv_lower(
                        a_tail.cast_const(),
                        n,
                        tail_len,
                        vj_tail,
                        &mut y_buf[..tail_len],
                    );
                }

                // Subtract pending block updates for p in 0..j using 4-way fused dot4 & axpy4
                let mut p = 0;
                while p + 4 <= j {
                    let v0 = &v_col[p * m + j + 1..p * m + m];
                    let v1 = &v_col[(p + 1) * m + j + 1..(p + 1) * m + m];
                    let v2 = &v_col[(p + 2) * m + j + 1..(p + 2) * m + m];
                    let v3 = &v_col[(p + 3) * m + j + 1..(p + 3) * m + m];
                    let w0 = &w_col[p * m + j + 1..p * m + m];
                    let w1 = &w_col[(p + 1) * m + j + 1..(p + 1) * m + m];
                    let w2 = &w_col[(p + 2) * m + j + 1..(p + 2) * m + m];
                    let w3 = &w_col[(p + 3) * m + j + 1..(p + 3) * m + m];
                    let d_wv = T::dot4_contiguous(w0, w1, w2, w3, vj_tail);
                    let d_vv = T::dot4_contiguous(v0, v1, v2, v3, vj_tail);
                    T::axpy4_contiguous(
                        [-d_wv[0], -d_wv[1], -d_wv[2], -d_wv[3]],
                        v0,
                        v1,
                        v2,
                        v3,
                        &mut y_buf[..tail_len],
                    );
                    T::axpy4_contiguous(
                        [-d_vv[0], -d_vv[1], -d_vv[2], -d_vv[3]],
                        w0,
                        w1,
                        w2,
                        w3,
                        &mut y_buf[..tail_len],
                    );
                    p += 4;
                }
                while p < j {
                    let vp_tail = &v_col[p * m + j + 1..p * m + m];
                    let wp_tail = &w_col[p * m + j + 1..p * m + m];
                    let dot_wv = T::dot_contiguous(wp_tail, vj_tail);
                    let dot_vv = T::dot_contiguous(vp_tail, vj_tail);
                    if !dot_wv.is_zero() {
                        T::axpy_contiguous(-dot_wv, vp_tail, &mut y_buf[..tail_len]);
                    }
                    if !dot_vv.is_zero() {
                        T::axpy_contiguous(-dot_vv, wp_tail, &mut y_buf[..tail_len]);
                    }
                    p += 1;
                }

                for yv in &mut y_buf[..tail_len] {
                    *yv *= tau;
                }
                let alpha_w = -half * tau * T::dot_contiguous(&y_buf[..tail_len], vj_tail);
                T::axpy_contiguous(alpha_w, vj_tail, &mut y_buf[..tail_len]);
                w_col[wj_off + j + 1..wj_off + m].copy_from_slice(&y_buf[..tail_len]);
            }
        }

        // Trailing symmetric lower-triangle-only rank-2k update on `A_sub[nb..m, nb..m]`:
        // A22_lower -= V_bot * W_bot^T + W_bot * V_bot^T
        let m2 = m - nb;
        let a22 = unsafe { a_sub.add(nb * n + nb) };
        unsafe {
            syr2k_lower_raw(
                m2,
                nb,
                -T::one(),
                v_col.as_ptr().add(nb),
                w_col.as_ptr().add(nb),
                1,
                m,
                a22,
                n,
            );
        }

        k += nb;
    }

    // Unblocked finish for the remaining `n - k <= NB` trailing block (`SYTD2`)
    let mut v_rem = vec![T::zero(); n - k];
    for j in k..(n - 1) {
        let tail_len = n - (j + 1);
        d[j] = unsafe { *a_ptr.add(j * n + j) };
        for (r, slot) in v_rem.iter_mut().enumerate().take(tail_len) {
            *slot = unsafe { *a_ptr.add((j + 1 + r) * n + j) };
        }
        let (alpha, tau) = householder_vec(&mut v_rem[..tail_len]);
        e[j] = alpha;
        taus[j] = tau;
        for (r, &val) in v_rem.iter().enumerate().take(tail_len).skip(1) {
            unsafe {
                *a_ptr.add((j + 1 + r) * n + j) = val;
            }
        }
        if !tau.is_zero() {
            let a_tail = unsafe { a_ptr.add((j + 1) * n + (j + 1)) };
            unsafe {
                symv_lower(
                    a_tail.cast_const(),
                    n,
                    tail_len,
                    &v_rem[..tail_len],
                    &mut y_buf[..tail_len],
                );
            }
            for yv in &mut y_buf[..tail_len] {
                *yv *= tau;
            }
            let alpha_w = -half * tau * T::dot_contiguous(&y_buf[..tail_len], &v_rem[..tail_len]);
            T::axpy_contiguous(alpha_w, &v_rem[..tail_len], &mut y_buf[..tail_len]);

            // Symmetric lower rank-2 update: A_tail[r, 0..=r] -= v[r]*w[0..=r] + w[r]*v[0..=r]
            for r in 0..tail_len {
                let vr = v_rem[r];
                let wr = y_buf[r];
                let row = unsafe { std::slice::from_raw_parts_mut(a_tail.add(r * n), r + 1) };
                if !vr.is_zero() {
                    T::axpy_contiguous(-vr, &y_buf[..=r], row);
                }
                if !wr.is_zero() {
                    T::axpy_contiguous(-wr, &v_rem[..=r], row);
                }
            }
        }
    }
    d[n - 1] = unsafe { *a_ptr.add((n - 1) * n + (n - 1)) };
    e[n - 1] = T::zero();
}

/// Phase 2: Forms the orthogonal matrix `Q` (`n × n`) from the `n - 1` Householder reflectors
/// stored below the subdiagonal of `a` (`DORGTR`), using Blocked Compact WY GEMM updates.
#[allow(clippy::similar_names)]
fn orgtr_lower_blocked<T: Float>(a: &Matrix<T>, taus: &[T]) -> Matrix<T> {
    const NB: usize = 32;
    let n = a.rows();
    let mut q = Matrix::zeros(n, n);
    q[(0, 0)] = T::one();
    if n <= 1 {
        return q;
    }

    let n_ref = n - 1; // Reflectors 0..n_ref act on rows/cols 1..n
    let a_ptr = a.as_slice().as_ptr();
    let q_ptr = q.as_mut_slice().as_mut_ptr();

    let mut v_col = vec![T::zero(); NB * n_ref];
    let mut t_mat = [T::zero(); NB * NB];
    let mut z_vec = [T::zero(); NB];
    let mut w_buf = vec![T::zero(); NB * n_ref];
    let mut w2_buf = vec![T::zero(); NB * n_ref];
    let mut tv_buf = [T::zero(); NB * NB];

    // Process blocks in reverse from the bottom-right corner back to (1, 1)
    let mut end = n_ref;
    while end > 0 {
        let nb = end.min(NB);
        let start = end - nb;
        let m_rem = n_ref - start; // reflector length

        // Copy `nb` Householder vectors (columns `start..end` of `a`, rows `start+1..n`)
        // into column-major unit-lower-trapezoidal `v_col` (`m_rem × nb`)
        for j in 0..nb {
            let col_off = j * m_rem;
            v_col[col_off..col_off + j].fill(T::zero());
            v_col[col_off + j] = T::one();
            let a_col = start + j;
            for r in (j + 1)..m_rem {
                v_col[col_off + r] = unsafe { *a_ptr.add((start + 1 + r) * n + a_col) };
            }
        }

        build_wy_t(&v_col, m_rem, nb, &taus[start..end], &mut t_mat, &mut z_vec);

        let q_sub = unsafe { q_ptr.add((start + 1) * n + (start + 1)) };
        unsafe {
            apply_wy_block_to_identity_panel(
                &v_col,
                &t_mat,
                m_rem,
                nb,
                q_sub,
                n,
                m_rem,
                &mut w_buf,
                &mut w2_buf,
                &mut tv_buf,
            );
        }

        end = start;
    }

    q
}

/// Phase 3: Implicit tridiagonal QL algorithm with Wilkinson shift (`TQL2`).
/// Computes eigenvalues on 1D arrays `(d, e)` using inline `fast_hypot`, recording Givens
/// rotations in batches and replaying them in parallel L1-blocked SIMD strips onto `z`.
#[allow(clippy::many_single_char_names)]
fn tql2_batched<T: Float>(z: &mut Matrix<T>, d: &mut [T], e: &mut [T]) -> Result<()> {
    const FLUSH_THRESHOLD: usize = 65_536;
    let n = z.rows();
    e[n - 1] = T::zero();

    let mut f = T::zero();
    let mut tst1 = T::zero();
    let eps = T::eps();
    let two = T::from_f64(2.0);
    let mut rots: Vec<(u32, u32, T, T)> = Vec::with_capacity((n * n).min(FLUSH_THRESHOLD));

    for l in 0..n {
        tst1 = tst1.max_val(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m > l {
            let mut iter = 0usize;
            loop {
                iter += 1;
                if iter > 100 {
                    return Err(MatrixError::ConvergenceFailure);
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (two * e[l]);
                let mut r = fast_hypot(p, T::one());
                if p < T::zero() {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for di in &mut d[(l + 2)..n] {
                    *di -= h;
                }
                f += h;

                // Implicit QL sweep from m down to l
                p = d[m];
                let mut c = T::one();
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = T::zero();
                let mut s2 = T::zero();

                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = fast_hypot(p, e[i]);
                    e[i + 1] = s * r;
                    let inv_r = r.inv();
                    s = e[i] * inv_r;
                    c = p * inv_r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);

                    // z_new[k, i+1] = c * z[k, i+1] + s * z[k, i]
                    // z_new[k, i]   = c * z[k, i]   - s * z[k, i+1]
                    #[allow(clippy::cast_possible_truncation)]
                    rots.push(((i + 1) as u32, i as u32, c, s));
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;

                if rots.len() >= FLUSH_THRESHOLD {
                    apply_givens_parallel(z, &rots);
                    rots.clear();
                }

                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = T::zero();
    }

    if !rots.is_empty() {
        apply_givens_parallel(z, &rots);
    }
    Ok(())
}

/// Sorts eigenvalues in ascending order and permutes corresponding columns of `z` in one pass.
fn sort_eigenpairs<T: Float>(d: &mut [T], z: &mut Matrix<T>) {
    let n = d.len();
    let mut perm: Vec<usize> = (0..n).collect();
    perm.sort_by(|&a, &b| d[a].partial_cmp(&d[b]).unwrap_or(std::cmp::Ordering::Equal));

    if perm.iter().enumerate().all(|(i, &p)| i == p) {
        return;
    }

    let d_sorted: Vec<T> = perm.iter().map(|&p| d[p]).collect();
    d.copy_from_slice(&d_sorted);

    let mut row_tmp = vec![T::zero(); n];
    for r in 0..n {
        let row = z.row_mut(r);
        for (dst_c, &src_c) in perm.iter().enumerate() {
            row_tmp[dst_c] = row[src_c];
        }
        row.copy_from_slice(&row_tmp);
    }
}

impl<T: Float> Matrix<T> {
    /// Computes the symmetric eigendecomposition `A = V * D * V^T` (reads lower triangle).
    ///
    /// # Errors
    /// Returns [`MatrixError::NotSquare`] or [`MatrixError::ConvergenceFailure`].
    #[inline]
    pub fn symmetric_eigen(&self) -> Result<SymmetricEigen<T>> {
        SymmetricEigen::decompose(self)
    }
}

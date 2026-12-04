#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};

use matrix::{
    Axis, Cholesky, Complex, Lu, Matrix, MatrixError, Qr, Ring, SMatrix, Scalar, Svd,
    SymmetricEigen, gemm_views, matmul_views,
};

// Deterministic pseudo-random generator (zero dependencies)
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    fn next_f64(&mut self) -> f64 {
        let bits = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        bits * 2.0 - 1.0
    }
    fn next_f32(&mut self) -> f32 {
        self.next_f64() as f32
    }
    fn next_i32(&mut self) -> i32 {
        ((self.next_u64() >> 32) % 21) as i32 - 10
    }
}

fn rand_f64(rows: usize, cols: usize, seed: u64) -> Matrix<f64> {
    let mut rng = Lcg::new(seed);
    Matrix::from_fn(rows, cols, |_, _| rng.next_f64())
}

fn rand_f32(rows: usize, cols: usize, seed: u64) -> Matrix<f32> {
    let mut rng = Lcg::new(seed);
    Matrix::from_fn(rows, cols, |_, _| rng.next_f32())
}

fn naive_gemm<T: Ring>(a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
    let (m, k) = a.shape();
    let n = b.cols();
    let mut c = Matrix::zeros(m, n);
    for i in 0..m {
        for p in 0..k {
            let aip = a[(i, p)];
            for j in 0..n {
                let prev = c[(i, j)];
                c[(i, j)] = aip.mul_add(b[(p, j)], prev);
            }
        }
    }
    c
}

fn assert_close_f64(a: &Matrix<f64>, b: &Matrix<f64>, tol: f64) {
    assert_eq!(a.shape(), b.shape());
    let diff = a.try_sub(b).unwrap().norm_max();
    assert!(
        diff <= tol,
        "max diff {} exceeds tol {} for shape {:?}",
        diff,
        tol,
        a.shape()
    );
}

fn assert_close_f32(a: &Matrix<f32>, b: &Matrix<f32>, tol: f32) {
    assert_eq!(a.shape(), b.shape());
    let diff = a.try_sub(b).unwrap().norm_max();
    assert!(
        diff <= tol,
        "max diff {} exceeds tol {} for shape {:?}",
        diff,
        tol,
        a.shape()
    );
}

// ============================================================================
// 1. Custom User Algebraic Ring (Mod 97) to prove true genericity
// ============================================================================

#[derive(Copy, Clone, Default, PartialEq, Debug)]
struct Mod97(i32);

impl Mod97 {
    fn new(v: i32) -> Self {
        Self(v.rem_euclid(97))
    }
}
impl Add for Mod97 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.0 + rhs.0)
    }
}
impl AddAssign for Mod97 {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl Sub for Mod97 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.0 - rhs.0)
    }
}
impl SubAssign for Mod97 {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl Mul for Mod97 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(self.0 * rhs.0)
    }
}
impl MulAssign for Mod97 {
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl Scalar for Mod97 {}
impl Ring for Mod97 {
    fn zero() -> Self {
        Mod97(0)
    }
    fn one() -> Self {
        Mod97(1)
    }
    fn is_zero(&self) -> bool {
        self.0 == 0
    }
}

#[test]
fn test_custom_ring_mod97() {
    let a = Matrix::from_fn(29, 37, |r, c| Mod97::new((r * 7 + c * 3 + 1) as i32));
    let b = Matrix::from_fn(37, 23, |r, c| Mod97::new((r * 5 + c * 11 + 2) as i32));
    let c_fast = a.matmul(&b).unwrap();
    let c_ref = naive_gemm(&a, &b);
    assert_eq!(c_fast, c_ref);

    // Kronecker on custom ring
    let x = Matrix::from_fn(2, 3, |r, c| Mod97::new((r + c + 1) as i32));
    let y = Matrix::from_fn(3, 2, |r, c| Mod97::new((r * 2 + c + 3) as i32));
    let k = x.kron(&y);
    assert_eq!(k.shape(), (6, 6));
    assert_eq!(k[(3 + 2, 2 * 2 + 1)], x[(1, 2)] * y[(2, 1)]);
}

// ============================================================================
// 2. GEMM Accuracy across types, odd sizes, strided views, alpha/beta, parallel
// ============================================================================

#[test]
fn test_gemm_f32_various_shapes() {
    let shapes = [
        (1, 1, 1),
        (3, 5, 7),
        (8, 12, 9),
        (17, 29, 23),
        (65, 73, 51),
        (137, 149, 131), // triggers parallel BLIS + edge panels
        (19, 260, 129),  // short-wide parallel path
        (260, 19, 129),  // tall-skinny parallel path
    ];
    for &(m, n, k) in &shapes {
        let a = rand_f32(m, k, (m * 31 + n * 17 + k) as u64);
        let b = rand_f32(k, n, (m * 13 + n * 29 + k + 7) as u64);
        let c_fast = a.matmul(&b).unwrap();
        let c_ref = naive_gemm(&a, &b);
        assert_close_f32(&c_fast, &c_ref, 1e-4 * (k as f32).sqrt().max(1.0));
    }
}

#[test]
fn test_gemm_f64_various_shapes() {
    let shapes = [
        (1, 1, 1),
        (4, 6, 5),
        (19, 23, 31),
        (67, 71, 61),
        (145, 139, 133), // parallel BLIS + odd edges
        (20, 270, 140),  // short-wide parallel
    ];
    for &(m, n, k) in &shapes {
        let a = rand_f64(m, k, (m * 41 + n * 19 + k) as u64);
        let b = rand_f64(k, n, (m * 7 + n * 53 + k + 3) as u64);
        let c_fast = a.matmul(&b).unwrap();
        let c_ref = naive_gemm(&a, &b);
        assert_close_f64(&c_fast, &c_ref, 1e-11 * (k as f64));
    }
}

#[test]
fn test_gemm_i32_exact() {
    for &(m, n, k) in &[(7, 9, 11), (33, 41, 29), (133, 141, 129)] {
        let mut rng = Lcg::new((m * 100 + n * 10 + k) as u64);
        let a = Matrix::from_fn(m, k, |_, _| rng.next_i32());
        let b = Matrix::from_fn(k, n, |_, _| rng.next_i32());
        let c_fast = a.matmul(&b).unwrap();
        let c_ref = naive_gemm(&a, &b);
        assert_eq!(c_fast, c_ref);
    }
}

#[test]
fn test_gemm_alpha_beta_and_transposed_views() {
    let a = rand_f64(135, 142, 101);
    let b = rand_f64(135, 139, 202);
    let mut c = rand_f64(142, 139, 303);
    let c_orig = c.clone();

    let alpha = 2.5;
    let beta = -1.25;
    // C = alpha * A^T * B + beta * C (zero-copy A.t()!)
    gemm_views(alpha, a.t(), b.as_view(), beta, c.as_view_mut()).unwrap();

    let expected = a
        .transpose()
        .matmul(&b)
        .unwrap()
        .scale(alpha)
        .try_add(&c_orig.scale(beta))
        .unwrap();
    assert_close_f64(&c, &expected, 1e-10);

    // Also test A * B^T and writing into transposed C.t_mut()
    let x = rand_f64(131, 137, 404);
    let y = rand_f64(129, 137, 505);
    let mut z = Matrix::zeros(129, 131);
    gemm_views(1.0, x.as_view(), y.t(), 0.0, z.t_mut()).unwrap();
    let expected_z = matmul_views(x.as_view(), y.t()).unwrap().transpose();
    assert_close_f64(&z, &expected_z, 1e-10);
}

#[test]
fn test_complex_matmul_and_lu() {
    let a = Matrix::from_rows(&[
        &[Complex::new(2.0f64, 1.0), Complex::new(1.0, -1.0)],
        &[Complex::new(0.0, 2.0), Complex::new(3.0, 1.0)],
    ])
    .unwrap();
    let b = Matrix::from_rows(&[&[Complex::new(1.0f64, 2.0)], &[Complex::new(-1.0, 3.0)]]).unwrap();

    let lu = a.lu().unwrap();
    let x = lu.solve(&b).unwrap();
    let ax = a.matmul(&x).unwrap();
    for i in 0..2 {
        assert!((ax[(i, 0)] - b[(i, 0)]).abs() < 1e-12);
    }

    let inv = lu.inverse().unwrap();
    let prod = a.matmul(&inv).unwrap();
    let eye = Matrix::<Complex<f64>>::eye(2);
    for r in 0..2 {
        for c in 0..2 {
            assert!((prod[(r, c)] - eye[(r, c)]).abs() < 1e-12);
        }
    }
}

// ============================================================================
// 3. Views, Slicing, Reshaping, Concatenation, Broadcasting, Reductions, Kronecker
// ============================================================================

#[test]
fn test_views_slicing_reshape_concat() {
    let m = Matrix::from_fn(4, 5, |r, c| (r * 10 + c) as f64);
    let sub = m.slice(1..3, 2..5).unwrap();
    assert_eq!(sub.shape(), (2, 3));
    assert_eq!(sub[(0, 0)], 12.0);
    assert_eq!(sub[(1, 2)], 24.0);

    let sub_t = sub.t().to_owned_matrix();
    assert_eq!(sub_t.shape(), (3, 2));
    assert_eq!(sub_t[(2, 1)], 24.0);

    let mut r = m.clone();
    r.reshape(2, 10).unwrap();
    assert_eq!(r[(1, 0)], 20.0);

    let a = Matrix::from_rows(&[&[1, 2], &[3, 4]]).unwrap();
    let b = Matrix::from_rows(&[&[5, 6], &[7, 8]]).unwrap();
    let v = Matrix::vstack(&[&a, &b]).unwrap();
    assert_eq!(v.shape(), (4, 2));
    assert_eq!(v[(3, 1)], 8);
    let h = Matrix::hstack(&[&a, &b]).unwrap();
    assert_eq!(h.shape(), (2, 4));
    assert_eq!(h[(1, 3)], 8);
}

#[test]
fn test_broadcasting_and_reductions() {
    let m = Matrix::from_rows(&[&[1.0f64, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    let row_bias = Matrix::from_rows(&[&[10.0, 20.0, 30.0]]).unwrap();
    let col_scale = Matrix::from_rows(&[&[2.0], &[3.0]]).unwrap();

    let added = m.broadcast_add(&row_bias).unwrap();
    assert_eq!(added.as_slice(), &[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

    let scaled = m.broadcast_mul(&col_scale).unwrap();
    assert_eq!(scaled.as_slice(), &[2.0, 4.0, 6.0, 12.0, 15.0, 18.0]);

    // (2, 1) + (1, 3) -> (2, 3)
    let outer_sum = col_scale.broadcast_add(&row_bias).unwrap();
    assert_eq!(outer_sum.shape(), (2, 3));
    assert_eq!(outer_sum[(1, 2)], 33.0);

    assert_eq!(m.sum_axis(Axis::Rows).as_slice(), &[5.0, 7.0, 9.0]);
    assert_eq!(m.sum_axis(Axis::Cols).as_slice(), &[6.0, 15.0]);
    assert_eq!(
        m.mean_axis(Axis::Rows).unwrap().as_slice(),
        &[2.5, 3.5, 4.5]
    );
    assert_eq!(m.min_axis(Axis::Cols).unwrap().as_slice(), &[1.0, 4.0]);
    assert_eq!(m.max_axis(Axis::Cols).unwrap().as_slice(), &[3.0, 6.0]);
    assert_eq!(m.argmax_axis(Axis::Cols).unwrap(), vec![2, 2]);
}

#[test]
fn test_kronecker_identities() {
    // Mixed-product property: (A ⊗ B)(C ⊗ D) = (AC) ⊗ (BD)
    let a = rand_f64(3, 4, 1);
    let b = rand_f64(5, 2, 2);
    let c = rand_f64(4, 3, 3);
    let d = rand_f64(2, 6, 4);

    let lhs = a.kron(&b).matmul(&c.kron(&d)).unwrap();
    let rhs = a.matmul(&c).unwrap().kron(&b.matmul(&d).unwrap());
    assert_close_f64(&lhs, &rhs, 1e-12);

    // Transpose property: (A ⊗ B)^T = A^T ⊗ B^T
    let kt = a.kron(&b).transpose();
    let tk = a.t().kron(b.t());
    assert_close_f64(&kt, &tk, 1e-14);
}

// ============================================================================
// 4. Fixed-Size Stack SMatrix
// ============================================================================

#[test]
fn test_smatrix_ops() {
    let a = SMatrix::from_array([[4.0f64, 7.0], [2.0, 6.0]]);
    assert!((a.det2() - 10.0).abs() < 1e-12);
    let inv = a.try_inverse2().unwrap();
    let id = a * inv;
    assert_close_f64(&id.to_matrix(), &Matrix::eye(2), 1e-12);

    let m3 = SMatrix::from_array([[1.0f64, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]]);
    assert!((m3.det3() - 1.0).abs() < 1e-12);
    let inv3 = m3.try_inverse3().unwrap();
    assert_close_f64(&(m3 * inv3).to_matrix(), &Matrix::eye(3), 1e-12);

    let u = SMatrix::from_array([[1.0f64], [0.0], [0.0]]);
    let v = SMatrix::from_array([[0.0f64], [1.0], [0.0]]);
    assert_eq!(u.cross(&v), SMatrix::from_array([[0.0], [0.0], [1.0]]));

    // 4×4 general det & inverse via LU
    let m4 = SMatrix::from_array([
        [4.0f64, 1.0, 2.0, 0.0],
        [1.0, 5.0, 1.0, 2.0],
        [2.0, 1.0, 6.0, 1.0],
        [0.0, 2.0, 1.0, 3.0],
    ]);
    let inv4 = m4.try_inverse().unwrap();
    assert_close_f64(&(m4 * inv4).to_matrix(), &Matrix::eye(4), 1e-12);
}

// ============================================================================
// 5. Decompositions: LU, Cholesky, QR, Symmetric Eigen, SVD
// ============================================================================

#[test]
fn test_lu_blocked_and_singular() {
    for &n in &[4usize, 15, 70, 135] {
        let mut a = rand_f64(n, n, (n * 17) as u64);
        // Make well-conditioned by adding diagonal dominance
        for i in 0..n {
            a[(i, i)] += (n as f64) * 0.5;
        }
        let b = rand_f64(n, 3, (n * 31) as u64);
        let lu = Lu::decompose(&a).unwrap();
        let x = lu.solve(&b).unwrap();
        let resid = a.matmul(&x).unwrap().try_sub(&b).unwrap().norm_max();
        assert!(resid < 1e-11, "LU residual {resid} for n={n}");

        // Verify PA = LU
        let l = lu.l();
        let u = lu.u();
        let lu_prod = l.matmul(&u).unwrap();
        let mut pa = Matrix::zeros(n, n);
        for i in 0..n {
            pa.row_mut(i).copy_from_slice(a.row(lu.pivots()[i]));
        }
        assert_close_f64(&pa, &lu_prod, 1e-10);

        if n <= 70 {
            let inv = lu.inverse().unwrap();
            assert_close_f64(&a.matmul(&inv).unwrap(), &Matrix::eye(n), 1e-10);
        }
    }

    // Singular matrix detection
    let sing = Matrix::from_rows(&[&[1.0f64, 2.0], &[2.0, 4.0]]).unwrap();
    let lu_s = sing.lu().unwrap();
    assert!(lu_s.is_singular());
    assert_eq!(lu_s.det(), 0.0);
    assert_eq!(lu_s.inverse().unwrap_err(), MatrixError::SingularMatrix);
}

#[test]
fn test_cholesky_blocked_and_non_spd() {
    for &n in &[5usize, 32, 96, 140] {
        let g = rand_f64(n, n, (n * 23) as u64);
        // SPD: A = G^T G + n * I
        let mut a = matmul_views(g.t(), g.as_view()).unwrap();
        for i in 0..n {
            a[(i, i)] += n as f64;
        }
        let chol = Cholesky::decompose(&a).unwrap();
        let l = chol.l();
        let llt = matmul_views(l.as_view(), l.t()).unwrap();
        assert_close_f64(&a, &llt, 1e-10);

        let b = rand_f64(n, 2, (n * 97) as u64);
        let x = chol.solve(&b).unwrap();
        assert_close_f64(&a.matmul(&x).unwrap(), &b, 1e-10);

        let det_chol = chol.det();
        let det_lu = a.det().unwrap();
        if det_lu.is_finite() && det_lu > 0.0 {
            assert!((det_chol - det_lu).abs() / det_lu.abs() < 1e-10);
        }
    }

    // Indefinite matrix must fail
    let indef = Matrix::from_rows(&[&[1.0f64, 2.0], &[2.0, 1.0]]).unwrap();
    assert_eq!(
        indef.cholesky().unwrap_err(),
        MatrixError::NotPositiveDefinite
    );
}

#[test]
fn test_qr_square_and_least_squares() {
    for &(m, n) in &[(5usize, 5usize), (30, 12), (80, 40)] {
        let a = rand_f64(m, n, (m * 11 + n) as u64);
        let qr = Qr::decompose(&a).unwrap();
        let q = qr.q();
        let r = qr.r();

        // Orthonormality: Q^T Q = I_n
        let qtq = matmul_views(q.t(), q.as_view()).unwrap();
        assert_close_f64(&qtq, &Matrix::eye(n), 1e-12);

        // Reconstruction: Q R = A
        assert_close_f64(&q.matmul(&r).unwrap(), &a, 1e-12);

        // Least squares normal equations: A^T (A x - b) = 0
        let b = rand_f64(m, 2, (m * 7 + n * 3) as u64);
        let x = qr.solve_least_squares(&b).unwrap();
        let resid = a.matmul(&x).unwrap().try_sub(&b).unwrap();
        let normal_err = matmul_views(a.t(), resid.as_view()).unwrap().norm_max();
        assert!(normal_err < 1e-11, "QR normal eq error {normal_err}");
    }
}

#[test]
fn test_symmetric_eigen() {
    for &n in &[1usize, 2, 5, 25, 64] {
        let g = rand_f64(n, n, (n * 59 + 3) as u64);
        let a = g.try_add(&g.transpose()).unwrap().scale(0.5);

        let eig = SymmetricEigen::decompose(&a).unwrap();
        let v = &eig.eigenvectors;
        let d = Matrix::from_diag(&eig.eigenvalues);

        // Eigenvalues sorted ascending
        for i in 1..n {
            assert!(eig.eigenvalues[i] >= eig.eigenvalues[i - 1] - 1e-12);
        }

        // V^T V = I
        let vtv = matmul_views(v.t(), v.as_view()).unwrap();
        assert_close_f64(&vtv, &Matrix::eye(n), 1e-11);

        // V D V^T = A
        let recon = matmul_views(v.matmul(&d).unwrap().as_view(), v.t()).unwrap();
        assert_close_f64(&recon, &a, 1e-11);

        // Trace equals sum of eigenvalues
        let eig_sum: f64 = eig.eigenvalues.iter().sum();
        assert!((eig_sum - a.trace().unwrap()).abs() < 1e-11);
    }
}

#[test]
fn test_svd_tall_square_wide_and_rank_deficient() {
    let shapes = [(4, 4), (10, 6), (6, 10), (35, 20), (20, 35)];
    for &(m, n) in &shapes {
        let a = rand_f64(m, n, (m * 73 + n * 19) as u64);
        let svd = Svd::decompose(&a).unwrap();
        let k = m.min(n);
        assert_eq!(svd.u.shape(), (m, k));
        assert_eq!(svd.s.len(), k);
        assert_eq!(svd.v.shape(), (n, k));

        // Singular values non-negative & descending
        for i in 0..k {
            assert!(svd.s[i] >= 0.0);
            if i > 0 {
                assert!(svd.s[i - 1] >= svd.s[i] - 1e-12);
            }
        }

        // U^T U = I_k, V^T V = I_k
        assert_close_f64(
            &matmul_views(svd.u.t(), svd.u.as_view()).unwrap(),
            &Matrix::eye(k),
            1e-11,
        );
        assert_close_f64(
            &matmul_views(svd.v.t(), svd.v.as_view()).unwrap(),
            &Matrix::eye(k),
            1e-11,
        );

        // Reconstruction: U * diag(s) * V^T = A
        let sigma = Matrix::from_diag(&svd.s);
        let recon = matmul_views(svd.u.matmul(&sigma).unwrap().as_view(), svd.v.t()).unwrap();
        assert_close_f64(&recon, &a, 1e-11);

        // Moore-Penrose pseudoinverse identity: A * A^+ * A = A and A^+ * A * A^+ = A^+
        let pinv = svd.pinv(None);
        assert_close_f64(&a.matmul(&pinv).unwrap().matmul(&a).unwrap(), &a, 1e-10);
        assert_close_f64(
            &pinv.matmul(&a).unwrap().matmul(&pinv).unwrap(),
            &pinv,
            1e-10,
        );
    }

    // Rank-deficient matrix: rank 2 in 6×5
    let u2 = rand_f64(6, 2, 777);
    let v2 = rand_f64(2, 5, 888);
    let rank2 = u2.matmul(&v2).unwrap();
    let svd_r2 = rank2.svd().unwrap();
    assert_eq!(svd_r2.rank(None), 2);
    let pinv_r2 = svd_r2.pinv(None);
    assert_close_f64(
        &rank2.matmul(&pinv_r2).unwrap().matmul(&rank2).unwrap(),
        &rank2,
        1e-11,
    );
}

#[test]
fn test_edge_cases_and_f32_decompositions() {
    // 0x0 and 1x1 edge cases
    let z0 = Matrix::<f64>::zeros(0, 0);
    assert_eq!(z0.matmul(&z0).unwrap().shape(), (0, 0));
    assert_eq!(z0.symmetric_eigen().unwrap().eigenvalues.len(), 0);
    assert_eq!(z0.svd().unwrap().s.len(), 0);

    let m1 = Matrix::from_vec(1, 1, vec![-5.0f64]).unwrap();
    let svd1 = m1.svd().unwrap();
    assert!((svd1.s[0] - 5.0).abs() < 1e-14);
    let recon1 = svd1
        .u
        .matmul(&Matrix::from_diag(&svd1.s))
        .unwrap()
        .matmul(&svd1.vt())
        .unwrap();
    assert_close_f64(&recon1, &m1, 1e-14);

    // Zero matrix eigen & SVD
    let z5 = Matrix::<f64>::zeros(5, 5);
    let eig_z = z5.symmetric_eigen().unwrap();
    assert!(eig_z.eigenvalues.iter().all(|&v| v == 0.0));
    let svd_z = Matrix::<f64>::zeros(5, 3).svd().unwrap();
    assert!(svd_z.s.iter().all(|&v| v == 0.0));

    // f32 decompositions
    let g = rand_f32(20, 20, 4242);
    let mut spd = matmul_views(g.t(), g.as_view()).unwrap();
    for i in 0..20 {
        spd[(i, i)] += 25.0;
    }
    let chol = spd.cholesky().unwrap();
    assert_close_f32(
        &matmul_views(chol.l().as_view(), chol.l().t()).unwrap(),
        &spd,
        1e-4,
    );

    let lu = spd.lu().unwrap();
    let inv = lu.inverse().unwrap();
    assert_close_f32(&spd.matmul(&inv).unwrap(), &Matrix::eye(20), 1e-4);

    let qr = g.qr().unwrap();
    assert_close_f32(&qr.q().matmul(&qr.r()).unwrap(), &g, 1e-4);

    let eig = spd.symmetric_eigen().unwrap();
    let recon_e = matmul_views(
        eig.eigenvectors
            .matmul(&Matrix::from_diag(&eig.eigenvalues))
            .unwrap()
            .as_view(),
        eig.eigenvectors.t(),
    )
    .unwrap();
    assert_close_f32(&recon_e, &spd, 1e-3);

    let svd = g.svd().unwrap();
    let recon_s = matmul_views(
        svd.u.matmul(&Matrix::from_diag(&svd.s)).unwrap().as_view(),
        svd.v.t(),
    )
    .unwrap();
    assert_close_f32(&recon_s, &g, 1e-4);

    // Operator overloads
    let a = Matrix::from_rows(&[&[1.0f64, 2.0], &[3.0, 4.0]]).unwrap();
    let b = Matrix::from_rows(&[&[5.0f64, 6.0], &[7.0, 8.0]]).unwrap();
    let sum = &a + &b;
    let diff = &b - &a;
    let neg = -&a;
    let scaled = (&a * 2.0) / 2.0;
    assert_eq!(sum[(0, 0)], 6.0);
    assert_eq!(diff[(1, 1)], 4.0);
    assert_eq!(neg[(1, 0)], -3.0);
    assert_close_f64(&scaled, &a, 1e-14);

    // Concurrent callers invoking parallel GEMM simultaneously (verifies pool re-entrancy safety)
    std::thread::scope(|s| {
        for tid in 0..4 {
            s.spawn(move || {
                let x = rand_f32(140, 140, 1000 + tid);
                let y = rand_f32(140, 140, 2000 + tid);
                let c = x.matmul(&y).unwrap();
                assert_eq!(c.shape(), (140, 140));
            });
        }
    });
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_large_blocked_decompositions_and_smatrix_4x4() {
    // SMatrix 4×4 f32 & f64 exact comparison against naive_gemm
    let a32 = SMatrix::from_array([
        [1.5f32, -2.25, 0.75, 3.0],
        [-0.5, 4.0, -1.25, 2.5],
        [2.0, 0.25, -3.5, 1.0],
        [-1.0, 3.25, 0.5, -2.0],
    ]);
    let b32 = SMatrix::from_array([
        [0.5f32, 1.0, -2.0, 0.25],
        [3.0, -0.75, 1.5, -1.0],
        [-2.5, 2.0, 0.5, 4.0],
        [1.25, -1.5, 3.0, 0.75],
    ]);
    let c32_fast = (a32 * b32).to_matrix();
    let c32_ref = naive_gemm(&a32.to_matrix(), &b32.to_matrix());
    assert_close_f32(&c32_fast, &c32_ref, 1e-5);

    let a64 = a32.map(f64::from);
    let b64 = b32.map(f64::from);
    let c64_fast = (a64 * b64).to_matrix();
    let c64_ref = naive_gemm(&a64.to_matrix(), &b64.to_matrix());
    assert_close_f64(&c64_fast, &c64_ref, 1e-13);

    // 160×160 blocked LU, Cholesky, QR, SymmetricEigen, SVD
    let n = 160usize;
    let g = rand_f64(n, n, 9001);
    let mut spd = matmul_views(g.t(), g.as_view()).unwrap();
    for i in 0..n {
        spd[(i, i)] += n as f64;
    }

    let chol = spd.cholesky().unwrap();
    let llt = matmul_views(chol.l().as_view(), chol.l().t()).unwrap();
    assert_close_f64(&llt, &spd, 1e-10);

    let mut dd = g.clone();
    for i in 0..n {
        dd[(i, i)] += n as f64;
    }
    let lu = dd.lu().unwrap();
    let rhs = rand_f64(n, 4, 9002);
    let x = lu.solve(&rhs).unwrap();
    assert_close_f64(&dd.matmul(&x).unwrap(), &rhs, 1e-10);

    let qr = dd.qr().unwrap();
    let q = qr.q();
    let r = qr.r();
    assert_close_f64(
        &matmul_views(q.t(), q.as_view()).unwrap(),
        &Matrix::eye(n),
        1e-11,
    );
    assert_close_f64(&q.matmul(&r).unwrap(), &dd, 1e-10);

    let sym = g.try_add(&g.transpose()).unwrap().scale(0.5);
    let eig = sym.symmetric_eigen().unwrap();
    let v = &eig.eigenvectors;
    let recon_e = matmul_views(
        v.matmul(&Matrix::from_diag(&eig.eigenvalues))
            .unwrap()
            .as_view(),
        v.t(),
    )
    .unwrap();
    assert_close_f64(
        &matmul_views(v.t(), v.as_view()).unwrap(),
        &Matrix::eye(n),
        1e-10,
    );
    assert_close_f64(&recon_e, &sym, 1e-10);

    let svd = g.svd().unwrap();
    let recon_s = matmul_views(
        svd.u.matmul(&Matrix::from_diag(&svd.s)).unwrap().as_view(),
        svd.v.t(),
    )
    .unwrap();
    assert_close_f64(
        &matmul_views(svd.u.t(), svd.u.as_view()).unwrap(),
        &Matrix::eye(n),
        1e-10,
    );
    assert_close_f64(
        &matmul_views(svd.v.t(), svd.v.as_view()).unwrap(),
        &Matrix::eye(n),
        1e-10,
    );
    assert_close_f64(&recon_s, &g, 1e-10);

    // Rectangular blocked SVD (180×110 and 110×180)
    let tall = rand_f64(180, 110, 9003);
    let svd_t = tall.svd().unwrap();
    let recon_t = matmul_views(
        svd_t
            .u
            .matmul(&Matrix::from_diag(&svd_t.s))
            .unwrap()
            .as_view(),
        svd_t.v.t(),
    )
    .unwrap();
    assert_close_f64(&recon_t, &tall, 1e-10);

    let wide = rand_f64(110, 180, 9004);
    let svd_w = wide.svd().unwrap();
    let recon_w = matmul_views(
        svd_w
            .u
            .matmul(&Matrix::from_diag(&svd_w.s))
            .unwrap()
            .as_view(),
        svd_w.v.t(),
    )
    .unwrap();
    assert_close_f64(&recon_w, &wide, 1e-10);
}

#[test]
fn test_diagonal_and_square_fast_paths() {
    let n = 96usize;
    let diag_vals: Vec<f64> = (0..n)
        .map(|i| {
            if i % 3 == 0 {
                -(i as f64 + 1.0)
            } else {
                i as f64 + 1.5
            }
        })
        .collect();
    let d = Matrix::from_diag(&diag_vals);
    assert!(d.is_diagonal());

    let dense = rand_f64(n, n, 5555);
    assert!(!dense.is_diagonal());

    // GEMM diagonal left (D * A) and diagonal right (A * D) with alpha/beta
    let mut c_left = rand_f64(n, n, 5556);
    let c_left_orig = c_left.clone();
    gemm_views(
        2.0,
        d.as_view(),
        dense.as_view(),
        -0.5,
        c_left.as_view_mut(),
    )
    .unwrap();
    let expected_left = naive_gemm(&d, &dense)
        .scale(2.0)
        .try_add(&c_left_orig.scale(-0.5))
        .unwrap();
    assert_close_f64(&c_left, &expected_left, 1e-11);

    let mut c_right = rand_f64(n, n, 5557);
    let c_right_orig = c_right.clone();
    gemm_views(
        1.5,
        dense.as_view(),
        d.as_view(),
        0.25,
        c_right.as_view_mut(),
    )
    .unwrap();
    let expected_right = naive_gemm(&dense, &d)
        .scale(1.5)
        .try_add(&c_right_orig.scale(0.25))
        .unwrap();
    assert_close_f64(&c_right, &expected_right, 1e-11);

    // Diagonal decompositions: LU, Cholesky (SPD), QR, SymmetricEigen, SVD
    let lu = d.lu().unwrap();
    let rhs = rand_f64(n, 3, 5558);
    assert_close_f64(&d.matmul(&lu.solve(&rhs).unwrap()).unwrap(), &rhs, 1e-11);

    let pos_diag: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 2.0).collect();
    let d_spd = Matrix::from_diag(&pos_diag);
    let chol = d_spd.cholesky().unwrap();
    assert_close_f64(
        &matmul_views(chol.l().as_view(), chol.l().t()).unwrap(),
        &d_spd,
        1e-12,
    );
    assert_eq!(d.cholesky().unwrap_err(), MatrixError::NotPositiveDefinite);

    let qr = d.qr().unwrap();
    assert_close_f64(&qr.q().matmul(&qr.r()).unwrap(), &d, 1e-12);

    let eig = d.symmetric_eigen().unwrap();
    for i in 1..n {
        assert!(eig.eigenvalues[i] >= eig.eigenvalues[i - 1]);
    }
    let v = &eig.eigenvectors;
    let recon_e = matmul_views(
        v.matmul(&Matrix::from_diag(&eig.eigenvalues))
            .unwrap()
            .as_view(),
        v.t(),
    )
    .unwrap();
    assert_close_f64(&recon_e, &d, 1e-12);

    let svd = d.svd().unwrap();
    for i in 1..n {
        assert!(svd.s[i - 1] >= svd.s[i]);
    }
    let recon_s = matmul_views(
        svd.u.matmul(&Matrix::from_diag(&svd.s)).unwrap().as_view(),
        svd.v.t(),
    )
    .unwrap();
    assert_close_f64(&recon_s, &d, 1e-12);

    // Square transpose & transpose_in_place
    let mut sq = dense.clone();
    sq.transpose_in_place().unwrap();
    assert_eq!(sq, dense.transpose());
    assert!(rand_f64(5, 7, 1).transpose_in_place().is_err());

    // Square SMatrix 2x2 and 3x3 matmul & try_inverse
    let s2 = SMatrix::from_array([[4.0f64, 7.0], [2.0, 6.0]]);
    assert_close_f64(
        &(s2 * s2.try_inverse().unwrap()).to_matrix(),
        &Matrix::eye(2),
        1e-12,
    );
    let s3 = SMatrix::from_array([[1.0f64, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]]);
    assert_close_f64(
        &(s3 * s3.try_inverse().unwrap()).to_matrix(),
        &Matrix::eye(3),
        1e-12,
    );
}

#[test]
fn test_safety_and_panic_propagation() {
    use matrix::ThreadPool;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // 1. Worker panics must propagate to the caller instead of being silently swallowed,
    //    and the pool must remain usable for subsequent jobs.
    let pool = ThreadPool::new(4);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.parallel_for(64, |tid| {
            assert!(tid != 37, "boom from worker");
        });
    }));
    assert!(panicked.is_err(), "worker panic must propagate to caller");

    let count = AtomicUsize::new(0);
    pool.parallel_for(32, |_| {
        count.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(count.load(Ordering::Relaxed), 32);

    // 2. parallel_for_chunks_mut distributes disjoint slices safely
    let mut buf = vec![0usize; 100];
    pool.parallel_for_chunks_mut(&mut buf, 13, |cid, chunk| {
        for (i, slot) in chunk.iter_mut().enumerate() {
            *slot = cid * 1000 + i;
        }
    });
    for (idx, &val) in buf.iter().enumerate() {
        assert_eq!(val, (idx / 13) * 1000 + (idx % 13));
    }

    // 3. Safe Ring SIMD methods must validate slice lengths even in --release
    assert!(
        std::panic::catch_unwind(|| {
            let mut y = [0.0f64; 3];
            let _ = f64::symv_lower_row(&[1.0; 4], &[1.0; 4], &mut y, 1.0);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let _ = f64::dot4_contiguous(&[1.0; 2], &[1.0; 4], &[1.0; 4], &[1.0; 4], &[1.0; 4]);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut y = [0.0f64; 4];
            f64::axpy4_contiguous([1.0; 4], &[1.0; 2], &[1.0; 4], &[1.0; 4], &[1.0; 4], &mut y);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut strip = [[0.0f64; 8]; 4];
            f64::apply_givens_8_batch(&mut strip, &[(0, 4, 1.0, 0.0)]);
        })
        .is_err()
    );

    // 4. Large parallel transpose & Kronecker correctness
    let rect = rand_f64(260, 275, 4242);
    let tr = rect.transpose();
    assert_eq!(tr.shape(), (275, 260));
    for r in 0..rect.rows() {
        for c in 0..rect.cols() {
            assert_eq!(tr[(c, r)], rect[(r, c)]);
        }
    }
    let ka = rand_f64(16, 16, 4243);
    let kb = rand_f64(16, 16, 4244);
    let kron = ka.kron(&kb);
    assert_eq!(kron.shape(), (256, 256));
    assert!((kron[(3 * 16 + 5, 7 * 16 + 11)] - ka[(3, 7)] * kb[(5, 11)]).abs() < 1e-12);
}

#[test]
fn test_ring_stride_and_size_overflow_checks() {
    assert!(
        std::panic::catch_unwind(|| {
            let mut c = [0.0f64; 4];
            f64::gemm_microkernel(0, 1.0, &[], &[], 0.0, &mut c, usize::MAX / 2 + 1, 1, 3, 1);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut c = [Complex::new(0.0f64, 0.0); 4];
            f64::complex_gemm_microkernel(
                0,
                Complex::new(1.0, 0.0),
                &[],
                &[],
                Complex::new(0.0, 0.0),
                &mut c,
                usize::MAX / 2 + 1,
                1,
                3,
                1,
            );
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut strip = [[0.0f32; 8]; 1];
            f32::pack_8_rows_to_strip(&[], usize::MAX / 8 + 1, &mut strip);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut strip = [[0.0f64; 8]; 1];
            f64::pack_8_rows_to_strip(&[], usize::MAX / 8 + 1, &mut strip);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut dst = [0.0f64; 1];
            f64::unpack_8_rows_from_strip(&[], &mut dst, usize::MAX / 8 + 1);
        })
        .is_err()
    );
    // Regression checks for `kc * MR` / `kc * NR` overflow in release builds
    assert!(
        std::panic::catch_unwind(|| {
            let mut c = [0.0f64; 48];
            f64::gemm_microkernel(usize::MAX / 8 + 1, 1.0, &[], &[], 0.0, &mut c, 6, 1, 1, 1);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut c = [0.0f32; 96];
            f32::gemm_microkernel(usize::MAX / 8 + 1, 1.0, &[], &[], 0.0, &mut c, 12, 1, 1, 1);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut c = [0i32; 96];
            i32::gemm_microkernel(usize::MAX / 8 + 1, 1, &[], &[], 0, &mut c, 12, 1, 1, 1);
        })
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| {
            let mut c = [Complex::new(0.0f64, 0.0); 24];
            f64::complex_gemm_microkernel(
                usize::MAX / 4 + 1,
                Complex::new(1.0, 0.0),
                &[],
                &[],
                Complex::new(0.0, 0.0),
                &mut c,
                6,
                1,
                1,
                1,
            );
        })
        .is_err()
    );
}

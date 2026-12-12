#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names
)]

use std::ops::{Add, AddAssign, Mul, MulAssign, Sub, SubAssign};

use matrix::{
    Axis, Cholesky, ColVector, Complex, ComplexFloat, Lu, Matrix, MatrixError, Qr, Ring, RowVector,
    SMatrix, Scalar, SquareMatrix, Svd, SymmetricEigen, gemm_views, matmul_views,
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

// ============================================================================
// SquareMatrix Tests
// ============================================================================

#[test]
fn test_square_matrix_construction_and_shape_enforcement() {
    // Valid constructors
    let a = SquareMatrix::from_rows(&[&[1.0f64, 2.0], &[3.0, 4.0]]).unwrap();
    assert_eq!(a.dim(), 2);
    assert_eq!(a.rows(), 2);
    assert_eq!(a.cols(), 2);
    assert_eq!(a.shape(), (2, 2));
    assert_eq!(a.len(), 4);
    assert!(!a.is_empty());
    assert_eq!(a.as_slice(), &[1.0, 2.0, 3.0, 4.0]);

    let b = SquareMatrix::from_vec(2, vec![1.0f64, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(a, b);
    let c = SquareMatrix::from_slice(2, &[1.0f64, 2.0, 3.0, 4.0]).unwrap();
    assert_eq!(a, c);
    let d = SquareMatrix::from_fn(2, |r, c| (r * 2 + c + 1) as f64);
    assert_eq!(a, d);

    assert_eq!(SquareMatrix::<i32>::zeros(3).sum(), 0);
    assert_eq!(SquareMatrix::<i32>::ones(3).sum(), 9);
    assert_eq!(SquareMatrix::<i32>::full(3, 5).sum(), 45);
    assert_eq!(SquareMatrix::<i32>::eye(4).trace(), 4);
    assert_eq!(SquareMatrix::from_diag(&[2, 3, 5]).diag(), vec![2, 3, 5]);

    // Reject non-square Matrix via try_from_matrix, TryFrom, and Matrix::into_square
    let rect = Matrix::from_rows(&[&[1.0f64, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
    assert_eq!(
        SquareMatrix::try_from_matrix(rect.clone()),
        Err(MatrixError::NotSquare { rows: 2, cols: 3 })
    );
    assert_eq!(
        SquareMatrix::try_from(rect.clone()),
        Err(MatrixError::NotSquare { rows: 2, cols: 3 })
    );
    assert_eq!(
        rect.into_square(),
        Err(MatrixError::NotSquare { rows: 2, cols: 3 })
    );

    // Reject non-square and ragged from_rows
    assert_eq!(
        SquareMatrix::from_rows(&[&[1, 2, 3], &[4, 5, 6]]),
        Err(MatrixError::NotSquare { rows: 2, cols: 3 })
    );
    assert_eq!(
        SquareMatrix::from_rows(&[&[1, 2], &[3, 4], &[5, 6]]),
        Err(MatrixError::NotSquare { rows: 3, cols: 2 })
    );
    assert_eq!(
        SquareMatrix::from_rows(&[&[1, 2], &[3]]),
        Err(MatrixError::InvalidLength {
            expected: 2,
            actual: 1
        })
    );

    // Reject invalid length and dimension overflow
    assert_eq!(
        SquareMatrix::from_vec(3, vec![1, 2, 3, 4]),
        Err(MatrixError::InvalidLength {
            expected: 9,
            actual: 4
        })
    );
    assert!(matches!(
        SquareMatrix::<i32>::from_vec(usize::MAX, vec![]),
        Err(MatrixError::InvalidArgument(_))
    ));

    // Zero-copy roundtrip with Matrix
    let sq_mat = Matrix::from_rows(&[&[5, 6], &[7, 8]]).unwrap();
    let sq = sq_mat.clone().into_square().unwrap();
    assert_eq!(sq.as_matrix(), &sq_mat);
    assert_eq!(sq.as_ref(), &sq_mat);
    let back: Matrix<i32> = sq.clone().into();
    assert_eq!(back, sq_mat);
    assert_eq!(sq.into_vec(), vec![5, 6, 7, 8]);

    // SMatrix interop
    let sm = SMatrix::from_array([[1.0f64, 2.0], [3.0, 4.0]]);
    let from_sm = SquareMatrix::from(sm);
    assert_eq!(from_sm, a);
    let back_sm: SMatrix<f64, 2, 2> = (&from_sm).try_into().unwrap();
    assert_eq!(back_sm, sm);
    assert!(from_sm.try_to_smatrix::<3>().is_err());

    // 0x0 and 1x1 edge cases
    let empty: SquareMatrix<f64> = SquareMatrix::from_rows(&[]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.dim(), 0);
    assert_eq!(empty.trace(), 0.0);
    assert_eq!(empty.det(), 1.0);
    assert!(empty.mean().is_err());
    assert_eq!(empty.pow(0).dim(), 0);
    assert_eq!(empty.pow(5).dim(), 0);

    let one = SquareMatrix::from_vec(1, vec![7.0f64]).unwrap();
    assert_eq!(one.det(), 7.0);
    assert_eq!(one.trace(), 7.0);
    assert!((one.inverse().unwrap()[(0, 0)] - 1.0 / 7.0).abs() < 1e-12);
}

#[test]
fn test_square_matrix_ops_predicates_and_operators() {
    let mut a = SquareMatrix::from_rows(&[&[1.0f64, 2.0, 3.0], &[4.0, 5.0, 6.0], &[7.0, 8.0, 9.0]])
        .unwrap();
    assert_eq!(a.trace(), 15.0);
    assert_eq!(a.diag(), vec![1.0, 5.0, 9.0]);
    assert!(!a.is_symmetric());
    assert!(!a.is_diagonal());
    assert!(!a.is_upper_triangular());
    assert!(!a.is_lower_triangular());

    // Infallible transpose_in_place (small and larger than BLOCK=32)
    let a_t = a.transpose();
    a.transpose_in_place();
    assert_eq!(a, a_t);

    let big = SquareMatrix::from_fn(45, |r, c| (r * 53 + c * 7) as i32);
    let mut big_ip = big.clone();
    big_ip.transpose_in_place();
    assert_eq!(big_ip, big.transpose());

    // Predicates
    let sym = SquareMatrix::from_rows(&[&[2.0f64, -1.0, 0.0], &[-1.0, 3.0, 4.0], &[0.0, 4.0, 5.0]])
        .unwrap();
    assert!(sym.is_symmetric());
    assert!(sym.is_symmetric_approx(0.0));
    let mut almost_sym = sym.clone();
    almost_sym[(0, 2)] = 1e-9;
    assert!(!almost_sym.is_symmetric());
    assert!(almost_sym.is_symmetric_approx(1e-8));
    assert!(!almost_sym.is_symmetric_approx(1e-10));

    let upper = SquareMatrix::from_rows(&[&[1, 2, 3], &[0, 4, 5], &[0, 0, 6]]).unwrap();
    assert!(upper.is_upper_triangular());
    assert!(!upper.is_lower_triangular());
    let lower = upper.transpose();
    assert!(lower.is_lower_triangular());
    assert!(!lower.is_upper_triangular());
    let diag = SquareMatrix::from_diag(&[1, 2, 3]);
    assert!(diag.is_diagonal());
    assert!(diag.is_upper_triangular());
    assert!(diag.is_lower_triangular());
    assert!(diag.is_symmetric());

    // swap_rows and swap_cols
    let mut sw = SquareMatrix::from_rows(&[&[1, 2], &[3, 4]]).unwrap();
    sw.swap_rows(0, 1);
    assert_eq!(sw.as_slice(), &[3, 4, 1, 2]);
    sw.swap_cols(0, 1);
    assert_eq!(sw.as_slice(), &[4, 3, 2, 1]);

    // Arithmetic & operator overloads
    let x = SquareMatrix::from_rows(&[&[2.0f64, 4.0], &[6.0, 8.0]]).unwrap();
    let y = SquareMatrix::from_rows(&[&[1.0f64, 2.0], &[3.0, 4.0]]).unwrap();
    assert_eq!((&x + &y).as_slice(), &[3.0, 6.0, 9.0, 12.0]);
    assert_eq!((&x - &y).as_slice(), &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(x.hadamard(&y).unwrap().as_slice(), &[2.0, 8.0, 18.0, 32.0]);
    assert_eq!(
        x.elementwise_div(&y).unwrap().as_slice(),
        &[2.0, 2.0, 2.0, 2.0]
    );
    assert_eq!((&y * 2.0), x);
    assert_eq!((&x / 2.0), y);
    assert_eq!((-&y).as_slice(), &[-1.0, -2.0, -3.0, -4.0]);

    let mut acc = y.clone();
    acc += &y;
    assert_eq!(acc, x);
    acc -= &y;
    assert_eq!(acc, y);
    acc *= 2.0;
    assert_eq!(acc, x);
    acc /= 2.0;
    assert_eq!(acc, y);
    acc.axpy(1.0, &y).unwrap();
    assert_eq!(acc, x);

    // Kronecker preserves SquareMatrix
    let k = x.kron(&SquareMatrix::eye(2));
    assert_eq!(k.dim(), 4);
    assert_eq!(k.trace(), 20.0);

    // Dimension mismatch errors
    let m3 = SquareMatrix::<f64>::eye(3);
    assert!(x.try_add(&m3).is_err());
    assert!(x.try_sub(&m3).is_err());
    assert!(x.hadamard(&m3).is_err());
    assert!(x.matmul(&m3).is_err());
    assert!(x.dot(&m3).is_err());

    // Norms, map, zip_with, Debug/Display
    assert!((y.norm_fro() - 30.0f64.sqrt()).abs() < 1e-12);
    assert_eq!(y.norm_l1(), 10.0);
    assert_eq!(y.norm_inf(), 7.0);
    assert_eq!(y.norm_max(), 4.0);
    assert!((y.mean().unwrap() - 2.5).abs() < 1e-12);
    assert_eq!(y.map(|v| v * 2.0), x);
    assert_eq!(x.zip_with(&y, |a, b| a - b).unwrap(), y);
    assert!(format!("{y:?}").starts_with("SquareMatrix(2x2)"));
    assert!(format!("{y}").contains("[1, 2]"));
}

#[test]
fn test_square_matrix_pow_and_custom_ring() {
    // Fibonacci matrix: [[1, 1], [1, 0]]^10 = [[89, 55], [55, 34]]
    let fib = SquareMatrix::from_rows(&[&[1i32, 1], &[1, 0]]).unwrap();
    assert_eq!(fib.pow(0), SquareMatrix::eye(2));
    assert_eq!(fib.pow(1), fib);
    assert_eq!(fib.pow(2).as_slice(), &[2, 1, 1, 1]);
    assert_eq!(fib.pow(10).as_slice(), &[89, 55, 55, 34]);

    // Compare binary exponentiation against repeated multiplication for f64
    let m = SquareMatrix::from_rows(&[&[0.5f64, -0.2, 0.1], &[0.3, 0.7, -0.4], &[-0.1, 0.2, 0.6]])
        .unwrap();
    let mut repeated = SquareMatrix::eye(3);
    for e in 0..=9u32 {
        let p = m.pow(e);
        assert_close_f64(p.as_matrix(), repeated.as_matrix(), 1e-12);
        repeated = repeated.matmul(&m).unwrap();
    }

    // Custom ring Mod97
    let r = SquareMatrix::from_rows(&[
        &[Mod97::new(3), Mod97::new(11)],
        &[Mod97::new(7), Mod97::new(5)],
    ])
    .unwrap();
    let r5 = r.pow(5);
    let r5_ref = &(&(&(&r * &r) * &r) * &r) * &r;
    assert_eq!(r5, r5_ref);
}

#[test]
fn test_square_matrix_linalg() {
    // Determinants for n = 1, 2, 3, 4, 24
    for &n in &[1usize, 2, 3, 4, 24] {
        let mut m = SquareMatrix::try_from_matrix(rand_f64(n, n, 100 + n as u64)).unwrap();
        for i in 0..n {
            m[(i, i)] += n as f64;
        }
        let det_sq = m.det();
        let det_mat = m.as_matrix().det().unwrap();
        let scale = det_mat.abs().max(1.0);
        assert!(
            (det_sq - det_mat).abs() <= 1e-10 * scale,
            "det mismatch for n={n}: {det_sq} vs {det_mat}"
        );
    }

    // SPD matrix: LU, Cholesky, QR, SymmetricEigen, SVD, inverse, pinv, solve_square
    let n = 16usize;
    let g = rand_f64(n, n, 42);
    let mut spd_mat = matmul_views(g.t(), g.as_view()).unwrap();
    for i in 0..n {
        spd_mat[(i, i)] += n as f64;
    }
    let spd = spd_mat.into_square().unwrap();

    // Inverse
    let inv = spd.inverse().unwrap();
    let id = spd.matmul(&inv).unwrap();
    assert_close_f64(id.as_matrix(), SquareMatrix::eye(n).as_matrix(), 1e-11);

    // solve_square
    let rhs = SquareMatrix::try_from_matrix(rand_f64(n, n, 77)).unwrap();
    let x = spd.solve_square(&rhs).unwrap();
    assert_close_f64(spd.matmul(&x).unwrap().as_matrix(), rhs.as_matrix(), 1e-11);

    // Cholesky
    let chol = spd.cholesky().unwrap();
    let recon_chol = matmul_views(chol.l().as_view(), chol.l().t()).unwrap();
    assert_close_f64(&recon_chol, spd.as_matrix(), 1e-11);

    // Infallible QR
    let qr = spd.qr();
    let recon_qr = qr.q().matmul(&qr.r()).unwrap();
    assert_close_f64(&recon_qr, spd.as_matrix(), 1e-11);

    // SymmetricEigen
    let eig = spd.symmetric_eigen().unwrap();
    let d_mat = Matrix::from_diag(&eig.eigenvalues);
    let recon_eig = eig
        .eigenvectors
        .matmul(&d_mat)
        .unwrap()
        .matmul(&eig.eigenvectors.transpose())
        .unwrap();
    assert_close_f64(&recon_eig, spd.as_matrix(), 1e-10);

    // SVD & pinv
    let svd = spd.svd().unwrap();
    assert_eq!(svd.rank(None), n);
    let pinv = spd.pinv(None).unwrap();
    assert_close_f64(pinv.as_matrix(), inv.as_matrix(), 1e-10);

    // Singular matrix rejected by inverse / solve
    let singular = SquareMatrix::from_rows(&[&[1.0f64, 2.0], &[2.0, 4.0]]).unwrap();
    assert!(singular.det().abs() < 1e-12);
    assert_eq!(singular.inverse(), Err(MatrixError::SingularMatrix));

    // Complex<f64> SquareMatrix
    let cm = SquareMatrix::from_rows(&[
        &[Complex::new(2.0f64, 1.0), Complex::new(1.0, -1.0)],
        &[Complex::new(0.0, 2.0), Complex::new(3.0, 1.0)],
    ])
    .unwrap();
    let cinv = cm.inverse().unwrap();
    let cid = cm.matmul(&cinv).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            let expected = if r == c { 1.0 } else { 0.0 };
            assert!((cid[(r, c)].re - expected).abs() < 1e-12);
            assert!(cid[(r, c)].im.abs() < 1e-12);
        }
    }
}

#[test]
fn test_large_pivoted_inverse_and_trace_edge_cases() {
    // Non-diagonally-dominant 80x80 matrix with reversed dominant anti-diagonal to force pivoting
    let n = 80usize;
    let a = SquareMatrix::from_fn(n, |r, c| {
        let base = (((r * 31 + c * 17) % 89) as f64 - 44.0) * 0.02;
        if r + c == n - 1 { base + 50.0 } else { base }
    });
    let lu = a.lu();
    assert!(
        lu.pivots().iter().enumerate().any(|(i, &p)| p != i),
        "expected non-trivial pivoting"
    );
    let inv = lu.inverse().unwrap();
    let prod_r = a.as_matrix().matmul(&inv).unwrap();
    let prod_l = inv.matmul(a.as_matrix()).unwrap();
    let eye = Matrix::<f64>::eye(n);
    assert_close_f64(&prod_r, &eye, 1e-10);
    assert_close_f64(&prod_l, &eye, 1e-10);

    // Multi-RHS solve via Level-3 TRSM
    let rhs = Matrix::from_fn(n, 48, |r, c| ((r * 11 + c * 7) % 23) as f64 * 0.1);
    let x = lu.solve(&rhs).unwrap();
    assert_close_f64(&a.as_matrix().matmul(&x).unwrap(), &rhs, 1e-10);

    // Trace across all 8-way unroll remainder sizes
    for dim in (0..=20).chain([63, 64, 65]) {
        let m = SquareMatrix::from_fn(dim, |r, c| (r * 13 + c * 7 + 1) as f64);
        let expected: f64 = (0..dim).map(|i| (i * 20 + 1) as f64).sum();
        assert!((m.trace() - expected).abs() < 1e-10);
        assert!((m.as_matrix().trace().unwrap() - expected).abs() < 1e-10);
    }
}

#[test]
fn test_matrix_macro_square_and_rectangular() {
    use ::matrix::matrix;

    // 0x0 -> SquareMatrix
    let empty1: SquareMatrix<f64> = matrix![];
    assert_eq!(empty1.dim(), 0);
    assert!(empty1.is_empty());

    let empty2: SquareMatrix<i32> = matrix!([]);
    assert_eq!(empty2.dim(), 0);

    // 1x1 -> SquareMatrix (both forms)
    let sq1: SquareMatrix<i32> = matrix![[42]];
    assert_eq!(sq1.dim(), 1);
    assert_eq!(sq1[(0, 0)], 42);
    assert_eq!(sq1.trace(), 42);

    let sq1_arr: SquareMatrix<i32> = matrix!([[42]]);
    assert_eq!(sq1, sq1_arr);

    // 2x2 -> SquareMatrix (both forms, with trailing commas)
    let sq2: SquareMatrix<f64> = matrix![[4.0, 2.0,], [2.0, 3.0,],];
    assert_eq!(sq2.dim(), 2);
    assert!((sq2.trace() - 7.0).abs() < 1e-12);
    assert!((sq2.det() - 8.0).abs() < 1e-12);

    let sq2_arr: SquareMatrix<f64> = matrix!([[4.0, 2.0], [2.0, 3.0]]);
    assert_eq!(sq2, sq2_arr);

    // 5x5 -> SquareMatrix (exercises 4-at-a-time peeling + 1 remainder)
    let sq5: SquareMatrix<i32> = matrix![
        [1, 0, 0, 0, 0],
        [0, 2, 0, 0, 0],
        [0, 0, 3, 0, 0],
        [0, 0, 0, 4, 0],
        [0, 0, 0, 0, 5],
    ];
    assert_eq!(sq5.dim(), 5);
    assert_eq!(sq5.trace(), 15);

    // Rectangular 2x3 and 3x2 -> Matrix (both forms)
    let rect23: Matrix<i32> = matrix![[1, 2, 3], [4, 5, 6],];
    assert_eq!(rect23.shape(), (2, 3));
    assert_eq!(rect23.as_slice(), &[1, 2, 3, 4, 5, 6]);

    let rect23_arr: Matrix<i32> = matrix!([[1, 2, 3], [4, 5, 6]]);
    assert_eq!(rect23, rect23_arr);

    let rect32: Matrix<i32> = matrix![[1, 2], [3, 4], [5, 6],];
    assert_eq!(rect32.shape(), (3, 2));
    assert_eq!(rect32[(2, 1)], 6);

    // 1x3 row and 3x1 column -> Matrix
    let row: Matrix<i32> = matrix![[10, 20, 30]];
    assert_eq!(row.shape(), (1, 3));
    let row_arr: Matrix<i32> = matrix!([[10, 20, 30]]);
    assert_eq!(row, row_arr);

    let col: Matrix<i32> = matrix![[10], [20], [30]];
    assert_eq!(col.shape(), (3, 1));
    let col_arr: Matrix<i32> = matrix!([[10], [20], [30]]);
    assert_eq!(col, col_arr);

    // 5x3 and 3x5 -> Matrix (exercises 4-at-a-time peel mismatch)
    let rect53: Matrix<i32> = matrix![[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15],];
    assert_eq!(rect53.shape(), (5, 3));

    let rect35: Matrix<i32> = matrix![[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15],];
    assert_eq!(rect35.shape(), (3, 5));

    // Zero-column non-square matrices -> Matrix
    let r1c0: Matrix<i32> = matrix!([[]]);
    assert_eq!(r1c0.shape(), (1, 0));
    let r2c0: Matrix<i32> = matrix![[], []];
    assert_eq!(r2c0.shape(), (2, 0));
    let r2c0_arr: Matrix<i32> = matrix!([[], []]);
    assert_eq!(r2c0, r2c0_arr);

    // Each element expression is evaluated exactly once
    let mut counter = 0;
    let mut next = || {
        counter += 1;
        counter
    };
    let eval_sq: SquareMatrix<i32> = matrix![[next(), next()], [next(), next()]];
    assert_eq!(counter, 4);
    assert_eq!(eval_sq.as_slice(), &[1, 2, 3, 4]);

    // Works with Complex, custom Ring, and non-Copy types
    let cm: SquareMatrix<Complex<f64>> = matrix![
        [Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)],
        [Complex::new(5.0, 6.0), Complex::new(7.0, 8.0)],
    ];
    assert_eq!(cm.dim(), 2);

    let mod_m: SquareMatrix<Mod97> = matrix![
        [Mod97::new(1), Mod97::new(2)],
        [Mod97::new(3), Mod97::new(4)],
    ];
    assert_eq!(mod_m.trace(), Mod97::new(5));

    let strings: Matrix<String> = matrix![
        [String::from("a"), String::from("b"), String::from("c")],
        [String::from("d"), String::from("e"), String::from("f")],
    ];
    assert_eq!(strings.shape(), (2, 3));
    assert_eq!(strings[(1, 2)], "f");
}

#[test]
fn test_scalar_multiplication_matrix() {
    let m = Matrix::from_rows(&[&[1.0f64, -2.0, 3.0], &[4.0, 5.0, -6.0]]).unwrap();
    let expected = Matrix::from_rows(&[&[2.5f64, -5.0, 7.5], &[10.0, 12.5, -15.0]]).unwrap();

    assert_eq!(&m * 2.5, expected);
    assert_eq!(2.5 * &m, expected);
    assert_eq!(m.clone() * 2.5, expected);
    assert_eq!(2.5 * m.clone(), expected);

    let mut m_mut = m.clone();
    m_mut *= 2.5;
    assert_eq!(m_mut, expected);

    // Integer scalars
    let mi = Matrix::from_rows(&[&[1i32, 2], &[3, 4], &[5, 6]]).unwrap();
    let expected_i = Matrix::from_rows(&[&[3i32, 6], &[9, 12], &[15, 18]]).unwrap();
    assert_eq!(3 * &mi, expected_i);
    assert_eq!(3 * mi.clone(), expected_i);
    assert_eq!(&mi * 3, expected_i);
    assert_eq!(mi * 3, expected_i);

    // Complex scalars
    let mc = Matrix::from_rows(&[
        &[Complex::new(1.0f64, 2.0), Complex::new(3.0, -1.0)],
        &[Complex::new(0.0, 4.0), Complex::new(-2.0, 0.0)],
    ])
    .unwrap();
    let alpha = Complex::new(0.0, 2.0);
    let expected_c = Matrix::from_rows(&[
        &[Complex::new(-4.0f64, 2.0), Complex::new(2.0, 6.0)],
        &[Complex::new(-8.0, 0.0), Complex::new(0.0, -4.0)],
    ])
    .unwrap();
    assert_eq!(alpha * &mc, expected_c);
    assert_eq!(alpha * mc.clone(), expected_c);
    assert_eq!(&mc * alpha, expected_c);
    assert_eq!(mc * alpha, expected_c);

    // Empty matrix
    let empty = Matrix::<f64>::zeros(0, 3);
    assert_eq!(5.0 * &empty, empty);
    assert_eq!(5.0 * empty.clone(), empty);
}

#[test]
fn test_scalar_multiplication_square_matrix() {
    let sq = SquareMatrix::from_rows(&[&[1.0f64, 2.0], &[3.0, 4.0]]).unwrap();
    let expected = SquareMatrix::from_rows(&[&[-3.0f64, -6.0], &[-9.0, -12.0]]).unwrap();

    assert_eq!(&sq * -3.0, expected);
    assert_eq!(-3.0 * &sq, expected);
    assert_eq!(sq.clone() * -3.0, expected);
    assert_eq!(-3.0 * sq.clone(), expected);

    let mut sq_mut = sq.clone();
    sq_mut *= -3.0;
    assert_eq!(sq_mut, expected);

    let sqc = SquareMatrix::from_rows(&[
        &[Complex::new(1.0f32, 1.0), Complex::new(2.0, 0.0)],
        &[Complex::new(0.0, -1.0), Complex::new(3.0, 2.0)],
    ])
    .unwrap();
    let s = Complex::new(2.0f32, -1.0);
    assert_eq!(s * &sqc, &sqc * s);
    assert_eq!(s * sqc.clone(), sqc * s);
}

#[test]
#[allow(clippy::op_ref)]
fn test_scalar_multiplication_smatrix() {
    let sm = SMatrix::from_array([[1.0f64, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    let expected = SMatrix::from_array([[2.0f64, 4.0, 6.0], [8.0, 10.0, 12.0]]);

    assert_eq!(sm * 2.0, expected);
    assert_eq!(&sm * 2.0, expected);
    assert_eq!(2.0 * sm, expected);
    assert_eq!(2.0 * &sm, expected);

    let mut sm_mut = sm;
    sm_mut *= 2.0;
    assert_eq!(sm_mut, expected);

    // Custom Ring right-hand scaling and MulAssign
    let sm_mod = SMatrix::from_array([
        [Mod97::new(10), Mod97::new(20)],
        [Mod97::new(50), Mod97::new(96)],
    ]);
    let expected_mod = SMatrix::from_array([
        [Mod97::new(20), Mod97::new(40)],
        [Mod97::new(3), Mod97::new(95)],
    ]);
    assert_eq!(sm_mod * Mod97::new(2), expected_mod);
    assert_eq!(&sm_mod * Mod97::new(2), expected_mod);
    let mut sm_mod_mut = sm_mod;
    sm_mod_mut *= Mod97::new(2);
    assert_eq!(sm_mod_mut, expected_mod);

    // Complex SMatrix left and right scaling
    let smc = SMatrix::from_array([[Complex::new(1.0f64, -1.0), Complex::new(2.0, 3.0)]]);
    let alpha = Complex::new(0.0, 1.0);
    assert_eq!(alpha * smc, smc * alpha);
    assert_eq!(alpha * &smc, &smc * alpha);
}

#[test]
fn test_scalar_multiplication_views() {
    let mut m = Matrix::from_rows(&[
        &[1.0f64, 2.0, 3.0, 4.0],
        &[5.0, 6.0, 7.0, 8.0],
        &[9.0, 10.0, 11.0, 12.0],
    ])
    .unwrap();

    // Contiguous view
    let v = m.as_view();
    let expected_full = &m * 3.0;
    assert_eq!(v * 3.0, expected_full);
    assert_eq!(&v * 3.0, expected_full);
    assert_eq!(3.0 * v, expected_full);
    assert_eq!(3.0 * &v, expected_full);

    // Row-strided submatrix slice (col_stride == 1, row_stride > cols)
    let sub = m.slice(0..2, 1..3).unwrap();
    let expected_sub = Matrix::from_rows(&[&[4.0f64, 6.0], &[12.0, 14.0]]).unwrap();
    assert_eq!(sub * 2.0, expected_sub);
    assert_eq!(2.0 * sub, expected_sub);
    assert_eq!(2.0 * &sub, expected_sub);

    // Transposed view (col_stride != 1)
    let sub_t = sub.t();
    let expected_sub_t = Matrix::from_rows(&[&[4.0f64, 12.0], &[6.0, 14.0]]).unwrap();
    assert_eq!(sub_t * 2.0, expected_sub_t);
    assert_eq!(2.0 * sub_t, expected_sub_t);

    // Mutable view in-place scaling on submatrix slice
    let mut sub_mut = m.slice_mut(0..2, 1..3).unwrap();
    sub_mut *= 10.0;
    assert_eq!(m[(0, 0)], 1.0);
    assert_eq!(m[(0, 1)], 20.0);
    assert_eq!(m[(0, 2)], 30.0);
    assert_eq!(m[(1, 1)], 60.0);
    assert_eq!(m[(1, 2)], 70.0);
    assert_eq!(m[(2, 1)], 10.0);

    // Mutable view in-place scaling on transposed view
    let mut t_mut = m.t_mut();
    t_mut *= 0.5;
    assert_eq!(m[(0, 0)], 0.5);
    assert_eq!(m[(0, 1)], 10.0);
    assert_eq!(m[(2, 3)], 6.0);
}

#[test]
fn test_row_and_col_vector_construction_and_conversions() {
    // RowVector construction
    let r1 = RowVector::from_vec(vec![1.0f64, 2.0, 3.0]);
    assert_eq!(r1.shape(), (1, 3));
    assert_eq!(r1.rows(), 1);
    assert_eq!(r1.cols(), 3);
    assert_eq!(r1.len(), 3);
    assert!(!r1.is_empty());
    assert_eq!(r1.as_slice(), &[1.0, 2.0, 3.0]);
    assert_eq!(r1[1], 2.0);
    assert_eq!(r1.get(2), Some(&3.0));
    assert_eq!(r1.get(3), None);

    let r_slice = RowVector::from_slice(&[1.0f64, 2.0, 3.0]);
    let r_fn = RowVector::from_fn(3, |i| (i + 1) as f64);
    let r_iter: RowVector<f64> = [1.0, 2.0, 3.0].into_iter().collect();
    let r_from_vec: RowVector<f64> = vec![1.0, 2.0, 3.0].into();
    assert_eq!(r1, r_slice);
    assert_eq!(r1, r_fn);
    assert_eq!(r1, r_iter);
    assert_eq!(r1, r_from_vec);

    // ColVector construction
    let c1 = ColVector::from_vec(vec![4.0f64, 5.0, 6.0]);
    assert_eq!(c1.shape(), (3, 1));
    assert_eq!(c1.rows(), 3);
    assert_eq!(c1.cols(), 1);
    assert_eq!(c1.len(), 3);
    assert!(!c1.is_empty());
    assert_eq!(c1.as_slice(), &[4.0, 5.0, 6.0]);
    assert_eq!(c1[0], 4.0);
    assert_eq!(c1.get(2), Some(&6.0));
    assert_eq!(c1.get(3), None);

    let c_slice = ColVector::from_slice(&[4.0f64, 5.0, 6.0]);
    let c_fn = ColVector::from_fn(3, |i| (i + 4) as f64);
    let c_iter: ColVector<f64> = [4.0, 5.0, 6.0].into_iter().collect();
    let c_from_vec: ColVector<f64> = vec![4.0, 5.0, 6.0].into();
    assert_eq!(c1, c_slice);
    assert_eq!(c1, c_fn);
    assert_eq!(c1, c_iter);
    assert_eq!(c1, c_from_vec);

    // Empty vectors
    let r_empty = RowVector::<f64>::zeros(0);
    assert_eq!(r_empty.shape(), (1, 0));
    assert!(r_empty.is_empty());
    let c_empty = ColVector::<f64>::zeros(0);
    assert_eq!(c_empty.shape(), (0, 1));
    assert!(c_empty.is_empty());

    // Matrix <-> RowVector / ColVector zero-copy conversions
    let rm: Matrix<f64> = r1.clone().into();
    assert!(rm.is_row_vector());
    assert!(!rm.is_col_vector());
    assert_eq!(rm.shape(), (1, 3));
    let r_back = rm.into_row_vector().unwrap();
    assert_eq!(r_back, r1);

    let cm: Matrix<f64> = c1.clone().into();
    assert!(cm.is_col_vector());
    assert!(!cm.is_row_vector());
    assert_eq!(cm.shape(), (3, 1));
    let c_back = cm.into_col_vector().unwrap();
    assert_eq!(c_back, c1);

    // Shape enforcement on TryFrom<Matrix>
    let rect = Matrix::zeros(2, 3);
    assert!(matches!(
        RowVector::<f64>::try_from(rect.clone()),
        Err(MatrixError::DimensionMismatch {
            expected: (1, 3),
            actual: (2, 3),
        })
    ));
    assert!(matches!(
        ColVector::<f64>::try_from(rect),
        Err(MatrixError::DimensionMismatch {
            expected: (2, 1),
            actual: (2, 3),
        })
    ));

    // Row <-> Col transpose & zero-copy reinterpret
    let r_as_c = r1.transpose();
    assert_eq!(r_as_c.shape(), (3, 1));
    assert_eq!(r_as_c.as_slice(), r1.as_slice());
    assert_eq!(r_as_c.transpose(), r1);
    assert_eq!(r1.clone().into_col().into_row(), r1);

    // SMatrix interop
    let s_row = SMatrix::from_array([[1.0f64, 2.0, 3.0]]);
    let r_from_s = RowVector::from(s_row);
    assert_eq!(r_from_s, r1);
    let s_row_back: SMatrix<f64, 1, 3> = (&r_from_s).try_into().unwrap();
    assert_eq!(s_row_back, s_row);
    assert!(r_from_s.try_to_smatrix::<2>().is_err());

    let s_col = SMatrix::from_array([[4.0f64], [5.0], [6.0]]);
    let c_from_s = ColVector::from(s_col);
    assert_eq!(c_from_s, c1);
    let s_col_back: SMatrix<f64, 3, 1> = (&c_from_s).try_into().unwrap();
    assert_eq!(s_col_back, s_col);
    assert!(c_from_s.try_to_smatrix::<4>().is_err());
}

#[test]
fn test_row_and_col_vector_ops_norms_and_operators() {
    let mut r = RowVector::from_vec(vec![3.0f64, -4.0, 0.0]);
    let r2 = RowVector::from_vec(vec![1.0f64, 2.0, 5.0]);

    // Norms (especially L_inf == max |v_i|, NOT L1)
    assert!((r.norm_l2() - 5.0).abs() < 1e-12);
    assert!((r.norm_l1() - 7.0).abs() < 1e-12);
    assert!((r.norm_inf() - 4.0).abs() < 1e-12);
    assert!((r.norm_max() - 4.0).abs() < 1e-12);
    assert!((r.mean().unwrap() - (-1.0 / 3.0)).abs() < 1e-12);

    let r_unit = r.normalize().unwrap();
    assert!((r_unit.norm_l2() - 1.0).abs() < 1e-12);
    assert!(RowVector::<f64>::zeros(3).normalize().is_err());

    let c = ColVector::from_vec(vec![3.0f64, -4.0, 0.0]);
    assert!((c.norm_l2() - 5.0).abs() < 1e-12);
    assert!((c.norm_l1() - 7.0).abs() < 1e-12);
    assert!((c.norm_inf() - 4.0).abs() < 1e-12);
    assert!((c.normalize().unwrap().norm_l2() - 1.0).abs() < 1e-12);
    assert!(ColVector::<f64>::zeros(3).normalize().is_err());

    // Arithmetic & scalar ops
    assert_eq!((&r + &r2).as_slice(), &[4.0, -2.0, 5.0]);
    assert_eq!((&r - &r2).as_slice(), &[2.0, -6.0, -5.0]);
    assert_eq!((-&r).as_slice(), &[-3.0, 4.0, 0.0]);
    assert_eq!((&r * 2.0).as_slice(), &[6.0, -8.0, 0.0]);
    assert_eq!((2.0 * &r).as_slice(), &[6.0, -8.0, 0.0]);
    assert_eq!((2.0 * r.clone()).as_slice(), &[6.0, -8.0, 0.0]);
    assert_eq!((&r / 2.0).as_slice(), &[1.5, -2.0, 0.0]);
    assert_eq!(r.hadamard(&r2).unwrap().as_slice(), &[3.0, -8.0, 0.0]);
    assert_eq!(r.dot(&r2).unwrap(), -5.0);
    assert_eq!(r.sum(), -1.0);

    r.axpy(2.0, &r2).unwrap();
    assert_eq!(r.as_slice(), &[5.0, 0.0, 10.0]);
    r.swap(0, 2);
    assert_eq!(r.as_slice(), &[10.0, 0.0, 5.0]);

    // Subvector slicing
    let sub_r = r.slice(1..3).unwrap();
    assert_eq!(sub_r.shape(), (1, 2));
    assert_eq!(sub_r[(0, 0)], 0.0);
    assert_eq!(sub_r[(0, 1)], 5.0);

    let sub_c = c.slice(0..2).unwrap();
    assert_eq!(sub_c.shape(), (2, 1));
    assert_eq!(sub_c[(0, 0)], 3.0);
    assert_eq!(sub_c[(1, 0)], -4.0);

    // Complex left & right scaling
    let vc = ColVector::from_vec(vec![Complex::new(1.0f64, 2.0), Complex::new(-1.0, 3.0)]);
    let alpha = Complex::new(0.0, 1.0);
    assert_eq!(alpha * &vc, &vc * alpha);
    assert_eq!(alpha * vc.clone(), vc * alpha);

    // Kronecker product preserves orientation
    let rk = RowVector::from_vec(vec![1i32, 2]).kron(&RowVector::from_vec(vec![3, 4]));
    assert_eq!(rk.shape(), (1, 4));
    assert_eq!(rk.as_slice(), &[3, 4, 6, 8]);
    let ck = ColVector::from_vec(vec![1i32, 2]).kron(&ColVector::from_vec(vec![3, 4]));
    assert_eq!(ck.shape(), (4, 1));
    assert_eq!(ck.as_slice(), &[3, 4, 6, 8]);

    // Debug & Display
    let dbg_r = format!("{:?}", RowVector::from_vec(vec![1, 2]));
    assert_eq!(dbg_r, "RowVector(2) [1, 2]");
    let dbg_c = format!("{:?}", ColVector::from_vec(vec![1, 2]));
    assert_eq!(dbg_c, "ColVector(2) [1, 2]");
}

#[test]
fn test_row_and_col_vector_algebraic_products_and_solvers() {
    let row = RowVector::from_vec(vec![1.0f64, 2.0, 3.0]);
    let col = ColVector::from_vec(vec![4.0f64, 5.0, 6.0]);

    // Inner product: RowVector * ColVector -> scalar
    assert_eq!(&row * &col, 32.0);
    assert_eq!(row.clone() * col.clone(), 32.0);
    assert!(row.mul_col(&ColVector::from_vec(vec![1.0, 2.0])).is_err());

    // Outer product: ColVector * RowVector -> Matrix
    let outer = &col * &row;
    assert_eq!(outer.shape(), (3, 3));
    assert_eq!(outer[(0, 0)], 4.0);
    assert_eq!(outer[(1, 2)], 15.0);
    assert_eq!(outer[(2, 2)], 18.0);
    assert_eq!(col.clone() * row.clone(), outer);

    // Matrix * ColVector -> ColVector
    let a = Matrix::from_rows(&[&[1.0f64, 0.0, 2.0], &[0.0, 3.0, -1.0]]).unwrap();
    let y = &a * &col;
    assert_eq!(y.shape(), (2, 1));
    assert_eq!(y.as_slice(), &[16.0, 9.0]);
    assert_eq!(a.clone() * col.clone(), y);
    assert!(a.mul_col(&ColVector::from_vec(vec![1.0, 2.0])).is_err());

    // RowVector * Matrix -> RowVector
    let r2 = RowVector::from_vec(vec![2.0f64, -1.0]);
    let w = &r2 * &a;
    assert_eq!(w.shape(), (1, 3));
    assert_eq!(w.as_slice(), &[2.0, -3.0, 5.0]);
    assert_eq!(r2.clone() * a, w);

    // SquareMatrix * ColVector and RowVector * SquareMatrix
    let sq = SquareMatrix::from_rows(&[&[4.0f64, 2.0], &[2.0, 3.0]]).unwrap();
    let b = ColVector::from_vec(vec![8.0f64, 7.0]);
    let x_sq = sq.solve_vec(&b).unwrap();
    assert!((x_sq[0] - 1.25).abs() < 1e-12);
    assert!((x_sq[1] - 1.5).abs() < 1e-12);
    let recon = &sq * &x_sq;
    assert!((&recon - &b).norm_max() < 1e-12);

    let r_sq = &RowVector::from_vec(vec![1.0f64, 2.0]) * &sq;
    assert_eq!(r_sq.as_slice(), &[8.0, 8.0]);

    // Matrix::solve_vec, Lu::solve_vec, Cholesky::solve_vec
    let m = sq.as_matrix();
    let x_lu = m.solve_vec(&b).unwrap();
    let x_chol = m.cholesky().unwrap().solve_vec(&b).unwrap();
    assert!((&x_lu - &x_sq).norm_max() < 1e-12);
    assert!((&x_chol - &x_sq).norm_max() < 1e-12);

    // Qr::solve_least_squares_vec & Matrix::solve_least_squares_vec
    let design = Matrix::from_rows(&[&[1.0f64, 0.0], &[1.0, 1.0], &[1.0, 2.0]]).unwrap();
    let target = ColVector::from_vec(vec![1.0, 3.0, 5.0]);
    let coeffs = design.solve_least_squares_vec(&target).unwrap();
    assert_eq!(coeffs.len(), 2);
    assert!((coeffs[0] - 1.0).abs() < 1e-12);
    assert!((coeffs[1] - 2.0).abs() < 1e-12);

    // Broadcasting with RowVector / ColVector via as_matrix()
    let mat = Matrix::from_rows(&[&[1.0f64, 2.0], &[3.0, 4.0]]).unwrap();
    let bias = RowVector::from_vec(vec![10.0, 20.0]);
    let shifted = mat.broadcast_add(bias.as_matrix()).unwrap();
    assert_eq!(shifted.as_slice(), &[11.0, 22.0, 13.0, 24.0]);

    // Large non-power-of-2 parallel GEMV / outer / dot / axpy / norm_l2 paths
    let rows = 301usize;
    let cols = 257usize;
    let big_a = Matrix::from_fn(rows, cols, |r, c| ((r * 7 + c * 13) % 23) as f64 * 0.1);
    let big_col = ColVector::from_fn(cols, |i| ((i * 5 + 3) % 19) as f64 * 0.1);
    let big_row = RowVector::from_fn(rows, |i| ((i * 11 + 1) % 17) as f64 * 0.1);

    let mv = &big_a * &big_col;
    let mv_ref = big_a.matmul(big_col.as_matrix()).unwrap();
    assert!((mv.as_matrix() - &mv_ref).norm_max() < 1e-10);

    let vm = &big_row * &big_a;
    let vm_ref = big_row.as_matrix().matmul(&big_a).unwrap();
    assert!((vm.as_matrix() - &vm_ref).norm_max() < 1e-10);

    let outer_big = &big_col * &big_row;
    let outer_ref = big_col.as_matrix().matmul(big_row.as_matrix()).unwrap();
    assert!((&outer_big - &outer_ref).norm_max() < 1e-10);

    let big_len = 200_003usize;
    let rx = RowVector::from_fn(big_len, |i| ((i * 3 + 1) % 13) as f64 * 0.1);
    let cy = ColVector::from_fn(big_len, |i| ((i * 5 + 2) % 11) as f64 * 0.1);
    let dot_par: f64 = &rx * &cy;
    let dot_ref: f64 = rx
        .as_slice()
        .iter()
        .zip(cy.as_slice().iter())
        .map(|(&a, &b)| a * b)
        .sum();
    assert!((dot_par - dot_ref).abs() < 1e-7 * dot_ref.abs().max(1.0));

    let norm_par = cy.norm_l2();
    let norm_ref = cy
        .as_slice()
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt();
    assert!((norm_par - norm_ref).abs() < 1e-9 * norm_ref);

    let mut cy_axpy = cy.clone();
    cy_axpy.axpy(2.5, &ColVector::from_slice(rx.as_slice())).unwrap();
    for i in [0, 1, 131_071, 131_072, big_len - 1] {
        assert!((cy_axpy[i] - (cy[i] + 2.5 * rx[i])).abs() < 1e-12);
    }
}

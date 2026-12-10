//! Head-to-head Criterion benchmark suite comparing `matrix` against `faer`,
//! `nalgebra`, `ndarray` (with Apple Accelerate / `matrixmultiply-threading`),
//! and `glam`.

extern crate blas_src;

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::linalg::solvers::DenseSolveCore;
use faer::{Accum, Mat as FaerMat, Par, Side};
use glam::{DMat4, Mat4};
use matrix::{Matrix, SMatrix, SquareMatrix, matmul_views};
use nalgebra::{DMatrix, Matrix4};
use ndarray::Array2;

fn bench_gemm_f32(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_f32");
    group.warm_up_time(Duration::from_secs(1));

    for &n in &[128usize, 256, 512, 1024, 2048] {
        let flops = 2 * (n as u64).pow(3);
        group.throughput(Throughput::Elements(flops));
        if n >= 1024 {
            group.sample_size(20);
            group.measurement_time(Duration::from_secs(4));
        } else {
            group.sample_size(50);
            group.measurement_time(Duration::from_secs(2));
        }

        let a_data: Vec<f32> = (0..n * n)
            .map(|i| ((i * 7 + 3) % 19) as f32 * 0.1)
            .collect();
        let b_data: Vec<f32> = (0..n * n)
            .map(|i| ((i * 5 + 11) % 17) as f32 * 0.1)
            .collect();

        let ma = Matrix::from_vec(n, n, a_data.clone()).unwrap();
        let mb = Matrix::from_vec(n, n, b_data.clone()).unwrap();
        let mut mc = Matrix::zeros(n, n);

        let fa = FaerMat::from_fn(n, n, |r, c| a_data[r * n + c]);
        let fb = FaerMat::from_fn(n, n, |r, c| b_data[r * n + c]);
        let mut fc = FaerMat::<f32>::zeros(n, n);

        // Sanity check numerical agreement before benchmarking.
        ma.matmul_into(&mb, &mut mc).unwrap();
        faer_matmul(
            fc.as_mut(),
            Accum::Replace,
            fa.as_ref(),
            fb.as_ref(),
            1.0f32,
            Par::rayon(0),
        );
        let err = (mc[(0, 0)] - fc[(0, 0)]).abs();
        assert!(err < 1e-1, "f32 GEMM mismatch vs faer: {err}");

        let na = Array2::from_shape_vec((n, n), a_data.clone()).unwrap();
        let nb = Array2::from_shape_vec((n, n), b_data.clone()).unwrap();
        let mut nc = Array2::<f32>::zeros((n, n));

        let nla = DMatrix::from_row_slice(n, n, &a_data);
        let nlb = DMatrix::from_row_slice(n, n, &b_data);
        let mut nlc = DMatrix::<f32>::zeros(n, n);

        group.bench_with_input(BenchmarkId::new("matrix", n), &n, |b, _| {
            b.iter(|| {
                ma.matmul_into(&mb, &mut mc).unwrap();
                black_box(&mc);
            });
        });

        group.bench_with_input(BenchmarkId::new("faer", n), &n, |b, _| {
            b.iter(|| {
                faer_matmul(
                    fc.as_mut(),
                    Accum::Replace,
                    fa.as_ref(),
                    fb.as_ref(),
                    1.0f32,
                    Par::rayon(0),
                );
                black_box(&fc);
            });
        });

        group.bench_with_input(BenchmarkId::new("ndarray_accelerate", n), &n, |b, _| {
            b.iter(|| {
                ndarray::linalg::general_mat_mul(1.0f32, &na, &nb, 0.0f32, &mut nc);
                black_box(&nc);
            });
        });

        group.bench_with_input(BenchmarkId::new("nalgebra", n), &n, |b, _| {
            b.iter(|| {
                nla.mul_to(&nlb, &mut nlc);
                black_box(&nlc);
            });
        });
    }

    group.finish();
}

fn bench_gemm_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_f64");
    group.warm_up_time(Duration::from_secs(1));

    for &n in &[128usize, 256, 512, 1024, 2048] {
        let flops = 2 * (n as u64).pow(3);
        group.throughput(Throughput::Elements(flops));
        if n >= 1024 {
            group.sample_size(20);
            group.measurement_time(Duration::from_secs(4));
        } else {
            group.sample_size(50);
            group.measurement_time(Duration::from_secs(2));
        }

        let a_data: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7 + 3) % 19) as f64 * 0.1)
            .collect();
        let b_data: Vec<f64> = (0..n * n)
            .map(|i| ((i * 5 + 11) % 17) as f64 * 0.1)
            .collect();

        let ma = Matrix::from_vec(n, n, a_data.clone()).unwrap();
        let mb = Matrix::from_vec(n, n, b_data.clone()).unwrap();
        let mut mc = Matrix::zeros(n, n);

        let fa = FaerMat::from_fn(n, n, |r, c| a_data[r * n + c]);
        let fb = FaerMat::from_fn(n, n, |r, c| b_data[r * n + c]);
        let mut fc = FaerMat::<f64>::zeros(n, n);

        ma.matmul_into(&mb, &mut mc).unwrap();
        faer_matmul(
            fc.as_mut(),
            Accum::Replace,
            fa.as_ref(),
            fb.as_ref(),
            1.0f64,
            Par::rayon(0),
        );
        let err = (mc[(0, 0)] - fc[(0, 0)]).abs();
        assert!(err < 1e-8, "f64 GEMM mismatch vs faer: {err}");

        let na = Array2::from_shape_vec((n, n), a_data.clone()).unwrap();
        let nb = Array2::from_shape_vec((n, n), b_data.clone()).unwrap();
        let mut nc = Array2::<f64>::zeros((n, n));

        let nla = DMatrix::from_row_slice(n, n, &a_data);
        let nlb = DMatrix::from_row_slice(n, n, &b_data);
        let mut nlc = DMatrix::<f64>::zeros(n, n);

        group.bench_with_input(BenchmarkId::new("matrix", n), &n, |b, _| {
            b.iter(|| {
                ma.matmul_into(&mb, &mut mc).unwrap();
                black_box(&mc);
            });
        });

        group.bench_with_input(BenchmarkId::new("faer", n), &n, |b, _| {
            b.iter(|| {
                faer_matmul(
                    fc.as_mut(),
                    Accum::Replace,
                    fa.as_ref(),
                    fb.as_ref(),
                    1.0f64,
                    Par::rayon(0),
                );
                black_box(&fc);
            });
        });

        group.bench_with_input(BenchmarkId::new("ndarray_accelerate", n), &n, |b, _| {
            b.iter(|| {
                ndarray::linalg::general_mat_mul(1.0f64, &na, &nb, 0.0f64, &mut nc);
                black_box(&nc);
            });
        });

        group.bench_with_input(BenchmarkId::new("nalgebra", n), &n, |b, _| {
            b.iter(|| {
                nla.mul_to(&nlb, &mut nlc);
                black_box(&nlc);
            });
        });
    }

    group.finish();
}

fn bench_small_4x4(c: &mut Criterion) {
    let mut group = c.benchmark_group("small_4x4");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.throughput(Throughput::Elements(2 * 64));

    let sa32 = SMatrix::from_array([
        [1.0f32, 0.2, 0.3, 0.1],
        [0.1, 1.0, 0.2, 0.3],
        [0.3, 0.1, 1.0, 0.2],
        [0.2, 0.3, 0.1, 1.0],
    ]);
    let sb32 = sa32.transpose();
    let ga32 = Mat4::from_cols_array_2d(&sa32.into_array());
    let gb32 = Mat4::from_cols_array_2d(&sb32.into_array());
    let na32 = Matrix4::from_row_slice(sa32.as_slice());
    let nb32 = Matrix4::from_row_slice(sb32.as_slice());

    group.bench_function("f32/matrix_smatrix", |b| {
        b.iter(|| black_box(black_box(sa32) * black_box(sb32)));
    });
    group.bench_function("f32/glam", |b| {
        b.iter(|| black_box(black_box(ga32) * black_box(gb32)));
    });
    group.bench_function("f32/nalgebra", |b| {
        b.iter(|| black_box(black_box(na32) * black_box(nb32)));
    });

    let sa64 = SMatrix::from_array([
        [1.0f64, 0.2, 0.3, 0.1],
        [0.1, 1.0, 0.2, 0.3],
        [0.3, 0.1, 1.0, 0.2],
        [0.2, 0.3, 0.1, 1.0],
    ]);
    let sb64 = sa64.transpose();
    let ga64 = DMat4::from_cols_array_2d(&sa64.into_array());
    let gb64 = DMat4::from_cols_array_2d(&sb64.into_array());
    let na64 = Matrix4::from_row_slice(sa64.as_slice());
    let nb64 = Matrix4::from_row_slice(sb64.as_slice());

    group.bench_function("f64/matrix_smatrix", |b| {
        b.iter(|| black_box(black_box(sa64) * black_box(sb64)));
    });
    group.bench_function("f64/glam", |b| {
        b.iter(|| black_box(black_box(ga64) * black_box(gb64)));
    });
    group.bench_function("f64/nalgebra", |b| {
        b.iter(|| black_box(black_box(na64) * black_box(nb64)));
    });

    group.finish();
}

fn bench_linalg_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("linalg_f64");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(30);

    let n = 512usize;
    let g = Matrix::from_fn(n, n, |r, c| (((r * 37 + c * 13) % 97) as f64 - 48.0) * 0.02);
    let mut spd = matmul_views(g.t(), g.as_view()).unwrap();
    for i in 0..n {
        spd[(i, i)] += n as f64;
    }
    let mut dd = g.clone();
    for i in 0..n {
        dd[(i, i)] += n as f64;
    }

    let fa_dd = FaerMat::from_fn(n, n, |r, c| dd[(r, c)]);
    let fa_spd = FaerMat::from_fn(n, n, |r, c| spd[(r, c)]);
    let na_dd = DMatrix::from_row_slice(n, n, dd.as_slice());
    let na_spd = DMatrix::from_row_slice(n, n, spd.as_slice());

    // LU 512x512
    group.bench_function("lu_512/matrix", |b| {
        b.iter(|| black_box(dd.lu().unwrap()));
    });
    group.bench_function("lu_512/faer", |b| {
        b.iter(|| black_box(fa_dd.partial_piv_lu()));
    });
    group.bench_function("lu_512/nalgebra", |b| {
        b.iter(|| black_box(na_dd.clone().lu()));
    });

    // Cholesky 512x512
    group.bench_function("cholesky_512/matrix", |b| {
        b.iter(|| black_box(spd.cholesky().unwrap()));
    });
    group.bench_function("cholesky_512/faer", |b| {
        b.iter(|| black_box(fa_spd.llt(Side::Lower).unwrap()));
    });
    group.bench_function("cholesky_512/nalgebra", |b| {
        b.iter(|| black_box(na_spd.clone().cholesky().unwrap()));
    });

    // QR 512x512
    group.bench_function("qr_512/matrix", |b| {
        b.iter(|| black_box(dd.qr().unwrap()));
    });
    group.bench_function("qr_512/faer", |b| {
        b.iter(|| black_box(fa_dd.qr()));
    });
    group.bench_function("qr_512/nalgebra", |b| {
        b.iter(|| black_box(na_dd.clone().qr()));
    });

    // 256x256 Symmetric Eigen & SVD
    let en = 256usize;
    let eg = Matrix::from_fn(en, en, |r, c| {
        (((r * 29 + c * 17) % 89) as f64 - 44.0) * 0.02
    });
    let sym = eg.try_add(&eg.transpose()).unwrap().scale(0.5);

    let fa_sym = FaerMat::from_fn(en, en, |r, c| sym[(r, c)]);
    let fa_eg = FaerMat::from_fn(en, en, |r, c| eg[(r, c)]);
    let na_sym = DMatrix::from_row_slice(en, en, sym.as_slice());
    let na_eg = DMatrix::from_row_slice(en, en, eg.as_slice());

    group.bench_function("sym_eigen_256/matrix", |b| {
        b.iter(|| black_box(sym.symmetric_eigen().unwrap()));
    });
    group.bench_function("sym_eigen_256/faer", |b| {
        b.iter(|| black_box(fa_sym.self_adjoint_eigen(Side::Lower).unwrap()));
    });
    group.bench_function("sym_eigen_256/nalgebra", |b| {
        b.iter(|| black_box(na_sym.clone().symmetric_eigen()));
    });

    group.bench_function("svd_256/matrix", |b| {
        b.iter(|| black_box(eg.svd().unwrap()));
    });
    group.bench_function("svd_256/faer", |b| {
        b.iter(|| black_box(fa_eg.svd().unwrap()));
    });
    group.bench_function("svd_256/nalgebra", |b| {
        b.iter(|| black_box(na_eg.clone().svd(true, true)));
    });

    // Kronecker (64x64) ⊗ (64x64) -> 4096x4096
    let ka = Matrix::from_fn(64, 64, |r, c| (r + c) as f64 * 0.1);
    let kb = Matrix::from_fn(64, 64, |r, c| (r + 2 * c) as f64 * 0.1);
    let na_ka = DMatrix::from_row_slice(64, 64, ka.as_slice());
    let na_kb = DMatrix::from_row_slice(64, 64, kb.as_slice());

    group.bench_function("kronecker_64/matrix", |b| {
        b.iter(|| black_box(ka.kron(&kb)));
    });
    group.bench_function("kronecker_64/nalgebra", |b| {
        b.iter(|| black_box(na_ka.kronecker(&na_kb)));
    });

    group.finish();
}

fn bench_square_matrix_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("square_matrix_f64");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    group.sample_size(30);

    let n = 512usize;
    let mut dd = SquareMatrix::from_fn(n, |r, c| (((r * 37 + c * 13) % 97) as f64 - 48.0) * 0.02);
    for i in 0..n {
        dd[(i, i)] += n as f64;
    }
    let fa_dd = FaerMat::from_fn(n, n, |r, c| dd[(r, c)]);
    let na_dd = DMatrix::from_row_slice(n, n, dd.as_slice());

    // Determinant 512x512
    group.bench_function("det_512/matrix", |b| {
        b.iter(|| black_box(dd.det()));
    });
    group.bench_function("det_512/faer", |b| {
        b.iter(|| black_box(fa_dd.determinant()));
    });
    group.bench_function("det_512/nalgebra", |b| {
        b.iter(|| black_box(na_dd.determinant()));
    });

    // Determinant 3x3
    let sq3 = SquareMatrix::from_rows(&[&[4.0f64, 2.0, 1.0], &[2.0, 5.0, 3.0], &[1.0, 3.0, 6.0]])
        .unwrap();
    let fa3 = FaerMat::from_fn(3, 3, |r, c| sq3[(r, c)]);
    let na3 = DMatrix::from_row_slice(3, 3, sq3.as_slice());

    group.bench_function("det_3x3/matrix", |b| {
        b.iter(|| black_box(black_box(&sq3).det()));
    });
    group.bench_function("det_3x3/faer", |b| {
        b.iter(|| black_box(black_box(&fa3).determinant()));
    });
    group.bench_function("det_3x3/nalgebra", |b| {
        b.iter(|| black_box(black_box(&na3).determinant()));
    });

    // Inverse 512x512
    group.bench_function("inverse_512/matrix", |b| {
        b.iter(|| black_box(dd.inverse().unwrap()));
    });
    group.bench_function("inverse_512/faer", |b| {
        b.iter(|| black_box(fa_dd.partial_piv_lu().inverse()));
    });
    group.bench_function("inverse_512/nalgebra", |b| {
        b.iter(|| black_box(na_dd.clone().try_inverse().unwrap()));
    });

    // Matrix Power pow(10) 256x256
    let pn = 256usize;
    let pmat = SquareMatrix::from_fn(pn, |r, c| {
        if r == c {
            0.99
        } else {
            (((r * 13 + c * 7) % 17) as f64 - 8.0) * 1e-4
        }
    });
    let na_pmat = DMatrix::from_row_slice(pn, pn, pmat.as_slice());

    group.bench_function("pow10_256/matrix", |b| {
        b.iter(|| black_box(pmat.pow(10)));
    });
    group.bench_function("pow10_256/nalgebra", |b| {
        b.iter(|| black_box(na_pmat.pow(10)));
    });

    // In-place transpose 1024x1024
    let mut tp = SquareMatrix::from_fn(1024, |r, c| (r + c) as f64 * 0.001);
    let mut na_tp = DMatrix::from_row_slice(1024, 1024, tp.as_slice());

    group.bench_function("transpose_in_place_1024/matrix", |b| {
        b.iter(|| {
            tp.transpose_in_place();
            black_box(&tp);
        });
    });
    group.bench_function("transpose_in_place_1024/nalgebra", |b| {
        b.iter(|| {
            na_tp.transpose_mut();
            black_box(&na_tp);
        });
    });

    // Trace 1024x1024
    let sym = SquareMatrix::from_fn(1024, |r, c| (r.min(c) * 1024 + r.max(c)) as f64);
    let fa_sym = FaerMat::from_fn(1024, 1024, |r, c| sym[(r, c)]);
    let na_sym = DMatrix::from_row_slice(1024, 1024, sym.as_slice());

    group.bench_function("trace_1024/matrix", |b| {
        b.iter(|| black_box(black_box(&sym).trace()));
    });
    group.bench_function("trace_1024/faer", |b| {
        b.iter(|| black_box(black_box(&fa_sym).diagonal().column_vector().sum()));
    });
    group.bench_function("trace_1024/nalgebra", |b| {
        b.iter(|| black_box(black_box(&na_sym).trace()));
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_gemm_f32,
    bench_gemm_f64,
    bench_small_4x4,
    bench_linalg_f64,
    bench_square_matrix_f64,
);
criterion_main!(benches);

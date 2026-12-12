//! Head-to-head Criterion benchmark suite comparing `matrix` against `faer`,
//! `nalgebra`, `ndarray` (with Apple Accelerate / `matrixmultiply-threading`),
//! and `glam`.

extern crate blas_src;

use std::hint::black_box;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use faer::linalg::matmul::matmul as faer_matmul;
use faer::linalg::solvers::DenseSolveCore;
use faer::{Accum, Col as FaerCol, Mat as FaerMat, Par, Row as FaerRow, Scale as FaerScale, Side};
use glam::{DMat4, Mat4};
use matrix::{ColVector, Matrix, RowVector, SMatrix, SquareMatrix, matmul_views};
use nalgebra::{DMatrix, DVector, Matrix4, RowDVector};
use ndarray::{Array1, Array2, Axis as NdAxis};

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

fn bench_vector_f64(c: &mut Criterion) {
    let mut group = c.benchmark_group("vector_f64");
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(2));
    group.sample_size(50);

    // 1. Inner product (RowVector * ColVector): 4096 (L1/L2) & 1,000,000 (DRAM)
    for &n in &[4_096usize, 1_000_000] {
        let x_data: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 * 0.1).collect();
        let y_data: Vec<f64> = (0..n).map(|i| ((i * 5 + 11) % 17) as f64 * 0.1).collect();

        let mr = RowVector::from_vec(x_data.clone());
        let mc = ColVector::from_vec(y_data.clone());
        let fr = FaerRow::from_fn(n, |i| x_data[i]);
        let fc = FaerCol::from_fn(n, |i| y_data[i]);
        let nr = RowDVector::from_vec(x_data.clone());
        let nc = DVector::from_vec(y_data.clone());
        let nd_x = Array1::from_vec(x_data.clone());
        let nd_y = Array1::from_vec(y_data.clone());

        let m_val: f64 = &mr * &mc;
        let f_val: f64 = &fr * &fc;
        assert!((m_val - f_val).abs() < 1e-6 * m_val.abs().max(1.0));

        let label = if n == 1_000_000 { "dot_1m" } else { "dot_4096" };
        group.bench_function(format!("{label}/matrix"), |b| {
            b.iter(|| black_box(black_box(&mr) * black_box(&mc)));
        });
        group.bench_function(format!("{label}/faer"), |b| {
            b.iter(|| black_box(black_box(&fr) * black_box(&fc)));
        });
        group.bench_function(format!("{label}/ndarray_accelerate"), |b| {
            b.iter(|| black_box(black_box(&nd_x).dot(black_box(&nd_y))));
        });
        group.bench_function(format!("{label}/nalgebra"), |b| {
            b.iter(|| black_box((black_box(&nr) * black_box(&nc))[(0, 0)]));
        });
    }

    // 2. Outer product (ColVector * RowVector): 512 x 512
    {
        let n = 512usize;
        let x_data: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 * 0.1).collect();
        let y_data: Vec<f64> = (0..n).map(|i| ((i * 5 + 11) % 17) as f64 * 0.1).collect();

        let mc = ColVector::from_vec(x_data.clone());
        let mr = RowVector::from_vec(y_data.clone());
        let fc = FaerCol::from_fn(n, |i| x_data[i]);
        let fr = FaerRow::from_fn(n, |i| y_data[i]);
        let nc = DVector::from_vec(x_data.clone());
        let nr = RowDVector::from_vec(y_data.clone());
        let nd_c = Array1::from_vec(x_data).insert_axis(NdAxis(1));
        let nd_r = Array1::from_vec(y_data).insert_axis(NdAxis(0));

        group.bench_function("outer_512/matrix", |b| {
            b.iter(|| black_box(black_box(&mc) * black_box(&mr)));
        });
        group.bench_function("outer_512/faer", |b| {
            b.iter(|| black_box(black_box(&fc) * black_box(&fr)));
        });
        group.bench_function("outer_512/ndarray", |b| {
            b.iter(|| black_box(black_box(&nd_c) * black_box(&nd_r)));
        });
        group.bench_function("outer_512/nalgebra", |b| {
            b.iter(|| black_box(black_box(&nc) * black_box(&nr)));
        });
    }

    // 3. Matrix-vector (Matrix * ColVector) & Vector-matrix (RowVector * Matrix): 1024 x 1024
    {
        let n = 1024usize;
        let a_data: Vec<f64> = (0..n * n)
            .map(|i| ((i * 7 + 3) % 19) as f64 * 0.1)
            .collect();
        let v_data: Vec<f64> = (0..n).map(|i| ((i * 5 + 11) % 17) as f64 * 0.1).collect();

        let ma = Matrix::from_vec(n, n, a_data.clone()).unwrap();
        let mc = ColVector::from_vec(v_data.clone());
        let mr = RowVector::from_vec(v_data.clone());

        let fa = FaerMat::from_fn(n, n, |r, c| a_data[r * n + c]);
        let fc = FaerCol::from_fn(n, |i| v_data[i]);
        let fr = FaerRow::from_fn(n, |i| v_data[i]);

        let na = DMatrix::from_row_slice(n, n, &a_data);
        let nc = DVector::from_vec(v_data.clone());
        let nr = RowDVector::from_vec(v_data.clone());

        let nd_a = Array2::from_shape_vec((n, n), a_data).unwrap();
        let nd_v = Array1::from_vec(v_data);

        let m_mv = &ma * &mc;
        let f_mv = &fa * &fc;
        assert!((m_mv[0] - f_mv[0]).abs() < 1e-8);

        let m_vm = &mr * &ma;
        let f_vm = &fr * &fa;
        assert!((m_vm[0] - f_vm[0]).abs() < 1e-8);

        group.bench_function("matvec_1024/matrix", |b| {
            b.iter(|| black_box(black_box(&ma) * black_box(&mc)));
        });
        group.bench_function("matvec_1024/faer", |b| {
            b.iter(|| black_box(black_box(&fa) * black_box(&fc)));
        });
        group.bench_function("matvec_1024/ndarray_accelerate", |b| {
            b.iter(|| black_box(black_box(&nd_a).dot(black_box(&nd_v))));
        });
        group.bench_function("matvec_1024/nalgebra", |b| {
            b.iter(|| black_box(black_box(&na) * black_box(&nc)));
        });

        group.bench_function("vecmat_1024/matrix", |b| {
            b.iter(|| black_box(black_box(&mr) * black_box(&ma)));
        });
        group.bench_function("vecmat_1024/faer", |b| {
            b.iter(|| black_box(black_box(&fr) * black_box(&fa)));
        });
        group.bench_function("vecmat_1024/ndarray_accelerate", |b| {
            b.iter(|| black_box(black_box(&nd_v).dot(black_box(&nd_a))));
        });
        group.bench_function("vecmat_1024/nalgebra", |b| {
            b.iter(|| black_box(black_box(&nr) * black_box(&na)));
        });
    }

    // 4. AXPY (y += alpha * x) & L2 norm: 1,000,000 elements
    {
        let n = 1_000_000usize;
        let x_data: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 19) as f64 * 0.1).collect();
        let y_data: Vec<f64> = (0..n).map(|i| ((i * 5 + 11) % 17) as f64 * 0.1).collect();
        let alpha = 2.5f64;

        let mx = ColVector::from_vec(x_data.clone());
        let mut my = ColVector::from_vec(y_data.clone());
        let fx = FaerCol::from_fn(n, |i| x_data[i]);
        let mut fy = FaerCol::from_fn(n, |i| y_data[i]);
        let nx = DVector::from_vec(x_data.clone());
        let mut ny = DVector::from_vec(y_data.clone());
        let nd_x = Array1::from_vec(x_data);
        let mut nd_y = Array1::from_vec(y_data);

        group.bench_function("axpy_1m/matrix", |b| {
            b.iter(|| {
                my.axpy(alpha, black_box(&mx)).unwrap();
                black_box(&my);
            });
        });
        group.bench_function("axpy_1m/faer", |b| {
            b.iter(|| {
                fy += FaerScale(alpha) * black_box(&fx);
                black_box(&fy);
            });
        });
        group.bench_function("axpy_1m/ndarray", |b| {
            b.iter(|| {
                nd_y.scaled_add(alpha, black_box(&nd_x));
                black_box(&nd_y);
            });
        });
        group.bench_function("axpy_1m/nalgebra", |b| {
            b.iter(|| {
                ny.axpy(alpha, black_box(&nx), 1.0);
                black_box(&ny);
            });
        });

        group.bench_function("norm_l2_1m/matrix", |b| {
            b.iter(|| black_box(black_box(&mx).norm_l2()));
        });
        group.bench_function("norm_l2_1m/faer", |b| {
            b.iter(|| black_box(black_box(&fx).norm_l2()));
        });
        group.bench_function("norm_l2_1m/ndarray_accelerate", |b| {
            b.iter(|| black_box(black_box(&nd_x).dot(black_box(&nd_x)).sqrt()));
        });
        group.bench_function("norm_l2_1m/nalgebra", |b| {
            b.iter(|| black_box(black_box(&nx).norm()));
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_gemm_f32,
    bench_gemm_f64,
    bench_small_4x4,
    bench_linalg_f64,
    bench_square_matrix_f64,
    bench_vector_f64,
);
criterion_main!(benches);

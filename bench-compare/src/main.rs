//! Head-to-head benchmark suite comparing `matrix` against `faer`, `nalgebra`,
//! `ndarray` (with `matrixmultiply-threading`), and `glam`.

extern crate blas_src;

use std::hint::black_box;
use std::time::{Duration, Instant};

use faer::linalg::matmul::matmul as faer_matmul;
use faer::{Accum, Mat as FaerMat, Par, Side};
use glam::{DMat4, Mat4};
use matrix::{Matrix, SMatrix, SquareMatrix, matmul_views};
use nalgebra::{DMatrix, Matrix4};
use ndarray::Array2;

fn bench_best<F: FnMut()>(iters: usize, mut f: F) -> Duration {
    // Warmup
    f();
    let mut best = Duration::MAX;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let dt = t0.elapsed();
        if dt < best {
            best = dt;
        }
    }
    best
}

fn fmt_gflops(d: Duration, flops: f64) -> String {
    let gflops = flops / d.as_secs_f64() / 1e9;
    let ms = d.as_secs_f64() * 1e3;
    format!("{gflops:6.1} GF/s ({ms:6.2}ms)")
}

fn fmt_ms(d: Duration) -> String {
    let ms = d.as_secs_f64() * 1e3;
    format!("{ms:7.3} ms")
}

fn bench_gemm_f32() {
    println!("=== [1] f32 GEMM (GFLOP/s & ms, multi-threaded where supported) ===");
    println!(
        "{:<10} | {:<21} | {:<21} | {:<21} | {:<21}",
        "Size", "matrix (this)", "faer (MT)", "ndarray (Accelerate)", "nalgebra"
    );
    println!("{}", "-".repeat(104));

    for &n in &[128usize, 256, 512, 1024, 2048] {
        let flops = 2.0 * (n as f64).powi(3);
        let iters = match n {
            0..=128 => 30,
            129..=256 => 15,
            257..=512 => 8,
            513..=1024 => 4,
            _ => 2,
        };

        let a_data: Vec<f32> = (0..n * n).map(|i| ((i * 7 + 3) % 19) as f32 * 0.1).collect();
        let b_data: Vec<f32> = (0..n * n).map(|i| ((i * 5 + 11) % 17) as f32 * 0.1).collect();

        // matrix
        let ma = Matrix::from_vec(n, n, a_data.clone()).unwrap();
        let mb = Matrix::from_vec(n, n, b_data.clone()).unwrap();
        let mut mc = Matrix::zeros(n, n);
        let t_mat = bench_best(iters, || {
            ma.matmul_into(&mb, &mut mc).unwrap();
            black_box(&mc);
        });

        // faer
        let fa = FaerMat::from_fn(n, n, |r, c| a_data[r * n + c]);
        let fb = FaerMat::from_fn(n, n, |r, c| b_data[r * n + c]);
        let mut fc = FaerMat::<f32>::zeros(n, n);
        let t_faer = bench_best(iters, || {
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

        // ndarray
        let na = Array2::from_shape_vec((n, n), a_data.clone()).unwrap();
        let nb = Array2::from_shape_vec((n, n), b_data.clone()).unwrap();
        let mut nc = Array2::<f32>::zeros((n, n));
        let t_nd = bench_best(iters, || {
            ndarray::linalg::general_mat_mul(1.0f32, &na, &nb, 0.0f32, &mut nc);
            black_box(&nc);
        });

        // nalgebra
        let nla = DMatrix::from_row_slice(n, n, &a_data);
        let nlb = DMatrix::from_row_slice(n, n, &b_data);
        let mut nlc = DMatrix::<f32>::zeros(n, n);
        let t_na = bench_best(iters, || {
            nla.mul_to(&nlb, &mut nlc);
            black_box(&nlc);
        });

        // Sanity check numerical agreement on first element
        let err = (mc[(0, 0)] - fc[(0, 0)]).abs();
        assert!(err < 1e-1, "f32 GEMM mismatch vs faer: {err}");

        println!(
            "{:<10} | {:<21} | {:<21} | {:<21} | {:<21}",
            format!("{n}x{n}"),
            fmt_gflops(t_mat, flops),
            fmt_gflops(t_faer, flops),
            fmt_gflops(t_nd, flops),
            fmt_gflops(t_na, flops),
        );
    }
}

fn bench_gemm_f64() {
    println!("\n=== [2] f64 GEMM (GFLOP/s & ms, multi-threaded where supported) ===");
    println!(
        "{:<10} | {:<21} | {:<21} | {:<21} | {:<21}",
        "Size", "matrix (this)", "faer (MT)", "ndarray (Accelerate)", "nalgebra"
    );
    println!("{}", "-".repeat(104));

    for &n in &[128usize, 256, 512, 1024, 2048] {
        let flops = 2.0 * (n as f64).powi(3);
        let iters = match n {
            0..=128 => 30,
            129..=256 => 15,
            257..=512 => 8,
            513..=1024 => 4,
            _ => 2,
        };

        let a_data: Vec<f64> = (0..n * n).map(|i| ((i * 7 + 3) % 19) as f64 * 0.1).collect();
        let b_data: Vec<f64> = (0..n * n).map(|i| ((i * 5 + 11) % 17) as f64 * 0.1).collect();

        let ma = Matrix::from_vec(n, n, a_data.clone()).unwrap();
        let mb = Matrix::from_vec(n, n, b_data.clone()).unwrap();
        let mut mc = Matrix::zeros(n, n);
        let t_mat = bench_best(iters, || {
            ma.matmul_into(&mb, &mut mc).unwrap();
            black_box(&mc);
        });

        let fa = FaerMat::from_fn(n, n, |r, c| a_data[r * n + c]);
        let fb = FaerMat::from_fn(n, n, |r, c| b_data[r * n + c]);
        let mut fc = FaerMat::<f64>::zeros(n, n);
        let t_faer = bench_best(iters, || {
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

        let na = Array2::from_shape_vec((n, n), a_data.clone()).unwrap();
        let nb = Array2::from_shape_vec((n, n), b_data.clone()).unwrap();
        let mut nc = Array2::<f64>::zeros((n, n));
        let t_nd = bench_best(iters, || {
            ndarray::linalg::general_mat_mul(1.0f64, &na, &nb, 0.0f64, &mut nc);
            black_box(&nc);
        });

        let nla = DMatrix::from_row_slice(n, n, &a_data);
        let nlb = DMatrix::from_row_slice(n, n, &b_data);
        let mut nlc = DMatrix::<f64>::zeros(n, n);
        let t_na = bench_best(iters, || {
            nla.mul_to(&nlb, &mut nlc);
            black_box(&nlc);
        });

        let err = (mc[(0, 0)] - fc[(0, 0)]).abs();
        assert!(err < 1e-8, "f64 GEMM mismatch vs faer: {err}");

        println!(
            "{:<10} | {:<21} | {:<21} | {:<21} | {:<21}",
            format!("{n}x{n}"),
            fmt_gflops(t_mat, flops),
            fmt_gflops(t_faer, flops),
            fmt_gflops(t_nd, flops),
            fmt_gflops(t_na, flops),
        );
    }
}

fn bench_small_4x4() {
    println!("\n=== [3] Small Fixed-Size 4x4 Matmul (1,000,000 iterations) ===");
    let reps = 1_000_000usize;
    let flops = (reps as f64) * 2.0 * 64.0;

    // f32 4x4
    let sa32 = SMatrix::from_array([
        [1.0f32, 0.2, 0.3, 0.1],
        [0.1, 1.0, 0.2, 0.3],
        [0.3, 0.1, 1.0, 0.2],
        [0.2, 0.3, 0.1, 1.0],
    ]);
    let sb32 = sa32.transpose();
    let t_s32 = bench_best(5, || {
        let mut acc = black_box(sa32);
        for _ in 0..reps {
            acc = black_box(acc) * black_box(sb32);
        }
        black_box(acc);
    });

    let ga32 = Mat4::from_cols_array_2d(&sa32.into_array());
    let gb32 = Mat4::from_cols_array_2d(&sb32.into_array());
    let t_g32 = bench_best(5, || {
        let mut acc = black_box(ga32);
        for _ in 0..reps {
            acc = black_box(acc) * black_box(gb32);
        }
        black_box(acc);
    });

    let na32 = Matrix4::from_row_slice(sa32.as_slice());
    let nb32 = Matrix4::from_row_slice(sb32.as_slice());
    let t_n32 = bench_best(5, || {
        let mut acc = black_box(na32);
        for _ in 0..reps {
            acc = black_box(acc) * black_box(nb32);
        }
        black_box(acc);
    });

    println!(
        "  f32 4x4: matrix::SMatrix = {} | glam::Mat4 = {} | nalgebra::Matrix4 = {}",
        fmt_gflops(t_s32, flops),
        fmt_gflops(t_g32, flops),
        fmt_gflops(t_n32, flops),
    );

    // f64 4x4
    let sa64 = SMatrix::from_array([
        [1.0f64, 0.2, 0.3, 0.1],
        [0.1, 1.0, 0.2, 0.3],
        [0.3, 0.1, 1.0, 0.2],
        [0.2, 0.3, 0.1, 1.0],
    ]);
    let sb64 = sa64.transpose();
    let t_s64 = bench_best(5, || {
        let mut acc = black_box(sa64);
        for _ in 0..reps {
            acc = black_box(acc) * black_box(sb64);
        }
        black_box(acc);
    });

    let ga64 = DMat4::from_cols_array_2d(&sa64.into_array());
    let gb64 = DMat4::from_cols_array_2d(&sb64.into_array());
    let t_g64 = bench_best(5, || {
        let mut acc = black_box(ga64);
        for _ in 0..reps {
            acc = black_box(acc) * black_box(gb64);
        }
        black_box(acc);
    });

    let na64 = Matrix4::from_row_slice(sa64.as_slice());
    let nb64 = Matrix4::from_row_slice(sb64.as_slice());
    let t_n64 = bench_best(5, || {
        let mut acc = black_box(na64);
        for _ in 0..reps {
            acc = black_box(acc) * black_box(nb64);
        }
        black_box(acc);
    });

    println!(
        "  f64 4x4: matrix::SMatrix = {} | glam::DMat4 = {} | nalgebra::Matrix4 = {}",
        fmt_gflops(t_s64, flops),
        fmt_gflops(t_g64, flops),
        fmt_gflops(t_n64, flops),
    );
}

fn bench_linalg_f64() {
    println!("\n=== [4] Linear Algebra Decompositions (f64, lower is better) ===");
    println!(
        "{:<24} | {:<14} | {:<14} | {:<14}",
        "Decomposition", "matrix (this)", "faer", "nalgebra"
    );
    println!("{}", "-".repeat(74));

    // 512x512 LU, Cholesky, QR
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
    let t_m = bench_best(5, || { black_box(dd.lu().unwrap()); });
    let t_f = bench_best(5, || { black_box(fa_dd.partial_piv_lu()); });
    let t_n = bench_best(5, || { black_box(na_dd.clone().lu()); });
    println!("{:<24} | {:<14} | {:<14} | {:<14}", "LU 512x512", fmt_ms(t_m), fmt_ms(t_f), fmt_ms(t_n));

    // Cholesky 512x512
    let t_m = bench_best(5, || { black_box(spd.cholesky().unwrap()); });
    let t_f = bench_best(5, || { black_box(fa_spd.llt(Side::Lower).unwrap()); });
    let t_n = bench_best(5, || { black_box(na_spd.clone().cholesky().unwrap()); });
    println!("{:<24} | {:<14} | {:<14} | {:<14}", "Cholesky 512x512", fmt_ms(t_m), fmt_ms(t_f), fmt_ms(t_n));

    // QR 512x512
    let t_m = bench_best(3, || { black_box(dd.qr().unwrap()); });
    let t_f = bench_best(3, || { black_box(fa_dd.qr()); });
    let t_n = bench_best(3, || { black_box(na_dd.clone().qr()); });
    println!("{:<24} | {:<14} | {:<14} | {:<14}", "QR 512x512", fmt_ms(t_m), fmt_ms(t_f), fmt_ms(t_n));

    // 256x256 Symmetric Eigen & SVD
    let en = 256usize;
    let eg = Matrix::from_fn(en, en, |r, c| (((r * 29 + c * 17) % 89) as f64 - 44.0) * 0.02);
    let sym = eg.try_add(&eg.transpose()).unwrap().scale(0.5);

    let fa_sym = FaerMat::from_fn(en, en, |r, c| sym[(r, c)]);
    let fa_eg = FaerMat::from_fn(en, en, |r, c| eg[(r, c)]);
    let na_sym = DMatrix::from_row_slice(en, en, sym.as_slice());
    let na_eg = DMatrix::from_row_slice(en, en, eg.as_slice());

    let t_m = bench_best(3, || { black_box(sym.symmetric_eigen().unwrap()); });
    let t_f = bench_best(3, || { black_box(fa_sym.self_adjoint_eigen(Side::Lower).unwrap()); });
    let t_n = bench_best(3, || { black_box(na_sym.clone().symmetric_eigen()); });
    println!("{:<24} | {:<14} | {:<14} | {:<14}", "Sym Eigen 256x256", fmt_ms(t_m), fmt_ms(t_f), fmt_ms(t_n));

    let t_m = bench_best(3, || { black_box(eg.svd().unwrap()); });
    let t_f = bench_best(3, || { black_box(fa_eg.svd().unwrap()); });
    let t_n = bench_best(3, || { black_box(na_eg.clone().svd(true, true)); });
    println!("{:<24} | {:<14} | {:<14} | {:<14}", "SVD 256x256", fmt_ms(t_m), fmt_ms(t_f), fmt_ms(t_n));

    // Kronecker (64x64) ⊗ (64x64) -> 4096x4096
    let ka = Matrix::from_fn(64, 64, |r, c| (r + c) as f64 * 0.1);
    let kb = Matrix::from_fn(64, 64, |r, c| (r + 2 * c) as f64 * 0.1);
    let na_ka = DMatrix::from_row_slice(64, 64, ka.as_slice());
    let na_kb = DMatrix::from_row_slice(64, 64, kb.as_slice());
    let t_m = bench_best(5, || { black_box(ka.kron(&kb)); });
    let t_n = bench_best(5, || { black_box(na_ka.kronecker(&na_kb)); });
    println!("{:<24} | {:<14} | {:<14} | {:<14}", "Kronecker 64² ⊗ 64²", fmt_ms(t_m), "n/a", fmt_ms(t_n));
}

fn bench_square_matrix_f64() {
    println!("\n=== [5] SquareMatrix Operations (f64, lower is better) ===");
    println!(
        "{:<26} | {:<14} | {:<14} | {:<14}",
        "Operation", "matrix (this)", "faer", "nalgebra"
    );
    println!("{}", "-".repeat(76));

    // 512x512 GEMM, determinant, and inverse
    let n = 512usize;
    let mut dd = SquareMatrix::from_fn(n, |r, c| {
        (((r * 37 + c * 13) % 97) as f64 - 48.0) * 0.02
    });
    for i in 0..n {
        dd[(i, i)] += n as f64;
    }
    let fa_dd = FaerMat::from_fn(n, n, |r, c| dd[(r, c)]);
    let na_dd = DMatrix::from_row_slice(n, n, dd.as_slice());

    // Determinant 512x512
    let t_m = bench_best(5, || {
        black_box(dd.det());
    });
    let t_f = bench_best(5, || {
        black_box(fa_dd.determinant());
    });
    let t_n = bench_best(5, || {
        black_box(na_dd.determinant());
    });
    println!(
        "{:<26} | {:<14} | {:<14} | {:<14}",
        "Det 512x512",
        fmt_ms(t_m),
        fmt_ms(t_f),
        fmt_ms(t_n)
    );

    // Determinant 3x3 x 1,000,000
    let sq3 = SquareMatrix::from_rows(&[
        &[4.0f64, 2.0, 1.0],
        &[2.0, 5.0, 3.0],
        &[1.0, 3.0, 6.0],
    ])
    .unwrap();
    let fa3 = FaerMat::from_fn(3, 3, |r, c| sq3[(r, c)]);
    let na3 = DMatrix::from_row_slice(3, 3, sq3.as_slice());
    let reps = 1_000_000usize;
    let t_m = bench_best(5, || {
        let mut acc = 0.0f64;
        for _ in 0..reps {
            acc += black_box(&sq3).det();
        }
        black_box(acc);
    });
    let t_f = bench_best(5, || {
        let mut acc = 0.0f64;
        for _ in 0..reps {
            acc += black_box(&fa3).determinant();
        }
        black_box(acc);
    });
    let t_n = bench_best(5, || {
        let mut acc = 0.0f64;
        for _ in 0..reps {
            acc += black_box(&na3).determinant();
        }
        black_box(acc);
    });
    println!(
        "{:<26} | {:<14} | {:<14} | {:<14}",
        "Det 3x3 (1M iters)",
        fmt_ms(t_m),
        fmt_ms(t_f),
        fmt_ms(t_n)
    );

    // Matrix Inverse 512x512
    use faer::linalg::solvers::DenseSolveCore;
    let t_m = bench_best(3, || {
        black_box(dd.inverse().unwrap());
    });
    let t_f = bench_best(3, || {
        black_box(fa_dd.partial_piv_lu().inverse());
    });
    let t_n = bench_best(3, || {
        black_box(na_dd.clone().try_inverse().unwrap());
    });
    println!(
        "{:<26} | {:<14} | {:<14} | {:<14}",
        "Inverse 512x512",
        fmt_ms(t_m),
        fmt_ms(t_f),
        fmt_ms(t_n)
    );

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
    let t_m = bench_best(10, || {
        black_box(pmat.pow(10));
    });
    let t_n = bench_best(10, || {
        black_box(na_pmat.pow(10));
    });
    println!(
        "{:<26} | {:<14} | {:<14} | {:<14}",
        "pow(10) 256x256",
        fmt_ms(t_m),
        "n/a",
        fmt_ms(t_n)
    );

    // In-place transpose 1024x1024
    let mut tp = SquareMatrix::from_fn(1024, |r, c| (r + c) as f64 * 0.001);
    let mut na_tp = DMatrix::from_row_slice(1024, 1024, tp.as_slice());
    let t_m = bench_best(10, || {
        tp.transpose_in_place();
        black_box(&tp);
    });
    let t_n = bench_best(10, || {
        na_tp.transpose_mut();
        black_box(&na_tp);
    });
    println!(
        "{:<26} | {:<14} | {:<14} | {:<14}",
        "Transpose in-place 1024²",
        fmt_ms(t_m),
        "n/a",
        fmt_ms(t_n)
    );

    // Trace 1024x1024 x 10,000
    let sym = SquareMatrix::from_fn(1024, |r, c| (r.min(c) * 1024 + r.max(c)) as f64);
    let fa_sym = FaerMat::from_fn(1024, 1024, |r, c| sym[(r, c)]);
    let na_sym = DMatrix::from_row_slice(1024, 1024, sym.as_slice());
    let trace_reps = 10_000usize;
    let t_m = bench_best(5, || {
        let mut acc = 0.0f64;
        for _ in 0..trace_reps {
            acc += black_box(&sym).trace();
        }
        black_box(acc);
    });
    let t_f = bench_best(5, || {
        let mut acc = 0.0f64;
        for _ in 0..trace_reps {
            acc += black_box(&fa_sym).diagonal().column_vector().sum();
        }
        black_box(acc);
    });
    let t_n = bench_best(5, || {
        let mut acc = 0.0f64;
        for _ in 0..trace_reps {
            acc += black_box(&na_sym).trace();
        }
        black_box(acc);
    });
    println!(
        "{:<26} | {:<14} | {:<14} | {:<14}",
        "Trace 1024² (10k iters)",
        fmt_ms(t_m),
        fmt_ms(t_f),
        fmt_ms(t_n)
    );
}

fn main() {
    println!("Head-to-Head Rust Matrix Benchmark Comparison (arch: {})\n", std::env::consts::ARCH);
    bench_gemm_f32();
    bench_gemm_f64();
    bench_small_4x4();
    bench_linalg_f64();
    bench_square_matrix_f64();
}

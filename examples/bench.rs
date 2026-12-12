//! Zero-dependency performance benchmark suite reporting GFLOP/s and wall-clock latency.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]

use std::hint::black_box;
use std::time::{Duration, Instant};

use matrix::{ColVector, Complex, Matrix, RowVector, SMatrix, SquareMatrix, global_pool, matmul_views};

fn bench<F: FnMut()>(label: &str, iters: usize, flops: f64, mut f: F) {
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
    let ms = best.as_secs_f64() * 1e3;
    if flops > 0.0 {
        let gflops = flops / best.as_secs_f64() / 1e9;
        println!("  {label:<42} {ms:9.3} ms  ({gflops:7.2} GFLOP/s)");
    } else {
        println!("  {label:<42} {ms:9.3} ms");
    }
}

fn bench_gemm_f32() {
    println!("[1] Matrix Multiplication (f32 GEMM)");
    for &n in &[64usize, 128, 256, 512, 1024, 2048] {
        let a = Matrix::from_fn(n, n, |r, c| ((r * 7 + c * 3) % 19) as f32 * 0.1);
        let b = Matrix::from_fn(n, n, |r, c| ((r * 5 + c * 11) % 17) as f32 * 0.1);
        let mut out = Matrix::zeros(n, n);
        let flops = 2.0 * (n as f64).powi(3);
        let iters = match n {
            0..=128 => 50,
            129..=256 => 20,
            257..=512 => 10,
            513..=1024 => 5,
            _ => 3,
        };
        bench(&format!("f32 GEMM {n}x{n}"), iters, flops, || {
            a.matmul_into(&b, &mut out).unwrap();
            black_box(&out);
        });
    }
}

fn bench_gemm_f64() {
    println!("\n[2] Matrix Multiplication (f64 GEMM)");
    for &n in &[64usize, 128, 256, 512, 1024, 2048] {
        let a = Matrix::from_fn(n, n, |r, c| ((r * 7 + c * 3) % 19) as f64 * 0.1);
        let b = Matrix::from_fn(n, n, |r, c| ((r * 5 + c * 11) % 17) as f64 * 0.1);
        let mut out = Matrix::zeros(n, n);
        let flops = 2.0 * (n as f64).powi(3);
        let iters = match n {
            0..=128 => 50,
            129..=256 => 20,
            257..=512 => 10,
            513..=1024 => 5,
            _ => 3,
        };
        bench(&format!("f64 GEMM {n}x{n}"), iters, flops, || {
            a.matmul_into(&b, &mut out).unwrap();
            black_box(&out);
        });
    }
}

fn bench_specialized_and_generic() {
    println!("\n[3] Specialized i32, Generic Complex<f64>, and Zero-Copy Transpose GEMM");
    let n = 512usize;
    let flops = 2.0 * (n as f64).powi(3);
    let a = Matrix::from_fn(n, n, |r, c| ((r + c) % 13) as i32);
    let b = Matrix::from_fn(n, n, |r, c| ((r * 3 + c) % 11) as i32);
    let mut out = Matrix::zeros(n, n);
    bench("i32 GEMM 512x512", 10, flops, || {
        a.matmul_into(&b, &mut out).unwrap();
        black_box(&out);
    });

    let a64 = Matrix::from_fn(n, n, |r, c| ((r + c) % 13) as f64 * 0.1);
    let b64 = Matrix::from_fn(n, n, |r, c| ((r * 3 + c) % 11) as f64 * 0.1);
    bench("f64 GEMM A.t() * B 512x512 (zero-copy)", 10, flops, || {
        let res = matmul_views(a64.t(), b64.as_view()).unwrap();
        black_box(res);
    });

    let cn = 256usize;
    let cflops = 8.0 * (cn as f64).powi(3);
    let ca = Matrix::from_fn(cn, cn, |r, c| {
        Complex::new(r as f64 * 0.01, c as f64 * 0.01)
    });
    let cb = Matrix::from_fn(cn, cn, |r, c| {
        Complex::new(c as f64 * 0.01, r as f64 * 0.01)
    });
    bench("Complex<f64> GEMM 256x256", 5, cflops, || {
        let res = ca.matmul(&cb).unwrap();
        black_box(res);
    });
}

fn bench_smatrix_and_ops() {
    println!("\n[4] Stack-Allocated SMatrix<f64, 4, 4> (1M matmuls)");
    let a = SMatrix::from_array([
        [1.0f64, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [13.0, 14.0, 15.0, 16.0],
    ]);
    let b = a.transpose();
    let reps = 1_000_000usize;
    let flops = (reps as f64) * 2.0 * 64.0;
    bench("SMatrix 4x4 x 1,000,000", 5, flops, || {
        let mut acc = black_box(a);
        for _ in 0..reps {
            acc = black_box(acc) * black_box(b);
        }
        black_box(acc);
    });

    println!("\n[5] Transpose, Dot, and Kronecker Product");
    let mat_a = Matrix::from_fn(1024, 1024, |r, c| (r + c) as f64 * 0.001);
    let mat_b = Matrix::from_fn(1024, 1024, |r, c| (r * 2 + c) as f64 * 0.001);
    bench("f64 transpose 1024x1024", 10, 0.0, || {
        black_box(mat_a.transpose());
    });
    bench(
        "f64 dot 1024x1024 (1M elems)",
        20,
        2.0 * 1024.0 * 1024.0,
        || {
            black_box(mat_a.dot(&mat_b).unwrap());
        },
    );

    let ka = Matrix::from_fn(64, 64, |r, c| (r + c) as f64 * 0.1);
    let kb = Matrix::from_fn(64, 64, |r, c| (r + 2 * c) as f64 * 0.1);
    bench(
        "f64 Kronecker (64x64) ⊗ (64x64) -> 4096²",
        5,
        (4096.0f64).powi(2),
        || {
            black_box(ka.kron(&kb));
        },
    );
}

fn bench_linalg() {
    println!("\n[6] Linear Algebra Decompositions (f64)");
    let n = 512usize;
    let g = Matrix::from_fn(n, n, |r, c| (((r * 37 + c * 13) % 97) as f64 - 48.0) * 0.02);
    let mut spd = matmul_views(g.t(), g.as_view()).unwrap();
    for i in 0..n {
        spd[(i, i)] += n as f64;
    }
    let mut diag_dom = g.clone();
    for i in 0..n {
        diag_dom[(i, i)] += n as f64;
    }

    bench(
        "Blocked LU 512x512 (f64)",
        5,
        (2.0 / 3.0) * (n as f64).powi(3),
        || {
            black_box(diag_dom.lu().unwrap());
        },
    );
    bench(
        "Blocked Cholesky 512x512 (f64)",
        5,
        (1.0 / 3.0) * (n as f64).powi(3),
        || {
            black_box(spd.cholesky().unwrap());
        },
    );
    bench(
        "Householder QR 512x512 (f64)",
        3,
        (4.0 / 3.0) * (n as f64).powi(3),
        || {
            black_box(diag_dom.qr().unwrap());
        },
    );

    let en = 256usize;
    let eg = Matrix::from_fn(en, en, |r, c| {
        (((r * 29 + c * 17) % 89) as f64 - 44.0) * 0.02
    });
    let sym = eg.try_add(&eg.transpose()).unwrap().scale(0.5);
    bench("Symmetric Eigen 256x256 (f64)", 3, 0.0, || {
        black_box(sym.symmetric_eigen().unwrap());
    });
    bench("SVD (Golub-Kahan) 256x256 (f64)", 3, 0.0, || {
        black_box(eg.svd().unwrap());
    });
}

fn bench_square_matrix() {
    println!("\n[7] SquareMatrix Operations (f64)");
    let n = 512usize;
    let flops_gemm = 2.0 * (n as f64).powi(3);
    let a = SquareMatrix::from_fn(n, |r, c| ((r * 7 + c * 3) % 19) as f64 * 0.1);
    let b = SquareMatrix::from_fn(n, |r, c| ((r * 5 + c * 11) % 17) as f64 * 0.1);
    let mut out = SquareMatrix::zeros(n);
    bench("SquareMatrix f64 GEMM 512x512", 10, flops_gemm, || {
        a.matmul_into(&b, &mut out).unwrap();
        black_box(&out);
    });

    let pn = 256usize;
    let pmat = SquareMatrix::from_fn(pn, |r, c| {
        if r == c {
            0.99
        } else {
            (((r * 13 + c * 7) % 17) as f64 - 8.0) * 1e-4
        }
    });
    // exp = 10 (binary 1010): 3 squarings + 1 multiply = 4 GEMMs
    let flops_pow = 4.0 * 2.0 * (pn as f64).powi(3);
    bench(
        "SquareMatrix pow(10) 256x256 (4 GEMMs)",
        10,
        flops_pow,
        || {
            black_box(pmat.pow(10));
        },
    );

    let mut tp = SquareMatrix::from_fn(1024, |r, c| (r + c) as f64 * 0.001);
    bench("SquareMatrix transpose_in_place 1024x1024", 10, 0.0, || {
        tp.transpose_in_place();
        black_box(&tp);
    });

    let sym = SquareMatrix::from_fn(1024, |r, c| (r.min(c) * 1024 + r.max(c)) as f64);
    bench("SquareMatrix is_symmetric 1024x1024", 20, 0.0, || {
        black_box(sym.is_symmetric());
    });

    let small3 =
        SquareMatrix::from_rows(&[&[4.0f64, 2.0, 1.0], &[2.0, 5.0, 3.0], &[1.0, 3.0, 6.0]])
            .unwrap();
    let reps = 1_000_000usize;
    bench("SquareMatrix det 3x3 x 1,000,000", 5, 0.0, || {
        let mut acc = 0.0f64;
        for _ in 0..reps {
            acc += black_box(&small3).det();
        }
        black_box(acc);
    });

    let mut diag_dom =
        SquareMatrix::from_fn(n, |r, c| (((r * 37 + c * 13) % 97) as f64 - 48.0) * 0.02);
    for i in 0..n {
        diag_dom[(i, i)] += n as f64;
    }
    bench(
        "SquareMatrix det 512x512 (LU)",
        5,
        (2.0 / 3.0) * (n as f64).powi(3),
        || {
            black_box(diag_dom.det());
        },
    );
    bench(
        "SquareMatrix inverse 512x512 (LU)",
        3,
        2.0 * (n as f64).powi(3),
        || {
            black_box(diag_dom.inverse().unwrap());
        },
    );
}

fn bench_vectors() {
    println!("\n[8] RowVector & ColVector Operations (f64)");
    let n_dot = 1_000_000usize;
    let r = RowVector::from_fn(n_dot, |i| ((i * 7 + 3) % 19) as f64 * 0.1);
    let c = ColVector::from_fn(n_dot, |i| ((i * 5 + 11) % 17) as f64 * 0.1);
    bench(
        "RowVector * ColVector 1,000,000 (dot)",
        20,
        2.0 * n_dot as f64,
        || {
            black_box(&r * &c);
        },
    );

    let n_outer = 512usize;
    let oc = ColVector::from_fn(n_outer, |i| ((i * 7 + 3) % 19) as f64 * 0.1);
    let or = RowVector::from_fn(n_outer, |i| ((i * 5 + 11) % 17) as f64 * 0.1);
    bench(
        "ColVector * RowVector 512x512 (outer)",
        20,
        (n_outer * n_outer) as f64,
        || {
            black_box(&oc * &or);
        },
    );

    let n_mv = 1024usize;
    let a = Matrix::from_fn(n_mv, n_mv, |i, j| ((i * 7 + j * 3) % 19) as f64 * 0.1);
    let vc = ColVector::from_fn(n_mv, |i| ((i * 5 + 11) % 17) as f64 * 0.1);
    let vr = RowVector::from_fn(n_mv, |i| ((i * 5 + 11) % 17) as f64 * 0.1);
    bench(
        "Matrix * ColVector 1024x1024",
        20,
        2.0 * (n_mv * n_mv) as f64,
        || {
            black_box(&a * &vc);
        },
    );
    bench(
        "RowVector * Matrix 1024x1024",
        20,
        2.0 * (n_mv * n_mv) as f64,
        || {
            black_box(&vr * &a);
        },
    );

    let mut y = ColVector::from_fn(n_dot, |i| ((i * 5 + 11) % 17) as f64 * 0.1);
    bench(
        "ColVector axpy 1,000,000",
        20,
        2.0 * n_dot as f64,
        || {
            y.axpy(2.5, &c).unwrap();
            black_box(&y);
        },
    );
    bench(
        "ColVector norm_l2 1,000,000",
        20,
        2.0 * n_dot as f64,
        || {
            black_box(c.norm_l2());
        },
    );
}

fn main() {
    println!("=== Matrix Library Benchmark Suite ===");
    println!(
        "Arch: {} | Threads: {}\n",
        std::env::consts::ARCH,
        global_pool().num_threads()
    );
    bench_gemm_f32();
    bench_gemm_f64();
    bench_specialized_and_generic();
    bench_smatrix_and_ops();
    bench_linalg();
    bench_square_matrix();
    bench_vectors();
}

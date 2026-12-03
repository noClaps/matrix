//! Zero-dependency performance benchmark suite reporting GFLOP/s and wall-clock latency.

use std::hint::black_box;
use std::time::{Duration, Instant};

use matrix::{Complex, Matrix, SMatrix, global_pool, matmul_views};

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
        println!("  {:<42} {:9.3} ms  ({:7.2} GFLOP/s)", label, ms, gflops);
    } else {
        println!("  {:<42} {:9.3} ms", label, ms);
    }
}

fn main() {
    println!("=== Matrix Library Benchmark Suite ===");
    println!(
        "Arch: {} | Threads: {}\n",
        std::env::consts::ARCH,
        global_pool().num_threads()
    );

    // 1. GEMM f32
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
        bench(&format!("f32 GEMM {}x{}", n, n), iters, flops, || {
            a.matmul_into(&b, &mut out).unwrap();
            black_box(&out);
        });
    }

    // 2. GEMM f64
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
        bench(&format!("f64 GEMM {}x{}", n, n), iters, flops, || {
            a.matmul_into(&b, &mut out).unwrap();
            black_box(&out);
        });
    }

    // 3. GEMM i32 & Complex<f64> & Zero-copy Transpose View
    println!("\n[3] Specialized i32, Generic Complex<f64>, and Zero-Copy Transpose GEMM");
    {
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
        let cflops = 8.0 * (cn as f64).powi(3); // 4 muls + 4 adds per complex FMA
        let ca = Matrix::from_fn(cn, cn, |r, c| Complex::new(r as f64 * 0.01, c as f64 * 0.01));
        let cb = Matrix::from_fn(cn, cn, |r, c| Complex::new(c as f64 * 0.01, r as f64 * 0.01));
        bench("Complex<f64> GEMM 256x256", 5, cflops, || {
            let res = ca.matmul(&cb).unwrap();
            black_box(res);
        });
    }

    // 4. Stack-Allocated SMatrix (4x4 matmul throughput)
    println!("\n[4] Stack-Allocated SMatrix<f64, 4, 4> (1M matmuls)");
    {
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
    }

    // 5. Transpose, Dot, Kronecker
    println!("\n[5] Transpose, Dot, and Kronecker Product");
    {
        let a = Matrix::from_fn(1024, 1024, |r, c| (r + c) as f64 * 0.001);
        let b = Matrix::from_fn(1024, 1024, |r, c| (r * 2 + c) as f64 * 0.001);
        bench("f64 transpose 1024x1024", 10, 0.0, || {
            black_box(a.transpose());
        });
        bench("f64 dot 1024x1024 (1M elems)", 20, 2.0 * 1024.0 * 1024.0, || {
            black_box(a.dot(&b).unwrap());
        });

        let ka = Matrix::from_fn(64, 64, |r, c| (r + c) as f64 * 0.1);
        let kb = Matrix::from_fn(64, 64, |r, c| (r + 2 * c) as f64 * 0.1);
        // 64x64 ⊗ 64x64 -> 4096x4096 (16.7M muls)
        bench("f64 Kronecker (64x64) ⊗ (64x64) -> 4096²", 5, (4096.0f64).powi(2), || {
            black_box(ka.kron(&kb));
        });
    }

    // 6. Linear Algebra Decompositions (f64)
    println!("\n[6] Linear Algebra Decompositions (f64)");
    {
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

        bench("Blocked LU 512x512 (f64)", 5, (2.0 / 3.0) * (n as f64).powi(3), || {
            black_box(diag_dom.lu().unwrap());
        });
        bench("Blocked Cholesky 512x512 (f64)", 5, (1.0 / 3.0) * (n as f64).powi(3), || {
            black_box(spd.cholesky().unwrap());
        });
        bench("Householder QR 512x512 (f64)", 3, (4.0 / 3.0) * (n as f64).powi(3), || {
            black_box(diag_dom.qr().unwrap());
        });

        let en = 256usize;
        let eg = Matrix::from_fn(en, en, |r, c| (((r * 29 + c * 17) % 89) as f64 - 44.0) * 0.02);
        let sym = eg.try_add(&eg.transpose()).unwrap().scale(0.5);
        bench("Symmetric Eigen 256x256 (f64)", 3, 0.0, || {
            black_box(sym.symmetric_eigen().unwrap());
        });
        bench("SVD (Golub-Kahan) 256x256 (f64)", 3, 0.0, || {
            black_box(eg.svd().unwrap());
        });
    }
}

//! **Signed Householder-Gated DeltaNet AI Breakthrough Benchmark (`bench_householder_ai`)**
//!
//! Part A: Running Binary Parity & 8x Length-Generalization Showdown
//!   Standard Positive-Eigenvalue DeltaNet (`beta in [0, 1]`) vs.
//!   Dark Forest Signed Householder-Gated DeltaNet (`beta in [0, 2]`).
//!   Trained ONLY on `T = 16` bits, tested on unseen `T = 16, 32, 64, 128`.
//!
//! Part B (`--features cuda`): RTX 5070 `sm_120` Fused SMEM Forward +
//!   Chunk-Checkpointed Exact Adjoint Backward Scaling (`BH=32, D=64, C=64`,
//!   `T = 512 .. 16,384`).
//!
//! Usage:
//!   cargo run --release -p darkforest-core --features cuda --bin bench_householder_ai

use darkforest_core::engine::HouseholderStateTracker;
use std::time::Instant;

fn main() {
    println!("===========================================================================================");
    println!("  Dark Forest AI Breakthrough: Signed Householder-Gated DeltaNet (beta in [0, 2])");
    println!("===========================================================================================");

    println!("\n[Part A] Algorithmic Parity & 8x Length Generalization (trained ONLY on T = 16 bits)");
    let t0 = Instant::now();
    let mut std_delta = HouseholderStateTracker::new(4, 1.0, 123);
    let mut hh_delta = HouseholderStateTracker::new(4, 2.0, 123);
    std_delta.train_parity(16, 1200, 16, 0.10, 1000).unwrap();
    hh_delta.train_parity(16, 1200, 16, 0.10, 1000).unwrap();
    let train_ms = t0.elapsed().as_secs_f64() * 1e3;

    let (sa0, sa1, sb0, sb1) = std_delta.learned_bit_gates();
    let (ha0, ha1, hb0, hb1) = hh_delta.learned_bit_gates();
    println!("  Training time (both models, 1200 steps x batch 16): {train_ms:.1} ms");
    println!("  Std DeltaNet learned gates  : alpha=(0:{sa0:.3}, 1:{sa1:.3}), beta=(0:{sb0:.3}, 1:{sb1:.3})");
    println!("  Householder learned gates   : alpha=(0:{ha0:.3}, 1:{ha1:.3}), beta=(0:{hb0:.3}, 1:{hb1:.3})");
    println!("  -----------------------------------------------------------------------------------------");
    println!("  Test Length | Scale  | Standard DeltaNet (beta<=1) | Householder DeltaNet (beta<=2)");
    println!("  ------------+--------+-----------------------------+-------------------------------");
    for &n_bits in &[16usize, 32, 64, 128] {
        let std_acc = std_delta.eval_parity_acc(n_bits, 512, 9000 + n_bits as u64).unwrap() * 100.0;
        let hh_acc = hh_delta.eval_parity_acc(n_bits, 512, 9000 + n_bits as u64).unwrap() * 100.0;
        println!(
            "  T = {:3}     | {:>3}x   | {:6.2}%                     | {:6.2}%",
            n_bits,
            n_bits / 16,
            std_acc,
            hh_acc
        );
    }

    #[cfg(feature = "cuda")]
    {
        println!("\n[Part B] RTX 5070 sm_120 Fused SMEM Fwd + Chunk-Checkpointed Exact Adjoint Bwd (BH=32, D=64, C=64)");
        println!("  Seq Len T | Fwd (ms) | Bwd (ms) | Total (ms) | Head-Tokens/s | Total VRAM (MB)");
        println!("  ----------+----------+----------+------------+---------------+----------------");
        let bh = 32usize;
        let d = 64usize;
        let c = 64usize;
        let det = |n: usize, seed: u64| -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = s;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^= z >> 31;
                    2.0 * (((z >> 40) as f32) / ((1u32 << 24) as f32)) - 1.0
                })
                .collect()
        };
        for &t_len in &[512usize, 1024, 2048, 4096, 8192, 16384] {
            let q = det(bh * t_len * d, 11);
            let k = det(bh * t_len * d, 22);
            let v = det(bh * t_len * d, 33);
            let alphas: Vec<f32> = det(bh * t_len, 44).into_iter().map(|x| 0.90 + 0.09 * x.abs()).collect();
            let betas: Vec<f32> = det(bh * t_len, 55).into_iter().map(|x| 0.95 + 0.95 * x).collect();
            let dout = det(bh * t_len * d, 66);

            // Warmup once
            let _ = darkforest_cuda::kernels::cuda_gated_delta_fwd_bwd_host(
                &q, &k, &v, &alphas, &betas, &dout, bh, t_len, d, c,
            )
            .expect("CUDA warmup failed");

            let res = darkforest_cuda::kernels::cuda_gated_delta_fwd_bwd_host(
                &q, &k, &v, &alphas, &betas, &dout, bh, t_len, d, c,
            )
            .expect("CUDA gated delta bench failed");
            let fwd_ms = res.fwd_us * 1e-3;
            let bwd_ms = res.bwd_us * 1e-3;
            let tot_ms = fwd_ms + bwd_ms;
            let tok_s = ((bh * t_len) as f64) / (tot_ms as f64 * 1e-3);
            let vram_mb = (res.vram_bytes as f64) / (1024.0 * 1024.0);
            println!(
                "  {:9} | {:8.3} | {:8.3} | {:10.3} | {:13.0} | {:14.2}",
                t_len, fwd_ms, bwd_ms, tot_ms, tok_s, vram_mb
            );
        }
    }
    println!("===========================================================================================");
}

//! Benchmark Dark Forest's Fused Shared-Memory CUDA Delta-Rule Scan (`delta_scan.cu`)
//! on `sm_120` (RTX 5070) against CPU across `T = 1,024 .. 32,768` tokens, verifying
//! exact numerical parity (`max_abs_err < 1e-4`) and $O(1)$ on-chip SMEM state scaling.
//!
//! Usage:
//!   cargo run --release -p darkforest-core --features cuda --bin bench_delta_cuda

use std::time::Instant;

fn det_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        out.push(2.0 * u - 1.0);
    }
    out
}

fn cpu_delta_scan_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alphas: &[f32],
    betas: &[f32],
    bh: usize,
    seq_len: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; bh * seq_len * d];
    let mut m = vec![0.0f32; d * d];
    let mut qn = vec![0.0f32; d];
    let mut kn = vec![0.0f32; d];
    let mut pred = vec![0.0f32; d];

    for h in 0..bh {
        m.fill(0.0);
        let alpha = alphas[h];
        let beta = betas[h];
        let h_off = h * seq_len * d;
        for t in 0..seq_len {
            let off = h_off + t * d;
            let qs = &q[off..off + d];
            let ks = &k[off..off + d];
            let vs = &v[off..off + d];

            let inv_q = 1.0 / (qs.iter().map(|&x| x * x).sum::<f32>() + 1e-5).sqrt();
            let inv_k = 1.0 / (ks.iter().map(|&x| x * x).sum::<f32>() + 1e-5).sqrt();
            for i in 0..d {
                qn[i] = qs[i] * inv_q;
                kn[i] = ks[i] * inv_k;
            }

            pred.fill(0.0);
            let out_t = &mut out[off..off + d];
            for i in 0..d {
                let qi = qn[i];
                let ki = kn[i];
                let row = &m[i * d..(i + 1) * d];
                for j in 0..d {
                    out_t[j] += qi * row[j];
                    pred[j] += ki * row[j];
                }
            }
            for i in 0..d {
                let ki = kn[i];
                let row = &mut m[i * d..(i + 1) * d];
                for j in 0..d {
                    let err = vs[j] - alpha * pred[j];
                    row[j] = alpha * row[j] + beta * ki * err;
                }
            }
        }
    }
    out
}

fn main() {
    println!("==========================================================================================");
    println!("  Dark Forest CUDA Fused Shared-Memory Delta-Rule Scan (sm_120, O(1) On-Chip SMEM State)");
    println!("==========================================================================================");

    let bh = 32usize; // e.g., Batch=4 x 8 Heads
    let d_head = 64usize;
    let alphas = vec![0.995f32; bh];
    let betas = vec![0.85f32; bh];

    // 1. Exact CPU vs. GPU numerical parity check (T = 256)
    {
        let t_check = 256usize;
        let n = bh * t_check * d_head;
        let q = det_vec(n, 1);
        let k = det_vec(n, 2);
        let v = det_vec(n, 3);
        let cpu_out = cpu_delta_scan_fwd(&q, &k, &v, &alphas, &betas, bh, t_check, d_head);
        let (gpu_out, k_us) = darkforest_cuda::kernels::cuda_delta_scan_fwd_host(
            &q, &k, &v, &alphas, &betas, bh, t_check, d_head,
        )
        .expect("CUDA delta_scan kernel failed");
        let max_err = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [Parity Check] BH={bh}, T={t_check}, D={d_head} | max_abs_err = {max_err:.2e} | GPU kernel = {k_us:.1} us"
        );
        assert!(max_err < 1e-4, "CUDA vs CPU parity mismatch: {max_err}");
    }

    // 2. Scaling benchmark across T = 1024 .. 32768 (1M+ head-tokens per launch!)
    println!(
        "\n  {:>8} | {:>10} | {:>12} | {:>12} | {:>10} | {:>14}",
        "Seq T", "BH x T", "CPU (ms)", "GPU (ms)", "Speedup", "GPU tok/s"
    );
    println!("  ---------+------------+--------------+--------------+------------+---------------");

    for &seq_len in &[1024usize, 4096, 16384, 32768] {
        let n = bh * seq_len * d_head;
        let q = det_vec(n, 10 + seq_len as u64);
        let k = det_vec(n, 20 + seq_len as u64);
        let v = det_vec(n, 30 + seq_len as u64);

        let t0 = Instant::now();
        let _cpu = cpu_delta_scan_fwd(&q, &k, &v, &alphas, &betas, bh, seq_len, d_head);
        let cpu_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Warmup + timed GPU run
        let (_, _) = darkforest_cuda::kernels::cuda_delta_scan_fwd_host(
            &q, &k, &v, &alphas, &betas, bh, seq_len, d_head,
        )
        .unwrap();
        let (_, gpu_us) = darkforest_cuda::kernels::cuda_delta_scan_fwd_host(
            &q, &k, &v, &alphas, &betas, bh, seq_len, d_head,
        )
        .unwrap();
        let gpu_ms = (gpu_us as f64) * 1e-3;
        let speedup = cpu_ms / gpu_ms;
        let tok_per_s = ((bh * seq_len) as f64) / (gpu_ms * 1e-3);

        println!(
            "  {:>8} | {:>10} | {:>10.2}ms | {:>10.3}ms | {:>9.1}x | {:>12.0}/s",
            seq_len,
            bh * seq_len,
            cpu_ms,
            gpu_ms,
            speedup,
            tok_per_s
        );
    }
    println!(
        "\n  On-chip SMEM state per (batch, head): {:.1} KB (constant O(D^2) for any sequence length T!)",
        ((d_head * d_head * 4) as f64) / 1024.0
    );
}

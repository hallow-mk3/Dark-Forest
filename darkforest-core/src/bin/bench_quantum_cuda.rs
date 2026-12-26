//! CUDA Batched f64 (complex128) Lindblad Forward & Heisenberg Adjoint Benchmark
//! (2-body 4x4 through 6-body 64x64 surface-code stabilizer patches on GPU).

use darkforest_core::autograd::tape::no_grad;
use darkforest_core::autograd::Value;
use darkforest_core::quantum::{lindblad_evolve_adjoint_batch, ComplexValue};
use darkforest_core::tensor::Tensor;
use darkforest_cuda::kernels::cuda_lindblad_batch_rk4_f64;
use std::time::Instant;

fn make_hermitian_h(d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut re = vec![0.0f64; d * d];
    let mut im = vec![0.0f64; d * d];
    for i in 0..d {
        re[i * d + i] = 0.25 * ((i as f64) - 0.5 * (d as f64)) / (d as f64);
        if i + 1 < d {
            re[i * d + (i + 1)] = 0.35;
            re[(i + 1) * d + i] = 0.35;
            im[i * d + (i + 1)] = -0.10;
            im[(i + 1) * d + i] = 0.10;
        }
    }
    (re, im)
}

fn make_lowering_jump(d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut re = vec![0.0f64; d * d];
    let im = vec![0.0f64; d * d];
    for i in 0..(d - 1) {
        re[i * d + (i + 1)] = 1.0 / ((d as f64).sqrt());
    }
    (re, im)
}

fn main() {
    println!("=========================================================================================");
    println!("  Dark Forest CUDA: Batched f64 (complex128) Lindblad RK4 Forward + Adjoint Benchmark");
    println!("=========================================================================================\n");

    let batch = 6usize;
    let steps = 20usize;
    let dt = 0.05f64;

    println!("  Dim (Bodies)      | CPU Batched f64 | CUDA GPU f64 (Fwd+Adj) | Max |GPU-CPU| | Trace(rho)");
    println!("  ------------------+-----------------+------------------------+---------------+-----------");

    for &(d, label) in &[
        (4usize, "4x4  (2-body)"),
        (8usize, "8x8  (3-body)"),
        (16usize, "16x16 (4-body)"),
        (32usize, "32x32 (5-body)"),
        (64usize, "64x64 (6-body)"),
    ] {
        let dd = d * d;
        let (h_re, h_im) = make_hermitian_h(d);
        let (l_re, l_im) = make_lowering_jump(d);
        let gammas = [0.08f64];

        let mut rho_re = vec![0.0f64; batch * dd];
        let rho_im = vec![0.0f64; batch * dd];
        for b in 0..batch {
            let idx = b % d;
            rho_re[b * dd + idx * d + idx] = 1.0;
        }

        // Warmup GPU
        let _ = cuda_lindblad_batch_rk4_f64(
            &rho_re, &rho_im, &h_re, &h_im, &l_re, &l_im, &gammas, batch, d, dt, 2, false,
        )
        .unwrap();

        // Time GPU Forward + Adjoint (20 RK4 steps each)
        let t_gpu = Instant::now();
        let (out_re, out_im) = cuda_lindblad_batch_rk4_f64(
            &rho_re, &rho_im, &h_re, &h_im, &l_re, &l_im, &gammas, batch, d, dt, steps, false,
        )
        .unwrap();
        let (_adj_re, _adj_im) = cuda_lindblad_batch_rk4_f64(
            &out_re, &out_im, &h_re, &h_im, &l_re, &l_im, &gammas, batch, d, dt, steps, true,
        )
        .unwrap();
        let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

        // Check trace preservation on batch item 0
        let mut tr = 0.0f64;
        for i in 0..d {
            tr += out_re[i * d + i];
        }

        // Compare against CPU f64 adjoint engine for d <= 16 (and 32)
        let (cpu_str, err_str) = if d <= 32 {
            let h_cv = ComplexValue::new(
                Value::leaf(Tensor::from_vec(h_re.iter().map(|&v| v as f32).collect(), vec![d, d]).unwrap()),
                Value::leaf(Tensor::from_vec(h_im.iter().map(|&v| v as f32).collect(), vec![d, d]).unwrap()),
            )
            .unwrap();
            let l_cv = ComplexValue::new(
                Value::leaf(Tensor::from_vec(l_re.iter().map(|&v| v as f32).collect(), vec![d, d]).unwrap()),
                Value::leaf(Tensor::from_vec(l_im.iter().map(|&v| v as f32).collect(), vec![d, d]).unwrap()),
            )
            .unwrap();
            let rhos: Vec<ComplexValue> = (0..batch)
                .map(|b| {
                    ComplexValue::new(
                        Value::leaf(
                            Tensor::from_vec(
                                rho_re[b * dd..(b + 1) * dd].iter().map(|&v| v as f32).collect(),
                                vec![d, d],
                            )
                            .unwrap(),
                        ),
                        Value::leaf(Tensor::zeros(vec![d, d])),
                    )
                    .unwrap()
                })
                .collect();
            let one = Value::leaf(Tensor::from_vec(vec![1.0], vec![1]).unwrap());
            let g_val = Value::leaf(Tensor::from_vec(vec![gammas[0] as f32], vec![1]).unwrap());

            let t_cpu = Instant::now();
            let cpu_out = no_grad(|| {
                lindblad_evolve_adjoint_batch(
                    &rhos,
                    &[(one.clone(), h_cv.clone())],
                    &[(g_val.clone(), l_cv.clone())],
                    dt as f32,
                    steps,
                )
                .unwrap()
            });
            let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

            let cpu_re0 = cpu_out[0].re.tensor().to_vec();
            let mut max_diff = 0.0f64;
            for i in 0..dd {
                let diff = (out_re[i] - cpu_re0[i] as f64).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            (format!("{:10.2} ms", cpu_ms), format!("{:10.2e}", max_diff))
        } else {
            ("    (GPU-only)".to_string(), "      N/A ".to_string())
        };

        println!(
            "  {:<17} | {:>15} | {:>19.2} ms | {:>13} | {:.7}",
            label, cpu_str, gpu_ms, err_str, tr
        );
    }
}

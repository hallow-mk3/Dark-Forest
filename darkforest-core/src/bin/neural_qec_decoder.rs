//! Dark Forest — Differentiable Neural QEC Syndrome Decoder Demo
//!
//! Benchmarks the 3-qubit Repetition Code (`8×8` density matrix) under
//! **correlated adjacent-qubit crosstalk bursts** (`X_0 X_1`, `X_1 X_2`) where
//! the textbook Majority-Vote / Minimum-Weight LUT decoder misclassifies
//! correlated errors into catastrophic logical bit-flips (`X_0 X_1 X_2 = X_L`),
//! while Dark Forest's `NeuralQECDecoder` learns the exact hardware correlation
//! structure end-to-end through the CPTP QEC density-matrix channel!

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    apply_correlated_qec_noise, decode_majority_vote_3q, encode_repetition_3q,
    pure_state_infidelity, NeuralQECDecoder,
};
use std::time::Instant;

fn main() {
    println!("================================================================================");
    println!("  DARK FOREST: Differentiable Neural QEC Decoder under Correlated Hardware Noise");
    println!("================================================================================\n");

    // Logical test states: |0_L>, |1_L>, |+_L> = (|000> + |111>)/√2 (GHZ)
    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
    let logical_states = [
        encode_repetition_3q(1.0, 0.0, 0.0, 0.0).unwrap(),
        encode_repetition_3q(0.0, 0.0, 1.0, 0.0).unwrap(),
        encode_repetition_3q(inv_s2, 0.0, inv_s2, 0.0).unwrap(),
    ];

    // Training across both independent-dominated AND correlated-burst-dominated regimes!
    // Noise context vector: [p_single, p_pair_01, p_pair_12]
    let train_regimes = [
        (0.08f32, 0.01f32, 0.01f32), // Regime 1: independent single-qubit noise
        (0.02, 0.18, 0.01),          // Regime 2: strong Q0-Q1 correlated crosstalk burst
        (0.02, 0.01, 0.18),          // Regime 3: strong Q1-Q2 correlated crosstalk burst
        (0.02, 0.14, 0.14),          // Regime 4: dual-pair correlated bursts
    ];

    let decoder = NeuralQECDecoder::new(3, 24, 2026).unwrap();
    let params = decoder.parameters();
    let mut opt = AdamW::new(0.08, 0.9, 0.999, 1e-8, 0.0);

    let t0 = Instant::now();
    for epoch in 1..=60 {
        opt.zero_grad(&params);
        let mut total_loss: Option<Value> = None;
        let mut count = 0usize;

        for &(ps, p01, p12) in &train_regimes {
            let ctx = [ps, p01, p12];
            for rho_l in &logical_states {
                let rho_noisy = no_grad(|| apply_correlated_qec_noise(rho_l, ps, p01, p12).unwrap());
                let rho_rec = decoder.decode_channel(&rho_noisy, &ctx).unwrap();
                let infid = pure_state_infidelity(&rho_rec, rho_l).unwrap();
                total_loss = Some(match total_loss {
                    None => infid,
                    Some(acc) => acc.add(&infid).unwrap(),
                });
                count += 1;
            }
        }
        let loss = total_loss.unwrap().scale(1.0 / (count as f32)).unwrap();
        let mean_fid = 1.0 - loss.tensor().get(0);
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch == 30 || epoch == 60 {
            println!("  Train epoch {:2} | mean logical fidelity across all regimes = {:.4}", epoch, mean_fid);
        }
    }
    println!(
        "  Neural QEC Decoder trained in {:.1} ms\n",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    // Compare on UNSEEN correlated hardware noise regimes
    let test_regimes = [
        ("Independent-dominated (ps=0.07, p01=0.01, p12=0.01)", 0.07f32, 0.01f32, 0.01f32),
        ("Q0-Q1 Crosstalk Burst (ps=0.02, p01=0.20, p12=0.01)", 0.02, 0.20, 0.01),
        ("Q1-Q2 Crosstalk Burst (ps=0.02, p01=0.01, p12=0.20)", 0.02, 0.01, 0.20),
        ("Dual-Pair Bursts      (ps=0.02, p01=0.15, p12=0.15)", 0.02, 0.15, 0.15),
    ];

    println!("  Hardware Noise Regime                               | Uncorrected | LUT QEC | Neural QEC");
    println!("  ----------------------------------------------------+-------------+---------+-----------");
    for &(label, ps, p01, p12) in &test_regimes {
        let ctx = [ps, p01, p12];
        let (raw_f, lut_f, nn_f) = no_grad(|| {
            let mut s_raw = 0.0f32;
            let mut s_lut = 0.0f32;
            let mut s_nn = 0.0f32;
            for rho_l in &logical_states {
                let rho_noisy = apply_correlated_qec_noise(rho_l, ps, p01, p12).unwrap();
                let rho_lut = decode_majority_vote_3q(&rho_noisy).unwrap();
                let rho_nn = decoder.decode_channel(&rho_noisy, &ctx).unwrap();
                s_raw += rho_noisy.expectation(rho_l).unwrap().tensor().get(0);
                s_lut += rho_lut.expectation(rho_l).unwrap().tensor().get(0);
                s_nn += rho_nn.expectation(rho_l).unwrap().tensor().get(0);
            }
            let n = logical_states.len() as f32;
            (s_raw / n, s_lut / n, s_nn / n)
        });
        println!(
            "  {:51} | {:11.4} | {:7.4} | {:10.4}",
            label, raw_f, lut_f, nn_f
        );
    }
}

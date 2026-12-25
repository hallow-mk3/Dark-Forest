//! Dark Forest — Zero-Shot 2-Qubit Neural Entangling Gate Compiler Demo
//!
//! Trains a single `Neural2QGateCompiler` MLP end-to-end through Dark Forest's
//! 8×8 (`Q0 ⊗ Q1 ⊗ Spectator-TLS`) Rayon-parallel `f64` driven adjoint over all
//! 16 two-qubit Pauli basis operators (exact 2Q Haar-averaged gate fidelity),
//! then benchmarks zero-shot microsecond `CZ` gate compilation on **UNSEEN**
//! residual ZZ crosstalk + drifting spectator TLS defects.

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    gate_cz, gate_process_infidelity_2q, lindblad_evolve_driven_adjoint_batch, partial_trace_env,
    pauli_basis_2q, pauli_string, state_zero, ComplexValue, Neural2QGateCompiler,
};
use darkforest_core::Tensor;
use std::time::Instant;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

fn main() {
    println!("=================================================================================");
    println!("  DARK FOREST: Zero-Shot 2-Qubit Neural Entangling Gate Compiler (8x8 + TLS)");
    println!("=================================================================================\n");

    let zii = pauli_string("ZII").unwrap();
    let izi = pauli_string("IZI").unwrap();
    let iiz = pauli_string("IIZ").unwrap();
    let zzi = pauli_string("ZZI").unwrap();
    let xy_q01 = pauli_string("XXI")
        .unwrap()
        .add(&pauli_string("YYI").unwrap())
        .unwrap()
        .scale_real(0.5)
        .unwrap();
    let tls_swap = pauli_string("IXX")
        .unwrap()
        .add(&pauli_string("IYY").unwrap())
        .unwrap()
        .scale_real(0.5)
        .unwrap();
    let sm_q0 = pauli_string("-II").unwrap();
    let sm_q1 = pauli_string("I-I").unwrap();
    let sm_tls = pauli_string("II-").unwrap();

    let basis_se: Vec<ComplexValue> = pauli_basis_2q()
        .into_iter()
        .map(|p| p.kron(&state_zero()).unwrap())
        .collect();
    let target_u = gate_cz();

    let (w0, w1, gamma_q, gamma_tls) = (0.30f32, -0.25f32, 0.01f32, 0.08f32);
    let slices = 8usize;
    let dt = 0.14f32;

    // 2x2 training grid over drifting residual ZZ crosstalk and spectator TLS coupling
    let train_grid = [
        (0.05f32, 0.20f32, 0.30f32),
        (0.25, 0.20, 0.30),
        (0.05, 0.20, 0.55),
        (0.25, 0.20, 0.55),
    ];

    let compiler = Neural2QGateCompiler::new(24, slices, 5.0, 77).unwrap();
    let params = compiler.parameters();
    let mut opt = AdamW::new(0.035, 0.9, 0.999, 1e-8, 0.0);

    let t_train = Instant::now();
    for epoch in 1..=55 {
        opt.zero_grad(&params);
        let mut total_loss: Option<Value> = None;
        for &(j_zz, w_tls, g_tls) in &train_grid {
            let (p_zz, p_xy, p_z0, p_z1) = compiler
                .compile_cz(
                    j_zz,
                    w_tls,
                    g_tls,
                    zzi.clone(),
                    xy_q01.clone(),
                    zii.clone(),
                    izi.clone(),
                )
                .unwrap();
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &basis_se,
                &[
                    (scalar(w0), zii.clone()),
                    (scalar(w1), izi.clone()),
                    (scalar(j_zz), zzi.clone()),
                    (scalar(w_tls), iiz.clone()),
                    (scalar(g_tls), tls_swap.clone()),
                ],
                &[p_zz, p_xy, p_z0, p_z1],
                &[
                    (scalar(gamma_q), sm_q0.clone()),
                    (scalar(gamma_q), sm_q1.clone()),
                    (scalar(gamma_tls), sm_tls.clone()),
                ],
                dt,
                slices,
                1,
            )
            .unwrap();
            let evolved_2q: Vec<ComplexValue> = evolved_se
                .iter()
                .map(|r| partial_trace_env(r, 4, 2).unwrap())
                .collect();
            let infid = gate_process_infidelity_2q(&evolved_2q, &target_u).unwrap();
            total_loss = Some(match total_loss {
                None => infid,
                Some(acc) => acc.add(&infid).unwrap(),
            });
        }
        let loss = total_loss
            .unwrap()
            .scale(1.0 / (train_grid.len() as f32))
            .unwrap();
        let mean_fid = 1.0 - loss.tensor().get(0);
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch == 25 || epoch == 55 {
            println!("  Train epoch {:2} | mean 2Q CZ exact Haar F_avg = {:.4}", epoch, mean_fid);
        }
    }
    let ckpt_kb = (compiler.to_json().unwrap().len() as f64) / 1024.0;
    println!(
        "  2Q Neural Compiler trained in {:.2} s | checkpoint size: {:.1} KB\n",
        t_train.elapsed().as_secs_f64(),
        ckpt_kb
    );

    let unseen = [
        (0.15f32, 0.20f32, 0.42f32),
        (0.10, 0.20, 0.48),
        (0.22, 0.20, 0.36),
    ];
    println!("  Zero-Shot 2-Qubit CZ Compilation on UNSEEN Crosstalk + Spectator TLS:");
    for &(j_zz, w_tls, g_tls) in &unseen {
        let t0 = Instant::now();
        let (p_zz, p_xy, p_z0, p_z1) = no_grad(|| {
            compiler
                .compile_cz(
                    j_zz,
                    w_tls,
                    g_tls,
                    zzi.clone(),
                    xy_q01.clone(),
                    zii.clone(),
                    izi.clone(),
                )
                .unwrap()
        });
        let us = t0.elapsed().as_secs_f64() * 1e6;

        let fid = no_grad(|| {
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &basis_se,
                &[
                    (scalar(w0), zii.clone()),
                    (scalar(w1), izi.clone()),
                    (scalar(j_zz), zzi.clone()),
                    (scalar(w_tls), iiz.clone()),
                    (scalar(g_tls), tls_swap.clone()),
                ],
                &[p_zz, p_xy, p_z0, p_z1],
                &[
                    (scalar(gamma_q), sm_q0.clone()),
                    (scalar(gamma_q), sm_q1.clone()),
                    (scalar(gamma_tls), sm_tls.clone()),
                ],
                dt,
                slices,
                1,
            )
            .unwrap();
            let evolved_2q: Vec<ComplexValue> = evolved_se
                .iter()
                .map(|r| partial_trace_env(r, 4, 2).unwrap())
                .collect();
            1.0 - gate_process_infidelity_2q(&evolved_2q, &target_u)
                .unwrap()
                .tensor()
                .get(0)
        });
        println!(
            "    Unseen (J_ZZ={j_zz:.2}, g_TLS={g_tls:.2}) -> 2Q Haar F_avg = {:.4} | compiled in {:5.1} µs",
            fid, us
        );
    }
}

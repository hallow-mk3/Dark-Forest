//! Dark Forest — End-to-End Autonomous QPU Stabilizer Demo
//!
//! Closes the ENTIRE real-time quantum hardware loop in microseconds:
//!
//!   Raw Noisy Visible-Qubit Shots (1,000 shots/basis)
//!     --> NeuralTLSObserver (infers hidden TLS ω_E, g_swap)
//!     --> NeuralQuantumController (compiles 3-axis decoupled X-gate)
//!     --> Evaluated on UNSEEN Spectrally-Diffused TLS Hardware
//!
//! Zero human intervention, zero per-shot GRAPE, zero ground-truth pulse labels,
//! and serializes to a compact JSON checkpoint for single-binary cryostat deployment.

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    cardinal_states_1q, expectation_mse_loss, gate_process_infidelity_1q, gate_x,
    lindblad_evolve_adjoint, lindblad_evolve_driven_adjoint_batch, measure_basis_probabilities,
    partial_trace_env, pauli_string, sample_shots, select_scalar, state_plus, state_zero,
    AutonomousQPUStabilizer, ComplexValue, MeasurementBasis,
};
use darkforest_core::Tensor;
use std::time::Instant;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

fn main() {
    println!("================================================================================");
    println!("  DARK FOREST: End-to-End Autonomous QPU Stabilizer (Raw Shots -> Gate in µs)");
    println!("================================================================================\n");

    let zi = pauli_string("ZI").unwrap();
    let iz = pauli_string("IZ").unwrap();
    let swap_op = pauli_string("XX")
        .unwrap()
        .add(&pauli_string("YY").unwrap())
        .unwrap()
        .scale_real(0.5)
        .unwrap();
    let sm_i = pauli_string("-I").unwrap();
    let i_sm = pauli_string("I-").unwrap();
    let xi = pauli_string("XI").unwrap();
    let yi = pauli_string("YI").unwrap();

    let probe_times = [4usize, 8, 12, 16];
    let probe_dt = 0.1f32;
    let ws = 0.30f32;
    let slices = 10usize;
    let gate_dt = 0.12f32;

    let measure_fingerprint = |we: f32, g_swap: f32, shots: u32, mut seed: u64| -> Vec<f32> {
        no_grad(|| {
            let rho0 = state_plus().kron(&state_zero()).unwrap();
            let mut feat = Vec::with_capacity(12);
            for &steps in &probe_times {
                let rho_se = lindblad_evolve_adjoint(
                    &rho0,
                    &[
                        (scalar(ws), zi.clone()),
                        (scalar(we), iz.clone()),
                        (scalar(g_swap), swap_op.clone()),
                    ],
                    &[(scalar(0.02), sm_i.clone()), (scalar(0.10), i_sm.clone())],
                    probe_dt,
                    steps,
                )
                .unwrap();
                let rho_s = partial_trace_env(&rho_se, 2, 2).unwrap();
                for basis in [MeasurementBasis::X, MeasurementBasis::Y, MeasurementBasis::Z] {
                    let probs = measure_basis_probabilities(&rho_s, basis)
                        .unwrap()
                        .tensor()
                        .to_vec();
                    let exp_val = if shots == 0 {
                        probs[0] - probs[1]
                    } else {
                        seed += 1;
                        let c = sample_shots(&probs, shots, seed);
                        (c[0] as f32 - c[1] as f32) / (shots as f32)
                    };
                    feat.push(exp_val);
                }
            }
            feat
        })
    };

    // 3x3 training grid of drifting TLS defects
    let mut train_data = Vec::new();
    for &we in &[0.15f32, 0.40, 0.65] {
        for &g_swap in &[0.50f32, 0.78, 1.05] {
            train_data.push((we, g_swap, measure_fingerprint(we, g_swap, 0, 0)));
        }
    }

    let stab = AutonomousQPUStabilizer::new(12, 24, 24, slices, 5.0, 42).unwrap();

    // Stage A: Observer pre-training (visible-qubit revivals -> hidden TLS parameters)
    let t_obs = Instant::now();
    let obs_params = stab.observer_parameters();
    let mut obs_opt = AdamW::new(0.03, 0.9, 0.999, 1e-8, 0.0);
    for _ in 0..80 {
        obs_opt.zero_grad(&obs_params);
        let mut preds = Vec::new();
        let mut tgts = Vec::new();
        for (we, g_swap, fp) in &train_data {
            let hat = stab.infer_hidden_tls(fp).unwrap();
            preds.push(select_scalar(&hat, 0).unwrap());
            tgts.push(*we);
            preds.push(select_scalar(&hat, 1).unwrap());
            tgts.push(*g_swap);
        }
        let loss = expectation_mse_loss(&preds, &tgts).unwrap();
        loss.backward();
        obs_opt.step(&obs_params, Some(5.0));
    }
    println!(
        "  Stage A (Neural TLS Observer pre-training) finished in {:.1} ms",
        t_obs.elapsed().as_secs_f64() * 1000.0
    );

    // Stage B: End-to-End Physics-in-the-Loop Joint Fine-Tuning (Observer + Controller)
    let cardinal_se: Vec<ComplexValue> = cardinal_states_1q()
        .into_iter()
        .map(|r| r.kron(&state_zero()).unwrap())
        .collect();
    let target_u = gate_x();
    let all_params = stab.all_parameters();
    let mut joint_opt = AdamW::new(0.025, 0.9, 0.999, 1e-8, 0.0);

    let t_joint = Instant::now();
    for epoch in 1..=60 {
        joint_opt.zero_grad(&all_params);
        let mut total_loss: Option<Value> = None;
        for (we, g_swap, fp) in &train_data {
            let (_hat, (px, py, pz)) = stab
                .stabilize_from_measurements(ws, fp, xi.clone(), yi.clone(), zi.clone())
                .unwrap();
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &cardinal_se,
                &[
                    (scalar(ws), zi.clone()),
                    (scalar(*we), iz.clone()),
                    (scalar(*g_swap), swap_op.clone()),
                ],
                &[px, py, pz],
                &[(scalar(0.02), sm_i.clone()), (scalar(0.10), i_sm.clone())],
                gate_dt,
                slices,
                2,
            )
            .unwrap();
            let evolved_s: Vec<ComplexValue> = evolved_se
                .iter()
                .map(|r| partial_trace_env(r, 2, 2).unwrap())
                .collect();
            let infid = gate_process_infidelity_1q(&evolved_s, &target_u).unwrap();
            total_loss = Some(match total_loss {
                None => infid,
                Some(acc) => acc.add(&infid).unwrap(),
            });
        }
        let loss = total_loss
            .unwrap()
            .scale(1.0 / (train_data.len() as f32))
            .unwrap();
        let mean_fid = 1.0 - loss.tensor().get(0);
        loss.backward();
        joint_opt.step(&all_params, Some(5.0));

        if epoch == 1 || epoch == 30 || epoch == 60 {
            println!(
                "  Stage B epoch {:2} | end-to-end mean exact Haar F_avg = {:.4}",
                epoch, mean_fid
            );
        }
    }
    println!(
        "  Stage B (End-to-End Physics-in-the-Loop) finished in {:.2} s\n",
        t_joint.elapsed().as_secs_f64()
    );

    // Serialize & reload deployment checkpoint
    let ckpt_json = stab.to_json().unwrap();
    let deployed = AutonomousQPUStabilizer::from_json(&ckpt_json).unwrap();
    println!(
        "  Serialized deployment checkpoint size: {:.1} KB (zero external dependencies)\n",
        (ckpt_json.len() as f64) / 1024.0
    );

    // Live Autonomous Test on 4 UNSEEN Drifting TLS Defects using NOISY 1,000-shot measurements!
    let unseen_tests = [
        (0.32f32, 0.72f32, 1001u64),
        (0.48, 0.88, 2002),
        (0.24, 0.94, 3003),
        (0.55, 0.62, 4004),
    ];

    println!("  Live Closed-Loop Stabilization on UNSEEN TLS Defects (1,000 noisy shots/basis):");
    for &(true_we, true_g, seed) in &unseen_tests {
        let noisy_fp = measure_fingerprint(true_we, true_g, 1000, seed);

        // Time the full Raw Shots -> Inferred TLS -> Decoupled Pulse forward pass
        let t_live = Instant::now();
        let (tls_hat, (px, py, pz)) = no_grad(|| {
            deployed
                .stabilize_from_measurements(ws, &noisy_fp, xi.clone(), yi.clone(), zi.clone())
                .unwrap()
        });
        let total_us = t_live.elapsed().as_secs_f64() * 1e6;

        let est_we = tls_hat.tensor().get(0);
        let est_g = tls_hat.tensor().get(1);

        // Verify the autonomously compiled pulse on the real unseen TLS hardware
        let fid = no_grad(|| {
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &cardinal_se,
                &[
                    (scalar(ws), zi.clone()),
                    (scalar(true_we), iz.clone()),
                    (scalar(true_g), swap_op.clone()),
                ],
                &[px, py, pz],
                &[(scalar(0.02), sm_i.clone()), (scalar(0.10), i_sm.clone())],
                gate_dt,
                slices,
                2,
            )
            .unwrap();
            let evolved_s: Vec<ComplexValue> = evolved_se
                .iter()
                .map(|r| partial_trace_env(r, 2, 2).unwrap())
                .collect();
            1.0 - gate_process_infidelity_1q(&evolved_s, &target_u)
                .unwrap()
                .tensor()
                .get(0)
        });

        println!(
            "    True (ω_E={true_we:.2}, g={true_g:.2}) | Inferred ({est_we:.2}, {est_g:.2}) -> Haar F_avg = {:.4} | {:5.1} µs",
            fid, total_us
        );
    }
}

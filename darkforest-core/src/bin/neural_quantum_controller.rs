//! Dark Forest — Hybrid AI × Quantum Physics Flagship Demo
//!
//! 1. **Zero-Shot Neural Quantum Controller (Amortized Non-Markovian Pulse Compiler)**:
//!    Trains a Rust neural network *end-to-end through Dark Forest's f64 Heisenberg-picture
//!    adjoint Lindblad solver* with ZERO supervised pulse labels—purely from exact
//!    Bowdrey Haar-averaged gate fidelity (`1 - F_avg`).
//!    Once trained, when a hidden TLS defect spectrally diffuses to unseen `(ω_E, g_swap)`,
//!    the neural network compiles a full-process decoupled X-gate in **< 0.1 ms**
//!    (thousands of times faster than re-running GRAPE!).
//!
//! 2. **Physics-Constrained Neural Lindbladian (`NeuralQuantumPhysics`)**:
//!    Discovers unknown nonlinear AC Stark shifts `ω_z(u)` and drive-induced dephasing
//!    `γ_φ(u)` purely from quantum measurements while strictly preserving `ρ = ρ†`,
//!    complete positivity, and `Tr(ρ) = 1`.

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    cardinal_states_1q, expectation_mse_loss, gate_process_infidelity_1q, gate_x,
    lindblad_evolve_adjoint, lindblad_evolve_driven_adjoint_batch, partial_trace_env, pauli_string,
    pauli_x, pauli_y, pauli_z, state_plus, state_zero, ComplexValue, NeuralQuantumController,
    NeuralQuantumPhysics,
};
use darkforest_core::Tensor;
use std::time::Instant;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

fn run_zero_shot_neural_quantum_controller() {
    println!("=============================================================================");
    println!("  1. ZERO-SHOT NEURAL QUANTUM CONTROLLER (Self-Supervised Physics-in-the-Loop)");
    println!("=============================================================================");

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

    let cardinal_se: Vec<ComplexValue> = cardinal_states_1q()
        .into_iter()
        .map(|r| r.kron(&state_zero()).unwrap())
        .collect();
    let target_u = gate_x();
    let slices = 10usize;
    let dt = 0.12f32;

    // 3x3 training grid over spectrally diffusing TLS defects (ω_S, ω_E, g_swap)
    // Ensures the MLP learns one smooth control manifold across the entire (ω_E, g_swap) plane
    let mut train_configs = Vec::new();
    for &we in &[0.15f32, 0.40, 0.65] {
        for &g_swap in &[0.50f32, 0.78, 1.05] {
            train_configs.push((0.30f32, we, g_swap));
        }
    }

    let controller = NeuralQuantumController::new(3, 24, slices, 5.0, 42).unwrap();
    let params = controller.parameters();
    let mut opt = AdamW::new(0.03, 0.9, 0.999, 1e-8, 0.0);

    let t_train = Instant::now();
    for epoch in 1..=65 {
        opt.zero_grad(&params);
        let mut total_loss: Option<Value> = None;
        for &(ws, we, g_swap) in &train_configs {
            let (px, py, pz) = controller
                .predict_pulses(&[ws, we, g_swap], xi.clone(), yi.clone(), zi.clone())
                .unwrap();
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &cardinal_se,
                &[
                    (scalar(ws), zi.clone()),
                    (scalar(we), iz.clone()),
                    (scalar(g_swap), swap_op.clone()),
                ],
                &[px, py, pz],
                &[(scalar(0.02), sm_i.clone()), (scalar(0.10), i_sm.clone())],
                dt,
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
            .scale(1.0 / (train_configs.len() as f32))
            .unwrap();
        let mean_fid = 1.0 - loss.tensor().get(0);
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch == 30 || epoch == 65 {
            println!("  train epoch {:2} | mean exact Haar F_avg = {:.4}", epoch, mean_fid);
        }
    }
    println!(
        "  Physics-in-the-loop training finished in {:.2} s (ZERO supervised pulse labels!)\n",
        t_train.elapsed().as_secs_f64()
    );

    // Zero-shot test on UNSEEN drifting TLS defects!
    let unseen_configs = [
        (0.30f32, 0.35f32, 0.75f32),
        (0.30, 0.50, 0.90),
        (0.30, 0.25, 0.95),
        (0.30, 0.45, 0.65),
    ];

    println!("  Zero-Shot Inference on UNSEEN Spectrally-Diffused TLS Defects:");
    for &(ws, we, g_swap) in &unseen_configs {
        // Time pure neural pulse compilation (no physics simulation needed at runtime!)
        let t_inf = Instant::now();
        let (px, py, pz) = no_grad(|| {
            controller
                .predict_pulses(&[ws, we, g_swap], xi.clone(), yi.clone(), zi.clone())
                .unwrap()
        });
        let compile_us = t_inf.elapsed().as_secs_f64() * 1e6;

        // Verify the compiled pulse on the true unseen TLS hardware
        let fid = no_grad(|| {
            let evolved_se = lindblad_evolve_driven_adjoint_batch(
                &cardinal_se,
                &[
                    (scalar(ws), zi.clone()),
                    (scalar(we), iz.clone()),
                    (scalar(g_swap), swap_op.clone()),
                ],
                &[px, py, pz],
                &[(scalar(0.02), sm_i.clone()), (scalar(0.10), i_sm.clone())],
                dt,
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
            "    Unseen TLS (ω_E={we:.2}, g_swap={g_swap:.2}) -> Haar F_avg = {:.4} | compiled in {:5.1} µs",
            fid, compile_us
        );
    }
    println!();
}

fn run_neural_lindbladian_discovery() {
    println!("=============================================================================");
    println!("  2. PHYSICS-CONSTRAINED NEURAL LINDBLADIAN (Nonlinear AC Stark & Heating)");
    println!("=============================================================================");

    let true_wz = |u: f32| 0.25 + 0.55 * u * u;
    let true_gp = |u: f32| 0.06 + 0.22 * u * u;
    let train_drives = [0.0f32, 0.4, 0.8, 1.2, 1.5];
    let obs = [pauli_x(), pauli_y(), pauli_z()];
    let dt = 0.1f32;
    let steps = 8usize;

    let targets: Vec<Vec<f32>> = no_grad(|| {
        train_drives
            .iter()
            .map(|&u| {
                let rho_t = lindblad_evolve_adjoint(
                    &state_plus(),
                    &[(scalar(true_wz(u)), pauli_z())],
                    &[(scalar(true_gp(u)), pauli_z())],
                    dt,
                    steps,
                )
                .unwrap();
                obs.iter()
                    .map(|o| rho_t.expectation(o).unwrap().tensor().get(0))
                    .collect()
            })
            .collect()
    });

    let model = NeuralQuantumPhysics::new(1, 16, 1, 1, 99).unwrap();
    let params = model.parameters();
    let mut opt = AdamW::new(0.04, 0.9, 0.999, 1e-8, 0.0);

    let t0 = Instant::now();
    for _ in 0..90 {
        opt.zero_grad(&params);
        let mut preds = Vec::new();
        let mut flat_targets = Vec::new();
        for (i, &u) in train_drives.iter().enumerate() {
            let (h_c, rates) = model.predict_generators(&[u]).unwrap();
            let rho_t = lindblad_evolve_adjoint(
                &state_plus(),
                &[(h_c[0].clone(), pauli_z())],
                &[(rates[0].clone(), pauli_z())],
                dt,
                steps,
            )
            .unwrap();
            for (oi, o) in obs.iter().enumerate() {
                preds.push(rho_t.expectation(o).unwrap());
                flat_targets.push(targets[i][oi]);
            }
        }
        let loss = expectation_mse_loss(&preds, &flat_targets).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));
    }
    println!(
        "  Discovered nonlinear drive physics in {:.1} ms (guaranteed CPTP & Tr(ρ)=1):",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    for &u in &[0.2f32, 0.6, 1.0, 1.35] {
        let (pwz, pgp) = no_grad(|| {
            let (h_c, rates) = model.predict_generators(&[u]).unwrap();
            (h_c[0].tensor().get(0), rates[0].tensor().get(0))
        });
        println!(
            "    Unseen drive u={u:.2} | ω_z: pred={pwz:.4} (true {:.4}) | γ_φ: pred={pgp:.4} (true {:.4})",
            true_wz(u),
            true_gp(u)
        );
    }
}

fn main() {
    run_zero_shot_neural_quantum_controller();
    run_neural_lindbladian_discovery();
}

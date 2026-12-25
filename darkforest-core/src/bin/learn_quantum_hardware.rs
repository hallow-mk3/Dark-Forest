//! Dark Forest — Noisy Quantum Hardware Physics Learning Demo
//!
//! Demonstrates learning unknown open-quantum-system parameters directly from
//! time-series Pauli expectation values using Dark Forest's Rust complex/Wirtinger
//! autograd engine and AdamW optimizer:
//!
//! 1. Single-qubit noisy superconducting qubit:
//!    Recovers detuning (ω_z), Rabi drive (ω_x), T1 relaxation (γ_1), and
//!    pure dephasing (γ_φ) from noisy trajectory measurements.
//!
//! 2. Two-qubit ZZ-crosstalk & asymmetric T1 relaxation:
//!    Recovers qubit detunings (ω_0, ω_1), crosstalk coupling (J_ZZ), and
//!    per-qubit relaxation rates (γ_1,0, γ_1,1).

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    driven_lindblad_evolve_rk4, expectation_mse_loss, lindblad_evolve_adjoint,
    lindblad_evolve_rk4, lindblad_trajectory_rk4, measure_basis_probabilities, pauli_string,
    pauli_x, pauli_y, pauli_z, pure_state_infidelity, sample_shots, shot_nll_loss, sigma_minus,
    softplus, state_one, state_plus, state_plus_i, state_zero, ComplexValue, ControlPulse,
    DrivenLindbladModel, LindbladModel, MeasurementBasis, PauliHamiltonian,
    SingleQubitReadoutModel,
};
use darkforest_core::Tensor;
use std::time::Instant;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

fn eval_single_qubit_observables(
    model: &LindbladModel,
    probes: &[ComplexValue],
    obs: &[ComplexValue],
    dt: f32,
    steps: usize,
) -> Vec<Value> {
    let mut preds = Vec::with_capacity(probes.len() * steps * obs.len());
    for rho0 in probes {
        let traj = lindblad_trajectory_rk4(model, rho0, dt, steps).unwrap();
        for rho_t in &traj[1..] {
            for o in obs {
                preds.push(rho_t.expectation(o).unwrap());
            }
        }
    }
    preds
}

fn run_single_qubit_experiment() {
    println!("=== Experiment 1: Single-Qubit Noisy Hardware Tomography ===");
    let true_wz = 0.75f32;
    let true_wx = 0.45f32;
    let true_g1 = 0.18f32;
    let true_gp = 0.12f32;

    let dt = 0.1f32;
    let steps = 10usize;
    let probes = vec![state_one(), state_plus(), state_plus_i()];
    let obs = vec![pauli_x(), pauli_y(), pauli_z()];

    // Generate ground-truth hardware expectations (no autograd needed)
    let targets: Vec<f32> = no_grad(|| {
        let h_true = PauliHamiltonian::new(vec![
            (scalar(true_wz), pauli_z()),
            (scalar(true_wx), pauli_x()),
        ])
        .build()
        .unwrap();
        let true_model = LindbladModel::from_rates(
            h_true,
            vec![
                (scalar(true_g1), sigma_minus()),
                (scalar(true_gp), pauli_z()),
            ],
        );
        eval_single_qubit_observables(&true_model, &probes, &obs, dt, steps)
            .into_iter()
            .map(|v| v.tensor().get(0))
            .collect()
    });

    // Learnable parameters initialized far from ground truth
    let wz = scalar(0.10);
    let wx = scalar(0.10);
    let raw_g1 = scalar(-2.0); // softplus(-2.0) ≈ 0.127
    let raw_gp = scalar(-0.5); // softplus(-0.5) ≈ 0.474
    let params = vec![wz.clone(), wx.clone(), raw_g1.clone(), raw_gp.clone()];
    let mut opt = AdamW::new(0.08, 0.9, 0.999, 1e-8, 0.0);

    let t0 = Instant::now();
    for epoch in 1..=160 {
        opt.zero_grad(&params);
        let h = PauliHamiltonian::new(vec![(wz.clone(), pauli_z()), (wx.clone(), pauli_x())])
            .build()
            .unwrap();
        let model = LindbladModel::from_raw_rates(
            h,
            vec![
                (raw_g1.clone(), sigma_minus()),
                (raw_gp.clone(), pauli_z()),
            ],
        )
        .unwrap();

        let preds = eval_single_qubit_observables(&model, &probes, &obs, dt, steps);
        let loss = expectation_mse_loss(&preds, &targets).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch % 40 == 0 || epoch == 160 {
            let g1 = softplus(&raw_g1).unwrap().tensor().get(0);
            let gp = softplus(&raw_gp).unwrap().tensor().get(0);
            println!(
                "  epoch {:3} | loss = {:.2e} | ω_z={:.4} ω_x={:.4} γ_1={:.4} γ_φ={:.4}",
                epoch,
                loss.tensor().get(0),
                wz.tensor().get(0),
                wx.tensor().get(0),
                g1,
                gp
            );
        }
    }
    let elapsed = t0.elapsed();
    let learned_g1 = softplus(&raw_g1).unwrap().tensor().get(0);
    let learned_gp = softplus(&raw_gp).unwrap().tensor().get(0);
    println!("  Ground truth : ω_z={true_wz:.4} ω_x={true_wx:.4} γ_1={true_g1:.4} γ_φ={true_gp:.4}");
    println!(
        "  Recovered    : ω_z={:.4} ω_x={:.4} γ_1={:.4} γ_φ={:.4} (in {:.1} ms)\n",
        wz.tensor().get(0),
        wx.tensor().get(0),
        learned_g1,
        learned_gp,
        elapsed.as_secs_f64() * 1000.0
    );
}

fn run_two_qubit_crosstalk_experiment() {
    println!("=== Experiment 2: Two-Qubit ZZ-Crosstalk & Asymmetric T1 Learning ===");
    let true_w0 = 0.60f32;
    let true_w1 = -0.45f32;
    let true_jzz = 0.35f32;
    let true_g1_0 = 0.15f32;
    let true_g1_1 = 0.25f32;

    let zi = pauli_string("ZI").unwrap();
    let iz = pauli_string("IZ").unwrap();
    let zz = pauli_string("ZZ").unwrap();
    let sm_i = pauli_string("-I").unwrap();
    let i_sm = pauli_string("I-").unwrap();

    let obs = vec![
        pauli_string("XI").unwrap(),
        pauli_string("YI").unwrap(),
        pauli_string("ZI").unwrap(),
        pauli_string("IX").unwrap(),
        pauli_string("IY").unwrap(),
        pauli_string("IZ").unwrap(),
    ];

    let probes = vec![
        state_plus().kron(&state_one()).unwrap(),
        state_one().kron(&state_plus()).unwrap(),
    ];

    let dt = 0.12f32;
    let steps = 8usize;

    let targets: Vec<f32> = no_grad(|| {
        let h_true = PauliHamiltonian::new(vec![
            (scalar(true_w0), zi.clone()),
            (scalar(true_w1), iz.clone()),
            (scalar(true_jzz), zz.clone()),
        ])
        .build()
        .unwrap();
        let true_model = LindbladModel::from_rates(
            h_true,
            vec![
                (scalar(true_g1_0), sm_i.clone()),
                (scalar(true_g1_1), i_sm.clone()),
            ],
        );
        eval_single_qubit_observables(&true_model, &probes, &obs, dt, steps)
            .into_iter()
            .map(|v| v.tensor().get(0))
            .collect()
    });

    let w0 = scalar(0.05);
    let w1 = scalar(0.05);
    let jzz = scalar(0.0);
    let raw_g0 = scalar(-1.5);
    let raw_g1 = scalar(-1.5);
    let params = vec![
        w0.clone(),
        w1.clone(),
        jzz.clone(),
        raw_g0.clone(),
        raw_g1.clone(),
    ];
    let mut opt = AdamW::new(0.08, 0.9, 0.999, 1e-8, 0.0);

    let t0 = Instant::now();
    for epoch in 1..=140 {
        opt.zero_grad(&params);
        let h = PauliHamiltonian::new(vec![
            (w0.clone(), zi.clone()),
            (w1.clone(), iz.clone()),
            (jzz.clone(), zz.clone()),
        ])
        .build()
        .unwrap();
        let model = LindbladModel::from_raw_rates(
            h,
            vec![
                (raw_g0.clone(), sm_i.clone()),
                (raw_g1.clone(), i_sm.clone()),
            ],
        )
        .unwrap();

        let preds = eval_single_qubit_observables(&model, &probes, &obs, dt, steps);
        let loss = expectation_mse_loss(&preds, &targets).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch % 35 == 0 || epoch == 140 {
            let g0 = softplus(&raw_g0).unwrap().tensor().get(0);
            let g1 = softplus(&raw_g1).unwrap().tensor().get(0);
            println!(
                "  epoch {:3} | loss = {:.2e} | ω_0={:.4} ω_1={:.4} J_ZZ={:.4} γ_1,0={:.4} γ_1,1={:.4}",
                epoch,
                loss.tensor().get(0),
                w0.tensor().get(0),
                w1.tensor().get(0),
                jzz.tensor().get(0),
                g0,
                g1
            );
        }
    }
    let elapsed = t0.elapsed();
    let learned_g0 = softplus(&raw_g0).unwrap().tensor().get(0);
    let learned_g1 = softplus(&raw_g1).unwrap().tensor().get(0);
    println!(
        "  Ground truth : ω_0={true_w0:.4} ω_1={true_w1:.4} J_ZZ={true_jzz:.4} γ_1,0={true_g1_0:.4} γ_1,1={true_g1_1:.4}"
    );
    println!(
        "  Recovered    : ω_0={:.4} ω_1={:.4} J_ZZ={:.4} γ_1,0={:.4} γ_1,1={:.4} (in {:.1} ms)",
        w0.tensor().get(0),
        w1.tensor().get(0),
        jzz.tensor().get(0),
        learned_g0,
        learned_g1,
        elapsed.as_secs_f64() * 1000.0
    );
}

fn run_shot_noise_spam_experiment() {
    println!("\n=== Experiment 3: Joint Hardware + Readout SPAM Learning from Finite Shots (Adjoint) ===");
    let (true_wz, true_g1, true_p10, true_p01) = (0.65f32, 0.22f32, 0.04f32, 0.11f32);
    let shots = 4000u32;
    let time_points = [0usize, 4, 8, 12];
    let dt = 0.1f32;
    let probes = [state_zero(), state_one(), state_plus()];
    let bases = [MeasurementBasis::X, MeasurementBasis::Y, MeasurementBasis::Z];

    let mut dataset: Vec<(usize, usize, MeasurementBasis, Vec<u32>)> = Vec::new();
    let mut seed = 100u64;
    no_grad(|| {
        let true_rm = SingleQubitReadoutModel::from_probs(true_p10, true_p01).unwrap();
        for (pi, rho0) in probes.iter().enumerate() {
            for &steps in &time_points {
                let rho_t = if steps == 0 {
                    rho0.clone()
                } else {
                    lindblad_evolve_adjoint(
                        rho0,
                        &[(scalar(true_wz), pauli_z())],
                        &[(scalar(true_g1), sigma_minus())],
                        dt,
                        steps,
                    )
                    .unwrap()
                };
                for &basis in &bases {
                    let ideal = measure_basis_probabilities(&rho_t, basis).unwrap();
                    let noisy = true_rm.apply(&ideal).unwrap().tensor().to_vec();
                    seed += 1;
                    dataset.push((pi, steps, basis, sample_shots(&noisy, shots, seed)));
                }
            }
        }
    });

    let wz = scalar(0.10);
    let raw_g1 = scalar(-1.5);
    let rm = SingleQubitReadoutModel::from_probs(0.15, 0.20).unwrap();
    let mut params = vec![wz.clone(), raw_g1.clone()];
    params.extend(rm.parameters());
    let mut opt = AdamW::new(0.10, 0.9, 0.999, 1e-8, 0.0);

    let t0 = Instant::now();
    for epoch in 1..=100 {
        opt.zero_grad(&params);
        let g1 = softplus(&raw_g1).unwrap();
        let mut total_loss: Option<Value> = None;
        for (pi, steps, basis, counts) in &dataset {
            let rho_t = if *steps == 0 {
                probes[*pi].clone()
            } else {
                lindblad_evolve_adjoint(
                    &probes[*pi],
                    &[(wz.clone(), pauli_z())],
                    &[(g1.clone(), sigma_minus())],
                    dt,
                    *steps,
                )
                .unwrap()
            };
            let ideal = measure_basis_probabilities(&rho_t, *basis).unwrap();
            let noisy = rm.apply(&ideal).unwrap();
            let nll = shot_nll_loss(&noisy, counts).unwrap();
            total_loss = Some(match total_loss {
                None => nll,
                Some(acc) => acc.add(&nll).unwrap(),
            });
        }
        let loss = total_loss.unwrap().scale(1.0 / (dataset.len() as f32)).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch == 50 || epoch == 100 {
            let lg1 = softplus(&raw_g1).unwrap().tensor().get(0);
            let (p10, p01) = rm.error_rates().unwrap();
            println!(
                "  epoch {:3} | NLL = {:.5} | ω_z={:.4} γ_1={:.4} p(1|0)={:.4} p(0|1)={:.4}",
                epoch,
                loss.tensor().get(0),
                wz.tensor().get(0),
                lg1,
                p10,
                p01
            );
        }
    }
    let elapsed = t0.elapsed();
    let lg1 = softplus(&raw_g1).unwrap().tensor().get(0);
    let (p10, p01) = rm.error_rates().unwrap();
    println!(
        "  Ground truth : ω_z={true_wz:.4} γ_1={true_g1:.4} p(1|0)={true_p10:.4} p(0|1)={true_p01:.4}"
    );
    println!(
        "  Recovered    : ω_z={:.4} γ_1={lg1:.4} p(1|0)={p10:.4} p(0|1)={p01:.4} (in {:.1} ms)",
        wz.tensor().get(0),
        elapsed.as_secs_f64() * 1000.0
    );
}

fn run_noisy_grape_experiment() {
    println!("\n=== Experiment 4: Open-System Noisy GRAPE (|0> -> |1> under T1/T_phi + Detuning) ===");
    let slices = 12usize;
    let dt = 0.1f32;
    let drift = pauli_z().scale_real(0.35).unwrap();
    let ux: Vec<Value> = (0..slices).map(|_| scalar(0.2)).collect();
    let uy: Vec<Value> = (0..slices).map(|_| scalar(0.0)).collect();
    let mut params = Vec::with_capacity(2 * slices);
    params.extend(ux.clone());
    params.extend(uy.clone());
    let mut opt = AdamW::new(0.15, 0.9, 0.999, 1e-8, 0.0);

    let t0 = Instant::now();
    for epoch in 1..=60 {
        opt.zero_grad(&params);
        let px = ControlPulse::new(pauli_x(), ux.clone());
        let py = ControlPulse::new(pauli_y(), uy.clone());
        let model = DrivenLindbladModel::new(
            drift.clone(),
            vec![px.clone(), py.clone()],
            vec![(scalar(0.02), sigma_minus()), (scalar(0.01), pauli_z())],
        );
        let rho_t = driven_lindblad_evolve_rk4(&model, &state_zero(), dt, slices, 1).unwrap();
        let infid = pure_state_infidelity(&rho_t, &state_one()).unwrap();
        let reg = px
            .smoothness_penalty()
            .unwrap()
            .add(&py.smoothness_penalty().unwrap())
            .unwrap()
            .scale(0.01)
            .unwrap();
        let loss = infid.add(&reg).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch == 30 || epoch == 60 {
            println!(
                "  epoch {:3} | fidelity = {:.4} | loss = {:.5}",
                epoch,
                1.0 - infid.tensor().get(0),
                loss.tensor().get(0)
            );
        }
    }
    println!(
        "  Pulse synthesis completed in {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn run_adjoint_speedup_benchmark() {
    println!("\n=== Benchmark: O(1)-Graph Adjoint vs. Unrolled RK4 (2-qubit, 40 steps, fwd+bwd) ===");
    let zi = pauli_string("ZI").unwrap();
    let zz = pauli_string("ZZ").unwrap();
    let sm_i = pauli_string("-I").unwrap();
    let obs = pauli_string("XI").unwrap();
    let rho0 = state_plus().kron(&state_one()).unwrap();
    let dt = 0.05f32;
    let steps = 40usize;
    let iters = 10usize;

    let t_unrolled = Instant::now();
    for _ in 0..iters {
        let w0 = scalar(0.5);
        let jzz = scalar(0.3);
        let g0 = scalar(0.15);
        let h = PauliHamiltonian::new(vec![(w0, zi.clone()), (jzz, zz.clone())])
            .build()
            .unwrap();
        let model = LindbladModel::from_rates(h, vec![(g0, sm_i.clone())]);
        let rho_t = lindblad_evolve_rk4(&model, &rho0, dt, steps).unwrap();
        rho_t.expectation(&obs).unwrap().backward();
    }
    let unrolled_ms = t_unrolled.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    let t_adjoint = Instant::now();
    for _ in 0..iters {
        let w0 = scalar(0.5);
        let jzz = scalar(0.3);
        let g0 = scalar(0.15);
        let rho_t = lindblad_evolve_adjoint(
            &rho0,
            &[(w0, zi.clone()), (jzz, zz.clone())],
            &[(g0, sm_i.clone())],
            dt,
            steps,
        )
        .unwrap();
        rho_t.expectation(&obs).unwrap().backward();
    }
    let adjoint_ms = t_adjoint.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

    println!("  Unrolled RK4 : {:.3} ms / fwd+bwd", unrolled_ms);
    println!("  Adjoint RK4  : {:.3} ms / fwd+bwd ({:.1}x faster)", adjoint_ms, unrolled_ms / adjoint_ms);
}

fn main() {
    run_single_qubit_experiment();
    run_two_qubit_crosstalk_experiment();
    run_shot_noise_spam_experiment();
    run_noisy_grape_experiment();
    run_adjoint_speedup_benchmark();
}

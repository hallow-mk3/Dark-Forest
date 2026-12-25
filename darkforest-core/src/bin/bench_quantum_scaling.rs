//! Dark Forest — Multi-TLS Scaling, Full Process Gate Synthesis under
//! Cryogenic Distortion, and Hardware JSON Shot-Dataset Benchmark.

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::quantum::{
    learn_hardware_physics_from_dataset, lindblad_evolve_adjoint, lindblad_evolve_adjoint_batch,
    measure_basis_probabilities, pauli_string, pauli_z, sample_shots, sigma_minus, state_one,
    state_plus, state_zero, synthesize_non_markovian_gate, ComplexValue, HardwareDataset,
    MeasurementBasis, ShotRecord, SingleQubitReadoutModel,
};
use darkforest_core::Tensor;
use std::collections::HashMap;
use std::time::Instant;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

fn bench_full_process_gates_with_distortion() {
    println!("=== 1. Exact Bowdrey Average Gate Fidelity under Hidden TLS + Cryogenic Distortion ===");
    let (ws, we, g_swap, gs, ge) = (0.40f32, 0.55f32, 1.00f32, 0.03f32, 0.14f32);
    let distortion_r = 0.45f32;
    let slices = 16usize;
    let dt = 0.1f32;

    for gate in ["X", "H", "SX"] {
        let t0 = Instant::now();
        let pulse = synthesize_non_markovian_gate(
            ws,
            we,
            g_swap,
            gs,
            ge,
            gate,
            slices,
            dt,
            distortion_r,
            70,
        )
        .unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "  Gate {:2} | Exact Haar F_avg = {:.4} | distortion r={:.2} | synthesized in {:.1} ms",
            pulse.gate_name, pulse.average_gate_fidelity, pulse.distortion_decay_r, ms
        );
    }
    println!();
}

fn bench_multi_tls_batched_scaling() {
    println!("=== 2. Rayon-Parallel Batched f64 Adjoint Scaling (Batch=6, 20 RK4 steps, fwd+bwd) ===");
    let specs: [(&str, &str, &str, &str, &str); 3] = [
        ("2-body (4x4:  Qubit + 1 TLS)", "ZI", "XX", "I-", "XI"),
        ("3-body (8x8:  Qubit + 2 TLS)", "ZII", "XXI", "II-", "XII"),
        ("4-body (16x16: 2 Qubits + 2 TLS)", "ZIII", "XXII", "III-", "XIII"),
    ];

    for (label, h1_s, h2_s, jump_s, obs_s) in specs {
        let h1 = pauli_string(h1_s).unwrap();
        let h2 = pauli_string(h2_s).unwrap();
        let jump = pauli_string(jump_s).unwrap();
        let obs = pauli_string(obs_s).unwrap();

        let n_bodies = h1_s.len();
        let mut rho_base = state_plus();
        for _ in 1..n_bodies {
            rho_base = rho_base.kron(&state_zero()).unwrap();
        }
        let batch: Vec<ComplexValue> = (0..6).map(|_| rho_base.clone()).collect();

        // Warmup
        {
            let out = lindblad_evolve_adjoint_batch(
                &batch,
                &[(scalar(0.4), h1.clone()), (scalar(0.8), h2.clone())],
                &[(scalar(0.1), jump.clone())],
                0.05,
                20,
            )
            .unwrap();
            let mut loss = out[0].expectation(&obs).unwrap();
            for r in &out[1..] {
                loss = loss.add(&r.expectation(&obs).unwrap()).unwrap();
            }
            loss.backward();
        }

        let iters = if n_bodies <= 3 { 5 } else { 2 };
        let t0 = Instant::now();
        for _ in 0..iters {
            let out = lindblad_evolve_adjoint_batch(
                &batch,
                &[(scalar(0.4), h1.clone()), (scalar(0.8), h2.clone())],
                &[(scalar(0.1), jump.clone())],
                0.05,
                20,
            )
            .unwrap();
            let mut loss = out[0].expectation(&obs).unwrap();
            for r in &out[1..] {
                loss = loss.add(&r.expectation(&obs).unwrap()).unwrap();
            }
            loss.backward();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        println!("  {:34} : {:7.2} ms / batched fwd+bwd", label, ms);
    }
    println!();
}

fn bench_hardware_json_roundtrip() {
    println!("=== 3. Qiskit/IBM-Compatible JSON Shot-Dataset Ingestion & Calibration ===");
    let (true_wz, true_g1, true_p10, true_p01) = (0.58f32, 0.19f32, 0.03f32, 0.09f32);
    let dt = 0.1f32;
    let shots = 4000u32;

    let mut records = Vec::new();
    let mut seed = 777u64;
    no_grad(|| {
        let rm = SingleQubitReadoutModel::from_probs(true_p10, true_p01).unwrap();
        let probes = [("0", state_zero()), ("1", state_one()), ("+", state_plus())];
        let bases = [
            ("X", MeasurementBasis::X),
            ("Y", MeasurementBasis::Y),
            ("Z", MeasurementBasis::Z),
        ];
        for (s_name, rho0) in &probes {
            for steps in [0usize, 5, 10] {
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
                for (b_name, basis) in &bases {
                    let ideal = measure_basis_probabilities(&rho_t, *basis).unwrap();
                    let noisy = rm.apply(&ideal).unwrap().tensor().to_vec();
                    seed += 1;
                    let c = sample_shots(&noisy, shots, seed);
                    let mut map = HashMap::new();
                    map.insert("0".to_string(), c[0]);
                    map.insert("1".to_string(), c[1]);
                    records.push(ShotRecord {
                        initial_state: (*s_name).to_string(),
                        basis: (*b_name).to_string(),
                        time_steps: steps,
                        counts: map,
                    });
                }
            }
        }
    });

    let dataset = HardwareDataset {
        backend_name: "ibm_simulated_transmon_q0".to_string(),
        dt,
        records,
    };
    let json_in = serde_json::to_string(&dataset).unwrap();
    let parsed: HardwareDataset = serde_json::from_str(&json_in).unwrap();

    let t0 = Instant::now();
    let report = learn_hardware_physics_from_dataset(&parsed, 90).unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "  Ground truth : ω_z={true_wz:.4} γ_1={true_g1:.4} p(1|0)={true_p10:.4} p(0|1)={true_p01:.4}"
    );
    println!(
        "  JSON Report  : ω_z={:.4} γ_1={:.4} p(1|0)={:.4} p(0|1)={:.4} (in {:.1} ms)",
        report.omega_z, report.gamma_1, report.readout_p10, report.readout_p01, ms
    );
}

fn main() {
    bench_full_process_gates_with_distortion();
    bench_multi_tls_batched_scaling();
    bench_hardware_json_roundtrip();
}

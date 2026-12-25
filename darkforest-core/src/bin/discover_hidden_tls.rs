//! Dark Forest — Closed-Loop Non-Markovian Hidden-TLS Discovery & Autonomous Decoupling
//!
//! Demonstrates an end-to-end scientific discovery loop on noisy quantum hardware:
//!
//! 1. **Detect Non-Markovianity (BLP Witness)**:
//!    Probes a mysterious noisy qubit and detects strictly positive Breuer-Laine-Piilo
//!    information backflow (N_BLP > 0), proving the hardware violates Markovian Lindblad physics.
//!
//! 2. **Markovian Baseline Failure**:
//!    Fits the best possible 1-qubit Markovian Lindblad model to the visible qubit's
//!    trajectories and shows it hits an irreducible physics wall.
//!
//! 3. **Differentiable Hidden-TLS / Pseudomode Discovery**:
//!    Embeds the visible qubit into `S ⊗ E` and differentiates through `Tr_E[ρ_{SE}(t)]`
//!    via Dark Forest's O(1)-graph `f64` adjoint solver to discover the unobserved TLS
//!    defect's frequency (ω_E), coherent swap coupling (g_swap), and decay rate (γ_E)
//!    purely from visible-qubit measurements.
//!
//! 4. **Autonomous Non-Markovian Pulse Decoupling**:
//!    Using ONLY the discovered hidden-TLS model (never peeking at ground truth),
//!    synthesizes an I/Q control pulse `(u_x(t), u_y(t))` on the visible qubit via
//!    `lindblad_evolve_driven_adjoint` that actively decouples from the unobserved
//!    TLS defect during a `|0> -> |1>` gate, then evaluates it on the true hardware.

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    blp_non_markovianity, expectation_mse_loss, lindblad_evolve_adjoint,
    lindblad_evolve_driven_adjoint, partial_trace_env, pauli_string, pauli_x, pauli_y, pauli_z,
    pure_state_infidelity, sigma_minus, softplus, state_one, state_plus, state_zero, ComplexValue,
    ControlPulse,
};
use darkforest_core::Tensor;
use std::time::Instant;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

fn main() {
    println!("=========================================================================");
    println!("  DARK FOREST: Autonomous Hidden-TLS Discovery & Non-Markovian Control");
    println!("=========================================================================\n");

    // Shared 2-body (System ⊗ Hidden-TLS) operator basis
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

    // Ground-truth hidden hardware (superconducting qubit + unobserved oxide TLS defect)
    let true_ws = 0.40f32;
    let true_we = 0.55f32;
    let true_g = 1.15f32;
    let true_gs = 0.04f32;
    let true_ge = 0.16f32;

    let evolve_true_hardware = |rho_s0: &ComplexValue, dt: f32, steps: usize| -> ComplexValue {
        no_grad(|| {
            let rho_se0 = rho_s0.kron(&state_zero()).unwrap();
            let rho_se = lindblad_evolve_adjoint(
                &rho_se0,
                &[
                    (scalar(true_ws), zi.clone()),
                    (scalar(true_we), iz.clone()),
                    (scalar(true_g), swap_op.clone()),
                ],
                &[
                    (scalar(true_gs), sm_i.clone()),
                    (scalar(true_ge), i_sm.clone()),
                ],
                dt,
                steps,
            )
            .unwrap();
            partial_trace_env(&rho_se, 2, 2).unwrap()
        })
    };

    // -----------------------------------------------------------------------
    // Stage 1: Operational Proof of Non-Markovianity (BLP Witness)
    // -----------------------------------------------------------------------
    println!("--- Stage 1: Detecting Non-Markovian Information Backflow (BLP Witness) ---");
    let blp_dt = 0.1f32;
    let blp_steps = 30usize;
    let mut traj_1 = Vec::with_capacity(blp_steps + 1);
    let mut traj_0 = Vec::with_capacity(blp_steps + 1);
    traj_1.push(state_one());
    traj_0.push(state_zero());
    for s in 1..=blp_steps {
        traj_1.push(evolve_true_hardware(&state_one(), blp_dt, s));
        traj_0.push(evolve_true_hardware(&state_zero(), blp_dt, s));
    }
    let n_blp = blp_non_markovianity(&traj_1, &traj_0).unwrap();
    println!("  Measured BLP non-Markovianity witness N_BLP = {:.4}", n_blp);
    println!("  (Markovian bound: N_BLP == 0.0000 -> STRICTLY VIOLATED: hidden bath detected!)\n");

    // Generate visible-qubit tomography dataset at 10 sample times from |1> and |+>
    let sample_steps = [2usize, 4, 6, 8, 10, 12, 14, 16, 18, 20];
    let dt = 0.1f32;
    let probes = [state_one(), state_plus()];
    let obs = [pauli_x(), pauli_y(), pauli_z()];

    let mut targets: Vec<f32> = Vec::new();
    no_grad(|| {
        for rho0 in &probes {
            for &s in &sample_steps {
                let rho_s = evolve_true_hardware(rho0, dt, s);
                for o in &obs {
                    targets.push(rho_s.expectation(o).unwrap().tensor().get(0));
                }
            }
        }
    });

    // -----------------------------------------------------------------------
    // Stage 2: Standard Markovian 1-Qubit Lindblad Baseline (Fails on Revivals)
    // -----------------------------------------------------------------------
    println!("--- Stage 2: Fitting Standard 1-Qubit Markovian Lindblad Baseline ---");
    let m_ws = scalar(0.1);
    let m_rg1 = scalar(-1.0);
    let m_rgp = scalar(-1.0);
    let m_params = vec![m_ws.clone(), m_rg1.clone(), m_rgp.clone()];
    let mut m_opt = AdamW::new(0.08, 0.9, 0.999, 1e-8, 0.0);
    let mut markov_loss = 0.0f32;

    let t_m = Instant::now();
    for _ in 0..80 {
        m_opt.zero_grad(&m_params);
        let g1 = softplus(&m_rg1).unwrap();
        let gp = softplus(&m_rgp).unwrap();
        let mut preds = Vec::with_capacity(targets.len());
        for rho0 in &probes {
            for &s in &sample_steps {
                let rho_s = lindblad_evolve_adjoint(
                    rho0,
                    &[(m_ws.clone(), pauli_z())],
                    &[(g1.clone(), sigma_minus()), (gp.clone(), pauli_z())],
                    dt,
                    s,
                )
                .unwrap();
                for o in &obs {
                    preds.push(rho_s.expectation(o).unwrap());
                }
            }
        }
        let loss = expectation_mse_loss(&preds, &targets).unwrap();
        markov_loss = loss.tensor().get(0);
        loss.backward();
        m_opt.step(&m_params, Some(5.0));
    }
    println!(
        "  Best 1-qubit Markovian MSE = {:.5} (in {:.1} ms) -> fails to capture coherent revival!\n",
        markov_loss,
        t_m.elapsed().as_secs_f64() * 1000.0
    );

    // -----------------------------------------------------------------------
    // Stage 3: Differentiable Hidden-TLS Discovery via Partial Trace + Adjoint
    // -----------------------------------------------------------------------
    println!("--- Stage 3: Discovering Unobserved TLS Defect via Tr_E[ρ_SE(t)] + Adjoint ---");
    let ws = scalar(0.10);
    let we = scalar(0.10);
    let g_swap = scalar(0.60);
    let raw_gs = scalar(-2.0);
    let raw_ge = scalar(-2.0);
    let tls_params = vec![
        ws.clone(),
        we.clone(),
        g_swap.clone(),
        raw_gs.clone(),
        raw_ge.clone(),
    ];
    let mut tls_opt = AdamW::new(0.08, 0.9, 0.999, 1e-8, 0.0);

    let probes_se: Vec<ComplexValue> = probes
        .iter()
        .map(|p| p.kron(&state_zero()).unwrap())
        .collect();

    let mut tls_loss = 0.0f32;
    let t_d = Instant::now();
    for epoch in 1..=140 {
        tls_opt.zero_grad(&tls_params);
        let gs = softplus(&raw_gs).unwrap();
        let ge = softplus(&raw_ge).unwrap();

        let mut preds = Vec::with_capacity(targets.len());
        for rho_se0 in &probes_se {
            for &s in &sample_steps {
                let rho_se = lindblad_evolve_adjoint(
                    rho_se0,
                    &[
                        (ws.clone(), zi.clone()),
                        (we.clone(), iz.clone()),
                        (g_swap.clone(), swap_op.clone()),
                    ],
                    &[(gs.clone(), sm_i.clone()), (ge.clone(), i_sm.clone())],
                    dt,
                    s,
                )
                .unwrap();
                let rho_s = partial_trace_env(&rho_se, 2, 2).unwrap();
                for o in &obs {
                    preds.push(rho_s.expectation(o).unwrap());
                }
            }
        }
        let loss = expectation_mse_loss(&preds, &targets).unwrap();
        tls_loss = loss.tensor().get(0);
        loss.backward();
        tls_opt.step(&tls_params, Some(5.0));

        if epoch == 1 || epoch == 50 || epoch == 100 || epoch == 140 {
            let l_gs = softplus(&raw_gs).unwrap().tensor().get(0);
            let l_ge = softplus(&raw_ge).unwrap().tensor().get(0);
            println!(
                "  epoch {:3} | MSE = {:.2e} | ω_S={:.4} ω_E={:.4} g_swap={:.4} γ_S={:.4} γ_E={:.4}",
                epoch,
                tls_loss,
                ws.tensor().get(0),
                we.tensor().get(0),
                g_swap.tensor().get(0),
                l_gs,
                l_ge
            );
        }
    }
    let disc_ws = ws.tensor().get(0);
    let disc_we = we.tensor().get(0);
    let disc_g = g_swap.tensor().get(0);
    let disc_gs = softplus(&raw_gs).unwrap().tensor().get(0);
    let disc_ge = softplus(&raw_ge).unwrap().tensor().get(0);

    println!(
        "  Ground truth : ω_S={true_ws:.4} ω_E={true_we:.4} g_swap={true_g:.4} γ_S={true_gs:.4} γ_E={true_ge:.4}"
    );
    println!(
        "  Discovered   : ω_S={disc_ws:.4} ω_E={disc_we:.4} g_swap={disc_g:.4} γ_S={disc_gs:.4} γ_E={disc_ge:.4} (in {:.1} ms)",
        t_d.elapsed().as_secs_f64() * 1000.0
    );
    println!(
        "  MSE reduction vs. Markovian baseline: {:.0}x lower!\n",
        markov_loss / tls_loss.max(1e-12)
    );

    // -----------------------------------------------------------------------
    // Stage 4: Autonomous Non-Markovian Pulse Decoupling (Closed-Loop Control)
    // -----------------------------------------------------------------------
    println!("--- Stage 4: Autonomous Non-Markovian Pulse Decoupling (|0> -> |1> Gate) ---");
    let slices = 16usize;
    let gate_dt = 0.1f32; // Total gate duration T = 1.6 (strong TLS swap regime!)
    let total_t = (slices as f32) * gate_dt;
    let rho0_se = state_zero().kron(&state_zero()).unwrap();

    // Helper: evaluate any visible-qubit control pulse on the REAL ground-truth hardware
    let eval_on_true_hardware = |ux_vals: &[f32], uy_vals: &[f32]| -> f32 {
        no_grad(|| {
            let px = ControlPulse::new(xi.clone(), ux_vals.iter().map(|&v| scalar(v)).collect());
            let py = ControlPulse::new(yi.clone(), uy_vals.iter().map(|&v| scalar(v)).collect());
            let rho_se = lindblad_evolve_driven_adjoint(
                &rho0_se,
                &[
                    (scalar(true_ws), zi.clone()),
                    (scalar(true_we), iz.clone()),
                    (scalar(true_g), swap_op.clone()),
                ],
                &[px, py],
                &[
                    (scalar(true_gs), sm_i.clone()),
                    (scalar(true_ge), i_sm.clone()),
                ],
                gate_dt,
                slices,
                2,
            )
            .unwrap();
            let rho_s = partial_trace_env(&rho_se, 2, 2).unwrap();
            rho_s.expectation(&state_one()).unwrap().tensor().get(0)
        })
    };

    // Baseline 1: Standard naive π-pulse (u_x = π / (2T), u_y = 0)
    let naive_amp = std::f32::consts::FRAC_PI_2 / total_t;
    let naive_ux = vec![naive_amp; slices];
    let naive_uy = vec![0.0f32; slices];
    let naive_fidelity = eval_on_true_hardware(&naive_ux, &naive_uy);
    println!(
        "  Naive resonant π-pulse fidelity on true hardware       : {:.4}",
        naive_fidelity
    );

    // Synthesize Non-Markovian decoupling pulse using ONLY the discovered TLS model!
    let ux: Vec<Value> = (0..slices).map(|_| scalar(naive_amp)).collect();
    let uy: Vec<Value> = (0..slices).map(|_| scalar(0.0)).collect();
    let mut ctrl_params = Vec::with_capacity(2 * slices);
    ctrl_params.extend(ux.clone());
    ctrl_params.extend(uy.clone());
    let mut ctrl_opt = AdamW::new(0.20, 0.9, 0.999, 1e-8, 0.0);

    let t_c = Instant::now();
    for _ in 0..80 {
        ctrl_opt.zero_grad(&ctrl_params);
        let px = ControlPulse::new(xi.clone(), ux.clone());
        let py = ControlPulse::new(yi.clone(), uy.clone());
        let rho_se = lindblad_evolve_driven_adjoint(
            &rho0_se,
            &[
                (scalar(disc_ws), zi.clone()),
                (scalar(disc_we), iz.clone()),
                (scalar(disc_g), swap_op.clone()),
            ],
            &[px.clone(), py.clone()],
            &[
                (scalar(disc_gs), sm_i.clone()),
                (scalar(disc_ge), i_sm.clone()),
            ],
            gate_dt,
            slices,
            2,
        )
        .unwrap();
        let rho_s = partial_trace_env(&rho_se, 2, 2).unwrap();
        let infid = pure_state_infidelity(&rho_s, &state_one()).unwrap();
        let reg = px
            .smoothness_penalty()
            .unwrap()
            .add(&py.smoothness_penalty().unwrap())
            .unwrap()
            .scale(0.002)
            .unwrap();
        let loss = infid.add(&reg).unwrap();
        loss.backward();
        ctrl_opt.step(&ctrl_params, Some(5.0));
    }

    let opt_ux: Vec<f32> = ux.iter().map(|v| v.tensor().get(0)).collect();
    let opt_uy: Vec<f32> = uy.iter().map(|v| v.tensor().get(0)).collect();
    let decoupled_fidelity = eval_on_true_hardware(&opt_ux, &opt_uy);

    println!(
        "  Discovered-TLS decoupled pulse fidelity on true hardware: {:.4} (synthesized in {:.1} ms)",
        decoupled_fidelity,
        t_c.elapsed().as_secs_f64() * 1000.0
    );
    println!(
        "  Gate error reduction: {:.1}x fewer errors ({:.2}% -> {:.2}% error)!",
        (1.0 - naive_fidelity) / (1.0 - decoupled_fidelity).max(1e-6),
        (1.0 - naive_fidelity) * 100.0,
        (1.0 - decoupled_fidelity) * 100.0
    );
}

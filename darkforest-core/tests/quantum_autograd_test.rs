//! Verification suite for Dark Forest's quantum physics autograd engine:
//! - Complex / Wirtinger derivative finite-difference checks
//! - Kronecker product & commutator gradient checks
//! - Hermiticity and physical density matrix invariants
//! - Differentiable Lindblad RK4 evolution & gradient checks
//! - CPTP Kraus channels and noisy hardware parameter recovery

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    amplitude_damping_kraus, apply_kraus, blp_non_markovianity, cptp_penalty, depolarizing_kraus,
    driven_lindblad_evolve_rk4, expectation_mse_loss, exponential_distortion_kernel,
    fir_filter_pulse, hilbert_schmidt_loss, learn_hardware_physics_from_dataset,
    lindblad_evolve_adjoint, lindblad_evolve_adjoint_batch, lindblad_evolve_driven_adjoint,
    lindblad_evolve_rk4, lindblad_trajectory_rk4, measure_basis_probabilities, partial_trace_env,
    partial_trace_sys, pauli_string, pauli_x, pauli_y, pauli_z, phase_damping_kraus,
    pure_state_infidelity, sample_shots, shot_nll_loss, sigmoid, sigma_minus, softplus, state_one,
    state_plus, state_plus_i, state_zero, synthesize_non_markovian_gate, ComplexValue,
    ControlPulse, DrivenLindbladModel, HardwareDataset, LindbladModel, MeasurementBasis,
    PauliHamiltonian, ReadoutConfusionModel, ShotRecord, SingleQubitReadoutModel,
};
use darkforest_core::Tensor;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

#[test]
fn wirtinger_gradients_match_finite_differences() {
    let a_re = vec![0.3, -0.5, 0.7, 0.2];
    let a_im = vec![-0.4, 0.6, -0.1, 0.8];
    let b_re = vec![0.5, 0.2, -0.3, 0.4];
    let b_im = vec![0.1, -0.7, 0.2, -0.5];

    let eval = |ar: &[f32], ai: &[f32]| -> f32 {
        no_grad(|| {
            let a = ComplexValue::from_slices(ar.to_vec(), ai.to_vec(), vec![2, 2]).unwrap();
            let b = ComplexValue::from_slices(b_re.clone(), b_im.clone(), vec![2, 2]).unwrap();
            // Real-valued non-holomorphic scalar loss: Re(Tr(A† B A)) + ||A B||_F^2
            let t1 = a.dagger().unwrap().matmul(&b).unwrap().matmul(&a).unwrap().trace_real().unwrap();
            let t2 = a.matmul(&b).unwrap().frobenius_norm_sq().unwrap();
            t1.add(&t2).unwrap().tensor().get(0)
        })
    };

    let a = ComplexValue::from_slices(a_re.clone(), a_im.clone(), vec![2, 2]).unwrap();
    let b = ComplexValue::from_slices(b_re.clone(), b_im.clone(), vec![2, 2]).unwrap();
    let t1 = a.dagger().unwrap().matmul(&b).unwrap().matmul(&a).unwrap().trace_real().unwrap();
    let t2 = a.matmul(&b).unwrap().frobenius_norm_sq().unwrap();
    let loss = t1.add(&t2).unwrap();
    loss.backward();

    let wg = a.wirtinger_grad();
    let eps = 1e-3f32;
    for i in 0..4 {
        let mut ar_p = a_re.clone();
        let mut ar_m = a_re.clone();
        ar_p[i] += eps;
        ar_m[i] -= eps;
        let num_da = (eval(&ar_p, &a_im) - eval(&ar_m, &a_im)) / (2.0 * eps);

        let mut ai_p = a_im.clone();
        let mut ai_m = a_im.clone();
        ai_p[i] += eps;
        ai_m[i] -= eps;
        let num_db = (eval(&a_re, &ai_p) - eval(&a_re, &ai_m)) / (2.0 * eps);

        // Wirtinger identities: dL/dZ = 0.5*(dL/da - i dL/db), dL/dZ* = 0.5*(dL/da + i dL/db)
        assert!(
            (wg.dz_re[i] - 0.5 * num_da).abs() < 2e-3,
            "idx={i} dz_re={} expected={}",
            wg.dz_re[i],
            0.5 * num_da
        );
        assert!(
            (wg.dz_im[i] - (-0.5 * num_db)).abs() < 2e-3,
            "idx={i} dz_im={} expected={}",
            wg.dz_im[i],
            -0.5 * num_db
        );
        assert!(
            (wg.dz_conj_im[i] - 0.5 * num_db).abs() < 2e-3,
            "idx={i} dz_conj_im={} expected={}",
            wg.dz_conj_im[i],
            0.5 * num_db
        );
    }
}

#[test]
fn kron_and_commutator_gradients_match_finite_differences() {
    let a_re = vec![0.2, -0.3, 0.5, 0.1];
    let a_im = vec![0.4, 0.1, -0.2, 0.3];
    let b_re = vec![-0.1, 0.6, 0.2, -0.4];
    let b_im = vec![0.3, -0.2, 0.5, 0.1];

    let eval = |ar: &[f32], br: &[f32]| -> f32 {
        no_grad(|| {
            let a = ComplexValue::from_slices(ar.to_vec(), a_im.clone(), vec![2, 2]).unwrap();
            let b = ComplexValue::from_slices(br.to_vec(), b_im.clone(), vec![2, 2]).unwrap();
            let k1 = a.kron(&b).unwrap();
            let k2 = b.kron(&a).unwrap();
            k1.commutator(&k2).unwrap().frobenius_norm_sq().unwrap().tensor().get(0)
        })
    };

    let a = ComplexValue::from_slices(a_re.clone(), a_im.clone(), vec![2, 2]).unwrap();
    let b = ComplexValue::from_slices(b_re.clone(), b_im.clone(), vec![2, 2]).unwrap();
    let k1 = a.kron(&b).unwrap();
    let k2 = b.kron(&a).unwrap();
    let loss = k1.commutator(&k2).unwrap().frobenius_norm_sq().unwrap();
    loss.backward();

    let ga = a.re.grad();
    let gb = b.re.grad();
    let eps = 1e-3f32;
    for i in 0..4 {
        let mut ap = a_re.clone();
        let mut am = a_re.clone();
        ap[i] += eps;
        am[i] -= eps;
        let num_a = (eval(&ap, &b_re) - eval(&am, &b_re)) / (2.0 * eps);
        assert!(
            (ga[i] - num_a).abs() < 3e-3,
            "a[{i}] analytical={} numerical={num_a}",
            ga[i]
        );

        let mut bp = b_re.clone();
        let mut bm = b_re.clone();
        bp[i] += eps;
        bm[i] -= eps;
        let num_b = (eval(&a_re, &bp) - eval(&a_re, &bm)) / (2.0 * eps);
        assert!(
            (gb[i] - num_b).abs() < 3e-3,
            "b[{i}] analytical={} numerical={num_b}",
            gb[i]
        );
    }
}

#[test]
fn density_matrix_and_hermitian_invariants() {
    let m = ComplexValue::from_slices(
        vec![1.2, -0.4, 0.7, 0.3],
        vec![0.5, 0.9, -0.2, -0.8],
        vec![2, 2],
    )
    .unwrap();

    let h = ComplexValue::hermitian_from(&m).unwrap();
    let h_dag = h.dagger().unwrap();
    let h_diff = h.sub(&h_dag).unwrap().frobenius_norm_sq().unwrap().tensor().get(0);
    assert!(h_diff < 1e-10, "H must be strictly Hermitian, diff={h_diff}");

    let rho = ComplexValue::density_matrix_from(&m).unwrap();
    let (tr_re, tr_im) = rho.trace().unwrap();
    assert!((tr_re.tensor().get(0) - 1.0).abs() < 1e-6);
    assert!(tr_im.tensor().get(0).abs() < 1e-6);

    let rho_diff = rho
        .sub(&rho.dagger().unwrap())
        .unwrap()
        .frobenius_norm_sq()
        .unwrap()
        .tensor()
        .get(0);
    assert!(rho_diff < 1e-10);

    let purity = rho.purity().unwrap().tensor().get(0);
    assert!(purity >= 0.5 - 1e-5 && purity <= 1.0 + 1e-5, "purity={purity}");
}

#[test]
fn lindblad_evolution_preserves_physics_and_gradients() {
    let eval = |wz: f32, wx: f32, raw_g1: f32, raw_gp: f32| -> f32 {
        no_grad(|| {
            let h = PauliHamiltonian::new(vec![(scalar(wz), pauli_z()), (scalar(wx), pauli_x())])
                .build()
                .unwrap();
            let model = LindbladModel::from_raw_rates(
                h,
                vec![(scalar(raw_g1), sigma_minus()), (scalar(raw_gp), pauli_z())],
            )
            .unwrap();
            let rho_t = lindblad_evolve_rk4(&model, &state_plus(), 0.1, 6).unwrap();
            let ex = rho_t.expectation(&pauli_x()).unwrap();
            let ez = rho_t.expectation(&pauli_z()).unwrap();
            ex.add(&ez).unwrap().tensor().get(0)
        })
    };

    let (wz_v, wx_v, g1_v, gp_v) = (0.6f32, 0.3f32, -1.2f32, -0.8f32);
    let wz = scalar(wz_v);
    let wx = scalar(wx_v);
    let raw_g1 = scalar(g1_v);
    let raw_gp = scalar(gp_v);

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
    let rho_t = lindblad_evolve_rk4(&model, &state_plus(), 0.1, 6).unwrap();

    // Physical invariants: Tr(ρ) == 1, ρ == ρ†, purity < 1 under decoherence
    let (tr_re, tr_im) = rho_t.trace().unwrap();
    assert!((tr_re.tensor().get(0) - 1.0).abs() < 1e-5);
    assert!(tr_im.tensor().get(0).abs() < 1e-5);
    let herm_err = rho_t
        .sub(&rho_t.dagger().unwrap())
        .unwrap()
        .frobenius_norm_sq()
        .unwrap()
        .tensor()
        .get(0);
    assert!(herm_err < 1e-10);
    let purity = rho_t.purity().unwrap().tensor().get(0);
    assert!(purity < 0.99 && purity > 0.5, "expected mixed state purity, got {purity}");

    // Gradient check through 6 unrolled RK4 steps
    let ex = rho_t.expectation(&pauli_x()).unwrap();
    let ez = rho_t.expectation(&pauli_z()).unwrap();
    let loss = ex.add(&ez).unwrap();
    loss.backward();

    let eps = 1e-3f32;
    let num_wz = (eval(wz_v + eps, wx_v, g1_v, gp_v) - eval(wz_v - eps, wx_v, g1_v, gp_v)) / (2.0 * eps);
    let num_wx = (eval(wz_v, wx_v + eps, g1_v, gp_v) - eval(wz_v, wx_v - eps, g1_v, gp_v)) / (2.0 * eps);
    let num_g1 = (eval(wz_v, wx_v, g1_v + eps, gp_v) - eval(wz_v, wx_v, g1_v - eps, gp_v)) / (2.0 * eps);
    let num_gp = (eval(wz_v, wx_v, g1_v, gp_v + eps) - eval(wz_v, wx_v, g1_v, gp_v - eps)) / (2.0 * eps);

    assert!((wz.grad()[0] - num_wz).abs() < 2e-3, "wz: {} vs {num_wz}", wz.grad()[0]);
    assert!((wx.grad()[0] - num_wx).abs() < 2e-3, "wx: {} vs {num_wx}", wx.grad()[0]);
    assert!((raw_g1.grad()[0] - num_g1).abs() < 2e-3, "g1: {} vs {num_g1}", raw_g1.grad()[0]);
    assert!((raw_gp.grad()[0] - num_gp).abs() < 2e-3, "gp: {} vs {num_gp}", raw_gp.grad()[0]);
}

#[test]
fn kraus_channels_are_cptp_and_learnable() {
    let g = scalar(0.32);
    let ad = amplitude_damping_kraus(&g).unwrap();
    let pd = phase_damping_kraus(&g).unwrap();
    let dep = depolarizing_kraus(&g).unwrap();

    assert!(cptp_penalty(&ad).unwrap().tensor().get(0) < 1e-6);
    assert!(cptp_penalty(&pd).unwrap().tensor().get(0) < 1e-6);
    assert!(cptp_penalty(&dep).unwrap().tensor().get(0) < 1e-6);

    // Learn unknown amplitude damping parameter γ = 0.37 from noisy |1> state
    let true_gamma = 0.37f32;
    let target_rho = no_grad(|| {
        let k = amplitude_damping_kraus(&scalar(true_gamma)).unwrap();
        apply_kraus(&state_one(), &k).unwrap()
    });

    let logit = scalar(-2.0);
    let params = vec![logit.clone()];
    let mut opt = AdamW::new(0.15, 0.9, 0.999, 1e-8, 0.0);

    for _ in 0..80 {
        opt.zero_grad(&params);
        let gamma = sigmoid(&logit).unwrap();
        let k = amplitude_damping_kraus(&gamma).unwrap();
        let pred_rho = apply_kraus(&state_one(), &k).unwrap();
        let loss = hilbert_schmidt_loss(&pred_rho, &target_rho).unwrap();
        loss.backward();
        opt.step(&params, None);
    }

    let learned = sigmoid(&logit).unwrap().tensor().get(0);
    assert!(
        (learned - true_gamma).abs() < 5e-3,
        "expected gamma ≈ {true_gamma}, got {learned}"
    );
}

#[test]
fn single_qubit_lindblad_tomography_recovers_hardware_physics() {
    let (true_wz, true_wx, true_g1, true_gp) = (0.75f32, 0.45f32, 0.18f32, 0.12f32);
    let probes = vec![state_one(), state_plus(), state_plus_i()];
    let obs = vec![pauli_x(), pauli_y(), pauli_z()];
    let dt = 0.1f32;
    let steps = 8usize;

    let targets: Vec<f32> = no_grad(|| {
        let h_true = PauliHamiltonian::new(vec![
            (scalar(true_wz), pauli_z()),
            (scalar(true_wx), pauli_x()),
        ])
        .build()
        .unwrap();
        let m_true = LindbladModel::from_rates(
            h_true,
            vec![
                (scalar(true_g1), sigma_minus()),
                (scalar(true_gp), pauli_z()),
            ],
        );
        let mut out = Vec::new();
        for rho0 in &probes {
            let traj = lindblad_trajectory_rk4(&m_true, rho0, dt, steps).unwrap();
            for rho_t in &traj[1..] {
                for o in &obs {
                    out.push(rho_t.expectation(o).unwrap().tensor().get(0));
                }
            }
        }
        out
    });

    let wz = scalar(0.15);
    let wx = scalar(0.10);
    let raw_g1 = scalar(-2.0);
    let raw_gp = scalar(-0.8);
    let params = vec![wz.clone(), wx.clone(), raw_g1.clone(), raw_gp.clone()];
    let mut opt = AdamW::new(0.08, 0.9, 0.999, 1e-8, 0.0);

    for _ in 0..140 {
        opt.zero_grad(&params);
        let h = PauliHamiltonian::new(vec![(wz.clone(), pauli_z()), (wx.clone(), pauli_x())])
            .build()
            .unwrap();
        let m = LindbladModel::from_raw_rates(
            h,
            vec![
                (raw_g1.clone(), sigma_minus()),
                (raw_gp.clone(), pauli_z()),
            ],
        )
        .unwrap();

        let mut preds = Vec::with_capacity(targets.len());
        for rho0 in &probes {
            let traj = lindblad_trajectory_rk4(&m, rho0, dt, steps).unwrap();
            for rho_t in &traj[1..] {
                for o in &obs {
                    preds.push(rho_t.expectation(o).unwrap());
                }
            }
        }
        let loss = expectation_mse_loss(&preds, &targets).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    let learned_g1 = softplus(&raw_g1).unwrap().tensor().get(0);
    let learned_gp = softplus(&raw_gp).unwrap().tensor().get(0);

    assert!((wz.tensor().get(0) - true_wz).abs() < 1e-2, "wz={}", wz.tensor().get(0));
    assert!((wx.tensor().get(0) - true_wx).abs() < 1e-2, "wx={}", wx.tensor().get(0));
    assert!((learned_g1 - true_g1).abs() < 1e-2, "g1={learned_g1}");
    assert!((learned_gp - true_gp).abs() < 1e-2, "gp={learned_gp}");
}

#[test]
fn adjoint_lindblad_matches_unrolled_rk4_and_finite_differences() {
    let (wz_v, wx_v, g1_v, gp_v) = (0.72f32, 0.38f32, -1.1f32, -0.7f32);
    let dt = 0.08f32;
    let steps = 12usize;

    // 1. Unrolled RK4 reference
    let wz_u = scalar(wz_v);
    let wx_u = scalar(wx_v);
    let rg1_u = scalar(g1_v);
    let rgp_u = scalar(gp_v);
    let rho0_u = state_plus();
    let h_u = PauliHamiltonian::new(vec![(wz_u.clone(), pauli_z()), (wx_u.clone(), pauli_x())])
        .build()
        .unwrap();
    let model_u = LindbladModel::from_raw_rates(
        h_u,
        vec![
            (rg1_u.clone(), sigma_minus()),
            (rgp_u.clone(), pauli_z()),
        ],
    )
    .unwrap();
    let rho_u = lindblad_evolve_rk4(&model_u, &rho0_u, dt, steps).unwrap();
    // Use <X> + <Y> + <Z> so both real AND imaginary parts of rho_T contribute to the loss
    let loss_u = rho_u
        .expectation(&pauli_x())
        .unwrap()
        .add(&rho_u.expectation(&pauli_y()).unwrap())
        .unwrap()
        .add(&rho_u.expectation(&pauli_z()).unwrap())
        .unwrap();
    loss_u.backward();

    // 2. O(1)-graph Adjoint RK4
    let wz_a = scalar(wz_v);
    let wx_a = scalar(wx_v);
    let rg1_a = scalar(g1_v);
    let rgp_a = scalar(gp_v);
    let rho0_a = state_plus();
    let g1_a = softplus(&rg1_a).unwrap();
    let gp_a = softplus(&rgp_a).unwrap();
    let rho_a = lindblad_evolve_adjoint(
        &rho0_a,
        &[(wz_a.clone(), pauli_z()), (wx_a.clone(), pauli_x())],
        &[(g1_a, sigma_minus()), (gp_a, pauli_z())],
        dt,
        steps,
    )
    .unwrap();
    let loss_a = rho_a
        .expectation(&pauli_x())
        .unwrap()
        .add(&rho_a.expectation(&pauli_y()).unwrap())
        .unwrap()
        .add(&rho_a.expectation(&pauli_z()).unwrap())
        .unwrap();
    loss_a.backward();

    // Forward match
    assert!((loss_u.tensor().get(0) - loss_a.tensor().get(0)).abs() < 1e-5);

    // Exact gradient match across all parameters AND initial density matrix rho0
    assert!((wz_u.grad()[0] - wz_a.grad()[0]).abs() < 1e-4, "wz: {} vs {}", wz_u.grad()[0], wz_a.grad()[0]);
    assert!((wx_u.grad()[0] - wx_a.grad()[0]).abs() < 1e-4, "wx: {} vs {}", wx_u.grad()[0], wx_a.grad()[0]);
    assert!((rg1_u.grad()[0] - rg1_a.grad()[0]).abs() < 1e-4, "g1: {} vs {}", rg1_u.grad()[0], rg1_a.grad()[0]);
    assert!((rgp_u.grad()[0] - rgp_a.grad()[0]).abs() < 1e-4, "gp: {} vs {}", rgp_u.grad()[0], rgp_a.grad()[0]);
    for i in 0..4 {
        assert!((rho0_u.re.grad()[i] - rho0_a.re.grad()[i]).abs() < 1e-4);
        assert!((rho0_u.im.grad()[i] - rho0_a.im.grad()[i]).abs() < 1e-4);
    }
}

#[test]
fn readout_model_and_shot_nll_gradients_match_finite_differences() {
    let counts = vec![740u32, 260u32];
    let l10_v = -2.5f32;
    let l01_v = -1.8f32;

    let eval = |l10: f32, l01: f32| -> f32 {
        no_grad(|| {
            let rm = SingleQubitReadoutModel::new(scalar(l10), scalar(l01));
            let ideal = measure_basis_probabilities(&state_plus_i(), MeasurementBasis::Y).unwrap();
            let noisy = rm.apply(&ideal).unwrap();
            shot_nll_loss(&noisy, &counts).unwrap().tensor().get(0)
        })
    };

    let l10 = scalar(l10_v);
    let l01 = scalar(l01_v);
    let rm = SingleQubitReadoutModel::new(l10.clone(), l01.clone());
    let ideal = measure_basis_probabilities(&state_plus_i(), MeasurementBasis::Y).unwrap();
    let noisy = rm.apply(&ideal).unwrap();
    let loss = shot_nll_loss(&noisy, &counts).unwrap();
    loss.backward();

    let eps = 1e-3f32;
    let num_10 = (eval(l10_v + eps, l01_v) - eval(l10_v - eps, l01_v)) / (2.0 * eps);
    let num_01 = (eval(l10_v, l01_v + eps) - eval(l10_v, l01_v - eps)) / (2.0 * eps);
    assert!((l10.grad()[0] - num_10).abs() < 2e-3, "l10: {} vs {num_10}", l10.grad()[0]);
    assert!((l01.grad()[0] - num_01).abs() < 2e-3, "l01: {} vs {num_01}", l01.grad()[0]);

    // Verify general ReadoutConfusionModel is strictly column-stochastic
    let cm = ReadoutConfusionModel::near_identity(4, 2.5).unwrap();
    let m = cm.confusion_matrix().unwrap().tensor().to_vec();
    for col in 0..4 {
        let col_sum: f32 = (0..4).map(|row| m[row * 4 + col]).sum();
        assert!((col_sum - 1.0).abs() < 1e-5, "col {col} sum={col_sum}");
    }
}

#[test]
fn joint_hardware_and_readout_learning_from_finite_shots() {
    // True noisy qubit + asymmetric readout confusion (typical transmon: p(0|1) > p(1|0))
    let true_wz = 0.65f32;
    let true_g1 = 0.22f32;
    let true_p10 = 0.04f32;
    let true_p01 = 0.11f32;

    let shots_per_setting = 4000u32;
    let time_points = [0usize, 4, 8, 12];
    let dt = 0.1f32;
    let probes = [state_zero(), state_one(), state_plus()];
    let bases = [MeasurementBasis::X, MeasurementBasis::Y, MeasurementBasis::Z];

    // Simulate experimental shot counts from the true hardware
    let mut dataset: Vec<(usize, usize, MeasurementBasis, Vec<u32>)> = Vec::new();
    let mut seed = 42u64;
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
                    let counts = sample_shots(&noisy, shots_per_setting, seed);
                    dataset.push((pi, steps, basis, counts));
                }
            }
        }
    });

    // Jointly learn ω_z, γ_1, p(1|0), and p(0|1) from raw shot counts via NLL
    let wz = scalar(0.1);
    let raw_g1 = scalar(-1.5);
    let rm = SingleQubitReadoutModel::from_probs(0.15, 0.20).unwrap();
    let mut params = vec![wz.clone(), raw_g1.clone()];
    params.extend(rm.parameters());
    let mut opt = AdamW::new(0.1, 0.9, 0.999, 1e-8, 0.0);

    for _ in 0..100 {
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
        let loss = total_loss
            .unwrap()
            .scale(1.0 / (dataset.len() as f32))
            .unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    let learned_g1 = softplus(&raw_g1).unwrap().tensor().get(0);
    let (learned_p10, learned_p01) = rm.error_rates().unwrap();

    assert!((wz.tensor().get(0) - true_wz).abs() < 0.03, "wz={}", wz.tensor().get(0));
    assert!((learned_g1 - true_g1).abs() < 0.03, "g1={learned_g1}");
    assert!((learned_p10 - true_p10).abs() < 0.02, "p10={learned_p10}");
    assert!((learned_p01 - true_p01).abs() < 0.02, "p01={learned_p01}");
}

#[test]
fn noisy_grape_synthesizes_x_gate_under_decoherence() {
    // Synthesize a pulse driving |0> -> |1> under static detuning + T1/T_phi noise
    let slices = 12usize;
    let dt = 0.1f32;
    let drift = pauli_z().scale_real(0.35).unwrap();
    let ux: Vec<Value> = (0..slices).map(|_| scalar(0.2)).collect();
    let uy: Vec<Value> = (0..slices).map(|_| scalar(0.0)).collect();

    let mut params = Vec::with_capacity(2 * slices);
    params.extend(ux.clone());
    params.extend(uy.clone());
    let mut opt = AdamW::new(0.15, 0.9, 0.999, 1e-8, 0.0);

    let mut final_fidelity = 0.0f32;
    for _ in 0..60 {
        opt.zero_grad(&params);
        let pulse_x = ControlPulse::new(pauli_x(), ux.clone());
        let pulse_y = ControlPulse::new(pauli_y(), uy.clone());
        let model = DrivenLindbladModel::new(
            drift.clone(),
            vec![pulse_x.clone(), pulse_y.clone()],
            vec![
                (scalar(0.02), sigma_minus()),
                (scalar(0.01), pauli_z()),
            ],
        );
        let rho_t = driven_lindblad_evolve_rk4(&model, &state_zero(), dt, slices, 1).unwrap();
        let infid = pure_state_infidelity(&rho_t, &state_one()).unwrap();
        let reg = pulse_x
            .smoothness_penalty()
            .unwrap()
            .add(&pulse_y.smoothness_penalty().unwrap())
            .unwrap()
            .scale(0.01)
            .unwrap();
        let loss = infid.add(&reg).unwrap();
        final_fidelity = 1.0 - infid.tensor().get(0);
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    assert!(
        final_fidelity > 0.96,
        "expected noisy GRAPE |0>->|1> fidelity > 0.96, got {final_fidelity}"
    );
}

#[test]
fn partial_trace_and_driven_adjoint_gradients_match_finite_differences() {
    let zi = pauli_string("ZI").unwrap();
    let iz = pauli_string("IZ").unwrap();
    let xx = pauli_string("XX").unwrap();
    let xi = pauli_string("XI").unwrap();
    let yi = pauli_string("YI").unwrap();
    let i_sm = pauli_string("I-").unwrap();
    let rho0 = state_plus().kron(&state_zero()).unwrap();

    let (wz_v, we_v, g_v, ge_v) = (0.4f32, 0.25f32, 0.7f32, 0.12f32);
    let ux_vals = vec![0.3f32, -0.5, 0.2, 0.6];
    let uy_vals = vec![-0.2f32, 0.4, -0.1, 0.3];

    let eval = |wz: f32, g: f32, ux: &[f32], ge: f32| -> f32 {
        no_grad(|| {
            let px = ControlPulse::new(xi.clone(), ux.iter().map(|&v| scalar(v)).collect());
            let py = ControlPulse::new(yi.clone(), uy_vals.iter().map(|&v| scalar(v)).collect());
            let rho_se = lindblad_evolve_driven_adjoint(
                &rho0,
                &[
                    (scalar(wz), zi.clone()),
                    (scalar(we_v), iz.clone()),
                    (scalar(g), xx.clone()),
                ],
                &[px, py],
                &[(scalar(ge), i_sm.clone())],
                0.15,
                4,
                2,
            )
            .unwrap();
            let rho_s = partial_trace_env(&rho_se, 2, 2).unwrap();
            let rho_e = partial_trace_sys(&rho_se, 2, 2).unwrap();
            rho_s
                .expectation(&pauli_y())
                .unwrap()
                .add(&rho_e.expectation(&pauli_z()).unwrap())
                .unwrap()
                .tensor()
                .get(0)
        })
    };

    let wz = scalar(wz_v);
    let we = scalar(we_v);
    let g = scalar(g_v);
    let ge = scalar(ge_v);
    let ux: Vec<Value> = ux_vals.iter().map(|&v| scalar(v)).collect();
    let uy: Vec<Value> = uy_vals.iter().map(|&v| scalar(v)).collect();

    let rho_se = lindblad_evolve_driven_adjoint(
        &rho0,
        &[
            (wz.clone(), zi.clone()),
            (we.clone(), iz.clone()),
            (g.clone(), xx.clone()),
        ],
        &[
            ControlPulse::new(xi.clone(), ux.clone()),
            ControlPulse::new(yi.clone(), uy.clone()),
        ],
        &[(ge.clone(), i_sm.clone())],
        0.15,
        4,
        2,
    )
    .unwrap();
    let rho_s = partial_trace_env(&rho_se, 2, 2).unwrap();
    let rho_e = partial_trace_sys(&rho_se, 2, 2).unwrap();
    let loss = rho_s
        .expectation(&pauli_y())
        .unwrap()
        .add(&rho_e.expectation(&pauli_z()).unwrap())
        .unwrap();
    loss.backward();

    let eps = 1e-3f32;
    let num_wz = (eval(wz_v + eps, g_v, &ux_vals, ge_v) - eval(wz_v - eps, g_v, &ux_vals, ge_v)) / (2.0 * eps);
    let num_g = (eval(wz_v, g_v + eps, &ux_vals, ge_v) - eval(wz_v, g_v - eps, &ux_vals, ge_v)) / (2.0 * eps);
    let num_ge = (eval(wz_v, g_v, &ux_vals, ge_v + eps) - eval(wz_v, g_v, &ux_vals, ge_v - eps)) / (2.0 * eps);

    assert!((wz.grad()[0] - num_wz).abs() < 2e-3, "wz: {} vs {num_wz}", wz.grad()[0]);
    assert!((g.grad()[0] - num_g).abs() < 2e-3, "g: {} vs {num_g}", g.grad()[0]);
    assert!((ge.grad()[0] - num_ge).abs() < 2e-3, "ge: {} vs {num_ge}", ge.grad()[0]);

    for s in 0..4 {
        let mut up = ux_vals.clone();
        let mut um = ux_vals.clone();
        up[s] += eps;
        um[s] -= eps;
        let num_u = (eval(wz_v, g_v, &up, ge_v) - eval(wz_v, g_v, &um, ge_v)) / (2.0 * eps);
        assert!(
            (ux[s].grad()[0] - num_u).abs() < 2e-3,
            "ux[{s}]: {} vs {num_u}",
            ux[s].grad()[0]
        );
    }
}

#[test]
fn blp_witness_detects_hidden_tls_backflow() {
    let dt = 0.1f32;
    let steps = 25usize;

    // 1. Pure Markovian Lindblad qubit: BLP backflow must be 0
    let markov_blp = no_grad(|| {
        let h = PauliHamiltonian::new(vec![(scalar(0.5), pauli_z())]).build().unwrap();
        let m = LindbladModel::from_rates(
            h,
            vec![(scalar(0.2), sigma_minus()), (scalar(0.1), pauli_z())],
        );
        let t1 = lindblad_trajectory_rk4(&m, &state_one(), dt, steps).unwrap();
        let t2 = lindblad_trajectory_rk4(&m, &state_zero(), dt, steps).unwrap();
        blp_non_markovianity(&t1, &t2).unwrap()
    });
    assert!(
        markov_blp < 1e-5,
        "Markovian Lindblad evolution must have zero BLP backflow, got {markov_blp}"
    );

    // 2. Qubit coupled to a hidden TLS defect via coherent swap g*(XX + YY):
    //    Information flows into TLS and revives -> BLP backflow strictly > 0!
    let tls_blp = no_grad(|| {
        let xx = pauli_string("XX").unwrap();
        let yy = pauli_string("YY").unwrap();
        let i_sm = pauli_string("I-").unwrap();
        let mut t1 = Vec::with_capacity(steps + 1);
        let mut t2 = Vec::with_capacity(steps + 1);
        let mut r1 = state_one().kron(&state_zero()).unwrap();
        let mut r2 = state_zero().kron(&state_zero()).unwrap();
        t1.push(partial_trace_env(&r1, 2, 2).unwrap());
        t2.push(partial_trace_env(&r2, 2, 2).unwrap());
        for _ in 0..steps {
            r1 = lindblad_evolve_adjoint(
                &r1,
                &[(scalar(0.8), xx.clone()), (scalar(0.8), yy.clone())],
                &[(scalar(0.05), i_sm.clone())],
                dt,
                1,
            )
            .unwrap();
            r2 = lindblad_evolve_adjoint(
                &r2,
                &[(scalar(0.8), xx.clone()), (scalar(0.8), yy.clone())],
                &[(scalar(0.05), i_sm.clone())],
                dt,
                1,
            )
            .unwrap();
            t1.push(partial_trace_env(&r1, 2, 2).unwrap());
            t2.push(partial_trace_env(&r2, 2, 2).unwrap());
        }
        blp_non_markovianity(&t1, &t2).unwrap()
    });
    assert!(
        tls_blp > 0.3,
        "Hidden TLS coherent swap must trigger strong BLP backflow, got {tls_blp}"
    );
}

#[test]
fn cryogenic_distortion_filter_gradients_match_finite_differences() {
    let raw_r_v = -0.3f32;
    let u_vals = vec![0.4f32, -0.2, 0.8, 0.1, -0.5];

    let eval = |raw_r: f32, u: &[f32]| -> f32 {
        no_grad(|| {
            let kernel = exponential_distortion_kernel(&scalar(raw_r), 3).unwrap();
            let pulse = ControlPulse::new(pauli_x(), u.iter().map(|&v| scalar(v)).collect());
            let filtered = fir_filter_pulse(&pulse, &kernel).unwrap();
            filtered.power_penalty().unwrap().tensor().get(0)
        })
    };

    let raw_r = scalar(raw_r_v);
    let u: Vec<Value> = u_vals.iter().map(|&v| scalar(v)).collect();
    let kernel = exponential_distortion_kernel(&raw_r, 3).unwrap();
    let pulse = ControlPulse::new(pauli_x(), u.clone());
    let filtered = fir_filter_pulse(&pulse, &kernel).unwrap();
    let loss = filtered.power_penalty().unwrap();
    loss.backward();

    let eps = 1e-3f32;
    let num_r = (eval(raw_r_v + eps, &u_vals) - eval(raw_r_v - eps, &u_vals)) / (2.0 * eps);
    assert!((raw_r.grad()[0] - num_r).abs() < 2e-3, "r: {} vs {num_r}", raw_r.grad()[0]);

    for i in 0..u_vals.len() {
        let mut up = u_vals.clone();
        let mut um = u_vals.clone();
        up[i] += eps;
        um[i] -= eps;
        let num_u = (eval(raw_r_v, &up) - eval(raw_r_v, &um)) / (2.0 * eps);
        assert!((u[i].grad()[0] - num_u).abs() < 2e-3, "u[{i}]: {} vs {num_u}", u[i].grad()[0]);
    }
}

#[test]
fn bowdrey_exact_gate_fidelity_and_pre_distorted_non_markovian_x_gate() {
    // Full 6-state Bowdrey exact Haar-averaged gate fidelity for an X gate under
    // strong hidden TLS coupling AND cryogenic line distortion (r = 0.40)
    let pulse = synthesize_non_markovian_gate(
        0.35, 0.50, 0.90, 0.02, 0.12, "X", 14, 0.1, 0.40, 55,
    )
    .unwrap();
    assert!(
        pulse.average_gate_fidelity > 0.95,
        "expected exact Haar F_avg > 0.95 under TLS + distortion, got {}",
        pulse.average_gate_fidelity
    );
}

#[test]
fn batched_adjoint_and_hardware_json_roundtrip() {
    // Verify batched adjoint matches single adjoint
    let batch = vec![state_plus(), state_one()];
    let wz = scalar(0.5);
    let g1 = scalar(0.15);
    let out_batch = lindblad_evolve_adjoint_batch(
        &batch,
        &[(wz.clone(), pauli_z())],
        &[(g1.clone(), sigma_minus())],
        0.1,
        6,
    )
    .unwrap();
    let out_single = lindblad_evolve_adjoint(
        &state_plus(),
        &[(scalar(0.5), pauli_z())],
        &[(scalar(0.15), sigma_minus())],
        0.1,
        6,
    )
    .unwrap();
    assert!(
        (out_batch[0].expectation(&pauli_x()).unwrap().tensor().get(0)
            - out_single.expectation(&pauli_x()).unwrap().tensor().get(0))
        .abs()
            < 1e-6
    );

    // Verify JSON HardwareDataset -> learn_hardware_physics_from_dataset
    let (true_wz, true_g1, true_p10, true_p01) = (0.55f32, 0.20f32, 0.04f32, 0.10f32);
    let mut records = Vec::new();
    let mut seed = 123u64;
    no_grad(|| {
        let rm = SingleQubitReadoutModel::from_probs(true_p10, true_p01).unwrap();
        for (sname, rho0) in [("0", state_zero()), ("1", state_one()), ("+", state_plus())] {
            for steps in [0usize, 5, 10] {
                let rho_t = if steps == 0 {
                    rho0.clone()
                } else {
                    lindblad_evolve_adjoint(
                        &rho0,
                        &[(scalar(true_wz), pauli_z())],
                        &[(scalar(true_g1), sigma_minus())],
                        0.1,
                        steps,
                    )
                    .unwrap()
                };
                for (bname, basis) in [
                    ("X", MeasurementBasis::X),
                    ("Y", MeasurementBasis::Y),
                    ("Z", MeasurementBasis::Z),
                ] {
                    let ideal = measure_basis_probabilities(&rho_t, basis).unwrap();
                    let noisy = rm.apply(&ideal).unwrap().tensor().to_vec();
                    seed += 1;
                    let c = sample_shots(&noisy, 4000, seed);
                    let mut map = std::collections::HashMap::new();
                    map.insert("0".to_string(), c[0]);
                    map.insert("1".to_string(), c[1]);
                    records.push(ShotRecord {
                        initial_state: sname.to_string(),
                        basis: bname.to_string(),
                        time_steps: steps,
                        counts: map,
                    });
                }
            }
        }
    });

    let ds = HardwareDataset {
        backend_name: "test_qpu".to_string(),
        dt: 0.1,
        records,
    };
    let json = serde_json::to_string(&ds).unwrap();
    let ds_back: HardwareDataset = serde_json::from_str(&json).unwrap();
    let report = learn_hardware_physics_from_dataset(&ds_back, 80).unwrap();
    assert!((report.omega_z - true_wz).abs() < 0.04, "wz={}", report.omega_z);
    assert!((report.gamma_1 - true_g1).abs() < 0.04, "g1={}", report.gamma_1);
    assert!((report.readout_p10 - true_p10).abs() < 0.03, "p10={}", report.readout_p10);
    assert!((report.readout_p01 - true_p01).abs() < 0.03, "p01={}", report.readout_p01);
}

#[test]
fn two_qubit_exact_process_fidelity_and_cz_under_spectator_tls() {
    use darkforest_core::quantum::{
        average_gate_fidelity_2q, gate_cz, pauli_basis_2q, synthesize_2q_entangling_gate,
    };

    // 1. Exact identity check: ideal CZ applied to the 16 Pauli ops must give F_avg == 1.0
    let cz = gate_cz();
    let cz_dag = cz.dagger().unwrap();
    let ideal_evolved: Vec<ComplexValue> = pauli_basis_2q()
        .into_iter()
        .map(|p| cz.matmul(&p).unwrap().matmul(&cz_dag).unwrap())
        .collect();
    let f_ideal = average_gate_fidelity_2q(&ideal_evolved, &cz)
        .unwrap()
        .tensor()
        .get(0);
    assert!((f_ideal - 1.0).abs() < 1e-5, "expected ideal CZ F_avg=1.0, got {f_ideal}");

    // 2. Synthesize CZ gate in 8x8 (Q0 ⊗ Q1 ⊗ Spectator TLS) under ZZ crosstalk + TLS swap
    let pulse = synthesize_2q_entangling_gate(
        0.30, -0.25, 0.15, 0.20, 0.45, 0.01, 0.08, "CZ", 10, 0.12, 60,
    )
    .unwrap();
    assert!(
        pulse.average_gate_fidelity > 0.95,
        "expected 2Q CZ exact Haar F_avg > 0.95 under spectator TLS, got {}",
        pulse.average_gate_fidelity
    );
}

#[test]
fn fisher_active_experiment_design_outperforms_naive_probing() {
    use darkforest_core::quantum::{
        fim_add, fim_log_det, select_next_optimal_experiment, CandidateExperiment,
    };

    // Candidate pool across probes (|0>, |1>, |+>, |+i>), times, and bases (X, Y, Z)
    let mut candidates = Vec::new();
    for probe_idx in 0..4 {
        for &time_steps in &[2usize, 6, 12, 20] {
            for &basis in &[MeasurementBasis::X, MeasurementBasis::Y, MeasurementBasis::Z] {
                candidates.push(CandidateExperiment {
                    probe_idx,
                    time_steps,
                    basis,
                });
            }
        }
    }

    // Active D-optimal selection over 6 rounds
    let mut active_fim = vec![vec![0.0f64; 2]; 2];
    for _ in 0..6 {
        let (_best_idx, _score, best_fim) = select_next_optimal_experiment(
            &candidates,
            &active_fim,
            0.60,
            0.20,
            None,
            0.1,
        )
        .unwrap();
        active_fim = fim_add(&active_fim, &best_fim);
    }
    let active_log_det = fim_log_det(&active_fim, 1e-4);

    // Naive baseline: probing |0> in Z basis (which is insensitive to both ω_z and γ_1!)
    // vs. fixed unoptimized subset of candidates
    let naive_subset = &candidates[0..6];
    let mut naive_fim = vec![vec![0.0f64; 2]; 2];
    for c in naive_subset {
        let (_, _, f) = select_next_optimal_experiment(
            &[*c],
            &naive_fim,
            0.60,
            0.20,
            None,
            0.1,
        )
        .unwrap();
        naive_fim = fim_add(&naive_fim, &f);
    }
    let naive_log_det = fim_log_det(&naive_fim, 1e-4);

    // Active Fisher-optimal probing must extract orders of magnitude more Fisher information
    assert!(
        active_log_det > naive_log_det + 5.0,
        "expected active D-optimal log-det ({active_log_det:.3}) >> naive ({naive_log_det:.3})"
    );
}

#[test]
fn neural_quantum_controller_zero_shot_generalizes_to_unseen_tls() {
    use darkforest_core::quantum::{
        cardinal_states_1q, gate_process_infidelity_1q, gate_x,
        lindblad_evolve_driven_adjoint_batch, NeuralQuantumController,
    };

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

    // Training distribution of drifting TLS defects (ws, we, g_swap)
    let train_configs = [
        (0.30f32, 0.20f32, 0.60f32),
        (0.30, 0.60, 0.60),
        (0.30, 0.20, 1.00),
        (0.30, 0.60, 1.00),
    ];

    let controller = NeuralQuantumController::new(3, 24, slices, 5.0, 42).unwrap();
    let params = controller.parameters();
    let mut opt = AdamW::new(0.03, 0.9, 0.999, 1e-8, 0.0);

    // Self-supervised physics-only training (zero ground-truth pulse labels!)
    for _ in 0..55 {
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
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    // Zero-shot generalization on an UNSEEN drifting TLS defect (we=0.40, g_swap=0.80)
    let unseen_fid = no_grad(|| {
        let (ws, we, g_swap) = (0.30f32, 0.40f32, 0.80f32);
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
        1.0 - gate_process_infidelity_1q(&evolved_s, &target_u)
            .unwrap()
            .tensor()
            .get(0)
    });

    assert!(
        unseen_fid > 0.93,
        "expected zero-shot unseen TLS Haar F_avg > 0.93, got {unseen_fid}"
    );
}

#[test]
fn neural_quantum_physics_learns_nonlinear_ac_stark_and_heating() {
    use darkforest_core::quantum::NeuralQuantumPhysics;

    // Unknown nonlinear hardware physics as a function of drive amplitude u:
    //   AC Stark shift:     ω_z(u) = 0.25 + 0.55 * u^2
    //   Drive heating/deph: γ_φ(u) = 0.06 + 0.22 * u^2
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

    // Evaluate on UNSEEN intermediate drive u = 1.0
    let (pred_wz, pred_gp, trace_val) = no_grad(|| {
        let (h_c, rates) = model.predict_generators(&[1.0]).unwrap();
        let rho_t = lindblad_evolve_adjoint(
            &state_plus(),
            &[(h_c[0].clone(), pauli_z())],
            &[(rates[0].clone(), pauli_z())],
            dt,
            steps,
        )
        .unwrap();
        let tr = rho_t.trace_real().unwrap().tensor().get(0);
        (h_c[0].tensor().get(0), rates[0].tensor().get(0), tr)
    });

    assert!((trace_val - 1.0).abs() < 1e-5, "must strictly preserve Tr(ρ)=1, got {trace_val}");
    assert!(
        (pred_wz - true_wz(1.0)).abs() < 0.08,
        "AC Stark shift at u=1.0: pred={pred_wz:.4} true={:.4}",
        true_wz(1.0)
    );
    assert!(
        (pred_gp - true_gp(1.0)).abs() < 0.06,
        "Drive dephasing at u=1.0: pred={pred_gp:.4} true={:.4}",
        true_gp(1.0)
    );
}

#[test]
fn autonomous_qpu_stabilizer_checkpoint_roundtrip_and_end_to_end_grad() {
    use darkforest_core::quantum::{
        cardinal_states_1q, gate_process_infidelity_1q, gate_x,
        lindblad_evolve_driven_adjoint_batch, AutonomousQPUStabilizer,
    };

    let stab = AutonomousQPUStabilizer::new(12, 16, 16, 6, 4.0, 7).unwrap();
    let json = stab.to_json().unwrap();
    let restored = AutonomousQPUStabilizer::from_json(&json).unwrap();

    let obs = vec![0.1f32; 12];
    let xi = pauli_string("XI").unwrap();
    let yi = pauli_string("YI").unwrap();
    let zi = pauli_string("ZI").unwrap();
    let iz = pauli_string("IZ").unwrap();
    let swap_op = pauli_string("XX")
        .unwrap()
        .add(&pauli_string("YY").unwrap())
        .unwrap()
        .scale_real(0.5)
        .unwrap();
    let i_sm = pauli_string("I-").unwrap();

    let (t1, (px1, _, _)) = stab
        .stabilize_from_measurements(0.3, &obs, xi.clone(), yi.clone(), zi.clone())
        .unwrap();
    let (t2, (px2, _, _)) = restored
        .stabilize_from_measurements(0.3, &obs, xi.clone(), yi.clone(), zi.clone())
        .unwrap();
    assert!((t1.tensor().get(0) - t2.tensor().get(0)).abs() < 1e-6);
    assert!((px1.amplitudes[0].tensor().get(0) - px2.amplitudes[0].tensor().get(0)).abs() < 1e-6);

    // Verify end-to-end physics gradient reaches Observer weights (w1)
    let cardinal_se: Vec<ComplexValue> = cardinal_states_1q()
        .into_iter()
        .map(|r| r.kron(&state_zero()).unwrap())
        .collect();
    let (_tls_hat, (px, py, pz)) = restored
        .stabilize_from_measurements(0.3, &obs, xi, yi, zi.clone())
        .unwrap();
    let evolved_se = lindblad_evolve_driven_adjoint_batch(
        &cardinal_se,
        &[
            (scalar(0.3), zi),
            (scalar(0.4), iz),
            (scalar(0.8), swap_op),
        ],
        &[px, py, pz],
        &[(scalar(0.1), i_sm)],
        0.1,
        6,
        1,
    )
    .unwrap();
    let evolved_s: Vec<ComplexValue> = evolved_se
        .iter()
        .map(|r| partial_trace_env(r, 2, 2).unwrap())
        .collect();
    let loss = gate_process_infidelity_1q(&evolved_s, &gate_x()).unwrap();
    loss.backward();

    let obs_grad_norm: f32 = restored
        .observer
        .w1
        .grad()
        .iter()
        .map(|g| g * g)
        .sum::<f32>()
        .sqrt();
    assert!(
        obs_grad_norm.is_finite() && obs_grad_norm > 1e-6,
        "expected nonzero finite gradient flowing through quantum physics into observer.w1, got {obs_grad_norm}"
    );
}

#[test]
fn autonomous_qpu_stabilizer_decouples_unseen_tls_from_noisy_shots() {
    use darkforest_core::quantum::{
        cardinal_states_1q, gate_process_infidelity_1q, gate_x,
        lindblad_evolve_driven_adjoint_batch, AutonomousQPUStabilizer,
    };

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

    // Helper: measure 12-number visible-qubit fingerprint [<X>,<Y>,<Z>] at 4 times from |+>
    // Optional finite-shot noise (shots > 0) simulates real QPU bitstring sampling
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
            let fp = measure_fingerprint(we, g_swap, 0, 0);
            train_data.push((we, g_swap, fp));
        }
    }

    let slices = 10usize;
    let dt = 0.12f32;
    let stab = AutonomousQPUStabilizer::new(12, 24, 24, slices, 5.0, 42).unwrap();

    // Stage A: Pre-train Observer to invert visible-qubit revivals -> (ω_E, g_swap)
    let obs_params = stab.observer_parameters();
    let mut obs_opt = AdamW::new(0.03, 0.9, 0.999, 1e-8, 0.0);
    for _ in 0..80 {
        obs_opt.zero_grad(&obs_params);
        let mut preds = Vec::new();
        let mut tgts = Vec::new();
        for (we, g_swap, fp) in &train_data {
            let hat = stab.infer_hidden_tls(fp).unwrap();
            preds.push(darkforest_core::quantum::select_scalar(&hat, 0).unwrap());
            tgts.push(*we);
            preds.push(darkforest_core::quantum::select_scalar(&hat, 1).unwrap());
            tgts.push(*g_swap);
        }
        let loss = expectation_mse_loss(&preds, &tgts).unwrap();
        loss.backward();
        obs_opt.step(&obs_params, Some(5.0));
    }

    // Stage B: End-to-End Physics-in-the-Loop Joint Training (Observer + Controller)
    let cardinal_se: Vec<ComplexValue> = cardinal_states_1q()
        .into_iter()
        .map(|r| r.kron(&state_zero()).unwrap())
        .collect();
    let target_u = gate_x();
    let all_params = stab.all_parameters();
    let mut joint_opt = AdamW::new(0.025, 0.9, 0.999, 1e-8, 0.0);

    for _ in 0..55 {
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
            .scale(1.0 / (train_data.len() as f32))
            .unwrap();
        loss.backward();
        joint_opt.step(&all_params, Some(5.0));
    }

    // Deploy via JSON checkpoint and test on UNSEEN TLS with realistic 1,000-shot noise!
    let deployed = AutonomousQPUStabilizer::from_json(&stab.to_json().unwrap()).unwrap();
    let unseen_we = 0.48f32;
    let unseen_g = 0.88f32;
    let noisy_fp = measure_fingerprint(unseen_we, unseen_g, 1000, 999);

    let fid = no_grad(|| {
        let (_hat, (px, py, pz)) = deployed
            .stabilize_from_measurements(ws, &noisy_fp, xi, yi, zi.clone())
            .unwrap();
        let evolved_se = lindblad_evolve_driven_adjoint_batch(
            &cardinal_se,
            &[
                (scalar(ws), zi),
                (scalar(unseen_we), iz),
                (scalar(unseen_g), swap_op),
            ],
            &[px, py, pz],
            &[(scalar(0.02), sm_i), (scalar(0.10), i_sm)],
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

    assert!(
        fid > 0.96,
        "expected autonomous noisy-shot unseen TLS Haar F_avg > 0.96, got {fid}"
    );
}

#[test]
fn universal_compiler_beats_naive_in_non_markovian_rb() {
    use darkforest_core::quantum::{
        cardinal_states_1q, evaluate_non_markovian_sequence, gate_process_infidelity_1q,
        lindblad_evolve_driven_adjoint_batch, naive_gate_pulses, sample_rb_sequence, NativeGate,
        UniversalGateCompiler,
    };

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
    let slices = 10usize;
    let dt = 0.10f32;
    let ws = 0.30f32;

    let compiler = UniversalGateCompiler::new(32, slices, 5.5, 101).unwrap();
    let params = compiler.parameters();
    let mut opt = AdamW::new(0.03, 0.9, 0.999, 1e-8, 0.0);

    // Train a single gate-conditioned MLP across all 4 native gates {X, Y, H, SX}
    // over a range of drifting TLS defects
    let train_tls = [(0.20f32, 0.65f32), (0.55, 0.65), (0.20, 0.95), (0.55, 0.95)];
    for _ in 0..55 {
        opt.zero_grad(&params);
        let mut total_loss: Option<Value> = None;
        let mut count = 0usize;
        for &(we, g_swap) in &train_tls {
            for &gate in &NativeGate::ALL {
                let (px, py, pz) = compiler
                    .compile_gate(gate, ws, we, g_swap, xi.clone(), yi.clone(), zi.clone())
                    .unwrap();
                let evolved_se = lindblad_evolve_driven_adjoint_batch(
                    &cardinal_se,
                    &[
                        (scalar(ws), zi.clone()),
                        (scalar(we), iz.clone()),
                        (scalar(g_swap), swap_op.clone()),
                    ],
                    &[px, py, pz],
                    &[(scalar(0.015), sm_i.clone()), (scalar(0.08), i_sm.clone())],
                    dt,
                    slices,
                    2,
                )
                .unwrap();
                let evolved_s: Vec<ComplexValue> = evolved_se
                    .iter()
                    .map(|r| partial_trace_env(r, 2, 2).unwrap())
                    .collect();
                let infid = gate_process_infidelity_1q(&evolved_s, &gate.unitary()).unwrap();
                total_loss = Some(match total_loss {
                    None => infid,
                    Some(acc) => acc.add(&infid).unwrap(),
                });
                count += 1;
            }
        }
        let loss = total_loss.unwrap().scale(1.0 / (count as f32)).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    // Evaluate depth-8 Non-Markovian RB (TLS NEVER reset between gates!) on UNSEEN TLS
    let (unseen_we, unseen_g) = (0.38f32, 0.80f32);
    let mut naive_sum = 0.0f32;
    let mut neural_sum = 0.0f32;
    let n_circuits = 4usize;

    for c in 0..n_circuits {
        let seq = sample_rb_sequence(8, 500 + c as u64);
        naive_sum += evaluate_non_markovian_sequence(
            &seq,
            ws,
            unseen_we,
            unseen_g,
            0.015,
            0.08,
            slices,
            dt,
            |g| naive_gate_pulses(g, slices, dt, xi.clone(), yi.clone(), zi.clone()),
        )
        .unwrap();

        neural_sum += evaluate_non_markovian_sequence(
            &seq,
            ws,
            unseen_we,
            unseen_g,
            0.015,
            0.08,
            slices,
            dt,
            |g| {
                compiler
                    .compile_gate(g, ws, unseen_we, unseen_g, xi.clone(), yi.clone(), zi.clone())
                    .unwrap()
            },
        )
        .unwrap();
    }

    let naive_avg = naive_sum / (n_circuits as f32);
    let neural_avg = neural_sum / (n_circuits as f32);
    assert!(
        neural_avg > 0.85 && neural_avg > naive_avg + 0.25,
        "expected Neural Universal Compiler depth-8 RB ({neural_avg:.4}) >> Naive ({naive_avg:.4})"
    );
}

#[test]
fn expm_unitary_and_frechet_adjoint_match_finite_differences_on_stiff_hamiltonian() {
    use darkforest_core::quantum::{unitary_evolve_expm_adjoint, unitary_from_hamiltonian};

    // Stiff 2-qubit Hamiltonian with large coupling & dt=2.5 (where single-step RK4 explodes)
    let zi = pauli_string("ZI").unwrap();
    let xx = pauli_string("XX").unwrap();
    let iz = pauli_string("IZ").unwrap();
    let obs = pauli_string("YI").unwrap();
    let rho0 = state_plus().kron(&state_one()).unwrap();

    let (w0_v, g_v, w1_v) = (3.4f32, 4.2f32, -2.7f32);
    let dt = 2.5f32;

    // 1. Check strict unitarity U† U == I
    let h = PauliHamiltonian::new(vec![
        (scalar(w0_v), zi.clone()),
        (scalar(g_v), xx.clone()),
        (scalar(w1_v), iz.clone()),
    ])
    .build()
    .unwrap();
    let u = unitary_from_hamiltonian(&h, dt).unwrap();
    let err_u = u
        .dagger()
        .unwrap()
        .matmul(&u)
        .unwrap()
        .sub(&ComplexValue::eye(4))
        .unwrap()
        .frobenius_norm_sq()
        .unwrap()
        .tensor()
        .get(0);
    assert!(err_u < 1e-10, "expm must be strictly unitary, err={err_u}");

    // 2. Check Fréchet adjoint gradients against central finite differences
    let eval = |w0: f32, g: f32, w1: f32| -> f32 {
        no_grad(|| {
            let rho_t = unitary_evolve_expm_adjoint(
                &rho0,
                &[
                    (scalar(w0), zi.clone()),
                    (scalar(g), xx.clone()),
                    (scalar(w1), iz.clone()),
                ],
                dt,
            )
            .unwrap();
            rho_t.expectation(&obs).unwrap().tensor().get(0)
        })
    };

    let w0 = scalar(w0_v);
    let g = scalar(g_v);
    let w1 = scalar(w1_v);
    let rho_t = unitary_evolve_expm_adjoint(
        &rho0,
        &[
            (w0.clone(), zi.clone()),
            (g.clone(), xx.clone()),
            (w1.clone(), iz.clone()),
        ],
        dt,
    )
    .unwrap();
    // Exact purity preservation Tr(ρ^2) == 1.0
    let purity = rho_t.purity().unwrap().tensor().get(0);
    assert!((purity - 1.0).abs() < 1e-5, "unitary expm must preserve purity, got {purity}");

    let loss = rho_t.expectation(&obs).unwrap();
    loss.backward();

    let eps = 1e-3f32;
    let num_w0 = (eval(w0_v + eps, g_v, w1_v) - eval(w0_v - eps, g_v, w1_v)) / (2.0 * eps);
    let num_g = (eval(w0_v, g_v + eps, w1_v) - eval(w0_v, g_v - eps, w1_v)) / (2.0 * eps);
    let num_w1 = (eval(w0_v, g_v, w1_v + eps) - eval(w0_v, g_v, w1_v - eps)) / (2.0 * eps);

    assert!((w0.grad()[0] - num_w0).abs() < 3e-3, "w0: {} vs {num_w0}", w0.grad()[0]);
    assert!((g.grad()[0] - num_g).abs() < 3e-3, "g: {} vs {num_g}", g.grad()[0]);
    assert!((w1.grad()[0] - num_w1).abs() < 3e-3, "w1: {} vs {num_w1}", w1.grad()[0]);
}

#[test]
fn neural_2q_compiler_zero_shot_cz_under_unseen_crosstalk_and_tls() {
    use darkforest_core::quantum::{
        gate_cz, gate_process_infidelity_2q, lindblad_evolve_driven_adjoint_batch, pauli_basis_2q,
        Neural2QGateCompiler,
    };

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
    let (w0, w1, gq, gt) = (0.30f32, -0.25f32, 0.01f32, 0.08f32);
    let slices = 8usize;
    let dt = 0.14f32;

    let train_grid = [
        (0.05f32, 0.20f32, 0.30f32),
        (0.25, 0.20, 0.30),
        (0.05, 0.20, 0.55),
        (0.25, 0.20, 0.55),
    ];

    let compiler = Neural2QGateCompiler::new(24, slices, 5.0, 77).unwrap();
    let params = compiler.parameters();
    let mut opt = AdamW::new(0.035, 0.9, 0.999, 1e-8, 0.0);

    for _ in 0..45 {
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
                    (scalar(gq), sm_q0.clone()),
                    (scalar(gq), sm_q1.clone()),
                    (scalar(gt), sm_tls.clone()),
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
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    // Reload via JSON and verify zero-shot 2Q CZ fidelity on unseen (J_ZZ=0.15, g_TLS=0.42)
    let restored = Neural2QGateCompiler::from_json(&compiler.to_json().unwrap()).unwrap();
    let fid = no_grad(|| {
        let (p_zz, p_xy, p_z0, p_z1) = restored
            .compile_cz(0.15, 0.20, 0.42, zzi.clone(), xy_q01, zii.clone(), izi.clone())
            .unwrap();
        let evolved_se = lindblad_evolve_driven_adjoint_batch(
            &basis_se,
            &[
                (scalar(w0), zii),
                (scalar(w1), izi),
                (scalar(0.15), zzi),
                (scalar(0.20), iiz),
                (scalar(0.42), tls_swap),
            ],
            &[p_zz, p_xy, p_z0, p_z1],
            &[(scalar(gq), sm_q0), (scalar(gq), sm_q1), (scalar(gt), sm_tls)],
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

    assert!(
        fid > 0.94,
        "expected zero-shot 2Q CZ Haar F_avg > 0.94 on unseen crosstalk+TLS, got {fid}"
    );
}

#[test]
fn neural_qec_decoder_beats_majority_vote_under_correlated_crosstalk() {
    use darkforest_core::quantum::{
        apply_correlated_qec_noise, decode_majority_vote_3q, encode_repetition_3q,
        NeuralQECDecoder,
    };

    let logical_zero = encode_repetition_3q(1.0, 0.0, 0.0, 0.0).unwrap();

    // Correlated Q0-Q1 crosstalk burst regime: p_pair_01 = 0.20 >> p_single = 0.02
    let (ps, p01, p12) = (0.02f32, 0.20f32, 0.01f32);
    let ctx = [ps, p01, p12];

    let rho_noisy = no_grad(|| apply_correlated_qec_noise(&logical_zero, ps, p01, p12).unwrap());
    let lut_fid = no_grad(|| {
        decode_majority_vote_3q(&rho_noisy)
            .unwrap()
            .expectation(&logical_zero)
            .unwrap()
            .tensor()
            .get(0)
    });

    let decoder = NeuralQECDecoder::new(3, 16, 2026).unwrap();
    let params = decoder.parameters();
    let mut opt = AdamW::new(0.10, 0.9, 0.999, 1e-8, 0.0);

    for _ in 0..45 {
        opt.zero_grad(&params);
        let rho_rec = decoder.decode_channel(&rho_noisy, &ctx).unwrap();
        let loss = pure_state_infidelity(&rho_rec, &logical_zero).unwrap();
        loss.backward();
        opt.step(&params, Some(5.0));
    }

    let (nn_fid, tr_val) = no_grad(|| {
        let rho_rec = decoder.decode_channel(&rho_noisy, &ctx).unwrap();
        (
            rho_rec.expectation(&logical_zero).unwrap().tensor().get(0),
            rho_rec.trace_real().unwrap().tensor().get(0),
        )
    });

    // CPTP trace preservation & dramatic improvement over textbook Majority-Vote LUT
    assert!((tr_val - 1.0).abs() < 1e-5, "QEC channel must preserve Tr(ρ)=1, got {tr_val}");
    assert!(
        nn_fid > 0.95 && nn_fid > lut_fid + 0.15,
        "expected Neural QEC ({nn_fid:.4}) >> Majority-Vote LUT ({lut_fid:.4}) under correlated bursts"
    );
}

#[test]
fn pec_and_richardson_zne_cancel_depolarizing_and_dephasing_noise() {
    use darkforest_core::quantum::{
        apply_pec_expectation, learn_pec_quasi_probabilities, pauli_i, richardson_zne,
    };

    // 1. PEC on a 15% depolarizing channel applied to |+>
    let p_err = 0.15f32;
    let noisy_paulis = no_grad(|| {
        let k = depolarizing_kraus(&scalar(p_err)).unwrap();
        [
            apply_kraus(&pauli_i(), &k).unwrap(),
            apply_kraus(&pauli_x(), &k).unwrap(),
            apply_kraus(&pauli_y(), &k).unwrap(),
            apply_kraus(&pauli_z(), &k).unwrap(),
        ]
    });

    let pec = learn_pec_quasi_probabilities(&noisy_paulis, 120).unwrap();
    assert!(
        pec.residual_error < 1e-4,
        "PEC inversion residual should be near 0, got {}",
        pec.residual_error
    );

    let rho_noisy = no_grad(|| {
        let k = depolarizing_kraus(&scalar(p_err)).unwrap();
        apply_kraus(&state_plus(), &k).unwrap()
    });
    let raw_x = rho_noisy.expectation(&pauli_x()).unwrap().tensor().get(0);
    let mit_x = apply_pec_expectation(&rho_noisy, &pauli_x(), &pec).unwrap();
    assert!((raw_x - 0.8).abs() < 0.05, "raw_x={raw_x}");
    assert!(
        (mit_x - 1.0).abs() < 5e-3,
        "PEC mitigated <X> should recover ideal 1.0, got {mit_x}"
    );

    // 2. Richardson ZNE across noise scales λ ∈ {1.0, 2.0, 3.0} on dephasing Lindblad evolution
    let lambdas = [1.0f32, 2.0, 3.0];
    let exps: Vec<f32> = no_grad(|| {
        lambdas
            .iter()
            .map(|&lam| {
                let rho_t = lindblad_evolve_adjoint(
                    &state_plus(),
                    &[(scalar(0.0), pauli_z())],
                    &[(scalar(0.06 * lam), pauli_z())],
                    0.1,
                    8,
                )
                .unwrap();
                rho_t.expectation(&pauli_x()).unwrap().tensor().get(0)
            })
            .collect()
    });
    let zne_x = richardson_zne(&lambdas, &exps).unwrap();
    assert!(
        (1.0 - zne_x).abs() < (1.0 - exps[0]).abs() * 0.15,
        "Richardson ZNE ({zne_x:.4}) must cut error dramatically vs raw ({:.4})",
        exps[0]
    );
}

#[test]
fn slow_loop_tracks_drifting_single_qubit_error_rate() {
    use darkforest_core::quantum::{
        drifting_error_rate, FastSingleQubitDecider, SlowDriftTracker,
    };

    let total_windows = 60usize;
    let shots_per_window = 300u32;
    let init_p = drifting_error_rate(0, total_windows, true);

    let static_fast = FastSingleQubitDecider::new(init_p);
    let mut adaptive_fast = FastSingleQubitDecider::new(init_p);
    let mut slow_loop = SlowDriftTracker::new(init_p, 0.12, 8).unwrap();

    let mut static_sq_err = 0.0f32;
    let mut adaptive_sq_err = 0.0f32;
    let mut static_nll_sum = 0.0f32;
    let mut adaptive_nll_sum = 0.0f32;

    for t in 0..total_windows {
        let p_true = drifting_error_rate(t, total_windows, true);
        let probs = [p_true, 1.0 - p_true];

        // Separate held-out test batch (evaluated BEFORE updating for window t: no lookahead)
        let test_c = sample_shots(&probs, shots_per_window, 10_000 + t as u64);
        let test_counts = [test_c[0], test_c[1]];

        static_sq_err += (static_fast.est_error_rate - p_true).powi(2);
        adaptive_sq_err += (adaptive_fast.est_error_rate - p_true).powi(2);
        static_nll_sum += static_fast.eval_nll(test_counts);
        adaptive_nll_sum += adaptive_fast.eval_nll(test_counts);

        // Training batch for the slow autograd loop -> updates fast loop
        let train_c = sample_shots(&probs, shots_per_window, 20_000 + t as u64);
        let new_p = slow_loop
            .observe_window_and_update([train_c[0], train_c[1]])
            .unwrap();
        adaptive_fast.update_from_slow_loop(new_p);
    }

    let static_rmse = (static_sq_err / (total_windows as f32)).sqrt();
    let adaptive_rmse = (adaptive_sq_err / (total_windows as f32)).sqrt();
    let static_nll = static_nll_sum / (total_windows as f32);
    let adaptive_nll = adaptive_nll_sum / (total_windows as f32);

    assert!(
        adaptive_rmse < 0.035 && adaptive_rmse < static_rmse * 0.45,
        "slow loop RMSE ({adaptive_rmse:.4}) should track drift much better than static ({static_rmse:.4})"
    );
    assert!(
        adaptive_nll < static_nll - 0.01,
        "adaptive fast-loop NLL ({adaptive_nll:.4}) should beat static ({static_nll:.4})"
    );
}

#[test]
fn fast_slow_3q_lut_tracks_drifting_correlated_crosstalk() {
    use darkforest_core::quantum::{
        drifting_3q_noise_schedule, Fast3QubitLUTDecoder, Slow3QubitDriftTracker,
    };

    let total_windows = 60usize;
    let test_shots = 500u32;
    let cal_shots = 400u32;

    let static_lut = Fast3QubitLUTDecoder::majority_vote();
    let mut adaptive_lut = Fast3QubitLUTDecoder::majority_vote();
    let mut slow_loop = Slow3QubitDriftTracker::new(0.25, 10).unwrap();

    let mut static_logical_errs = 0u64;
    let mut adaptive_logical_errs = 0u64;
    let mut total_test_shots = 0u64;

    for t in 0..total_windows {
        let regime = drifting_3q_noise_schedule(t, total_windows);
        let probs = regime.probs_from_zero();

        // 1. Held-out test QEC cycles (strictly BEFORE slow loop sees window t)
        let test_counts = sample_shots(&probs, test_shots, 30_000 + t as u64);
        for (bits, &cnt) in test_counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let b = bits as u8;
            if static_lut.decode(b) != 0 {
                static_logical_errs += cnt as u64;
            }
            if adaptive_lut.decode(b) != 0 {
                adaptive_logical_errs += cnt as u64;
            }
            total_test_shots += cnt as u64;
        }

        // 2. Separate calibration window -> Slow Autograd Loop -> pushes 4-byte LUT
        let cal_c = sample_shots(&probs, cal_shots, 40_000 + t as u64);
        let cal_arr: [u32; 8] = cal_c.try_into().unwrap();
        let new_lut = slow_loop.observe_window_and_update(&cal_arr).unwrap();
        adaptive_lut.update_lut(new_lut);
    }

    let static_ler = (static_logical_errs as f64) / (total_test_shots as f64);
    let adaptive_ler = (adaptive_logical_errs as f64) / (total_test_shots as f64);

    // Adaptive fast/slow split must cut logical error rate dramatically vs static LUT
    assert!(
        adaptive_ler < 0.045 && adaptive_ler < static_ler * 0.40,
        "adaptive 4-byte LUT LER ({adaptive_ler:.4}) should be << static LUT ({static_ler:.4})"
    );
}

#[test]
fn syndrome_only_5q_tracker_adapts_without_calibration_shots() {
    use darkforest_core::quantum::{
        drifting_5q_noise_schedule, syndrome_5q, Fast5QubitLUTDecoder, SyndromeOnly5QTracker,
    };

    let total_windows = 45usize;
    let shots_per_window = 600u32;

    let static_mwpm = Fast5QubitLUTDecoder::minimum_weight();
    let mut adaptive_lut = Fast5QubitLUTDecoder::minimum_weight();
    let mut slow_loop = SyndromeOnly5QTracker::new(0.25, 10).unwrap();

    let mut static_errs = 0u64;
    let mut adaptive_errs = 0u64;
    let mut total_shots = 0u64;

    for t in 0..total_windows {
        let regime = drifting_5q_noise_schedule(t, total_windows);
        let p32 = regime.error_probs_32();

        // Live QEC cycles: we evaluate held-out logical errors BEFORE slow loop updates,
        // and feed ONLY the 4-bit stabilizer syndromes (ZERO data-qubit info!) to the slow loop.
        let err_counts = sample_shots(&p32, shots_per_window, 50_000 + t as u64);
        let mut syn_counts = [0u32; 16];

        for (e, &cnt) in err_counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let bits = e as u8;
            syn_counts[syndrome_5q(bits)] += cnt;

            if static_mwpm.decode(bits) != 0 {
                static_errs += cnt as u64;
            }
            if adaptive_lut.decode(bits) != 0 {
                adaptive_errs += cnt as u64;
            }
            total_shots += cnt as u64;
        }

        let new_lut = slow_loop.observe_syndromes_and_update(&syn_counts).unwrap();
        adaptive_lut.update_lut(new_lut);
    }

    let static_ler = (static_errs as f64) / (total_shots as f64);
    let adaptive_ler = (adaptive_errs as f64) / (total_shots as f64);

    assert!(
        adaptive_ler < static_ler * 0.72,
        "syndrome-only adaptive 16-byte LUT LER ({adaptive_ler:.4}) should beat static MWPM ({static_ler:.4})"
    );
}

#[test]
fn inhomogeneous_syndrome_autograd_matches_finite_diff() {
    use darkforest_core::quantum::differentiable_inhomogeneous_syndrome_probs;

    let pq_vals = [0.04f32, 0.22, 0.15, 0.06, 0.03];
    let pp_vals = [0.02f32, 0.11, 0.03, 0.01];
    let syn_counts: [u32; 16] = [
        210, 14, 9, 18, 12, 11, 45, 7, 16, 4, 34, 6, 72, 8, 15, 5,
    ];

    let eval_loss = |pq: &[f32; 5], pp: &[f32; 4]| -> f32 {
        no_grad(|| {
            let vq = [
                scalar(pq[0]),
                scalar(pq[1]),
                scalar(pq[2]),
                scalar(pq[3]),
                scalar(pq[4]),
            ];
            let vp = [scalar(pp[0]), scalar(pp[1]), scalar(pp[2]), scalar(pp[3])];
            let probs = differentiable_inhomogeneous_syndrome_probs(&vq, &vp).unwrap();
            shot_nll_loss(&probs, &syn_counts).unwrap().tensor().get(0)
        })
    };

    let vq = [
        scalar(pq_vals[0]),
        scalar(pq_vals[1]),
        scalar(pq_vals[2]),
        scalar(pq_vals[3]),
        scalar(pq_vals[4]),
    ];
    let vp = [
        scalar(pp_vals[0]),
        scalar(pp_vals[1]),
        scalar(pp_vals[2]),
        scalar(pp_vals[3]),
    ];
    let probs = differentiable_inhomogeneous_syndrome_probs(&vq, &vp).unwrap();
    let loss = shot_nll_loss(&probs, &syn_counts).unwrap();
    loss.backward();

    let eps = 1e-3f32;
    for k in 0..5 {
        let mut p_plus = pq_vals;
        let mut p_minus = pq_vals;
        p_plus[k] += eps;
        p_minus[k] -= eps;
        let fd = (eval_loss(&p_plus, &pp_vals) - eval_loss(&p_minus, &pp_vals)) / (2.0 * eps);
        let ag = vq[k].grad()[0];
        assert!(
            (ag - fd).abs() < 2e-2,
            "qubit {k} grad mismatch: autograd={ag:.5}, fd={fd:.5}"
        );
    }
    for k in 0..4 {
        let mut p_plus = pp_vals;
        let mut p_minus = pp_vals;
        p_plus[k] += eps;
        p_minus[k] -= eps;
        let fd = (eval_loss(&pq_vals, &p_plus) - eval_loss(&pq_vals, &p_minus)) / (2.0 * eps);
        let ag = vp[k].grad()[0];
        assert!(
            (ag - fd).abs() < 2e-2,
            "pair {k} grad mismatch: autograd={ag:.5}, fd={fd:.5}"
        );
    }
}

#[test]
fn self_healing_syndrome_to_pulse_qec_beats_decoder_only() {
    use darkforest_core::quantum::{
        drifting_5q_tls_schedule, syndrome_5q, train_self_healing_pulse_compiler,
        Fast5QubitLUTDecoder, InhomogeneousNoise5Q, QubitTlsOperators, SelfHealingQECSystem,
        SyndromeOnlyPerQubitTracker,
    };

    let ops = QubitTlsOperators::new_x_gate(10, 0.12).unwrap();
    let compiler = train_self_healing_pulse_compiler(&ops, 32, 110, 42).unwrap();
    let naive_pulses = ops.naive_x_pulses().unwrap();

    let total_windows = 36usize;
    let shots_per_window = 500u32;

    let static_mwpm = Fast5QubitLUTDecoder::minimum_weight();
    let mut dec_only_lut = Fast5QubitLUTDecoder::minimum_weight();
    let mut dec_only_tracker = SyndromeOnlyPerQubitTracker::new(0.28, 12).unwrap();
    let mut self_heal = SelfHealingQECSystem::new(compiler, &ops, 0.28, 12, 0.085).unwrap();

    let mut errs_static = 0u64;
    let mut errs_dec_only = 0u64;
    let mut errs_self_heal = 0u64;
    let mut total_shots = 0u64;
    let mut total_recompiles = 0usize;

    for t in 0..total_windows {
        let chip = drifting_5q_tls_schedule(t, total_windows);

        let mut p_static = [0.0f32; 5];
        let mut p_healed = [0.0f32; 5];
        for k in 0..5 {
            p_static[k] = ops
                .evaluate_gate_infidelity(chip.qubits[k], &naive_pulses)
                .unwrap();
            p_healed[k] = ops
                .evaluate_gate_infidelity(chip.qubits[k], &self_heal.active_pulses[k])
                .unwrap();
        }

        let reg_static = InhomogeneousNoise5Q {
            p_qubit: p_static,
            p_pair: chip.p_pair,
        };
        let reg_healed = InhomogeneousNoise5Q {
            p_qubit: p_healed,
            p_pair: chip.p_pair,
        };

        let c_static = sample_shots(&reg_static.error_probs_32(), shots_per_window, 71_000 + t as u64);
        let mut syn_dec = [0u32; 16];
        for (e, &cnt) in c_static.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let bits = e as u8;
            syn_dec[syndrome_5q(bits)] += cnt;
            if static_mwpm.decode(bits) != 0 {
                errs_static += cnt as u64;
            }
            if dec_only_lut.decode(bits) != 0 {
                errs_dec_only += cnt as u64;
            }
        }

        let c_heal = sample_shots(&reg_healed.error_probs_32(), shots_per_window, 81_000 + t as u64);
        let mut syn_heal = [0u32; 16];
        for (e, &cnt) in c_heal.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let bits = e as u8;
            syn_heal[syndrome_5q(bits)] += cnt;
            if self_heal.fast_decoder.decode(bits) != 0 {
                errs_self_heal += cnt as u64;
            }
        }

        total_shots += shots_per_window as u64;

        let new_lut = dec_only_tracker.observe_syndromes_and_update(&syn_dec).unwrap();
        dec_only_lut.update_lut(new_lut);

        let report = self_heal.observe_and_heal(&syn_heal, &ops).unwrap();
        total_recompiles += report.recompiled_qubits.len();
    }

    let ler_static = (errs_static as f64) / (total_shots as f64);
    let ler_dec = (errs_dec_only as f64) / (total_shots as f64);
    let ler_heal = (errs_self_heal as f64) / (total_shots as f64);

    assert!(total_recompiles > 0, "expected live syndrome-triggered pulse recompilations");
    assert!(
        ler_heal < ler_static * 0.50,
        "self-healing QEC LER ({ler_heal:.4}) should cut static MWPM ({ler_static:.4}) by >2x"
    );
    assert!(
        ler_heal < ler_dec * 0.65,
        "self-healing QEC LER ({ler_heal:.4}) should significantly beat decoder-only adaptive ({ler_dec:.4})"
    );
}

#[test]
fn surface_code_3d_dem_autograd_matches_finite_diff() {
    use darkforest_core::quantum::{differentiable_dem_moment_loss, SurfaceCode3DDem};

    let dem = SurfaceCode3DDem::rotated_d3(2);
    let n_edges = dem.edges.len();
    let true_p: Vec<f32> = (0..n_edges)
        .map(|i| 0.03 + 0.08 * ((i % 5) as f32) / 4.0)
        .collect();
    let shots = dem.sample_shots(&true_p, 800, 99_001);
    let masks: Vec<u64> = shots.iter().map(|&(m, _)| m).collect();
    let (emp_mu, emp_corrs) = dem.empirical_moments(&masks);

    let test_p: Vec<f32> = (0..n_edges)
        .map(|i| 0.05 + 0.04 * ((i % 3) as f32))
        .collect();

    let eval_loss = |p: &[f32]| -> f32 {
        no_grad(|| {
            let vals: Vec<Value> = p.iter().map(|&v| scalar(v)).collect();
            differentiable_dem_moment_loss(&dem, &vals, &emp_mu, &emp_corrs)
                .unwrap()
                .tensor()
                .get(0)
        })
    };

    let vals: Vec<Value> = test_p.iter().map(|&v| scalar(v)).collect();
    let loss = differentiable_dem_moment_loss(&dem, &vals, &emp_mu, &emp_corrs).unwrap();
    loss.backward();

    let eps = 1e-3f32;
    // Check a representative spread across space-like, time-like, and diagonal hook edges
    for &idx in &[0usize, 4, 10, n_edges - 8, n_edges - 1] {
        let mut p_plus = test_p.clone();
        let mut p_minus = test_p.clone();
        p_plus[idx] += eps;
        p_minus[idx] -= eps;
        let fd = (eval_loss(&p_plus) - eval_loss(&p_minus)) / (2.0 * eps);
        let ag = vals[idx].grad()[0];
        assert!(
            (ag - fd).abs() < 2e-3,
            "3D DEM edge {idx} grad mismatch: autograd={ag:.6}, fd={fd:.6}"
        );
    }
}

#[test]
fn surface_code_3d_calibration_free_tracker_beats_static_mwpm() {
    use darkforest_core::quantum::{
        drifting_surface_code_3d_schedule, FastSurfaceCodeDecoder, SurfaceCode3DDem,
        SurfaceCode3DTracker,
    };

    let dem = SurfaceCode3DDem::rotated_d3(3);
    let uniform_p = vec![0.02f32; dem.edges.len()];
    let static_dec = FastSurfaceCodeDecoder::from_edge_probs(&dem, &uniform_p);
    let mut adaptive_dec = FastSurfaceCodeDecoder::from_edge_probs(&dem, &uniform_p);
    let mut tracker = SurfaceCode3DTracker::new(0.25, 14).unwrap();

    let total_windows = 24usize;
    let shots_per_window = 900u32;
    let mut errs_static = 0u64;
    let mut errs_adapt = 0u64;

    for t in 0..total_windows {
        let true_p = drifting_surface_code_3d_schedule(&dem, t, total_windows);
        let shots = dem.sample_shots(&true_p, shots_per_window, 130_000 + t as u64);
        let mut masks = Vec::with_capacity(shots.len());
        for &(m, flip) in &shots {
            masks.push(m);
            if static_dec.decode(m) != flip {
                errs_static += 1;
            }
            if adaptive_dec.decode(m) != flip {
                errs_adapt += 1;
            }
        }
        let (inferred_p, _) = tracker.observe_detectors_and_update(&dem, &masks).unwrap();
        adaptive_dec.update_weights(&dem, &inferred_p);
    }

    assert!(
        (errs_adapt as f64) < (errs_static as f64) * 0.78,
        "3D surface code adaptive DEM ({errs_adapt}) should significantly beat static MWPM ({errs_static})"
    );
}

#[test]
fn awg_hardware_export_and_syndrome_log_roundtrip() {
    use darkforest_core::quantum::{
        CompiledAwgWaveform, HardwarePulseConfig, QubitTlsOperators, SyndromeLogDataset,
    };

    let ops = QubitTlsOperators::new_x_gate(8, 0.12).unwrap();
    let naive = ops.naive_x_pulses().unwrap();
    let cfg = HardwarePulseConfig {
        sample_rate_ghz: 2.0,
        dac_bits: 14,
        max_amplitude: 6.0,
        if_freq_ghz: 0.125,
        slice_duration_ns: 4.0,
        cryo_preemphasis_tau_ns: Some(0.5),
    };

    let wf = CompiledAwgWaveform::compile_from_pulses(&naive, cfg).unwrap();
    assert_eq!(wf.num_samples, 8 * 8); // 8 slices * (4 ns * 2 GS/s)
    let max_code = (1i16 << 13) - 1;
    assert!(wf.i_dac.iter().all(|&c| c.abs() <= max_code));
    assert!(wf.q_dac.iter().all(|&c| c.abs() <= max_code));
    assert_eq!(wf.interleaved_iq_dma_i16().len(), wf.num_samples * 2);

    let qick = wf.to_qick_json(0, Some(1)).unwrap();
    assert!(qick.contains("qick_rfsoc_v1"));
    let opx = wf.to_opx_json("qubit0", "x180").unwrap();
    assert!(opx.contains("qm_opx_qua_v1"));
    let qiskit = wf.to_qiskit_pulse_json(0, "x").unwrap();
    assert!(qiskit.contains("qiskit_openpulse_v1"));

    // Stim .01 ASCII & .b8 binary syndrome log roundtrip
    let ascii = "# comment\n1001000000000001\n0100100000000010\n";
    let ds = SyndromeLogDataset::from_01_ascii(ascii, 16).unwrap();
    assert_eq!(ds.shots.len(), 2);
    assert_eq!(ds.shots[0], 0b1000_0000_0000_1001u64);
    assert_eq!(ds.shots[1], 0b0100_0000_0001_0010u64);

    let b8 = ds.to_b8_bytes();
    assert_eq!(b8.len(), 4);
    let ds2 = SyndromeLogDataset::from_b8_bytes(&b8, 16).unwrap();
    assert_eq!(ds.shots, ds2.shots);
}

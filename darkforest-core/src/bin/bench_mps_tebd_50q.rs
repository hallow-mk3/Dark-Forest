//! Benchmark Dark Forest's Differentiable 10–50 Qubit MPS / Open-Quantum-System TEBD Solver
//! (breaking the dense `64×64` 6-qubit exponential wall!).
//!
//! Simulates 10Q, 20Q, 30Q, and 50Q interacting superconducting qubit chains
//! ($2^{50} = 1.12 \times 10^{15}$ Hilbert-space dimension!) with ZZ crosstalk,
//! local $T_1/T_\phi$ noise trajectories, entanglement entropy tracking, and
//! differentiable multi-qubit pulse optimization.
//!
//! Usage:
//!   cargo run --release -p darkforest-core --bin bench_mps_tebd_50q

use darkforest_core::quantum::{mps_tebd_loss_and_grad, MpsState};
use std::time::Instant;

fn main() {
    println!("==========================================================================================");
    println!("  Dark Forest Quantum Tensor-Network Engine: Differentiable 10Q -> 50Q MPS / TEBD Solver");
    println!("  (Breaking the dense 64x64 6-qubit wall — up to 2^50 = 1.12e15 Hilbert space!)");
    println!("==========================================================================================");

    println!(
        "\n  {:>8} | {:>14} | {:>8} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Qubits N", "Hilbert 2^N", "Max chi", "MPS RAM", "TEBD Time", "Max S_vN", "Trunc Err"
    );
    println!("  ---------+----------------+----------+------------+------------+------------+-----------");

    for &n in &[10usize, 20, 30, 50] {
        let max_bond = 8usize;
        let wx: Vec<f64> = (0..n).map(|i| 1.1 + 0.1 * ((i % 3) as f64)).collect();
        let wz: Vec<f64> = (0..n).map(|i| 0.15 * if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let jz = vec![0.35f64; n - 1];

        let t0 = Instant::now();
        let mut mps = MpsState::zero_state(n, max_bond);
        mps.evolve_tebd_2nd_order(&wx, &wz, &jz, 0.08, 10);
        let mut rng = 0xCAFE_BABEu64 + n as u64;
        mps.apply_open_system_noise_step(0.02, 0.03, 0.08, &mut rng);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        let max_s = mps
            .last_bond_entropy
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        let hilbert = format!("2^{n} (~{:.1e})", 2.0f64.powi(n as i32));
        println!(
            "  {:>8} | {:>14} | {:>8} | {:>7.1} KB | {:>8.2}ms | {:>10.4} | {:>9.2e}",
            n,
            hilbert,
            mps.current_max_bond(),
            (mps.memory_bytes() as f64) / 1024.0,
            elapsed_ms,
            max_s,
            mps.total_truncation_err
        );
    }

    // Differentiable 20-qubit pulse optimization (2^20 = 1,048,576 Hilbert space!)
    println!("\n  [Differentiable 20-Qubit Interacting Pulse Optimization (ZZ crosstalk = 0.25)]");
    let n_opt = 20usize;
    let mut wx = vec![0.4f64; n_opt];
    let wz = vec![0.12f64; n_opt];
    let jz = vec![0.25f64; n_opt - 1];
    let target_z = vec![-0.9f64; n_opt];
    let t_opt = Instant::now();
    let (loss0, _) = mps_tebd_loss_and_grad(n_opt, 4, &wx, &wz, &jz, &target_z, 0.2, 5);
    let mut final_loss = loss0;
    for step in 0..15 {
        let (l, grads) = mps_tebd_loss_and_grad(n_opt, 4, &wx, &wz, &jz, &target_z, 0.2, 5);
        final_loss = l;
        for i in 0..n_opt {
            wx[i] -= (1.5 * n_opt as f64) * grads[i];
        }
        if step % 5 == 0 || step == 14 {
            println!("    iter {:2}/15 | 20Q target <Z> MSE = {:.6}", step + 1, l);
        }
    }
    println!(
        "  20Q Pulse Optimization: MSE {:.6} -> {:.6} ({:.1}x reduction) in {:.2}s!",
        loss0,
        final_loss,
        loss0 / final_loss.max(1e-9),
        t_opt.elapsed().as_secs_f64()
    );
}

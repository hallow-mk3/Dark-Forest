//! Dark Forest — Non-Markovian Randomized Benchmarking (RB) under Persistent Hidden-TLS
//!
//! Trains a single `UniversalGateCompiler` MLP across the entire 1-qubit gate set
//! `{X, Y, H, SX}` (zero supervised pulse labels), then executes **deep random
//! multi-gate circuits (depth L = 1, 2, 4, 8, 12, 16)** continuously on a persistent
//! 4×4 `Qubit ⊗ Hidden-TLS` hardware simulator (NEVER resetting the TLS between gates!)
//! at an **UNSEEN spectrally-diffused TLS defect**.
//!
//! Compares RB survival fidelity `F(L)` and Effective Error Per Gate (EPG) for:
//! - Standard resonant pulses (catastrophic non-Markovian error buildup)
//! - Dark Forest Universal Neural Quantum Compiler (~35 µs / gate compilation)

use darkforest_core::autograd::{no_grad, Value};
use darkforest_core::optimizer::AdamW;
use darkforest_core::quantum::{
    cardinal_states_1q, estimate_epg_from_survival, evaluate_non_markovian_sequence,
    gate_process_infidelity_1q, lindblad_evolve_driven_adjoint_batch, naive_gate_pulses,
    partial_trace_env, pauli_string, sample_rb_sequence, state_zero, ComplexValue, ControlPulse,
    NativeGate, UniversalGateCompiler,
};
use darkforest_core::Tensor;
use std::time::Instant;

fn scalar(v: f32) -> Value {
    Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap())
}

fn main() {
    println!("=================================================================================");
    println!("  DARK FOREST: Non-Markovian Randomized Benchmarking (Persistent Hidden-TLS)");
    println!("=================================================================================\n");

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
    let gs = 0.015f32;
    let ge = 0.08f32;

    let compiler = UniversalGateCompiler::new(32, slices, 5.5, 101).unwrap();
    let params = compiler.parameters();
    let mut opt = AdamW::new(0.03, 0.9, 0.999, 1e-8, 0.0);

    // Train single gate-conditioned MLP across ALL 4 gates {X, Y, H, SX} on a 2x2 TLS grid
    let train_tls = [(0.20f32, 0.65f32), (0.55, 0.65), (0.20, 0.95), (0.55, 0.95)];
    let t_train = Instant::now();
    for epoch in 1..=65 {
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
                    &[(scalar(gs), sm_i.clone()), (scalar(ge), i_sm.clone())],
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
        let mean_fid = 1.0 - loss.tensor().get(0);
        loss.backward();
        opt.step(&params, Some(5.0));

        if epoch == 1 || epoch == 30 || epoch == 65 {
            println!(
                "  Train epoch {:2} | mean 4-gate {{X,Y,H,SX}} Haar F_avg = {:.4}",
                epoch, mean_fid
            );
        }
    }
    let ckpt_kb = (compiler.to_json().unwrap().len() as f64) / 1024.0;
    println!(
        "  Universal 4-gate compiler trained in {:.2} s | checkpoint size: {:.1} KB\n",
        t_train.elapsed().as_secs_f64(),
        ckpt_kb
    );

    // Benchmark on UNSEEN drifting TLS defect: (ω_E = 0.38, g_swap = 0.80)
    let (unseen_we, unseen_g) = (0.38f32, 0.80f32);
    let t_comp = Instant::now();
    let compiled_table: Vec<(ControlPulse, ControlPulse, ControlPulse)> = no_grad(|| {
        NativeGate::ALL
            .iter()
            .map(|&g| {
                compiler
                    .compile_gate(g, ws, unseen_we, unseen_g, xi.clone(), yi.clone(), zi.clone())
                    .unwrap()
            })
            .collect()
    });
    let per_gate_us = t_comp.elapsed().as_secs_f64() * 1e6 / 4.0;
    println!(
        "  Compiled full {{X, Y, H, SX}} gate set for UNSEEN TLS (ω_E={unseen_we:.2}, g={unseen_g:.2}) in {:.1} µs/gate\n",
        per_gate_us
    );

    let depths = [1usize, 2, 4, 8, 12, 16];
    let circuits_per_depth = 8usize;

    println!("  Depth L | Naive Survival F(L) | Dark Forest F(L) | Naive EPG | Dark Forest EPG");
    println!("  --------+---------------------+------------------+-----------+----------------");

    for &depth in &depths {
        let mut naive_sum = 0.0f32;
        let mut df_sum = 0.0f32;

        for c in 0..circuits_per_depth {
            let seq = sample_rb_sequence(depth, (depth as u64) * 1000 + c as u64);
            naive_sum += evaluate_non_markovian_sequence(
                &seq,
                ws,
                unseen_we,
                unseen_g,
                gs,
                ge,
                slices,
                dt,
                |g| naive_gate_pulses(g, slices, dt, xi.clone(), yi.clone(), zi.clone()),
            )
            .unwrap();

            df_sum += evaluate_non_markovian_sequence(
                &seq,
                ws,
                unseen_we,
                unseen_g,
                gs,
                ge,
                slices,
                dt,
                |g| compiled_table[g as usize].clone(),
            )
            .unwrap();
        }

        let naive_f = naive_sum / (circuits_per_depth as f32);
        let df_f = df_sum / (circuits_per_depth as f32);
        let naive_epg = estimate_epg_from_survival(naive_f, depth);
        let df_epg = estimate_epg_from_survival(df_f, depth);

        println!(
            "  {:7} | {:19.4} | {:16.4} | {:8.2}% | {:14.2}%",
            depth,
            naive_f,
            df_f,
            naive_epg * 100.0,
            df_epg * 100.0
        );
    }
}

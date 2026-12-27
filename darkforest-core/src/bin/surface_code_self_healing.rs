//! Closed-Loop Rotated Surface-Code QEC <-> Differentiable Lindblad TLS Self-Healing Benchmark.
//!
//! Demonstrates `DemPhysicsBridge`:
//!   Stim-Compiled Rotated Surface Code (d=3, R=3, 9 data qubits)
//!   -> Sudden Hidden-TLS Defect on a single data qubit (exact 4x4 Lindblad physics)
//!   -> Syndrome-Only Hotspot Localization (0 logical labels, 0 data-qubit readout)
//!   -> Exact 4x4 Lindblad TLS Coupling Inversion
//!   -> Zero-Shot NeuralQuantumController Pulse Synthesis (~30 us) + 14-bit IQ AWG Export
//!   -> Physical LER drop strictly BELOW even an Oracle-Weight Decoder-Only baseline!

use anyhow::Result;
use darkforest_core::quantum::DemPhysicsBridge;

fn main() -> Result<()> {
    println!("===========================================================================================");
    println!("  Dark Forest DemPhysicsBridge: Closed-Loop Surface-Code Syndrome-to-Pulse Self-Healing");
    println!("===========================================================================================");

    let report = DemPhysicsBridge::run_closed_loop_surface_code_experiment(
        3,    // distance (9 data qubits)
        3,    // rounds
        4,    // center data qubit Q4 hit by hidden TLS defect
        0.95, // strong hidden-TLS swap coupling
        4000, // zero-label syndrome calibration shots
        4000, // held-out evaluation shots
        42,
    )?;

    println!(
        "  Code Geometry         : rotated surface code d={}, R={} ({} data qubits)",
        report.distance,
        report.rounds,
        report.distance * report.distance
    );
    println!(
        "  TLS Localization      : true=Q{}, localized=Q{} (exact={})",
        report.drifted_qubit, report.localized_qubit, report.localization_exact
    );
    println!(
        "  Physical Gate Infid.  : {:.2}% -> {:.2}% ({:.2}x lower via {:.1} us neural pulse compile)",
        report.pre_heal_phys_infidelity * 100.0,
        report.post_heal_phys_infidelity * 100.0,
        report.pre_heal_phys_infidelity / report.post_heal_phys_infidelity.max(1e-9),
        report.compile_us
    );
    println!(
        "  AWG Waveform Export   : {} quantized 14-bit IQ samples (QICK/OPX ready)",
        report.awg_samples
    );
    println!("  -----------------------------------------------------------------------------------------");
    println!("  Static Uncalibrated Decoder LER         : {:5.2}%", report.static_ler);
    println!("  Oracle-Weight Decoder-Only LER (no heal): {:5.2}%", report.oracle_decoder_only_ler);
    println!(
        "  Dark Forest Self-Healing QEC LER        : {:5.2}%  ({:.2}x vs Static | {:.2}x vs Oracle!)",
        report.self_healing_ler,
        report.static_ler / report.self_healing_ler.max(1e-6),
        report.oracle_decoder_only_ler / report.self_healing_ler.max(1e-6)
    );
    println!("===========================================================================================");
    Ok(())
}

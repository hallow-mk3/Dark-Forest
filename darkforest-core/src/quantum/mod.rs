//! Quantum Physics Autograd Engine for Noisy Quantum Hardware.
//!
//! Provides complex-valued tensors with Wirtinger automatic differentiation,
//! Pauli/ladder operator builders, differentiable Lindblad master equations
//! (unrolled RK4, O(1)-graph `f64` adjoint, and Rayon-parallel batched adjoint),
//! non-Markovian partial trace & BLP information-backflow witnesses for
//! hidden-TLS discovery, cryogenic pulse distortion (FIR/exponential filters),
//! exact Bowdrey Haar-averaged gate fidelity, SPAM/readout error models with
//! finite-shot NLL, CPTP Kraus channels, and JSON hardware dataset I/O.

pub mod adjoint;
pub mod autonomous_qpu;
pub mod backend;
pub mod blossom_mwpm;
pub mod boundary_mps;
pub mod bp_mwpm;
pub mod channel;
pub mod complex;
pub mod dem_physics_bridge;
pub mod distortion;
pub mod drift_loop;
pub mod experiment_design;
pub mod expm;
pub mod hardware_export;
pub mod hardware_io;
pub mod hypergraph_decoder;
pub mod joint_mps;
pub mod lindblad;
pub mod measurement;
pub mod mitigation;
pub mod mps_tebd;
pub mod mwpm_sparse;
pub mod neural_2q;
pub mod neural_coset;
pub mod neural_delta_decoder;
pub mod neural_quantum;
pub mod non_markovian;
pub mod observables;
pub mod ops;
pub mod operators;
pub mod process;
pub mod pulse;
pub mod qec;
pub mod qec_5q_syndrome;
pub mod qec_ffi;
pub mod rb;
pub mod self_healing_qec;
pub mod sparse_blossom;
pub mod stim_dem;
pub mod streaming_qec;
pub mod surface_code_3d;

pub use adjoint::{
    lindblad_evolve_adjoint, lindblad_evolve_adjoint_batch, lindblad_evolve_driven_adjoint,
    lindblad_evolve_driven_adjoint_batch,
};
pub use autonomous_qpu::{AutonomousQPUStabilizer, StabilizerCheckpoint};
pub use backend::{BackendKind, CpuBpBackend, CpuLindbladBackend, QecBpBackend, QuantumLindbladBackend};
#[cfg(feature = "cuda")]
pub use backend::{CudaBpBackend, CudaLindbladBackend};
#[cfg(feature = "wgpu")]
pub use backend::{WgpuBpBackend, WgpuLindbladBackend};
pub use blossom_mwpm::{
    max_weight_matching_general, solve_surface_code_mwpm, solve_surface_code_mwpm_ws,
    BlossomWorkspace,
};
pub use boundary_mps::{BoundaryInterHook, BoundaryIntraEdge, BoundaryMpsDecoder};
pub use mwpm_sparse::{solve_pruned_components_mwpm_ws, SparseMwpmWorkspace};
pub use sparse_blossom::SparseBlossomWorkspace;
pub use bp_mwpm::{HyperEdge, JointHypergraphBp};
pub use channel::{
    amplitude_damping_kraus, apply_kraus, cptp_penalty, depolarizing_kraus, phase_damping_kraus,
};
pub use complex::{ComplexValue, WirtingerGrad};
pub use dem_physics_bridge::{
    DemPhysicsBridge, InvertedTlsEstimate, QubitHotspot, SurfaceCodeHealAction,
    SurfaceCodeSelfHealingReport,
};
pub use distortion::{exponential_distortion_kernel, fir_filter_pulse};
pub use drift_loop::{
    drifting_3q_noise_schedule, drifting_error_rate, syndrome_3q, Fast3QubitLUTDecoder,
    FastSingleQubitDecider, NoiseRegime3Q, Slow3QubitDriftTracker, SlowDriftTracker, MASK_III,
    MASK_IIX, MASK_IXI, MASK_IXX, MASK_XII, MASK_XXI,
};
pub use experiment_design::{
    fim_add, fim_log_det, fim_trace, fisher_information_matrix, select_next_optimal_experiment,
    CandidateExperiment,
};
pub use expm::{unitary_evolve_expm_adjoint, unitary_from_hamiltonian};
pub use hardware_export::{CompiledAwgWaveform, HardwarePulseConfig, SyndromeLogDataset};
pub use hardware_io::{
    learn_hardware_physics_from_dataset, synthesize_2q_entangling_gate,
    synthesize_non_markovian_gate, DiscoveredPhysicsReport, HardwareDataset, ShotRecord,
    Synthesized2QGatePulse, SynthesizedGatePulse,
};
pub use hypergraph_decoder::{
    simulate_gaussian_iq_readout, BpWorkspace, CircuitBeliefMatchingDecoder, DecodeMode,
    MwpmWorkspace, ProductionQecDecoder, ProjectedPrimEdge, QecTelemetry, QecWeightsCheckpoint,
};
pub use joint_mps::{
    JointInterHyperEdge, JointIntraHyperEdge, JointXZModelParams, JointXZMpsDecoder,
};
pub use lindblad::{
    lindblad_evolve_rk4, lindblad_step_rk4, lindblad_trajectory_rk4, LindbladModel,
};
pub use measurement::{
    diagonal_probabilities, measure_basis_probabilities, sample_shots, shot_nll_loss,
    MeasurementBasis, ReadoutConfusionModel, SingleQubitReadoutModel,
};
pub use mitigation::{
    apply_pec_expectation, learn_pec_quasi_probabilities, richardson_weights, richardson_zne,
    PecInverse,
};
pub use mps_tebd::{exp_1q_xz, exp_2q_zz, mps_tebd_loss_and_grad, MpsSite, MpsState, C64};
pub use neural_2q::{Neural2QCompilerCheckpoint, Neural2QGateCompiler};
pub use neural_coset::{NeuralCosetRefiner, COSET_FEAT_DIM};
pub use neural_delta_decoder::{
    QecShotFeatures, QuantumDeltaDecoder, QuantumDeltaGrads, GLOBAL_FEAT_DIM, ROUND_FEAT_DIM,
};
pub use neural_quantum::{
    select_scalar, tanh_val, NeuralQuantumController, NeuralQuantumPhysics, QuantumMLP,
    QuantumMLPSnapshot,
};
pub use non_markovian::{
    blp_non_markovianity, partial_trace_env, partial_trace_sys, trace_distance_qubit,
};
pub use observables::{expectation_mse_loss, hilbert_schmidt_loss, scalar_mse};
pub use ops::{
    div_scalar_val, kron_2d, mul_scalar_val, one_minus, pow2, sigmoid, softplus, sqrt_safe,
    trace_2d,
};
pub use operators::{
    density_from_ket, hadamard, maximally_mixed, pauli_i, pauli_string, pauli_x, pauli_y, pauli_z,
    sigma_minus, sigma_plus, state_minus, state_minus_i, state_one, state_plus, state_plus_i,
    state_zero, PauliHamiltonian,
};
pub use process::{
    average_gate_fidelity_1q, average_gate_fidelity_2q, cardinal_states_1q,
    entanglement_fidelity_2q, gate_cnot, gate_cz, gate_h, gate_iswap, gate_process_infidelity_1q,
    gate_process_infidelity_2q, gate_rx, gate_ry, gate_rz, gate_sx, gate_x, gate_y, gate_z,
    pauli_basis_2q, target_cardinal_states_1q,
};
pub use pulse::{
    driven_lindblad_evolve_rk4, pure_state_infidelity, ControlPulse, DrivenLindbladModel,
};
pub use qec::{
    apply_correlated_qec_noise, decode_majority_vote_3q, encode_repetition_3q,
    repetition_recovery_ops, repetition_syndrome_projectors, NeuralQECDecoder,
};
pub use qec_5q_syndrome::{
    drifting_5q_noise_schedule, syndrome_5q, Fast5QubitLUTDecoder, NoiseRegime5Q,
    SyndromeOnly5QTracker,
};
pub use rb::{
    estimate_epg_from_survival, evaluate_non_markovian_sequence, naive_gate_pulses,
    sample_rb_sequence, NativeGate, UniversalCompilerCheckpoint, UniversalGateCompiler,
};
pub use self_healing_qec::{
    differentiable_inhomogeneous_syndrome_probs, drifting_5q_tls_schedule,
    train_self_healing_pulse_compiler, ChipPhysicalState5Q, HealingStepReport,
    InhomogeneousNoise5Q, QubitTlsOperators, QubitTlsState, SelfHealingQECSystem,
    SyndromeOnlyPerQubitTracker,
};
pub use stim_dem::{
    compile_dem_from_stim_with_params, compile_si1000_dem_from_stim,
    generate_rotated_surface_code_stim, try_compile_dem_from_stim_file,
    try_compile_dem_from_stim_str, CircuitHyperEdge, CircuitNoiseParams, CompiledCircuitDem,
};
pub use streaming_qec::{CommitChunk, StreamingConfig, StreamingQecDecoder, StreamingTelemetry};
pub use surface_code_3d::{
    differentiable_dem_moment_loss, drifting_surface_code_3d_schedule, DemEdge, DemEdgeKind,
    ExactMpsCosetDecoder, FastSurfaceCodeDecoder, MpsInterEdge, MpsIntraEdge, SurfaceCode3DDem,
    SurfaceCode3DTracker, BOUNDARY_NODE,
};

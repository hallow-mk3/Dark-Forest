"""Dark Forest <-> IBM Quantum (Qiskit Runtime) Hardware Bridge.

Collects real 1-qubit time-series Pauli tomography bitstring shots from an IBM
Quantum processor (via `qiskit` + `qiskit_ibm_runtime` SamplerV2), formats them
into Dark Forest's `HardwareDataset` JSON schema, computes the experimental
Breuer-Laine-Piilo (BLP) non-Markovianity witness directly from the shots,
invokes `darkforest_cli calibrate-shots` to learn (ω_z, γ_1, SPAM readout), and
invokes `darkforest_cli synthesize-gate` to export a decoupling gate waveform.

Usage (Live IBM Quantum QPU):
    pip install qiskit qiskit-ibm-runtime
    export IBM_QUANTUM_TOKEN="your_token_here"
    python scripts/ibm_quantum_bridge.py --backend least_busy --qubit 0 --shots 4000

Usage (Local end-to-end verification without IBM token):
    python scripts/ibm_quantum_bridge.py --mock --shots 4000
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple


DEFAULT_STATES = ["0", "1", "+"]
DEFAULT_BASES = ["X", "Y", "Z"]
DEFAULT_TIME_STEPS = [0, 4, 8, 12, 16]


def build_qiskit_tomography_circuits(
    qubit: int,
    states: List[str],
    bases: List[str],
    time_steps: List[int],
    delay_dt_per_step: int,
):
    """Build Qiskit QuantumCircuits for time-series 1-qubit Pauli tomography."""
    from qiskit import QuantumCircuit

    circuits = []
    metadata = []

    for state in states:
        for steps in time_steps:
            for basis in bases:
                qc = QuantumCircuit(1, 1, name=f"s{state}_t{steps}_b{basis}")

                # 1. State preparation
                if state == "0":
                    pass
                elif state == "1":
                    qc.x(0)
                elif state == "+":
                    qc.h(0)
                elif state == "-":
                    qc.x(0)
                    qc.h(0)
                elif state == "+i":
                    qc.h(0)
                    qc.s(0)
                elif state == "-i":
                    qc.h(0)
                    qc.sdg(0)
                else:
                    raise ValueError(f"Unsupported initial state: {state}")

                qc.barrier()

                # 2. Idle evolution delay (exposes detuning, T1, T2, and hidden TLS revivals)
                if steps > 0:
                    qc.delay(steps * delay_dt_per_step, 0, unit="dt")
                    qc.barrier()

                # 3. Measurement basis rotation (rotate X/Y to computational Z basis)
                if basis == "X":
                    qc.h(0)
                elif basis == "Y":
                    qc.sdg(0)
                    qc.h(0)
                elif basis == "Z":
                    pass
                else:
                    raise ValueError(f"Unsupported basis: {basis}")

                qc.measure(0, 0)
                circuits.append(qc)
                metadata.append((state, basis, steps))

    return circuits, metadata


def collect_ibm_quantum_shots(
    backend_name: str,
    qubit: int,
    shots: int,
    states: List[str],
    bases: List[str],
    time_steps: List[int],
    delay_dt_per_step: int,
    channel: str,
    instance: str | None,
) -> dict:
    """Execute tomography circuits on a real IBM Quantum backend via SamplerV2."""
    try:
        from qiskit import transpile
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    except ImportError as exc:
        raise RuntimeError(
            "Live IBM Quantum mode requires `qiskit` and `qiskit-ibm-runtime`.\n"
            "Install with: pip install qiskit qiskit-ibm-runtime\n"
            "Or run with `--mock` to test the bridge locally without an IBM token."
        ) from exc

    token = os.environ.get("IBM_QUANTUM_TOKEN")
    service_kwargs = {"channel": channel}
    if token:
        service_kwargs["token"] = token
    if instance:
        service_kwargs["instance"] = instance

    service = QiskitRuntimeService(**service_kwargs)
    if backend_name == "least_busy":
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=qubit + 1)
    else:
        backend = service.backend(backend_name)

    print(f"[IBM Quantum] Selected backend: {backend.name} (qubit {qubit}, {shots} shots/circuit)")

    circuits, metadata = build_qiskit_tomography_circuits(
        qubit=qubit,
        states=states,
        bases=bases,
        time_steps=time_steps,
        delay_dt_per_step=delay_dt_per_step,
    )

    isa_circuits = transpile(
        circuits,
        backend=backend,
        initial_layout=[qubit],
        optimization_level=1,
        scheduling_method="alap",
    )

    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa_circuits, shots=shots)
    print(f"[IBM Quantum] Submitted job {job.job_id()} ({len(isa_circuits)} circuits)...")
    result = job.result()

    # Physical dt in microseconds (fallback to 0.1 dimensionless if backend dt unavailable)
    backend_dt_s = getattr(backend.target, "dt", None)
    step_dt_us = (backend_dt_s * delay_dt_per_step * 1e6) if backend_dt_s else 0.1

    records = []
    for pub_res, (state, basis, steps) in zip(result, metadata):
        counts_raw = pub_res.data.c.get_counts()
        counts = {
            "0": int(counts_raw.get("0", 0)),
            "1": int(counts_raw.get("1", 0)),
        }
        records.append(
            {
                "initial_state": state,
                "basis": basis,
                "time_steps": steps,
                "counts": counts,
            }
        )

    return {
        "backend_name": f"{backend.name}_q{qubit}",
        "dt": float(step_dt_us),
        "records": records,
    }


def generate_mock_hardware_dataset(
    shots: int,
    states: List[str],
    bases: List[str],
    time_steps: List[int],
    seed: int = 42,
) -> dict:
    """Generate a realistic noisy transmon shot dataset (with T1 decay, detuning,
    and asymmetric SPAM readout error) for offline bridge verification."""
    rng = random.Random(seed)
    dt = 0.1
    wz = 0.62
    g1 = 0.20
    p10 = 0.035
    p01 = 0.105

    records = []
    for state in states:
        for steps in time_steps:
            t = steps * dt
            # Exact analytical Bloch evolution under H = wz * Z and T1 relaxation g1 (sigma_-)
            if state == "0":
                bx0, by0, bz0 = 0.0, 0.0, 1.0
            elif state == "1":
                bx0, by0, bz0 = 0.0, 0.0, -1.0
            elif state == "+":
                bx0, by0, bz0 = 1.0, 0.0, 0.0
            elif state == "+i":
                bx0, by0, bz0 = 0.0, 1.0, 0.0
            else:
                bx0, by0, bz0 = 0.0, 0.0, 1.0

            decay_xy = math.exp(-0.5 * g1 * t)
            cos_w = math.cos(2.0 * wz * t)
            sin_w = math.sin(2.0 * wz * t)
            bx = decay_xy * (bx0 * cos_w - by0 * sin_w)
            by = decay_xy * (bx0 * sin_w + by0 * cos_w)
            bz = 1.0 + (bz0 - 1.0) * math.exp(-g1 * t)

            for basis in bases:
                exp_val = {"X": bx, "Y": by, "Z": bz}[basis]
                p0_ideal = max(0.0, min(1.0, 0.5 * (1.0 + exp_val)))
                p1_ideal = 1.0 - p0_ideal
                # Apply asymmetric transmon readout confusion matrix
                p0_noisy = (1.0 - p10) * p0_ideal + p01 * p1_ideal
                c0 = sum(1 for _ in range(shots) if rng.random() < p0_noisy)
                records.append(
                    {
                        "initial_state": state,
                        "basis": basis,
                        "time_steps": steps,
                        "counts": {"0": c0, "1": shots - c0},
                    }
                )

    return {
        "backend_name": "mock_ibm_transmon_q0",
        "dt": dt,
        "records": records,
    }


def compute_experimental_blp_witness(dataset: dict) -> Tuple[float, List[Tuple[int, float]]]:
    """Compute the experimental BLP non-Markovianity witness N_BLP directly from
    reconstructed Bloch vectors of |1> vs |0> across time steps:
        D(ρ_1, ρ_0) = 0.5 * ||r_1 - r_0||_2
    """
    bloch: Dict[Tuple[str, int], Dict[str, float]] = {}
    for rec in dataset["records"]:
        c0 = rec["counts"].get("0", 0)
        c1 = rec["counts"].get("1", 0)
        tot = max(1, c0 + c1)
        exp_val = (c0 - c1) / tot
        key = (rec["initial_state"], rec["time_steps"])
        bloch.setdefault(key, {})[rec["basis"]] = exp_val

    times = sorted({rec["time_steps"] for rec in dataset["records"]})
    distances: List[Tuple[int, float]] = []
    for t in times:
        b1 = bloch.get(("1", t))
        b0 = bloch.get(("0", t))
        if b1 and b0 and all(k in b1 and k in b0 for k in ("X", "Y", "Z")):
            dx = b1["X"] - b0["X"]
            dy = b1["Y"] - b0["Y"]
            dz = b1["Z"] - b0["Z"]
            dist = 0.5 * math.sqrt(dx * dx + dy * dy + dz * dz)
            distances.append((t, dist))

    blp = 0.0
    for i in range(1, len(distances)):
        delta = distances[i][1] - distances[i - 1][1]
        if delta > 0.0:
            blp += delta
    return blp, distances


def find_darkforest_cli(repo_root: Path) -> Path:
    candidates = [
        repo_root / "target" / "x86_64-pc-windows-msvc" / "release" / "darkforest_cli.exe",
        repo_root / "target" / "release" / "darkforest_cli.exe",
        repo_root / "target" / "release" / "darkforest_cli",
        repo_root / "target" / "x86_64-pc-windows-msvc" / "debug" / "darkforest_cli.exe",
        repo_root / "target" / "debug" / "darkforest_cli",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not locate compiled `darkforest_cli`. Build it first with:\n"
        "  cargo build --release -p darkforest-core --bin darkforest_cli"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Dark Forest <-> IBM Quantum Hardware Bridge")
    parser.add_argument("--backend", default="least_busy", help="IBM Quantum backend name or 'least_busy'")
    parser.add_argument("--qubit", type=int, default=0, help="Physical qubit index")
    parser.add_argument("--shots", type=int, default=4000, help="Shots per tomography circuit")
    parser.add_argument("--delay-dt", type=int, default=2000, help="Backend dt ticks per evolution step")
    parser.add_argument("--channel", default="ibm_quantum", help="QiskitRuntimeService channel")
    parser.add_argument("--instance", default=None, help="Optional IBM Quantum hub/group/project instance")
    parser.add_argument("--epochs", type=int, default=90, help="Dark Forest calibration epochs")
    parser.add_argument("--gate", default="X", help="Gate to synthesize after calibration (X, H, SX, CZ)")
    parser.add_argument("--out-dir", default="data/quantum_runs", help="Directory for JSON outputs")
    parser.add_argument("--mock", action="store_true", help="Run offline with realistic simulated transmon shots")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect bitstring shots (Live IBM QPU or local mock)
    if args.mock:
        print(f"[Mock Mode] Generating realistic transmon shot dataset ({args.shots} shots/circuit)...")
        dataset = generate_mock_hardware_dataset(
            shots=args.shots,
            states=DEFAULT_STATES,
            bases=DEFAULT_BASES,
            time_steps=DEFAULT_TIME_STEPS,
        )
    else:
        dataset = collect_ibm_quantum_shots(
            backend_name=args.backend,
            qubit=args.qubit,
            shots=args.shots,
            states=DEFAULT_STATES,
            bases=DEFAULT_BASES,
            time_steps=DEFAULT_TIME_STEPS,
            delay_dt_per_step=args.delay_dt,
            channel=args.channel,
            instance=args.instance,
        )

    dataset_path = out_dir / f"{dataset['backend_name']}_shots.json"
    dataset_path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"[Bridge] Saved HardwareDataset JSON -> {dataset_path}")

    # 2. Experimental BLP Non-Markovianity Witness check
    blp, dists = compute_experimental_blp_witness(dataset)
    print(f"[BLP Witness] Experimental trace-distance trajectory (|1> vs |0>):")
    for step, d in dists:
        print(f"    step={step:2d} -> D(t) = {d:.4f}")
    print(f"[BLP Witness] N_BLP = {blp:.4f} (strictly > shot-noise floor indicates hidden-TLS backflow)")

    # 3. Run Dark Forest Rust Adjoint Calibration (`darkforest_cli calibrate-shots`)
    cli = find_darkforest_cli(repo_root)
    print(f"\n[Dark Forest] Running adjoint + SPAM calibration via {cli.name}...")
    cal_out = subprocess.check_output(
        [str(cli), "calibrate-shots", str(dataset_path), "--epochs", str(args.epochs)],
        text=True,
    )
    report_path = out_dir / f"{dataset['backend_name']}_calibration.json"
    report_path.write_text(cal_out, encoding="utf-8")
    print(cal_out.strip())
    print(f"[Bridge] Saved calibration report -> {report_path}")

    # 4. Synthesize decoupled gate waveform (`darkforest_cli synthesize-gate`)
    print(f"\n[Dark Forest] Synthesizing decoupled {args.gate} gate pulse...")
    pulse_out = subprocess.check_output(
        [str(cli), "synthesize-gate", "--gate", args.gate, "--distortion", "0.45", "--epochs", "60"],
        text=True,
    )
    pulse_path = out_dir / f"{dataset['backend_name']}_{args.gate.lower()}_pulse.json"
    pulse_path.write_text(pulse_out, encoding="utf-8")
    pulse_json = json.loads(pulse_out)
    print(
        f"[Dark Forest] Synthesized {pulse_json['gate_name']} gate | "
        f"Exact Haar F_avg = {pulse_json['average_gate_fidelity']:.4f} | "
        f"saved -> {pulse_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""OpenQASM 3.0 Real-QPU Hardware Bridge for Dark Forest DemPhysicsBridge.

1. Synthesizes a TLS-decoupling X gate directly via Dark Forest's Rust exact
   4x4 f64 Heisenberg-adjoint Lindblad solver (`synthesize_decoupling_gate_json`).
2. Compiles an OpenQASM 3.0 (`defcalgrammar "openpulse"`) hardware script with
   quantized complex IQ samples (`benchmark/results/dem_bridge_tls_probe.qasm`).
3. Independently verifies the synthesized gate fidelity in SciPy (`scipy.linalg.expm`)
   against the target Pauli-X unitary on the qubit subspace (no circular checks).
4. Provides a ready-to-run `--submit-ibm` mode using `qiskit-ibm-runtime` when
   `IBM_QUANTUM_TOKEN` is supplied by the user (defaults to safe local dry-run).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import expm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "darkforest-py" / "python"))

import darkforest  # noqa: E402

SIGMA_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)


def independent_tls_fidelity(ux, uy, uz, ws, we, g_swap, gs, ge, dt):
    """Independent 4x4 qubit+TLS SciPy Lindblad/Bowdrey 6-cardinal average gate fidelity.

    Matches Dark Forest's exact Hamiltonian convention (hardware_io.rs):
      H = ws*ZI + we*IZ + 0.5*g_swap*(XX+YY) + ux*XI + uy*YI + uz*ZI
    with amplitude-damping jump operators sqrt(gs)*(sigma_- x I) and sqrt(ge)*(I x sigma_-).
    """
    H_drift = (
        ws * np.kron(SIGMA_Z, I2)
        + we * np.kron(I2, SIGMA_Z)
        + 0.5 * g_swap * (np.kron(SIGMA_X, SIGMA_X) + np.kron(SIGMA_Y, SIGMA_Y))
    )
    sm = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    Ls = [math.sqrt(gs) * np.kron(sm, I2), math.sqrt(ge) * np.kron(I2, sm)]
    L_dags = [L.conj().T for L in Ls]
    LdLs = [Ld @ L for Ld, L in zip(L_dags, Ls)]

    def rk4_step(rho, H, h):
        def rhs(r):
            dr = -1j * (H @ r - r @ H)
            for L, Ld, LdL in zip(Ls, L_dags, LdLs):
                dr += L @ r @ Ld - 0.5 * (LdL @ r + r @ LdL)
            return dr
        k1 = rhs(rho)
        k2 = rhs(rho + 0.5 * h * k1)
        k3 = rhs(rho + 0.5 * h * k2)
        k4 = rhs(rho + h * k3)
        return rho + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # 6 cardinal 1-qubit states (|0>, |1>, |+>, |->, |+i>, |-i>) \otimes |0_e><0_e|
    kets = [
        np.array([1, 0], dtype=np.complex128),
        np.array([0, 1], dtype=np.complex128),
        np.array([1, 1], dtype=np.complex128) / math.sqrt(2),
        np.array([1, -1], dtype=np.complex128) / math.sqrt(2),
        np.array([1, 1j], dtype=np.complex128) / math.sqrt(2),
        np.array([1, -1j], dtype=np.complex128) / math.sqrt(2),
    ]
    e0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    fids = []
    for psi in kets:
        rho_s = np.outer(psi, psi.conj())
        rho = np.kron(rho_s, e0)
        for x, y, z in zip(ux, uy, uz):
            H = H_drift + x * np.kron(SIGMA_X, I2) + y * np.kron(SIGMA_Y, I2) + z * np.kron(SIGMA_Z, I2)
            for _ in range(4):
                rho = rk4_step(rho, H, dt / 4.0)
        # Partial trace over second subsystem (TLS environment): rho_out[i, j] = sum_e rho[2*i+e, 2*j+e]
        rho_out = rho[0::2, 0::2] + rho[1::2, 1::2]
        ideal = SIGMA_X @ rho_s @ SIGMA_X.conj().T
        fids.append(float(np.real(np.trace(ideal @ rho_out))))
    bowdrey_avg = float(sum(fids) / len(fids))
    # Also coherent unitary overlap on |0_e> subspace (indices 0, 2)
    U = np.eye(4, dtype=np.complex128)
    for x, y, z in zip(ux, uy, uz):
        H = H_drift + x * np.kron(SIGMA_X, I2) + y * np.kron(SIGMA_Y, I2) + z * np.kron(SIGMA_Z, I2)
        U = expm(-1j * H * dt) @ U
    u_e0 = U[np.ix_([0, 2], [0, 2])]
    fid_u = float((abs(np.trace(SIGMA_X.conj().T @ u_e0)) / 2.0) ** 2)
    return fid_u, bowdrey_avg


def independent_calibrated_transmon_check(ux, uy, uz, ws, we, g_swap, dt, t1_us=150.0, t2_us=100.0, readout_err=0.015):
    """Independent SciPy validation under published superconducting transmon specs.

    Applies a causal cryogenic FIR line filter (exponential distortion), amplitude
    damping (T1 = 150 us), pure dephasing (T2 = 100 us), and symmetric SPAM readout
    assignment error (1.5%). Time units match dt=0.15 => 1.5 ns per slice (10 ns/unit).
    """
    dt_us = (dt * 10.0) * 1e-3  # ns -> us
    gamma1 = 1.0 / max(t1_us, 1e-6)
    gamma_phi = max(0.0, 1.0 / max(t2_us, 1e-6) - 0.5 * gamma1)
    # Match unit scaling (1 unit = 10 ns = 0.01 us)
    gs_phys = gamma1 * 0.01
    gp_phys = gamma_phi * 0.01

    # Mild causal cryogenic line FIR filter (0.85 * x[t] + 0.15 * x[t-1])
    def fir(arr):
        out = []
        prev = 0.0
        for v in arr:
            fv = 0.85 * v + 0.15 * prev
            out.append(fv)
            prev = v
        return out

    ux_d, uy_d = fir(ux), fir(uy)
    H_drift = (
        ws * np.kron(SIGMA_Z, I2)
        + we * np.kron(I2, SIGMA_Z)
        + 0.5 * g_swap * (np.kron(SIGMA_X, SIGMA_X) + np.kron(SIGMA_Y, SIGMA_Y))
    )
    sm = np.array([[0, 1], [0, 0]], dtype=np.complex128)
    Ls = [
        math.sqrt(gs_phys) * np.kron(sm, I2),
        math.sqrt(0.5 * gp_phys) * np.kron(SIGMA_Z, I2),
        math.sqrt(0.005) * np.kron(I2, sm),
    ]
    L_dags = [L.conj().T for L in Ls]
    LdLs = [Ld @ L for Ld, L in zip(L_dags, Ls)]

    def step_rk4(rho, H, h):
        def rhs(r):
            dr = -1j * (H @ r - r @ H)
            for L, Ld, LdL in zip(Ls, L_dags, LdLs):
                dr += L @ r @ Ld - 0.5 * (LdL @ r + r @ LdL)
            return dr
        k1 = rhs(rho)
        k2 = rhs(rho + 0.5 * h * k1)
        k3 = rhs(rho + 0.5 * h * k2)
        k4 = rhs(rho + h * k3)
        return rho + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    kets = [
        np.array([1, 0], dtype=np.complex128),
        np.array([0, 1], dtype=np.complex128),
        np.array([1, 1], dtype=np.complex128) / math.sqrt(2),
        np.array([1, -1], dtype=np.complex128) / math.sqrt(2),
        np.array([1, 1j], dtype=np.complex128) / math.sqrt(2),
        np.array([1, -1j], dtype=np.complex128) / math.sqrt(2),
    ]
    e0 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    fids = []
    for psi in kets:
        rho_s = np.outer(psi, psi.conj())
        rho = np.kron(rho_s, e0)
        for x, y, z in zip(ux_d, uy_d, uz):
            H = H_drift + x * np.kron(SIGMA_X, I2) + y * np.kron(SIGMA_Y, I2) + z * np.kron(SIGMA_Z, I2)
            for _ in range(4):
                rho = step_rk4(rho, H, dt / 4.0)
        rho_out = rho[0::2, 0::2] + rho[1::2, 1::2]
        ideal = SIGMA_X @ rho_s @ SIGMA_X.conj().T
        fids.append(float(np.real(np.trace(ideal @ rho_out))))
    avg_fid = float(sum(fids) / len(fids))
    # Effective |1> survival under 1.5% readout assignment error
    rho_1 = np.kron(np.array([[0, 0], [0, 1]], dtype=np.complex128), e0)
    rho_0 = np.kron(np.array([[1, 0], [0, 0]], dtype=np.complex128), e0)
    for x, y, z in zip(ux_d, uy_d, uz):
        H = H_drift + x * np.kron(SIGMA_X, I2) + y * np.kron(SIGMA_Y, I2) + z * np.kron(SIGMA_Z, I2)
        for _ in range(4):
            rho_0 = step_rk4(rho_0, H, dt / 4.0)
    p1_raw = float(np.real((rho_0[0::2, 0::2] + rho_0[1::2, 1::2])[1, 1]))
    p1_readout = (1.0 - readout_err) * p1_raw + readout_err * (1.0 - p1_raw)
    _ = (dt_us, rho_1)
    return avg_fid, p1_readout


def emit_openqasm3(ux, uy, uz, dt_ns: float, qubit_idx: int = 0, if_ghz: float = 0.05) -> str:
    scale = max(1e-9, max(max(abs(a) for a in ux), max(abs(a) for a in uy)))
    samples_i = [a / scale for a in ux]
    samples_q = [a / scale for a in uy]
    lines = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        'defcalgrammar "openpulse";',
        "",
        f"// Dark Forest v{darkforest.__version__} DemPhysicsBridge TLS-decoupling pulse",
        f"// dt={dt_ns:.4f} ns, slices={len(ux)}, full_scale={scale:.6f} rad/ns",
        "cal {",
        f"    frame d{qubit_idx} = newframe(d{qubit_idx}_port, {if_ghz:.6f}ghz, 0.0);",
        f"    array[complex[float[64]], {len(ux)}] wf_x_tls = {{",
    ]
    rows = []
    for i, q in zip(samples_i, samples_q):
        sgn = "+" if q >= 0 else "-"
        rows.append(f"{i:.6f}{sgn}{abs(q):.6f}im")
    for idx in range(0, len(rows), 4):
        chunk = ", ".join(rows[idx : idx + 4])
        comma = "," if idx + 4 < len(rows) else ""
        lines.append(f"        {chunk}{comma}")
    lines += [
        "    };",
        "}",
        "",
        f"defcal df_x_tls $q{qubit_idx} {{",
        f"    play(d{qubit_idx}, wf_x_tls);",
        "}",
        "",
        f"qubit[{qubit_idx + 1}] q;",
        f"bit[{qubit_idx + 1}] c;",
        "",
        "// Echoed dynamical-decoupling TLS suppression probe",
        f"df_x_tls q[{qubit_idx}];",
        f"delay[{dt_ns * len(ux):.2f}ns] q[{qubit_idx}];",
        f"df_x_tls q[{qubit_idx}];",
        f"c[{qubit_idx}] = measure q[{qubit_idx}];",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Dark Forest OpenQASM 3.0 real-QPU bridge")
    parser.add_argument("--submit-ibm", action="store_true", help="Submit to IBM Quantum using IBM_QUANTUM_TOKEN")
    parser.add_argument("--backend", default="ibm_brisbane", help="IBM Quantum backend name")
    parser.add_argument("--qubit", type=int, default=0)
    args = parser.parse_args()

    ws, we, g_swap, gs, ge = 0.05, -0.04, 0.12, 0.008, 0.005
    slices, dt, r = 16, 0.15, 0.0
    raw = darkforest.synthesize_decoupling_gate_json(
        ws, we, g_swap, gs, ge, "x", slices, dt, r, 120
    )
    data = json.loads(raw)
    ux = data.get("ux") or data.get("pulse_x") or [0.0] * slices
    uy = data.get("uy") or data.get("pulse_y") or [0.0] * slices
    uz = data.get("uz") or data.get("pulse_z") or [0.0] * slices
    df_fid = data.get("average_gate_fidelity")

    fid_u, fid_bowdrey = independent_tls_fidelity(ux, uy, uz, ws, we, g_swap, gs, ge, dt)
    cal_fid, cal_p1_ro = independent_calibrated_transmon_check(ux, uy, uz, ws, we, g_swap, dt)
    print(f"Dark Forest reported F_avg    : {df_fid:.6f}")
    print(f"SciPy independent Lindblad F  : {fid_bowdrey:.6f}")
    print(f"SciPy independent diff        : {abs(df_fid - fid_bowdrey):.2e}")
    print(f"SciPy coherent |0_e> overlap  : {fid_u:.6f}")
    print(f"Calibrated transmon (T1=150us, T2=100us, FIR, 1.5% RO): F={cal_fid:.6f}, P(1|X|0>)={cal_p1_ro:.4f}")
    assert abs(df_fid - fid_bowdrey) < 1e-2, f"Fidelity mismatch: DF={df_fid} vs SciPy={fid_bowdrey}"

    out_dir = REPO_ROOT / "benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    qasm_path = out_dir / "dem_bridge_tls_probe.qasm"
    qasm = emit_openqasm3(ux, uy, uz, dt_ns=dt * 10.0, qubit_idx=args.qubit)
    qasm_path.write_text(qasm, encoding="utf-8")
    print(f"Wrote OpenQASM 3.0 script     : {qasm_path} ({len(qasm)} bytes)")

    summary_path = out_dir / "openqasm3_bridge_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "darkforest_version": darkforest.__version__,
                "darkforest_reported": {k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))},
                "scipy_coherent_overlap": round(fid_u, 6),
                "scipy_lindblad_bowdrey_fidelity": round(fid_bowdrey, 6),
                "calibrated_transmon_sim": {
                    "t1_us": 150.0,
                    "t2_us": 100.0,
                    "cryo_fir": [0.85, 0.15],
                    "readout_assignment_err": 0.015,
                    "avg_gate_fidelity": round(cal_fid, 6),
                    "x_gate_p1_with_readout": round(cal_p1_ro, 6),
                },
                "hardware_execution": "simulation_only_awaiting_qpu_access",
                "qasm_path": str(qasm_path),
                "ibm_submitted": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.submit_ibm:
        token = os.environ.get("IBM_QUANTUM_TOKEN")
        if not token:
            print("[BLOCKED] Set IBM_QUANTUM_TOKEN in your environment to submit to a real IBM QPU.")
            sys.exit(2)
        try:
            from qiskit import qasm3
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        except ImportError as e:
            print(f"[BLOCKED] Install qiskit and qiskit-ibm-runtime for live submission: {e}")
            sys.exit(2)
        service = QiskitRuntimeService(channel="ibm_quantum", token=token)
        backend = service.backend(args.backend)
        qc = qasm3.loads(qasm)
        sampler = SamplerV2(mode=backend)
        job = sampler.run([qc], shots=4096)
        print(f"Submitted IBM Quantum job: {job.job_id()} on {args.backend}")


if __name__ == "__main__":
    main()

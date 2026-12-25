"""Head-to-head benchmark: Dark Forest (Rust f64 batched adjoint) vs. PyTorch (complex128 autograd)
on identical open-quantum-system Lindblad RK4 trajectories (2-body, 3-body, 4-body; batch=6, 20 RK4 steps).

Usage:
    python benchmark/bench_quantum_vs_pytorch.py
"""

import subprocess
import time
import sys


def bench_pytorch():
    try:
        import torch
    except ImportError:
        print("PyTorch not installed; skipping PyTorch baseline.")
        return None

    def pauli_mat(ch):
        if ch == "I":
            return torch.tensor([[1, 0], [0, 1]], dtype=torch.complex128)
        if ch == "X":
            return torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
        if ch == "Z":
            return torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)
        if ch == "-":
            return torch.tensor([[0, 1], [0, 0]], dtype=torch.complex128)
        raise ValueError(ch)

    def pauli_str(s):
        m = pauli_mat(s[0])
        for c in s[1:]:
            m = torch.kron(m, pauli_mat(c))
        return m

    def state_plus():
        v = torch.tensor([1.0, 1.0], dtype=torch.complex128) / (2.0 ** 0.5)
        return torch.outer(v, v.conj())

    def state_zero():
        v = torch.tensor([1.0, 0.0], dtype=torch.complex128)
        return torch.outer(v, v.conj())

    specs = [
        ("2-body (4x4:  Qubit + 1 TLS)", "ZI", "XX", "I-", "XI"),
        ("3-body (8x8:  Qubit + 2 TLS)", "ZII", "XXI", "II-", "XII"),
        ("4-body (16x16: 2 Qubits + 2 TLS)", "ZIII", "XXII", "III-", "XIII"),
    ]

    results = {}
    print("=== PyTorch CPU complex128 Autograd (Batch=6, 20 RK4 steps, fwd+bwd) ===")
    for label, h1_s, h2_s, jump_s, obs_s in specs:
        h1 = pauli_str(h1_s)
        h2 = pauli_str(h2_s)
        l_op = pauli_str(jump_s)
        l_dag = l_op.conj().T
        l_dag_l = l_dag @ l_op
        obs = pauli_str(obs_s)

        n_bodies = len(h1_s)
        rho_base = state_plus()
        for _ in range(1, n_bodies):
            rho_base = torch.kron(rho_base, state_zero())
        rho0 = rho_base.unsqueeze(0).repeat(6, 1, 1)  # [6, d, d]

        def run_once():
            w1 = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
            w2 = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
            g = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
            h = w1 * h1 + w2 * h2
            dt = 0.05

            def rhs(r):
                comm = h @ r - r @ h
                diss = l_op @ r @ l_dag - 0.5 * (l_dag_l @ r + r @ l_dag_l)
                return -1j * comm + g * diss

            rho = rho0
            for _ in range(20):
                k1 = rhs(rho)
                k2 = rhs(rho + 0.5 * dt * k1)
                k3 = rhs(rho + 0.5 * dt * k2)
                k4 = rhs(rho + dt * k3)
                rho = rho + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            loss = torch.einsum("ij,bji->b", obs, rho).real.sum()
            loss.backward()

        # Warmup
        run_once()
        iters = 5 if n_bodies <= 3 else 3
        t0 = time.perf_counter()
        for _ in range(iters):
            run_once()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        results[label] = ms
        print(f"  {label:34s} : {ms:7.2f} ms / batched fwd+bwd")

    return results


def main():
    pt_results = bench_pytorch()
    print("\n=== Dark Forest Rust Batched f64 Adjoint ===")
    exe = r"target\x86_64-pc-windows-msvc\release\bench_quantum_scaling.exe"
    try:
        out = subprocess.check_output([exe], text=True)
        for line in out.splitlines():
            if "body (" in line:
                print(line)
    except Exception as e:
        print(f"Run `cargo run --release --bin bench_quantum_scaling` first ({e})")


if __name__ == "__main__":
    main()

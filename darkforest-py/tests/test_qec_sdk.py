"""Comprehensive production SDK tests for Dark Forest Python bindings."""

from pathlib import Path
import tempfile

import numpy as np
import pytest

SAMPLE_STIM = """
QUBIT_COORDS(0, 0) 0
QUBIT_COORDS(1, 0) 1
QUBIT_COORDS(2, 0) 2
R 0 1 2
REPEAT 3 {
    SHIFT_COORDS(0, 0, 1)
    CNOT 0 1
    CNOT 2 1
    DEPOLARIZE2(0.01) 0 1
    DEPOLARIZE2(0.01) 2 1
    MR 1
    DETECTOR(1, 0, 0) rec[-1]
}
M 0 2
DETECTOR(1, 0, 1) rec[-1] rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
"""

WILLOW_D3_DIR = Path(__file__).resolve().parents[2] / "data" / "google_willow_d3"


def test_exports_and_metadata():
    import darkforest

    expected = (
        "version",
        "product_name",
        "status",
        "has_cuda",
        "smoke_test",
        "cuda_sync",
        "learn_quantum_hardware_json",
        "synthesize_decoupling_gate_json",
        "Tensor",
        "SGD",
        "AdamW",
        "no_grad",
        "CircuitDem",
        "QecDecoder",
        "StreamingQecDecoder",
    )
    for sym in expected:
        assert hasattr(darkforest, sym), f"missing export: {sym}"
        assert sym in darkforest.__all__

    assert darkforest.version() == "1.2.0"
    assert "production" in darkforest.status().lower()
    assert isinstance(darkforest.has_cuda(), bool)
    assert "loss=" in darkforest.smoke_test()


def test_dem_compile_roundtrip_and_errors():
    import darkforest

    dem = darkforest.CircuitDem.from_stim_str(SAMPLE_STIM, prior="circuit")
    assert dem.num_detectors == 4
    assert dem.num_hyperedges >= 4

    with tempfile.TemporaryDirectory() as tmp:
        dem_path = str(Path(tmp) / "dem.json")
        dem.save_json(dem_path)
        loaded = darkforest.CircuitDem.load_json(dem_path)
        assert loaded.num_detectors == dem.num_detectors
        assert loaded.num_hyperedges == dem.num_hyperedges

        dec = darkforest.QecDecoder.from_dem_json(dem_path, mode="realtime")
        assert dec.num_detectors == 4
        assert dec.bytes_per_shot == 1
        assert dec.mode == "realtime"

    with pytest.raises(RuntimeError):
        darkforest.CircuitDem.from_stim_str("INVALID_GATE 0 1\n", prior="circuit")


def test_qec_decoder_modes_soft_and_weights():
    import darkforest

    dec = darkforest.QecDecoder.from_stim_str(SAMPLE_STIM, prior="circuit", mode="realtime")
    for mode in ("realtime", "balanced", "max"):
        dec.set_mode(mode)
        assert dec.mode == mode
        assert dec.decode_shot([False, False, False, False]) is False
        assert dec.decode_shot_soft([False, False, False, False], [8.0, 8.0, 8.0, 8.0]) is False

    batch = bytes([0, 0, 0, 0])
    preds = dec.decode_batch_b8(batch, 4)
    assert preds == [False, False, False, False]
    tel = dec.telemetry()
    assert tel["shots_decoded"] == 4.0

    with tempfile.TemporaryDirectory() as tmp:
        w_path = str(Path(tmp) / "weights.json")
        dec.save_weights(w_path)
        dec.load_weights(w_path)


def test_streaming_decoder_from_dem_and_decoder():
    import darkforest

    dem = darkforest.CircuitDem.from_stim_str(SAMPLE_STIM, prior="circuit")
    dec = darkforest.QecDecoder.from_dem(dem, mode="realtime")
    for stream in (
        darkforest.StreamingQecDecoder.from_dem(dem),
        darkforest.StreamingQecDecoder.from_decoder(dec),
    ):
        dpr = stream.dets_per_round
        assert dpr >= 1
        committed = 0
        for _ in range(16):
            chunk = stream.push_round_soft([False] * dpr, [8.0] * dpr)
            if chunk is not None:
                committed += int(chunk["committed_rounds"])
        tail = stream.flush()
        committed += int(tail["committed_rounds"])
        assert committed == 16
        tel = stream.telemetry()
        assert tel["rounds_committed"] == 16.0
        stream.reset()
        assert stream.telemetry()["rounds_ingested"] == 0.0


def test_tensor_numpy_roundtrip():
    import darkforest

    arr = np.array([[1.0, -2.0], [3.5, 4.25]], dtype=np.float32)
    t = darkforest.Tensor.from_numpy(arr)
    out = t.numpy()
    np.testing.assert_allclose(out, arr, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(not (WILLOW_D3_DIR / "detection_events.b8").exists(), reason="Willow d=3 dataset absent")
def test_willow_d3_calibration_cpu_and_cuda():
    import darkforest

    stim_path = str(WILLOW_D3_DIR / "circuit_ideal.stim")
    det_bytes = (WILLOW_D3_DIR / "detection_events.b8").read_bytes()
    dec = darkforest.QecDecoder.from_stim_file(stim_path, prior="willow", base_p=0.003, mode="realtime")
    dec.calibrate_b8(det_bytes, 500)

    n = 64
    cpu_preds = dec.decode_batch_b8(det_bytes[: n * dec.bytes_per_shot], n)
    assert len(cpu_preds) == n

    if darkforest.has_cuda():
        gpu_preds = dec.decode_batch_b8_cuda(det_bytes[: n * dec.bytes_per_shot], n)
        assert len(gpu_preds) == n
        agree = sum(a == b for a, b in zip(cpu_preds, gpu_preds))
        assert agree / n >= 0.85, f"GPU/CPU agreement too low: {agree}/{n}"
    else:
        with pytest.raises(RuntimeError):
            dec.decode_batch_b8_cuda(det_bytes[: n * dec.bytes_per_shot], n)

    dec.set_mode("max")
    max_preds = dec.decode_batch_b8(det_bytes[: 16 * dec.bytes_per_shot], 16)
    assert len(max_preds) == 16


def test_multi_observable_and_memory_telemetry():
    import darkforest

    stim = """
    R 0 1 2 3
    MPP Z0*Z1 Z1*Z2 Z2*Z3
    DETECTOR(0, 0, 0) rec[-3]
    DETECTOR(1, 0, 0) rec[-2]
    DETECTOR(2, 0, 0) rec[-1]
    X_ERROR(0.05) 0 1 2 3
    M 0 1 2 3
    DETECTOR(0, 0, 1) rec[-4] rec[-3] rec[-7]
    DETECTOR(1, 0, 1) rec[-3] rec[-2] rec[-6]
    DETECTOR(2, 0, 1) rec[-2] rec[-1] rec[-5]
    OBSERVABLE_INCLUDE(0) rec[-4]
    OBSERVABLE_INCLUDE(1) rec[-1]
    """
    dec = darkforest.QecDecoder.from_stim_str(stim, prior="circuit", mode="realtime")
    assert dec.num_observables == 2
    assert dec.memory_bytes() > 0
    assert dec.decode_shot_multi([False] * dec.num_detectors) == 0

    syn1 = [False] * dec.num_detectors
    syn1[5] = True
    assert (dec.decode_shot_multi(syn1) & 2) == 2

    masks = dec.decode_batch_b8_multi(bytes([0, 0]), 2)
    assert masks == [0, 0]

    stream = darkforest.StreamingQecDecoder.from_decoder(dec)
    assert stream.memory_bytes() > 0


def test_gated_delta_householder_fwd_bwd():
    import darkforest

    bh, t_len, d = 2, 12, 8
    rng = np.random.default_rng(7)
    q = rng.standard_normal(bh * t_len * d).astype(np.float32).tolist()
    k = rng.standard_normal(bh * t_len * d).astype(np.float32).tolist()
    v = rng.standard_normal(bh * t_len * d).astype(np.float32).tolist()
    a = rng.uniform(0.7, 0.99, size=bh * t_len).astype(np.float32).tolist()
    b = rng.uniform(0.1, 1.95, size=bh * t_len).astype(np.float32).tolist()
    do = rng.standard_normal(bh * t_len * d).astype(np.float32).tolist()

    res = darkforest.gated_delta_fwd_bwd(q, k, v, a, b, do, bh, t_len, d, 4)
    for key in ("out", "dq", "dk", "dv"):
        arr = np.array(res[key], dtype=np.float32)
        assert arr.shape == (bh * t_len * d,)
        assert np.all(np.isfinite(arr))
    for key in ("dalphas", "dbetas"):
        arr = np.array(res[key], dtype=np.float32)
        assert arr.shape == (bh * t_len,)
        assert np.all(np.isfinite(arr))


def test_gated_delta_wy_pytorch_autograd_parity():
    import darkforest
    if not darkforest.has_cuda():
        pytest.skip("CUDA not enabled")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")
    from darkforest.torch_ops import householder_delta_net, release_wy_pool

    torch.manual_seed(42)
    bh, t_len, d, chunk_size = 4, 130, 32, 32
    q0 = torch.randn(bh, t_len, d, device="cuda", dtype=torch.float32)
    k0 = torch.randn(bh, t_len, d, device="cuda", dtype=torch.float32)
    v0 = torch.randn(bh, t_len, d, device="cuda", dtype=torch.float32)
    a0 = (0.72 + 0.25 * torch.rand(bh, t_len, device="cuda", dtype=torch.float32))
    b0 = (0.10 + 1.85 * torch.rand(bh, t_len, device="cuda", dtype=torch.float32))
    dout = torch.randn(bh, t_len, d, device="cuda", dtype=torch.float32)

    # Dark Forest 2-step stacked WY autograd (tests pooled multi-layer safety)
    q1 = q0.clone().requires_grad_(True)
    k1 = k0.clone().requires_grad_(True)
    v1 = v0.clone().requires_grad_(True)
    a1 = a0.clone().requires_grad_(True)
    b1 = b0.clone().requires_grad_(True)
    y1 = householder_delta_net(q1, k1, v1, a1, b1, chunk_size=chunk_size, use_tf32=False)
    y2 = householder_delta_net(q1, k1, y1, a1, b1, chunk_size=chunk_size, use_tf32=False)
    (y2 * dout).sum().backward()

    # Exact PyTorch reference recurrence
    def ref_scan(q, k, v, a, b):
        qn = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-5)
        kn = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-5)
        m = torch.zeros(bh, d, d, device="cuda", dtype=torch.float32)
        outs = []
        for t in range(t_len):
            qt, kt, vt = qn[:, t, :], kn[:, t, :], v[:, t, :]
            at = a[:, t].unsqueeze(-1)
            bt = b[:, t].unsqueeze(-1)
            outs.append(torch.einsum("bd,bde->be", qt, m))
            pred = torch.einsum("bd,bde->be", kt, m)
            err = vt - at * pred
            m = at.unsqueeze(-1) * m + torch.einsum("bd,be->bde", kt, bt * err)
        return torch.stack(outs, dim=1)

    q2 = q0.clone().requires_grad_(True)
    k2 = k0.clone().requires_grad_(True)
    v2 = v0.clone().requires_grad_(True)
    a2 = a0.clone().requires_grad_(True)
    b2 = b0.clone().requires_grad_(True)
    r1 = ref_scan(q2, k2, v2, a2, b2)
    r2 = ref_scan(q2, k2, r1, a2, b2)
    (r2 * dout).sum().backward()

    for name, g1, g2 in [
        ("out", y2, r2),
        ("dq", q1.grad, q2.grad),
        ("dk", k1.grad, k2.grad),
        ("dv", v1.grad, v2.grad),
        ("da", a1.grad, a2.grad),
        ("db", b1.grad, b2.grad),
    ]:
        err = (g1 - g2).abs().max().item()
        assert err < 2e-4, f"{name} max abs err too high: {err:.2e}"
    release_wy_pool()

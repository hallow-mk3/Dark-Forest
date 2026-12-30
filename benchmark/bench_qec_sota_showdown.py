"""Head-to-Head SOTA QEC Showdown for Track 1.

Benchmarks Dark Forest QEC SDK directly against the leading open-source decoders:
  - Google Harmony (RL-optimized prior) — from Google's official .b8 files
  - Google Libra (RL-optimized prior)   — from Google's official .b8 files
  - PyMatching 2.4.0 (MWPM)             — from Stim DEM
  - LDPC 3.0.0 BpOsdDecoder (BP+OSD)    — from Stim DEM (undecomposed hypergraph)

Runs two reproducible experiments:
  A. Real Google 105Q Willow hardware datasets (d=3, 5, 7), strictly causal
     50/50 split (zero logical labels used during Dark Forest calibration).
  B. High-distance scaling (d=3, 5, 7, 9, 11) with p50 / p95 / p99 / p99.9
     single-shot tail latency profiling (µs/round) for FPGA/QICK control budgets.

Saves benchmark/results/qec_sota_showdown.{json,csv} and 3 PDF/PNG figures in
papers/dark_forest_qec/figures/.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import ldpc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pymatching
import stim

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "darkforest-py" / "python"))

import darkforest  # noqa: E402


def read_b8(path: Path, n_bits: int) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    bps = (n_bits + 7) // 8
    assert raw.size % bps == 0, f"{path}: size {raw.size} not divisible by {bps}"
    n_shots = raw.size // bps
    unpacked = np.unpackbits(raw.reshape(n_shots, bps), axis=1, bitorder="little")
    return unpacked[:, :n_bits]


def pack_b8(bits: np.ndarray) -> bytes:
    n_shots, n_bits = bits.shape
    bps = (n_bits + 7) // 8
    pad = bps * 8 - n_bits
    if pad > 0:
        bits = np.pad(bits, ((0, 0), (0, pad)), mode="constant")
    return np.packbits(bits.astype(np.uint8), axis=1, bitorder="little").tobytes()


def pcts(vals_us: list[float]) -> dict[str, float]:
    a = np.asarray(vals_us, dtype=np.float64)
    return {
        "mean": round(float(a.mean()), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "p99": round(float(np.percentile(a, 99)), 3),
        "p99_9": round(float(np.percentile(a, 99.9)), 3),
    }


def make_si1000_circuit_from_ideal(ideal_path: Path, p: float = 0.003) -> stim.Circuit:
    c = stim.Circuit.from_file(str(ideal_path))
    # Build approximate SI1000 noise model for PyMatching/LDPC fair baseline priors
    try:
        dem = c.detector_error_model(decompose_errors=True)
        if dem.num_errors > 0:
            return c
    except Exception:
        pass
    # Inject standard uniform physical noise onto ideal Willow circuit
    noisy = stim.Circuit()
    def add_noise(block, target):
        for inst in block:
            if inst.name == "REPEAT":
                sub = stim.Circuit()
                add_noise(inst.body_copy(), sub)
                target.append(stim.CircuitRepeatBlock(inst.repeat_count, sub))
            elif inst.name in ("CZ", "CX"):
                target.append(inst)
                q_targets = [t for t in inst.targets_copy() if t.is_qubit_target]
                if len(q_targets) >= 2 and len(q_targets) == len(inst.targets_copy()):
                    target.append("DEPOLARIZE2", q_targets, p)
            elif inst.name in ("H", "X", "Y", "Z", "S", "SQRT_X", "SQRT_Y", "SQRT_X_DAG", "SQRT_Y_DAG"):
                target.append(inst)
                q_targets = [t for t in inst.targets_copy() if t.is_qubit_target]
                if q_targets:
                    target.append("DEPOLARIZE1", q_targets, p * 0.2)
            elif inst.name in ("M", "MR", "MX", "MZ", "MRX", "MRZ"):
                q_targets = [t for t in inst.targets_copy() if t.is_qubit_target]
                if q_targets:
                    target.append(inst.name, inst.targets_copy(), p * 1.5)
                else:
                    target.append(inst)
            elif inst.name in ("R", "RX", "RZ"):
                target.append(inst)
                q_targets = [t for t in inst.targets_copy() if t.is_qubit_target]
                if q_targets:
                    target.append("X_ERROR", q_targets, p * 0.5)
            else:
                target.append(inst)
    add_noise(c, noisy)
    return noisy


def run_willow_experiment():
    print("\n=== Experiment A: Real Google 105Q Willow Hardware (d=3, 5, 7) ===")
    results = {}
    for d in (3, 5, 7):
        wdir = REPO_ROOT / "data" / f"google_willow_d{d}"
        ideal_path = wdir / "circuit_ideal.stim"
        circuit_ideal = stim.Circuit.from_file(str(ideal_path))
        n_det = circuit_ideal.num_detectors
        det_all = read_b8(wdir / "detection_events.b8", n_det)
        obs_all = read_b8(wdir / "obs_flips_actual.b8", 1)[:, 0]
        n_shots = det_all.shape[0]
        split = n_shots // 2
        det_cal, det_eval = det_all[:split], det_all[split:]
        obs_eval = obs_all[split:]
        n_eval = det_eval.shape[0]

        print(f"\nWillow d={d}: n_det={n_det}, total={n_shots}, cal={split} (0 labels), eval={n_eval}")
        entry = {"distance": d, "n_det": n_det, "n_cal": split, "n_eval": n_eval}

        # Google Harmony / Libra RL baselines from official files
        for name, fname in [
            ("google_harmony_rl", "google_harmony_decoder_with_rl_optimized_prior.b8"),
            ("google_libra_rl", "google_libra_decoder_with_rl_optimized_prior.b8"),
            ("google_corr_matching_rl", "google_correlated_matching_decoder_with_rl_optimized_prior.b8"),
            ("google_harmony_si1000", "google_harmony_decoder_with_si1000_prior.b8"),
        ]:
            fp = wdir / fname
            if fp.exists():
                pred = read_b8(fp, 1)[split:, 0]
                ler = float(np.mean(pred != obs_eval))
                entry[name] = {"ler": round(ler, 6)}
                print(f"  {name:26s}: LER = {ler*100:.3f}%")

        # Dark Forest QecDecoder (strictly causal zero-label calibration on first half)
        cal_bytes = pack_b8(det_cal)
        eval_bytes = pack_b8(det_eval)
        for mode in ("realtime", "max"):
            dec = darkforest.QecDecoder.from_stim_file(str(ideal_path), prior="willow", base_p=0.003, mode=mode)
            t_cal0 = time.perf_counter()
            dec.calibrate_b8(cal_bytes, split)
            cal_ms = (time.perf_counter() - t_cal0) * 1000.0
            t0 = time.perf_counter()
            preds = np.array(dec.decode_batch_b8(eval_bytes, n_eval), dtype=np.uint8)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ler = float(np.mean(preds != obs_eval))
            us_shot = (dt_ms * 1000.0) / n_eval
            key = f"darkforest_{mode}"
            entry[key] = {
                "ler": round(ler, 6),
                "cal_ms": round(cal_ms, 2),
                "batch_us_per_shot": round(us_shot, 2),
            }
            print(f"  {key:26s}: LER = {ler*100:.3f}% | cal={cal_ms:.1f} ms | {us_shot:.2f} us/shot")

        # PyMatching 2.4.0 (SI1000 DEM prior — no access to Google's RL prior or calibration shots)
        noisy_c = make_si1000_circuit_from_ideal(ideal_path, p=0.003)
        dem_dec = noisy_c.detector_error_model(decompose_errors=True)
        pm = pymatching.Matching.from_detector_error_model(dem_dec)
        t0 = time.perf_counter()
        pm_preds = pm.decode_batch(det_eval)[:, 0].astype(np.uint8)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ler_pm = float(np.mean(pm_preds != obs_eval))
        entry["pymatching_2_4_si1000"] = {
            "ler": round(ler_pm, 6),
            "batch_us_per_shot": round((dt_ms * 1000.0) / n_eval, 2),
        }
        print(f"  {'pymatching_2_4_si1000':26s}: LER = {ler_pm*100:.3f}% | {(dt_ms*1000)/n_eval:.2f} us/shot")

        # LDPC 3.0.0 BpOsdDecoder (undecomposed SI1000 DEM prior)
        dem_raw = noisy_c.detector_error_model(decompose_errors=False)
        bp = ldpc.BpOsdDecoder(dem_raw, max_iterations=30)
        sub_n = min(n_eval, 10000)  # full batch fast in ldpc 3.0, cap only if needed
        t0 = time.perf_counter()
        bp_preds = bp.batch_decode(det_eval[:sub_n])[:, 0].astype(np.uint8)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ler_bp = float(np.mean(bp_preds != obs_eval[:sub_n]))
        entry["ldpc_3_0_bposd_si1000"] = {
            "ler": round(ler_bp, 6),
            "n_eval": sub_n,
            "batch_us_per_shot": round((dt_ms * 1000.0) / sub_n, 2),
        }
        print(f"  {'ldpc_3_0_bposd_si1000':26s}: LER = {ler_bp*100:.3f}% | {(dt_ms*1000)/sub_n:.2f} us/shot (n={sub_n})")

        results[f"d{d}"] = entry
    return results


def run_scaling_experiment():
    print("\n=== Experiment B: High-Distance Scaling (d=3..21) & Tail Latency ===")
    rows = []
    for d in (3, 5, 7, 9, 11, 13, 15, 17, 21):
        p = 0.003
        n_shots = 2000 if d <= 7 else (1000 if d <= 11 else (500 if d <= 15 else 250))
        n_lat = 400 if d <= 9 else (250 if d <= 13 else 120)
        c = stim.Circuit.generated(
            "surface_code:rotated_memory_z",
            distance=d,
            rounds=d,
            after_clifford_depolarization=p,
            after_reset_flip_probability=p,
            before_measure_flip_probability=p,
            before_round_data_depolarization=p,
        )
        stim_text = str(c)
        dem_dec = c.detector_error_model(decompose_errors=True)
        dem_raw = c.detector_error_model(decompose_errors=False)
        sampler = c.compile_detector_sampler(seed=42 + d)
        dets, obs = sampler.sample(n_shots, separate_observables=True)
        dets_u8 = dets.astype(np.uint8)
        obs_u8 = obs[:, 0].astype(np.uint8)
        det_bytes = pack_b8(dets_u8)

        print(f"\nd={d} (rounds={d}, n_det={c.num_detectors}, shots={n_shots}):")
        row = {"distance": d, "rounds": d, "n_det": c.num_detectors, "n_shots": n_shots}

        # Dark Forest QecDecoder (realtime, exact Stim circuit noise prior)
        df = darkforest.QecDecoder.from_stim_str(stim_text, prior="circuit", base_p=p, mode="realtime")
        df_preds = np.array(df.decode_batch_b8(det_bytes, n_shots), dtype=np.uint8)
        row["df_ler"] = round(float(np.mean(df_preds != obs_u8)), 6)
        lat_df = []
        bps = (c.num_detectors + 7) // 8
        shot_blobs = [det_bytes[s * bps : (s + 1) * bps] for s in range(n_lat)]
        for s in range(n_lat):
            blob = shot_blobs[s]
            t0 = time.perf_counter_ns()
            df.decode_shot_b8(blob, s)
            lat_df.append((time.perf_counter_ns() - t0) / 1000.0 / d)
        row["df_us_per_round"] = pcts(lat_df)
        print(f"  DF realtime  : LER={row['df_ler']*100:5.2f}% | p50={row['df_us_per_round']['p50']:6.2f} p99={row['df_us_per_round']['p99']:6.2f} p99.9={row['df_us_per_round']['p99_9']:6.2f} us/round")

        # PyMatching 2.4.0
        pm = pymatching.Matching.from_detector_error_model(dem_dec)
        pm_preds = pm.decode_batch(dets_u8)[:, 0].astype(np.uint8)
        row["pm_ler"] = round(float(np.mean(pm_preds != obs_u8)), 6)
        lat_pm = []
        for s in range(n_lat):
            syn = dets_u8[s]
            t0 = time.perf_counter_ns()
            pm.decode(syn)
            lat_pm.append((time.perf_counter_ns() - t0) / 1000.0 / d)
        row["pm_us_per_round"] = pcts(lat_pm)
        print(f"  PyMatching   : LER={row['pm_ler']*100:5.2f}% | p50={row['pm_us_per_round']['p50']:6.2f} p99={row['pm_us_per_round']['p99']:6.2f} p99.9={row['pm_us_per_round']['p99_9']:6.2f} us/round")

        # LDPC 3.0.0 BP+OSD
        bp = ldpc.BpOsdDecoder(dem_raw, max_iterations=30)
        bp_n_lat = n_lat if d <= 15 else min(n_lat, 40)
        bp_preds = bp.batch_decode(dets_u8)[:, 0].astype(np.uint8)
        row["bp_ler"] = round(float(np.mean(bp_preds != obs_u8)), 6)
        lat_bp = []
        for s in range(bp_n_lat):
            syn = dets_u8[s]
            t0 = time.perf_counter_ns()
            bp.decode(syn)
            lat_bp.append((time.perf_counter_ns() - t0) / 1000.0 / d)
        row["bp_us_per_round"] = pcts(lat_bp)
        print(f"  LDPC BP+OSD  : LER={row['bp_ler']*100:5.2f}% | p50={row['bp_us_per_round']['p50']:6.2f} p99={row['bp_us_per_round']['p99']:6.2f} p99.9={row['bp_us_per_round']['p99_9']:6.2f} us/round")

        rows.append(row)
    return rows


def generate_figures(willow_res, scaling_rows):
    fig_dir = REPO_ROOT / "papers" / "dark_forest_qec" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Google Willow d=3,5,7 LER showdown
    ds = [3, 5, 7]
    x = np.arange(len(ds))
    w = 0.16
    series = [
        ("darkforest_max", "Dark Forest (Max, 0 labels)", "#0f766e"),
        ("darkforest_realtime", "Dark Forest (Realtime, 0 labels)", "#14b8a6"),
        ("google_libra_rl", "Google Libra (RL prior)", "#2563eb"),
        ("google_harmony_rl", "Google Harmony (RL prior)", "#7c3aed"),
        ("pymatching_2_4_si1000", "PyMatching 2.4 (SI1000)", "#d97706"),
        ("ldpc_3_0_bposd_si1000", "LDPC 3.0 BP+OSD (SI1000)", "#dc2626"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for i, (key, lbl, col) in enumerate(series):
        ys = [willow_res[f"d{d}"].get(key, {}).get("ler", np.nan) * 100.0 for d in ds]
        ax.bar(x + (i - 2.5) * w, ys, width=w, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Willow d={d}" for d in ds])
    ax.set_ylabel("Logical Error Rate (%)")
    ax.set_title("Google 105Q Willow Held-Out Hardware Benchmarks (Causal 50/50 Split)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_willow_sota_ler.pdf")
    fig.savefig(fig_dir / "fig1_willow_sota_ler.png", dpi=180)
    plt.close(fig)

    # Fig 2: d=3..11 tail latency (p50 & p99 us/round)
    ds2 = [r["distance"] for r in scaling_rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    for key, lbl, col, mk in [
        ("df_us_per_round", "Dark Forest (Realtime)", "#0f766e", "o"),
        ("pm_us_per_round", "PyMatching 2.4.0", "#d97706", "s"),
        ("bp_us_per_round", "LDPC 3.0.0 BP+OSD", "#dc2626", "^"),
    ]:
        ax1.plot(ds2, [r[key]["p50"] for r in scaling_rows], label=lbl, color=col, marker=mk, linewidth=2)
        ax2.plot(ds2, [r[key]["p99"] for r in scaling_rows], label=lbl, color=col, marker=mk, linewidth=2)
    ax1.axhline(1.0, color="#64748b", linestyle="--", linewidth=1, label="1 us/round cycle budget")
    ax2.axhline(1.0, color="#64748b", linestyle="--", linewidth=1, label="1 us/round cycle budget")
    ax1.set_yscale("log"); ax2.set_yscale("log")
    ax1.set_xlabel("Code Distance d"); ax2.set_xlabel("Code Distance d")
    ax1.set_ylabel("Latency (µs / round)")
    ax1.set_title("Median (p50) Single-Shot Latency")
    ax2.set_title("Tail (p99) Single-Shot Latency")
    ax1.set_xticks(ds2); ax2.set_xticks(ds2)
    ax1.legend(fontsize=8); ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_tail_latency_scaling.pdf")
    fig.savefig(fig_dir / "fig2_tail_latency_scaling.png", dpi=180)
    plt.close(fig)

    # Fig 3: Closed-loop synthesis latency + simulated fidelity summary placeholder populated from openqasm3 summary if available
    qasm_sum = REPO_ROOT / "benchmark" / "results" / "openqasm3_bridge_summary.json"
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    labels = ["p50 (d=3)", "p99 (d=3)", "p50 (d=7)", "p99 (d=7)", "p50 (d=11)", "p99 (d=11)"]
    df_vals = [
        scaling_rows[0]["df_us_per_round"]["p50"],
        scaling_rows[0]["df_us_per_round"]["p99"],
        scaling_rows[2]["df_us_per_round"]["p50"],
        scaling_rows[2]["df_us_per_round"]["p99"],
        scaling_rows[4]["df_us_per_round"]["p50"],
        scaling_rows[4]["df_us_per_round"]["p99"],
    ]
    pm_vals = [
        scaling_rows[0]["pm_us_per_round"]["p50"],
        scaling_rows[0]["pm_us_per_round"]["p99"],
        scaling_rows[2]["pm_us_per_round"]["p50"],
        scaling_rows[2]["pm_us_per_round"]["p99"],
        scaling_rows[4]["pm_us_per_round"]["p50"],
        scaling_rows[4]["pm_us_per_round"]["p99"],
    ]
    xx = np.arange(len(labels))
    ax.bar(xx - 0.18, df_vals, width=0.35, color="#0f766e", label="Dark Forest (Python->Rust)")
    ax.bar(xx + 0.18, pm_vals, width=0.35, color="#d97706", label="PyMatching 2.4.0 (Python->C++)")
    ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("µs / round")
    ax.set_title("Per-Round Tail Latency Summary (Includes FFI Call Overhead)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_closed_loop_tls_healing.pdf")
    fig.savefig(fig_dir / "fig3_closed_loop_tls_healing.png", dpi=180)
    plt.close(fig)
    print(f"Saved Track 1 publication figures to {fig_dir}")


def main():
    willow_res = run_willow_experiment()
    scaling_rows = run_scaling_experiment()

    out_dir = REPO_ROOT / "benchmark" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "qec_sota_showdown.json"
    csv_path = out_dir / "qec_sota_showdown.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "darkforest_version": darkforest.__version__,
                "pymatching_version": pymatching.__version__,
                "ldpc_version": ldpc.__version__,
                "stim_version": stim.__version__,
                "willow": willow_res,
                "scaling": scaling_rows,
            },
            f,
            indent=2,
        )
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["distance", "n_det", "df_ler", "pm_ler", "bp_ler", "df_p50_us_r", "df_p99_us_r", "pm_p50_us_r", "pm_p99_us_r", "bp_p50_us_r", "bp_p99_us_r"])
        for r in scaling_rows:
            w.writerow([
                r["distance"], r["n_det"], r["df_ler"], r["pm_ler"], r["bp_ler"],
                r["df_us_per_round"]["p50"], r["df_us_per_round"]["p99"],
                r["pm_us_per_round"]["p50"], r["pm_us_per_round"]["p99"],
                r["bp_us_per_round"]["p50"], r["bp_us_per_round"]["p99"],
            ])
    print(f"\nSaved: {csv_path}\nSaved: {json_path}")
    generate_figures(willow_res, scaling_rows)


if __name__ == "__main__":
    main()

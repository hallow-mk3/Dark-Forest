//! Production Quantum Hardware Control-Plane Interface:
//! 1. **AWG / FPGA Waveform Compiler (`CompiledAwgWaveform`)**:
//!    Converts Dark Forest's continuous `(u_x, u_y, u_z)` `ControlPulse` slices
//!    into quantized, IQ-modulated, cryogenic-pre-distorted hardware waveforms
//!    with native exporters for:
//!    - **QICK / RFSoC FPGA** waveform table JSON
//!    - **Quantum Machines OPX / QUA** waveform config JSON
//!    - **Qiskit OpenPulse** `Waveform` schedule JSON
//!    - **Flat interleaved `[i16]` DMA buffer** for zero-copy FPGA streaming
//! 2. **Real QPU Syndrome Stream Loader (`SyndromeLogDataset`)**:
//!    Parses standard Stim / Google Quantum AI `.01` ASCII, `.b8` bit-packed
//!    binary, and JSON detector-event streams directly into `Vec<u64>` bitmasks
//!    for `SurfaceCode3DTracker` and `SelfHealingQECSystem`.

use crate::quantum::pulse::ControlPulse;
use anyhow::{anyhow, Result};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

/// Hardware DAC / AWG timing and quantization configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwarePulseConfig {
    /// DAC sample rate in GS/s (e.g. `2.0` for RFSoC/QICK, `1.0` for OPX).
    pub sample_rate_ghz: f64,
    /// Signed DAC resolution in bits (e.g. `14` or `16`).
    pub dac_bits: u8,
    /// Full-scale amplitude corresponding to `max_dac_code` (in rad/ns or V).
    pub max_amplitude: f64,
    /// Intermediate frequency `f_IF` in GHz for digital IQ upconversion (`0.0` = baseband).
    pub if_freq_ghz: f64,
    /// Duration of each piecewise-constant control slice in nanoseconds.
    pub slice_duration_ns: f64,
    /// Optional first-order cryogenic coax inverse-exponential pre-distortion
    /// time constant `tau` in ns (compensates `1 - exp(-t/tau)` step droop).
    pub cryo_preemphasis_tau_ns: Option<f64>,
}

impl Default for HardwarePulseConfig {
    fn default() -> Self {
        Self {
            sample_rate_ghz: 2.0,
            dac_bits: 14,
            max_amplitude: 6.0,
            if_freq_ghz: 0.10,
            slice_duration_ns: 4.0,
            cryo_preemphasis_tau_ns: None,
        }
    }
}

/// Hardware-ready quantized AWG/FPGA waveform compiled from Dark Forest control pulses.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledAwgWaveform {
    pub config: HardwarePulseConfig,
    pub num_samples: usize,
    /// Normalized floating-point I/Q/Z envelopes in `[-1.0, 1.0]`.
    pub i_norm: Vec<f64>,
    pub q_norm: Vec<f64>,
    pub z_flux_norm: Vec<f64>,
    /// Quantized signed DAC codes bounded by `±(2^(dac_bits-1) - 1)`.
    pub i_dac: Vec<i16>,
    pub q_dac: Vec<i16>,
    pub z_flux_dac: Vec<i16>,
}

impl CompiledAwgWaveform {
    /// Compile Dark Forest 3-axis `(px, py, pz)` control pulses into quantized
    /// hardware DAC waveforms with optional cryogenic pre-emphasis and IQ
    /// upconversion.
    pub fn compile_from_pulses(
        pulses: &[ControlPulse; 3],
        config: HardwarePulseConfig,
    ) -> Result<Self> {
        if !(8..=16).contains(&config.dac_bits) {
            return Err(anyhow!(
                "dac_bits must be in 8..=16, got {}",
                config.dac_bits
            ));
        }
        if config.sample_rate_ghz <= 0.0 || config.slice_duration_ns <= 0.0 || config.max_amplitude <= 0.0 {
            return Err(anyhow!("sample_rate_ghz, slice_duration_ns, and max_amplitude must be > 0"));
        }

        let slices = pulses[0].amplitudes.len();
        if slices == 0 || pulses[1].amplitudes.len() != slices || pulses[2].amplitudes.len() != slices {
            return Err(anyhow!("all 3 control pulses must have equal non-zero slice counts"));
        }

        let samples_per_slice = ((config.slice_duration_ns * config.sample_rate_ghz).round() as usize).max(1);
        let num_samples = slices * samples_per_slice;
        let dt_ns = 1.0 / config.sample_rate_ghz;

        // 1. Upsample piecewise-constant slices to DAC sample grid
        let mut raw_x = Vec::with_capacity(num_samples);
        let mut raw_y = Vec::with_capacity(num_samples);
        let mut raw_z = Vec::with_capacity(num_samples);
        for s in 0..slices {
            let ux = pulses[0].amplitudes[s].tensor().get(0) as f64;
            let uy = pulses[1].amplitudes[s].tensor().get(0) as f64;
            let uz = pulses[2].amplitudes[s].tensor().get(0) as f64;
            for _ in 0..samples_per_slice {
                raw_x.push(ux);
                raw_y.push(uy);
                raw_z.push(uz);
            }
        }

        // 2. Optional causal discrete inverse-exponential cryogenic pre-emphasis:
        //    y[n] = x[n] + (tau / dt) * (x[n] - x[n-1])
        if let Some(tau) = config.cryo_preemphasis_tau_ns {
            if tau > 0.0 {
                let alpha = (tau / dt_ns).min(4.0);
                let apply_pre = |src: &[f64]| -> Vec<f64> {
                    let mut out = Vec::with_capacity(src.len());
                    for n in 0..src.len() {
                        let prev = if n == 0 { 0.0 } else { src[n - 1] };
                        out.push(src[n] + alpha * (src[n] - prev));
                    }
                    out
                };
                raw_x = apply_pre(&raw_x);
                raw_y = apply_pre(&raw_y);
                raw_z = apply_pre(&raw_z);
            }
        }

        // 3. Digital IQ upconversion + DAC full-scale clamping + signed quantization
        let max_code = ((1i32 << (config.dac_bits - 1)) - 1) as f64;
        let mut i_norm = Vec::with_capacity(num_samples);
        let mut q_norm = Vec::with_capacity(num_samples);
        let mut z_flux_norm = Vec::with_capacity(num_samples);
        let mut i_dac = Vec::with_capacity(num_samples);
        let mut q_dac = Vec::with_capacity(num_samples);
        let mut z_flux_dac = Vec::with_capacity(num_samples);

        for n in 0..num_samples {
            let t_ns = (n as f64) * dt_ns;
            let phase = TAU * config.if_freq_ghz * t_ns;
            let (sin_p, cos_p) = phase.sin_cos();

            // Complex envelope (ux + i*uy) modulated by exp(i * 2*pi*f_IF*t)
            let i_val = (raw_x[n] * cos_p - raw_y[n] * sin_p) / config.max_amplitude;
            let q_val = (raw_x[n] * sin_p + raw_y[n] * cos_p) / config.max_amplitude;
            let z_val = raw_z[n] / config.max_amplitude;

            let ic = i_val.clamp(-1.0, 1.0);
            let qc = q_val.clamp(-1.0, 1.0);
            let zc = z_val.clamp(-1.0, 1.0);

            i_norm.push(ic);
            q_norm.push(qc);
            z_flux_norm.push(zc);

            i_dac.push((ic * max_code).round() as i16);
            q_dac.push((qc * max_code).round() as i16);
            z_flux_dac.push((zc * max_code).round() as i16);
        }

        Ok(Self {
            config,
            num_samples,
            i_norm,
            q_norm,
            z_flux_norm,
            i_dac,
            q_dac,
            z_flux_dac,
        })
    }

    /// Flat interleaved `[I0, Q0, I1, Q1, ...]` signed 16-bit DMA buffer for
    /// zero-copy FPGA / RFSoC streaming.
    pub fn interleaved_iq_dma_i16(&self) -> Vec<i16> {
        let mut buf = Vec::with_capacity(self.num_samples * 2);
        for n in 0..self.num_samples {
            buf.push(self.i_dac[n]);
            buf.push(self.q_dac[n]);
        }
        buf
    }

    /// Export to **QICK / Xilinx RFSoC** waveform table JSON format.
    pub fn to_qick_json(&self, gen_ch: u32, flux_ch: Option<u32>) -> Result<String> {
        #[derive(Serialize)]
        struct QickExport<'a> {
            format: &'static str,
            gen_channel: u32,
            flux_channel: Option<u32>,
            sample_rate_ghz: f64,
            dac_bits: u8,
            length: usize,
            idata: &'a [i16],
            qdata: &'a [i16],
            zdata: &'a [i16],
        }
        let payload = QickExport {
            format: "qick_rfsoc_v1",
            gen_channel: gen_ch,
            flux_channel: flux_ch,
            sample_rate_ghz: self.config.sample_rate_ghz,
            dac_bits: self.config.dac_bits,
            length: self.num_samples,
            idata: &self.i_dac,
            qdata: &self.q_dac,
            zdata: &self.z_flux_dac,
        };
        Ok(serde_json::to_string_pretty(&payload)?)
    }

    /// Export to **Quantum Machines OPX / QUA** arbitrary waveform JSON format.
    pub fn to_opx_json(&self, element: &str, op_name: &str) -> Result<String> {
        #[derive(Serialize)]
        struct OpxExport<'a> {
            format: &'static str,
            element: &'a str,
            operation: &'a str,
            sample_rate_ghz: f64,
            length_ns: f64,
            waveforms: OpxWaveforms<'a>,
        }
        #[derive(Serialize)]
        struct OpxWaveforms<'a> {
            #[serde(rename = "I")]
            i: &'a [f64],
            #[serde(rename = "Q")]
            q: &'a [f64],
            flux: &'a [f64],
        }
        let payload = OpxExport {
            format: "qm_opx_qua_v1",
            element,
            operation: op_name,
            sample_rate_ghz: self.config.sample_rate_ghz,
            length_ns: (self.num_samples as f64) / self.config.sample_rate_ghz,
            waveforms: OpxWaveforms {
                i: &self.i_norm,
                q: &self.q_norm,
                flux: &self.z_flux_norm,
            },
        };
        Ok(serde_json::to_string_pretty(&payload)?)
    }

    /// Export to **Qiskit OpenPulse** complex `Waveform` schedule JSON format.
    pub fn to_qiskit_pulse_json(&self, qubit: u32, gate_name: &str) -> Result<String> {
        #[derive(Serialize)]
        struct QiskitPulseExport<'a> {
            format: &'static str,
            qubit: u32,
            gate: &'a str,
            dt_ns: f64,
            samples_iq: Vec<[f64; 2]>,
            flux_z: &'a [f64],
        }
        let samples_iq: Vec<[f64; 2]> = self
            .i_norm
            .iter()
            .zip(self.q_norm.iter())
            .map(|(&i, &q)| [i, q])
            .collect();
        let payload = QiskitPulseExport {
            format: "qiskit_openpulse_v1",
            qubit,
            gate: gate_name,
            dt_ns: 1.0 / self.config.sample_rate_ghz,
            samples_iq,
            flux_z: &self.z_flux_norm,
        };
        Ok(serde_json::to_string_pretty(&payload)?)
    }

    /// Export to **OpenQASM 3.0 (`defcalgrammar "openpulse"`)** calibration and
    /// dynamical-decoupling verification circuit for real superconducting QPUs.
    pub fn to_openqasm3_cal(&self, qubit_index: usize, gate_name: &str) -> String {
        let dt_ns = 1.0 / self.config.sample_rate_ghz;
        let mut s = String::new();
        s.push_str("OPENQASM 3.0;\n");
        s.push_str("include \"stdgates.inc\";\n");
        s.push_str("defcalgrammar \"openpulse\";\n\n");
        s.push_str(&format!(
            "// Dark Forest DemPhysicsBridge TLS-decoupling pulse export (dt={dt_ns:.4} ns, samples={})\n",
            self.num_samples
        ));
        s.push_str(&format!(
            "cal {{\n    frame d{qubit_index} = newframe(d{qubit_index}_port, {:.6}ghz, 0.0);\n",
            self.config.if_freq_ghz
        ));
        s.push_str(&format!(
            "    array[complex[float[64]], {}] wf_{gate_name} = {{\n        ",
            self.num_samples
        ));
        for (idx, (&iv, &qv)) in self.i_norm.iter().zip(self.q_norm.iter()).enumerate() {
            if idx > 0 {
                if idx % 4 == 0 {
                    s.push_str(",\n        ");
                } else {
                    s.push_str(", ");
                }
            }
            let sign = if qv >= 0.0 { "+" } else { "-" };
            s.push_str(&format!("{iv:.6}{sign}{:.6}im", qv.abs()));
        }
        s.push_str("\n    };\n}\n\n");
        s.push_str(&format!(
            "defcal df_{gate_name} $q{qubit_index} {{\n    play(d{qubit_index}, wf_{gate_name});\n}}\n\n"
        ));
        s.push_str(&format!(
            "qubit[{n}] q;\nbit[{n}] c;\n\n",
            n = qubit_index + 1
        ));
        s.push_str(&format!(
            "// Dynamical-decoupling verification circuit\ndf_{gate_name} q[{qubit_index}];\ndf_{gate_name} q[{qubit_index}];\nc[{qubit_index}] = measure q[{qubit_index}];\n"
        ));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::Value;
    use crate::tensor::Tensor;

    #[test]
    fn openqasm3_export_emits_valid_defcal_and_samples() {
        let mk = |p: &str, vals: &[f32]| ControlPulse::new(
            crate::quantum::operators::pauli_string(p).unwrap(),
            vals.iter()
                .map(|&v| Value::leaf(Tensor::from_vec(vec![v], vec![1]).unwrap()))
                .collect(),
        );
        let pulses = [mk("X", &[1.0, -0.5, 0.25]), mk("Y", &[0.0, 0.5, -0.25]), mk("Z", &[0.0, 0.0, 0.0])];
        let cfg = HardwarePulseConfig {
            sample_rate_ghz: 1.0,
            slice_duration_ns: 2.0,
            ..Default::default()
        };
        let wf = CompiledAwgWaveform::compile_from_pulses(&pulses, cfg).unwrap();
        let qasm = wf.to_openqasm3_cal(0, "x_tls");
        assert!(qasm.starts_with("OPENQASM 3.0;"));
        assert!(qasm.contains("defcalgrammar \"openpulse\";"));
        assert!(qasm.contains("defcal df_x_tls $q0"));
        assert!(qasm.contains("array[complex[float[64]], 6] wf_x_tls"));
        assert!(qasm.contains("play(d0, wf_x_tls);"));
    }
}

/// Real QPU / Stim detector-event syndrome stream loader.
///
/// Supports standard `.01` ASCII detector logs (one shot per line of `'0'`/`'1'`),
/// Stim `.b8` bit-packed binary detector logs, and JSON syndrome logs exported
/// from IBM Quantum / Google Quantum AI experiments.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SyndromeLogDataset {
    pub num_detectors: usize,
    pub shots: Vec<u64>,
    pub observable_flips: Option<Vec<bool>>,
}

impl SyndromeLogDataset {
    /// Parse standard Stim / Google Quantum AI `.01` ASCII detector-event text
    /// (one shot per line; e.g. `"0010100000000000"`).
    pub fn from_01_ascii(text: &str, num_detectors: usize) -> Result<Self> {
        if num_detectors == 0 || num_detectors > 64 {
            return Err(anyhow!(
                "num_detectors must be in 1..=64, got {num_detectors}"
            ));
        }
        let mut shots = Vec::new();
        for (line_idx, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if line.len() < num_detectors {
                return Err(anyhow!(
                    "line {line_idx} has {} bits, expected at least {num_detectors}",
                    line.len()
                ));
            }
            let mut mask = 0u64;
            for (bit_idx, ch) in line.chars().take(num_detectors).enumerate() {
                match ch {
                    '0' => {}
                    '1' => mask |= 1u64 << bit_idx,
                    other => {
                        return Err(anyhow!(
                            "unexpected char '{other}' at line {line_idx} col {bit_idx}"
                        ))
                    }
                }
            }
            shots.push(mask);
        }
        Ok(Self {
            num_detectors,
            shots,
            observable_flips: None,
        })
    }

    /// Parse standard Stim `.b8` bit-packed binary detector-event buffer
    /// (LSB-first, `ceil(num_detectors / 8)` bytes per shot).
    pub fn from_b8_bytes(bytes: &[u8], num_detectors: usize) -> Result<Self> {
        if num_detectors == 0 || num_detectors > 64 {
            return Err(anyhow!(
                "num_detectors must be in 1..=64, got {num_detectors}"
            ));
        }
        let bytes_per_shot = (num_detectors + 7) / 8;
        if bytes.len() % bytes_per_shot != 0 {
            return Err(anyhow!(
                "b8 byte length {} is not a multiple of bytes_per_shot ({bytes_per_shot})",
                bytes.len()
            ));
        }
        let n_shots = bytes.len() / bytes_per_shot;
        let bit_mask = if num_detectors == 64 {
            u64::MAX
        } else {
            (1u64 << num_detectors) - 1
        };
        let mut shots = Vec::with_capacity(n_shots);
        for s in 0..n_shots {
            let mut mask = 0u64;
            for b in 0..bytes_per_shot {
                mask |= (bytes[s * bytes_per_shot + b] as u64) << (8 * b);
            }
            shots.push(mask & bit_mask);
        }
        Ok(Self {
            num_detectors,
            shots,
            observable_flips: None,
        })
    }

    /// Serialize to Stim `.b8` bit-packed bytes (useful for roundtrip tests & export).
    pub fn to_b8_bytes(&self) -> Vec<u8> {
        let bytes_per_shot = (self.num_detectors + 7) / 8;
        let mut out = Vec::with_capacity(self.shots.len() * bytes_per_shot);
        for &mask in &self.shots {
            for b in 0..bytes_per_shot {
                out.push(((mask >> (8 * b)) & 0xFF) as u8);
            }
        }
        out
    }

    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

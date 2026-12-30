//! Portable batched Belief-Propagation compute backend trait (`QecBpBackend`).
//!
//! Eliminates NVIDIA CUDA lock-in by providing a single uniform interface across:
//! - `CpuBpBackend`: Rayon-parallel flooding BP (always available, zero GPU deps)
//! - `CudaBpBackend` (`feature = "cuda"`): persistent CUDA context (`qec_bp.cu`)
//! - `WgpuBpBackend` (`feature = "wgpu"`): portable WGSL compute shader (`qec_bp.wgsl`)
//!   running on Vulkan, DirectX 12, and Metal (AMD, Intel, Apple Silicon, NVIDIA).

use crate::quantum::hypergraph_decoder::{fast_atanh_f32, fast_tanh_f32, CircuitBeliefMatchingDecoder};
use anyhow::Result;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    CpuRayon,
    Cuda,
    Wgpu,
}

/// Uniform interface for batched flooding Sum-Product BP across CPU, CUDA, and wgpu.
pub trait QecBpBackend {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> String;
    /// Run batched damped fractional Sum-Product BP.
    /// `syndromes` has length `batch_size * num_checks` (values `0` or `1`).
    /// Returns flattened posterior LLRs of length `batch_size * num_vars`.
    fn run_bp_batch(
        &mut self,
        syndromes: &[u8],
        batch_size: usize,
        bp_iters: usize,
        gamma: f32,
        msg_scale: f32,
        prim_msg_weight: f32,
    ) -> Result<Vec<f32>>;
}

/// Portable Rayon-parallel CPU flooding BP backend (exact algorithmic reference
/// matching both `qec_bp.cu` and `shaders/qec_bp.wgsl`).
pub struct CpuBpBackend {
    check_ptr: Vec<u32>,
    check_vars: Vec<u32>,
    var_ptr: Vec<u32>,
    var_checks: Vec<u32>,
    var_c2v_slots: Vec<u32>,
    prior_llr: Vec<f32>,
    det_is_prim: Vec<u8>,
    num_checks: usize,
    num_vars: usize,
    total_incidences: usize,
}

impl CpuBpBackend {
    pub fn from_decoder(dec: &CircuitBeliefMatchingDecoder) -> Self {
        Self {
            check_ptr: dec.check_ptr.clone(),
            check_vars: dec.check_vars.clone(),
            var_ptr: dec.var_ptr.clone(),
            var_checks: dec.var_checks.clone(),
            var_c2v_slots: dec.var_c2v_slots.clone(),
            prior_llr: dec.he_prior_llr_f32.clone(),
            det_is_prim: dec.det_is_prim_u8.clone(),
            num_checks: dec.num_detectors,
            num_vars: dec.he_probs.len(),
            total_incidences: dec.check_vars.len(),
        }
    }

    fn run_single(
        &self,
        syn: &[u8],
        bp_iters: usize,
        gamma: f32,
        msg_scale: f32,
        prim_msg_weight: f32,
    ) -> Vec<f32> {
        let mut c2v = vec![0.0f32; self.total_incidences];
        let mut post = self.prior_llr.clone();
        let mut avg = vec![0.0f32; self.num_vars];
        let one_m_gamma = 1.0 - gamma;
        let avg_start = bp_iters / 2;
        let mut avg_cnt = 0usize;

        for iter in 0..bp_iters {
            for c in 0..self.num_checks {
                let s = self.check_ptr[c] as usize;
                let e = self.check_ptr[c + 1] as usize;
                if e <= s {
                    continue;
                }
                let syn_sign = if syn[c] != 0 { -1.0f32 } else { 1.0f32 };
                let mut prod_all = syn_sign;
                let mut zero_cnt = 0usize;
                let mut zero_idx = s;
                for idx in s..e {
                    let v = self.check_vars[idx] as usize;
                    let v2c = (post[v] - c2v[idx]).clamp(-10.0, 10.0);
                    let th = fast_tanh_f32(0.5 * v2c);
                    if th.abs() < 1e-6 {
                        zero_cnt += 1;
                        zero_idx = idx;
                    } else {
                        prod_all *= th;
                    }
                }
                for idx in s..e {
                    let prod_ex = if zero_cnt >= 2 {
                        0.0
                    } else if zero_cnt == 1 {
                        if idx == zero_idx { prod_all } else { 0.0 }
                    } else {
                        let v = self.check_vars[idx] as usize;
                        let v2c = (post[v] - c2v[idx]).clamp(-10.0, 10.0);
                        let th = fast_tanh_f32(0.5 * v2c);
                        prod_all / th
                    };
                    let new_msg = (msg_scale * 2.0 * fast_atanh_f32(prod_ex)).clamp(-16.0, 16.0);
                    c2v[idx] = one_m_gamma * c2v[idx] + gamma * new_msg;
                }
            }
            for v in 0..self.num_vars {
                let vs = self.var_ptr[v] as usize;
                let ve = self.var_ptr[v + 1] as usize;
                let mut acc = self.prior_llr[v];
                for vi in vs..ve {
                    acc += c2v[self.var_c2v_slots[vi] as usize];
                }
                post[v] = acc;
                if iter >= avg_start {
                    avg[v] += acc;
                }
            }
            if iter >= avg_start {
                avg_cnt += 1;
            }
        }

        let inv_avg = if avg_cnt > 0 { 1.0 / (avg_cnt as f32) } else { 1.0 };
        let scale_p = 1.0 - prim_msg_weight;
        let mut out = vec![0.0f32; self.num_vars];
        for v in 0..self.num_vars {
            let mut val = if avg_cnt > 0 { avg[v] * inv_avg } else { post[v] };
            if scale_p.abs() > 1e-5 {
                let vs = self.var_ptr[v] as usize;
                let ve = self.var_ptr[v + 1] as usize;
                let mut p_msg = 0.0f32;
                for vi in vs..ve {
                    let c = self.var_checks[vi] as usize;
                    if self.det_is_prim[c] != 0 {
                        p_msg += c2v[self.var_c2v_slots[vi] as usize];
                    }
                }
                val -= scale_p * p_msg;
            }
            out[v] = val;
        }
        out
    }
}

impl QecBpBackend for CpuBpBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::CpuRayon
    }

    fn name(&self) -> String {
        format!("CPU Rayon ({} threads)", rayon::current_num_threads())
    }

    fn run_bp_batch(
        &mut self,
        syndromes: &[u8],
        batch_size: usize,
        bp_iters: usize,
        gamma: f32,
        msg_scale: f32,
        prim_msg_weight: f32,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            syndromes.len() == batch_size * self.num_checks,
            "syndrome buffer length mismatch"
        );
        let chunks: Vec<Vec<f32>> = (0..batch_size)
            .into_par_iter()
            .map(|s| {
                let syn = &syndromes[s * self.num_checks..(s + 1) * self.num_checks];
                self.run_single(syn, bp_iters, gamma, msg_scale, prim_msg_weight)
            })
            .collect();
        let mut out = Vec::with_capacity(batch_size * self.num_vars);
        for c in chunks {
            out.extend_from_slice(&c);
        }
        Ok(out)
    }
}

#[cfg(feature = "cuda")]
pub struct CudaBpBackend {
    ctx: darkforest_cuda::kernels::CudaQecContext,
    num_vars: usize,
}

#[cfg(feature = "cuda")]
impl CudaBpBackend {
    pub fn from_decoder(dec: &CircuitBeliefMatchingDecoder, max_batch: usize) -> Result<Self> {
        let ctx = dec.create_cuda_context(max_batch)?;
        Ok(Self {
            ctx,
            num_vars: dec.he_probs.len(),
        })
    }
}

#[cfg(feature = "cuda")]
impl QecBpBackend for CudaBpBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn name(&self) -> String {
        "NVIDIA CUDA (qec_bp.cu)".to_string()
    }

    fn run_bp_batch(
        &mut self,
        syndromes: &[u8],
        batch_size: usize,
        bp_iters: usize,
        gamma: f32,
        msg_scale: f32,
        prim_msg_weight: f32,
    ) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; batch_size * self.num_vars];
        self.ctx
            .run_batch(syndromes, &mut out, batch_size, bp_iters, gamma, msg_scale, prim_msg_weight)?;
        Ok(out)
    }
}

#[cfg(feature = "wgpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WgpuBpParams {
    num_checks: u32,
    num_vars: u32,
    total_incidences: u32,
    bp_iters: u32,
    gamma: f32,
    msg_scale: f32,
    prim_msg_weight: f32,
    _pad: u32,
}

/// Portable GPU backend powered by `wgpu` + WGSL (`Vulkan` / `DX12` / `Metal`).
/// Runs on AMD, Intel, Apple Silicon, and NVIDIA GPUs with zero CUDA dependency.
#[cfg(feature = "wgpu")]
pub struct WgpuBpBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    adapter_name: String,
    buf_check_ptr: wgpu::Buffer,
    buf_check_vars: wgpu::Buffer,
    buf_var_ptr: wgpu::Buffer,
    buf_var_checks: wgpu::Buffer,
    buf_var_c2v_slots: wgpu::Buffer,
    buf_prior_llr: wgpu::Buffer,
    buf_det_is_prim: wgpu::Buffer,
    buf_params: wgpu::Buffer,
    buf_syndromes: wgpu::Buffer,
    buf_c2v_all: wgpu::Buffer,
    buf_post_all: wgpu::Buffer,
    buf_avg_all: wgpu::Buffer,
    buf_out_llrs: wgpu::Buffer,
    buf_readback: wgpu::Buffer,
    max_batch: usize,
    num_checks: usize,
    num_vars: usize,
    total_incidences: usize,
}

#[cfg(feature = "wgpu")]
impl WgpuBpBackend {
    pub fn from_decoder(dec: &CircuitBeliefMatchingDecoder, max_batch: usize) -> Result<Self> {
        use wgpu::util::DeviceExt;
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("no wgpu adapter available"))?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let mut limits = wgpu::Limits::default();
        let adapter_limits = adapter.limits();
        limits.max_storage_buffers_per_shader_stage =
            adapter_limits.max_storage_buffers_per_shader_stage.max(12);
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("darkforest_qec_bp"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("qec_bp_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/qec_bp.wgsl").into()),
        });

        let ro_entry = |binding: u32, uniform: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if uniform {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: true }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("qec_bp_bgl"),
            entries: &[
                ro_entry(0, true),
                ro_entry(1, false),
                ro_entry(2, false),
                ro_entry(3, false),
                ro_entry(4, false),
                ro_entry(5, false),
                ro_entry(6, false),
                ro_entry(7, false),
                ro_entry(8, false),
                rw_entry(9),
                rw_entry(10),
                rw_entry(11),
                rw_entry(12),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("qec_bp_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("qec_bp_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let num_checks = dec.num_detectors;
        let num_vars = dec.he_probs.len();
        let total_incidences = dec.check_vars.len().max(1);
        let det_is_prim_u32: Vec<u32> = dec.det_is_prim_u8.iter().map(|&x| x as u32).collect();

        let make_ro = |label: &str, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: if bytes.is_empty() { &[0, 0, 0, 0] } else { bytes },
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let make_rw = |label: &str, size: u64| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let buf_params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qec_bp_params"),
            size: std::mem::size_of::<WgpuBpParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_bytes = (max_batch * num_vars * 4) as u64;
        let buf_readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("qec_bp_readback"),
            size: out_bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            buf_check_ptr: make_ro("check_ptr", bytemuck::cast_slice(&dec.check_ptr)),
            buf_check_vars: make_ro("check_vars", bytemuck::cast_slice(&dec.check_vars)),
            buf_var_ptr: make_ro("var_ptr", bytemuck::cast_slice(&dec.var_ptr)),
            buf_var_checks: make_ro("var_checks", bytemuck::cast_slice(&dec.var_checks)),
            buf_var_c2v_slots: make_ro("var_c2v_slots", bytemuck::cast_slice(&dec.var_c2v_slots)),
            buf_prior_llr: make_ro("prior_llr", bytemuck::cast_slice(&dec.he_prior_llr_f32)),
            buf_det_is_prim: make_ro("det_is_prim", bytemuck::cast_slice(&det_is_prim_u32)),
            buf_params,
            buf_syndromes: make_rw("syndromes", (max_batch * num_checks * 4) as u64),
            buf_c2v_all: make_rw("c2v_all", (max_batch * total_incidences * 4) as u64),
            buf_post_all: make_rw("post_all", out_bytes),
            buf_avg_all: make_rw("avg_all", out_bytes),
            buf_out_llrs: make_rw("out_llrs", out_bytes),
            buf_readback,
            device,
            queue,
            pipeline,
            bgl,
            adapter_name,
            max_batch,
            num_checks,
            num_vars,
            total_incidences,
        })
    }
}

#[cfg(feature = "wgpu")]
impl QecBpBackend for WgpuBpBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Wgpu
    }

    fn name(&self) -> String {
        format!("wgpu ({})", self.adapter_name)
    }

    fn run_bp_batch(
        &mut self,
        syndromes: &[u8],
        batch_size: usize,
        bp_iters: usize,
        gamma: f32,
        msg_scale: f32,
        prim_msg_weight: f32,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(batch_size <= self.max_batch, "batch_size exceeds max_batch");
        anyhow::ensure!(
            syndromes.len() == batch_size * self.num_checks,
            "syndrome buffer length mismatch"
        );
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let params = WgpuBpParams {
            num_checks: self.num_checks as u32,
            num_vars: self.num_vars as u32,
            total_incidences: self.total_incidences as u32,
            bp_iters: bp_iters as u32,
            gamma,
            msg_scale,
            prim_msg_weight,
            _pad: 0,
        };
        let syn_u32: Vec<u32> = syndromes.iter().map(|&b| b as u32).collect();
        self.queue.write_buffer(&self.buf_params, 0, bytemuck::bytes_of(&params));
        self.queue.write_buffer(&self.buf_syndromes, 0, bytemuck::cast_slice(&syn_u32));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("qec_bp_bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.buf_params.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.buf_check_ptr.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.buf_check_vars.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.buf_var_ptr.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: self.buf_var_checks.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: self.buf_var_c2v_slots.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: self.buf_prior_llr.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: self.buf_det_is_prim.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: self.buf_syndromes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: self.buf_c2v_all.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: self.buf_post_all.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: self.buf_avg_all.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: self.buf_out_llrs.as_entire_binding() },
            ],
        });

        let out_bytes = (batch_size * self.num_vars * 4) as u64;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("qec_bp_encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("qec_bp_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.pipeline);
            cpass.set_bind_group(0, &bind_group, &[]);
            cpass.dispatch_workgroups(batch_size as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.buf_out_llrs, 0, &self.buf_readback, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.buf_readback.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv().map_err(|_| anyhow::anyhow!("wgpu readback channel closed"))??;
        let mapped = slice.get_mapped_range();
        let floats: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        self.buf_readback.unmap();
        Ok(floats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantum::stim_dem::{generate_rotated_surface_code_stim, try_compile_dem_from_stim_str};

    #[test]
    fn cpu_bp_backend_runs_batch() {
        let stim = generate_rotated_surface_code_stim(3, 3, 0.005);
        let dem = try_compile_dem_from_stim_str(&stim, None).unwrap();
        let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 10, 0.65);
        let (syns, _) = dem.sample_synthetic_shots(&[], 8, 42);
        let mut flat = vec![0u8; 8 * dem.num_detectors];
        for (s, syn) in syns.iter().enumerate() {
            for (d, &b) in syn.iter().enumerate() {
                flat[s * dem.num_detectors + d] = b as u8;
            }
        }
        let mut cpu = CpuBpBackend::from_decoder(&dec);
        let out = cpu.run_bp_batch(&flat, 8, 10, 0.65, 0.75, 0.20).unwrap();
        assert_eq!(out.len(), 8 * dem.hyperedges.len());
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn wgpu_bp_matches_cpu_flooding_reference() {
        let stim = generate_rotated_surface_code_stim(3, 3, 0.005);
        let dem = try_compile_dem_from_stim_str(&stim, None).unwrap();
        let dec = CircuitBeliefMatchingDecoder::from_dem(&dem, 10, 0.65);
        let Ok(mut gpu) = WgpuBpBackend::from_decoder(&dec, 8) else {
            eprintln!("[skip] no wgpu adapter available");
            return;
        };
        let (syns, _) = dem.sample_synthetic_shots(&[], 8, 42);
        let mut flat = vec![0u8; 8 * dem.num_detectors];
        for (s, syn) in syns.iter().enumerate() {
            for (d, &b) in syn.iter().enumerate() {
                flat[s * dem.num_detectors + d] = b as u8;
            }
        }
        let mut cpu = CpuBpBackend::from_decoder(&dec);
        let cpu_out = cpu.run_bp_batch(&flat, 8, 10, 0.65, 0.75, 0.20).unwrap();
        let gpu_out = gpu.run_bp_batch(&flat, 8, 10, 0.65, 0.75, 0.20).unwrap();
        let max_diff = cpu_out
            .iter()
            .zip(gpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("wgpu adapter={} max_abs_diff={max_diff:.2e}", gpu.name());
        assert!(max_diff < 1e-2, "wgpu vs cpu BP mismatch: {max_diff}");
    }
}

/// Uniform interface for batched Open-Quantum-System Lindblad RK4 evolution
/// (forward density-matrix propagation or Heisenberg adjoint).
pub trait QuantumLindbladBackend {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> String;
    #[allow(clippy::too_many_arguments)]
    fn evolve_rk4(
        &mut self,
        rho_re: &[f64],
        rho_im: &[f64],
        h_re: &[f64],
        h_im: &[f64],
        l_re: &[f64],
        l_im: &[f64],
        gammas: &[f64],
        batch: usize,
        d: usize,
        dt: f64,
        steps: usize,
        is_adjoint: bool,
    ) -> Result<(Vec<f64>, Vec<f64>)>;
}

/// Always-available exact `f64` CPU Lindblad RK4 backend.
#[derive(Default)]
pub struct CpuLindbladBackend;

impl CpuLindbladBackend {
    fn cgemm(
        a_re: &[f64],
        a_im: &[f64],
        b_re: &[f64],
        b_im: &[f64],
        d: usize,
        op_a_dag: bool,
        op_b_dag: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut c_re = vec![0.0f64; d * d];
        let mut c_im = vec![0.0f64; d * d];
        for r in 0..d {
            for c in 0..d {
                let mut sr = 0.0f64;
                let mut si = 0.0f64;
                for k in 0..d {
                    let (ar, ai) = if !op_a_dag {
                        (a_re[r * d + k], a_im[r * d + k])
                    } else {
                        (a_re[k * d + r], -a_im[k * d + r])
                    };
                    let (br, bi) = if !op_b_dag {
                        (b_re[k * d + c], b_im[k * d + c])
                    } else {
                        (b_re[c * d + k], -b_im[c * d + k])
                    };
                    sr += ar * br - ai * bi;
                    si += ar * bi + ai * br;
                }
                c_re[r * d + c] = sr;
                c_im[r * d + c] = si;
            }
        }
        (c_re, c_im)
    }

    #[allow(clippy::too_many_arguments)]
    fn rhs(
        x_re: &[f64],
        x_im: &[f64],
        h_re: &[f64],
        h_im: &[f64],
        l_re: &[f64],
        l_im: &[f64],
        ldl_re: &[f64],
        ldl_im: &[f64],
        gammas: &[f64],
        d: usize,
        is_adjoint: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let dd = d * d;
        let comm_sign = if is_adjoint { 1.0 } else { -1.0 };
        let (hx_r, hx_i) = Self::cgemm(h_re, h_im, x_re, x_im, d, false, false);
        let (xh_r, xh_i) = Self::cgemm(x_re, x_im, h_re, h_im, d, false, false);
        let mut out_r = vec![0.0f64; dd];
        let mut out_i = vec![0.0f64; dd];
        for i in 0..dd {
            let dr = hx_r[i] - xh_r[i];
            let di = hx_i[i] - xh_i[i];
            out_r[i] += -comm_sign * di;
            out_i[i] += comm_sign * dr;
        }
        for (k, &gamma) in gammas.iter().enumerate() {
            if gamma == 0.0 {
                continue;
            }
            let lr = &l_re[k * dd..(k + 1) * dd];
            let li = &l_im[k * dd..(k + 1) * dd];
            let ldlr = &ldl_re[k * dd..(k + 1) * dd];
            let ldli = &ldl_im[k * dd..(k + 1) * dd];
            let (j_r, j_i) = if !is_adjoint {
                let (t_r, t_i) = Self::cgemm(lr, li, x_re, x_im, d, false, false);
                Self::cgemm(&t_r, &t_i, lr, li, d, false, true)
            } else {
                let (t_r, t_i) = Self::cgemm(lr, li, x_re, x_im, d, true, false);
                Self::cgemm(&t_r, &t_i, lr, li, d, false, false)
            };
            let (ax_r, ax_i) = Self::cgemm(ldlr, ldli, x_re, x_im, d, false, false);
            let (xa_r, xa_i) = Self::cgemm(x_re, x_im, ldlr, ldli, d, false, false);
            for i in 0..dd {
                out_r[i] += gamma * (j_r[i] - 0.5 * (ax_r[i] + xa_r[i]));
                out_i[i] += gamma * (j_i[i] - 0.5 * (ax_i[i] + xa_i[i]));
            }
        }
        (out_r, out_i)
    }
}

impl QuantumLindbladBackend for CpuLindbladBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::CpuRayon
    }

    fn name(&self) -> String {
        "CPU f64 Lindblad RK4".to_string()
    }

    fn evolve_rk4(
        &mut self,
        rho_re: &[f64],
        rho_im: &[f64],
        h_re: &[f64],
        h_im: &[f64],
        l_re: &[f64],
        l_im: &[f64],
        gammas: &[f64],
        batch: usize,
        d: usize,
        dt: f64,
        steps: usize,
        is_adjoint: bool,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let dd = d * d;
        let n_jump = gammas.len();
        let mut ldl_re = vec![0.0f64; n_jump * dd];
        let mut ldl_im = vec![0.0f64; n_jump * dd];
        for k in 0..n_jump {
            let lr = &l_re[k * dd..(k + 1) * dd];
            let li = &l_im[k * dd..(k + 1) * dd];
            let (pr, pi) = Self::cgemm(lr, li, lr, li, d, true, false);
            ldl_re[k * dd..(k + 1) * dd].copy_from_slice(&pr);
            ldl_im[k * dd..(k + 1) * dd].copy_from_slice(&pi);
        }
        let mut out_re = rho_re.to_vec();
        let mut out_im = rho_im.to_vec();
        let dt6 = dt / 6.0;
        let add = |ar: &[f64], ai: &[f64], br: &[f64], bi: &[f64], s: f64| -> (Vec<f64>, Vec<f64>) {
            (
                ar.iter().zip(br.iter()).map(|(x, y)| x + s * y).collect(),
                ai.iter().zip(bi.iter()).map(|(x, y)| x + s * y).collect(),
            )
        };
        for b in 0..batch {
            let mut rr = out_re[b * dd..(b + 1) * dd].to_vec();
            let mut ri = out_im[b * dd..(b + 1) * dd].to_vec();
            for _ in 0..steps {
                let (k1r, k1i) = Self::rhs(&rr, &ri, h_re, h_im, l_re, l_im, &ldl_re, &ldl_im, gammas, d, is_adjoint);
                let (s2r, s2i) = add(&rr, &ri, &k1r, &k1i, 0.5 * dt);
                let (k2r, k2i) = Self::rhs(&s2r, &s2i, h_re, h_im, l_re, l_im, &ldl_re, &ldl_im, gammas, d, is_adjoint);
                let (s3r, s3i) = add(&rr, &ri, &k2r, &k2i, 0.5 * dt);
                let (k3r, k3i) = Self::rhs(&s3r, &s3i, h_re, h_im, l_re, l_im, &ldl_re, &ldl_im, gammas, d, is_adjoint);
                let (s4r, s4i) = add(&rr, &ri, &k3r, &k3i, dt);
                let (k4r, k4i) = Self::rhs(&s4r, &s4i, h_re, h_im, l_re, l_im, &ldl_re, &ldl_im, gammas, d, is_adjoint);
                for i in 0..dd {
                    rr[i] += dt6 * (k1r[i] + 2.0 * k2r[i] + 2.0 * k3r[i] + k4r[i]);
                    ri[i] += dt6 * (k1i[i] + 2.0 * k2i[i] + 2.0 * k3i[i] + k4i[i]);
                }
            }
            out_re[b * dd..(b + 1) * dd].copy_from_slice(&rr);
            out_im[b * dd..(b + 1) * dd].copy_from_slice(&ri);
        }
        Ok((out_re, out_im))
    }
}

/// NVIDIA CUDA backend (`quantum_adjoint.cu`).
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct CudaLindbladBackend;

#[cfg(feature = "cuda")]
impl QuantumLindbladBackend for CudaLindbladBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn name(&self) -> String {
        "NVIDIA CUDA (quantum_adjoint.cu)".to_string()
    }

    fn evolve_rk4(
        &mut self,
        rho_re: &[f64],
        rho_im: &[f64],
        h_re: &[f64],
        h_im: &[f64],
        l_re: &[f64],
        l_im: &[f64],
        gammas: &[f64],
        batch: usize,
        d: usize,
        dt: f64,
        steps: usize,
        is_adjoint: bool,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        darkforest_cuda::kernels::cuda_lindblad_batch_rk4_f64(
            rho_re, rho_im, h_re, h_im, l_re, l_im, gammas, batch, d, dt, steps, is_adjoint,
        )
    }
}

#[cfg(feature = "wgpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WgpuLindbladParams {
    batch: u32,
    d: u32,
    total: u32,
    a_batched: u32,
    b_batched: u32,
    op_a: u32,
    op_b: u32,
    _pad: u32,
    alpha: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
}

/// Portable GPU Lindblad RK4 & Heisenberg Adjoint backend powered by `wgpu` + WGSL
/// (`shaders/lindblad_rk4.wgsl`, running on Vulkan / DX12 / Metal).
#[cfg(feature = "wgpu")]
pub struct WgpuLindbladBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    p_cgemm: wgpu::ComputePipeline,
    p_comm: wgpu::ComputePipeline,
    p_diss: wgpu::ComputePipeline,
    p_axpy: wgpu::ComputePipeline,
    p_acc: wgpu::ComputePipeline,
    adapter_name: String,
}

#[cfg(feature = "wgpu")]
impl WgpuLindbladBackend {
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| anyhow::anyhow!("no wgpu adapter available"))?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);
        let mut limits = wgpu::Limits::default();
        limits.max_storage_buffers_per_shader_stage =
            adapter.limits().max_storage_buffers_per_shader_stage.max(10);
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("darkforest_lindblad_wgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lindblad_rk4_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/lindblad_rk4.wgsl").into()),
        });
        let ro = |binding: u32, uniform: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: if uniform {
                    wgpu::BufferBindingType::Uniform
                } else {
                    wgpu::BufferBindingType::Storage { read_only: true }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lindblad_bgl"),
            entries: &[
                ro(0, true),
                ro(1, false),
                ro(2, false),
                ro(3, false),
                ro(4, false),
                ro(5, false),
                ro(6, false),
                rw(7),
                rw(8),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Ok(Self {
            p_cgemm: mk("batched_cgemm"),
            p_comm: mk("commutator_acc"),
            p_diss: mk("dissipator_acc"),
            p_axpy: mk("axpy_complex"),
            p_acc: mk("acc_scaled_complex"),
            device,
            queue,
            bgl,
            adapter_name,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        pipe: &wgpu::ComputePipeline,
        params: WgpuLindbladParams,
        a: (&wgpu::Buffer, &wgpu::Buffer),
        b: (&wgpu::Buffer, &wgpu::Buffer),
        c: (&wgpu::Buffer, &wgpu::Buffer),
        out: (&wgpu::Buffer, &wgpu::Buffer),
    ) {
        use wgpu::util::DeviceExt;
        let pbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: a.1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: b.0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: b.1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: c.0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: c.1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: out.0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: out.1.as_entire_binding() },
            ],
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            cp.set_pipeline(pipe);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups((params.total + 63) / 64, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
    }

    fn read_buf(&self, src: &wgpu::Buffer, n: usize) -> Result<Vec<f32>> {
        let bytes = (n * 4) as u64;
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(src, 0, &rb, 0, bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = rb.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| anyhow::anyhow!("wgpu lindblad readback closed"))??;
        let mapped = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        rb.unmap();
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_rhs(
        &self,
        batch: usize,
        d: usize,
        total: usize,
        comm_sign: f32,
        is_adjoint: bool,
        x: (&wgpu::Buffer, &wgpu::Buffer),
        h: (&wgpu::Buffer, &wgpu::Buffer),
        jumps: &[((wgpu::Buffer, wgpu::Buffer), (wgpu::Buffer, wgpu::Buffer), f32)],
        out: (&wgpu::Buffer, &wgpu::Buffer),
        t1: (&wgpu::Buffer, &wgpu::Buffer),
        t2: (&wgpu::Buffer, &wgpu::Buffer),
        t3: (&wgpu::Buffer, &wgpu::Buffer),
    ) {
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.clear_buffer(out.0, 0, None);
        enc.clear_buffer(out.1, 0, None);
        self.queue.submit(Some(enc.finish()));

        let base_p = WgpuLindbladParams {
            batch: batch as u32,
            d: d as u32,
            total: total as u32,
            a_batched: 0,
            b_batched: 1,
            op_a: 0,
            op_b: 0,
            _pad: 0,
            alpha: comm_sign,
            _p1: 0.0,
            _p2: 0.0,
            _p3: 0.0,
        };
        // H * X -> t1, X * H -> t2
        self.dispatch(&self.p_cgemm, base_p, h, x, h, t1);
        self.dispatch(
            &self.p_cgemm,
            WgpuLindbladParams { a_batched: 1, b_batched: 0, ..base_p },
            x, h, h, t2,
        );
        self.dispatch(&self.p_comm, base_p, t1, t2, h, out);

        for (lk, ldlk, gamma) in jumps {
            if *gamma == 0.0 {
                continue;
            }
            let lr = (&lk.0, &lk.1);
            let ldlr = (&ldlk.0, &ldlk.1);
            if !is_adjoint {
                self.dispatch(&self.p_cgemm, base_p, lr, x, h, t1);
                self.dispatch(
                    &self.p_cgemm,
                    WgpuLindbladParams { a_batched: 1, b_batched: 0, op_b: 1, ..base_p },
                    t1, lr, h, t3,
                );
            } else {
                self.dispatch(
                    &self.p_cgemm,
                    WgpuLindbladParams { op_a: 1, ..base_p },
                    lr, x, h, t1,
                );
                self.dispatch(
                    &self.p_cgemm,
                    WgpuLindbladParams { a_batched: 1, b_batched: 0, ..base_p },
                    t1, lr, h, t3,
                );
            }
            self.dispatch(&self.p_cgemm, base_p, ldlr, x, h, t1);
            self.dispatch(
                &self.p_cgemm,
                WgpuLindbladParams { a_batched: 1, b_batched: 0, ..base_p },
                x, ldlr, h, t2,
            );
            self.dispatch(
                &self.p_diss,
                WgpuLindbladParams { alpha: *gamma, ..base_p },
                t1, t2, t3, out,
            );
        }
    }
}

#[cfg(feature = "wgpu")]
impl QuantumLindbladBackend for WgpuLindbladBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Wgpu
    }

    fn name(&self) -> String {
        format!("wgpu ({})", self.adapter_name)
    }

    fn evolve_rk4(
        &mut self,
        rho_re: &[f64],
        rho_im: &[f64],
        h_re: &[f64],
        h_im: &[f64],
        l_re: &[f64],
        l_im: &[f64],
        gammas: &[f64],
        batch: usize,
        d: usize,
        dt: f64,
        steps: usize,
        is_adjoint: bool,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        use wgpu::util::DeviceExt;
        let dd = d * d;
        let total = batch * dd;
        let to_f32 = |s: &[f64]| -> Vec<f32> { s.iter().map(|&x| x as f32).collect() };
        let mk_ro = |data: &[f32]| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let mk_rw = |data: Option<&[f32]>| match data {
            Some(s) => self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(s),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            }),
            None => self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: ((total * 4) as u64).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        };

        let rho = (mk_rw(Some(&to_f32(rho_re))), mk_rw(Some(&to_f32(rho_im))));
        let h = (mk_ro(&to_f32(h_re)), mk_ro(&to_f32(h_im)));
        let mut jumps = Vec::with_capacity(gammas.len());
        for (k, &g) in gammas.iter().enumerate() {
            let lr = &l_re[k * dd..(k + 1) * dd];
            let li = &l_im[k * dd..(k + 1) * dd];
            let (ldlr, ldli) = CpuLindbladBackend::cgemm(lr, li, lr, li, d, true, false);
            jumps.push((
                (mk_ro(&to_f32(lr)), mk_ro(&to_f32(li))),
                (mk_ro(&to_f32(&ldlr)), mk_ro(&to_f32(&ldli))),
                g as f32,
            ));
        }

        let k1 = (mk_rw(None), mk_rw(None));
        let k2 = (mk_rw(None), mk_rw(None));
        let k3 = (mk_rw(None), mk_rw(None));
        let k4 = (mk_rw(None), mk_rw(None));
        let stage = (mk_rw(None), mk_rw(None));
        let t1 = (mk_rw(None), mk_rw(None));
        let t2 = (mk_rw(None), mk_rw(None));
        let t3 = (mk_rw(None), mk_rw(None));

        let comm_sign = if is_adjoint { 1.0f32 } else { -1.0f32 };
        let dt_f = dt as f32;
        let base_p = WgpuLindbladParams {
            batch: batch as u32,
            d: d as u32,
            total: total as u32,
            a_batched: 1,
            b_batched: 1,
            op_a: 0,
            op_b: 0,
            _pad: 0,
            alpha: 0.0,
            _p1: 0.0,
            _p2: 0.0,
            _p3: 0.0,
        };
        let r_ref = (&rho.0, &rho.1);
        let h_ref = (&h.0, &h.1);
        let s_ref = (&stage.0, &stage.1);
        let t1_ref = (&t1.0, &t1.1);
        let t2_ref = (&t2.0, &t2.1);
        let t3_ref = (&t3.0, &t3.1);
        let k1_ref = (&k1.0, &k1.1);
        let k2_ref = (&k2.0, &k2.1);
        let k3_ref = (&k3.0, &k3.1);
        let k4_ref = (&k4.0, &k4.1);

        for _ in 0..steps {
            self.eval_rhs(batch, d, total, comm_sign, is_adjoint, r_ref, h_ref, &jumps, k1_ref, t1_ref, t2_ref, t3_ref);
            self.dispatch(&self.p_axpy, WgpuLindbladParams { alpha: 0.5 * dt_f, ..base_p }, r_ref, k1_ref, h_ref, s_ref);
            self.eval_rhs(batch, d, total, comm_sign, is_adjoint, s_ref, h_ref, &jumps, k2_ref, t1_ref, t2_ref, t3_ref);
            self.dispatch(&self.p_axpy, WgpuLindbladParams { alpha: 0.5 * dt_f, ..base_p }, r_ref, k2_ref, h_ref, s_ref);
            self.eval_rhs(batch, d, total, comm_sign, is_adjoint, s_ref, h_ref, &jumps, k3_ref, t1_ref, t2_ref, t3_ref);
            self.dispatch(&self.p_axpy, WgpuLindbladParams { alpha: dt_f, ..base_p }, r_ref, k3_ref, h_ref, s_ref);
            self.eval_rhs(batch, d, total, comm_sign, is_adjoint, s_ref, h_ref, &jumps, k4_ref, t1_ref, t2_ref, t3_ref);

            let dt6 = dt_f / 6.0;
            self.dispatch(&self.p_acc, WgpuLindbladParams { alpha: dt6, ..base_p }, h_ref, k1_ref, h_ref, r_ref);
            self.dispatch(&self.p_acc, WgpuLindbladParams { alpha: 2.0 * dt6, ..base_p }, h_ref, k2_ref, h_ref, r_ref);
            self.dispatch(&self.p_acc, WgpuLindbladParams { alpha: 2.0 * dt6, ..base_p }, h_ref, k3_ref, h_ref, r_ref);
            self.dispatch(&self.p_acc, WgpuLindbladParams { alpha: dt6, ..base_p }, h_ref, k4_ref, h_ref, r_ref);
        }

        let out_r: Vec<f64> = self.read_buf(&rho.0, total)?.into_iter().map(|x| x as f64).collect();
        let out_i: Vec<f64> = self.read_buf(&rho.1, total)?.into_iter().map(|x| x as f64).collect();
        Ok((out_r, out_i))
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod lindblad_wgpu_tests {
    use super::*;

    #[test]
    fn wgpu_lindblad_rk4_matches_cpu_reference() {
        let Ok(mut gpu) = WgpuLindbladBackend::new() else {
            eprintln!("[skip] no wgpu adapter available");
            return;
        };
        let mut cpu = CpuLindbladBackend;
        for &d in &[4usize, 8] {
            let dd = d * d;
            let batch = 2usize;
            // Hermitian H with non-zero off-diagonals
            let mut h_re = vec![0.0f64; dd];
            let mut h_im = vec![0.0f64; dd];
            for i in 0..d {
                h_re[i * d + i] = 0.2 * (i as f64) - 0.3;
                if i + 1 < d {
                    h_re[i * d + i + 1] = 0.4;
                    h_re[(i + 1) * d + i] = 0.4;
                    h_im[i * d + i + 1] = -0.15;
                    h_im[(i + 1) * d + i] = 0.15;
                }
            }
            // Amplitude-damping & dephasing jump operators
            let mut l1_re = vec![0.0f64; dd];
            let l1_im = vec![0.0f64; dd];
            for i in 1..d {
                l1_re[(i - 1) * d + i] = 1.0;
            }
            let mut l2_re = vec![0.0f64; dd];
            let l2_im = vec![0.0f64; dd];
            for i in 0..d {
                l2_re[i * d + i] = if i % 2 == 0 { 1.0 } else { -1.0 };
            }
            let mut l_re = Vec::with_capacity(2 * dd);
            let mut l_im = Vec::with_capacity(2 * dd);
            l_re.extend_from_slice(&l1_re);
            l_re.extend_from_slice(&l2_re);
            l_im.extend_from_slice(&l1_im);
            l_im.extend_from_slice(&l2_im);
            let gammas = [0.12, 0.08];

            let mut rho_re = vec![0.0f64; batch * dd];
            let mut rho_im = vec![0.0f64; batch * dd];
            for b in 0..batch {
                rho_re[b * dd + b] = 0.7;
                rho_re[b * dd + (d - 1) * d + (d - 1)] = 0.3;
                rho_re[b * dd + b * d + (d - 1)] = 0.15;
                rho_re[b * dd + (d - 1) * d + b] = 0.15;
                rho_im[b * dd + b * d + (d - 1)] = -0.05;
                rho_im[b * dd + (d - 1) * d + b] = 0.05;
            }

            for &is_adj in &[false, true] {
                let (cr, ci) = cpu
                    .evolve_rk4(&rho_re, &rho_im, &h_re, &h_im, &l_re, &l_im, &gammas, batch, d, 0.05, 8, is_adj)
                    .unwrap();
                let (gr, gi) = gpu
                    .evolve_rk4(&rho_re, &rho_im, &h_re, &h_im, &l_re, &l_im, &gammas, batch, d, 0.05, 8, is_adj)
                    .unwrap();
                let max_d = cr
                    .iter()
                    .zip(gr.iter())
                    .chain(ci.iter().zip(gi.iter()))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                eprintln!("wgpu lindblad d={d} adjoint={is_adj} adapter={} max_abs_diff={max_d:.2e}", gpu.name());
                assert!(max_d < 1e-3, "wgpu lindblad mismatch (d={d}, adj={is_adj}): {max_d}");
            }
        }
    }
}

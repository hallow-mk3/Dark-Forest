//! Portable compute backends for Signed Householder-Gated DeltaNet & Tiled SGEMM.
//!
//! Provides a uniform `GatedDeltaBackend` trait across:
//! - `CpuGatedDeltaBackend`: always-available exact CPU reference (`gated_delta.rs`)
//! - `CudaGatedDeltaBackend` (`feature = "cuda"`): `gated_delta_scan.cu`
//! - `WgpuGatedDeltaBackend` (`feature = "wgpu"`): portable WGSL (`shaders/gated_delta_scan.wgsl`)
//!   running on Vulkan, DirectX 12, and Apple Metal.
//!
//! Also provides `WgpuMatmulBackend` (`feature = "wgpu"`) wrapping `shaders/sgemm_tiled.wgsl`.

use crate::engine::gated_delta::{
    gated_delta_scan_bwd_cpu, gated_delta_scan_fwd_cpu, GatedDeltaGrads,
};
use anyhow::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeBackendKind {
    Cpu,
    Cuda,
    Wgpu,
}

/// Uniform interface for Signed Householder-Gated DeltaNet forward + exact adjoint backward.
pub trait GatedDeltaBackend {
    fn kind(&self) -> ComputeBackendKind;
    fn name(&self) -> String;
    #[allow(clippy::too_many_arguments)]
    fn forward_backward(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        alphas: &[f32],
        betas: &[f32],
        dout: &[f32],
        bh: usize,
        seq_len: usize,
        d: usize,
    ) -> Result<(Vec<f32>, GatedDeltaGrads)>;
}

/// Always-available exact CPU backend.
#[derive(Default)]
pub struct CpuGatedDeltaBackend;

impl GatedDeltaBackend for CpuGatedDeltaBackend {
    fn kind(&self) -> ComputeBackendKind {
        ComputeBackendKind::Cpu
    }

    fn name(&self) -> String {
        "CPU (gated_delta.rs)".to_string()
    }

    fn forward_backward(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        alphas: &[f32],
        betas: &[f32],
        dout: &[f32],
        bh: usize,
        seq_len: usize,
        d: usize,
    ) -> Result<(Vec<f32>, GatedDeltaGrads)> {
        let _ = gated_delta_scan_fwd_cpu;
        gated_delta_scan_bwd_cpu(q, k, v, alphas, betas, dout, bh, seq_len, d)
    }
}

/// NVIDIA CUDA backend (`gated_delta_scan.cu`).
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct CudaGatedDeltaBackend;

#[cfg(feature = "cuda")]
impl GatedDeltaBackend for CudaGatedDeltaBackend {
    fn kind(&self) -> ComputeBackendKind {
        ComputeBackendKind::Cuda
    }

    fn name(&self) -> String {
        "NVIDIA CUDA (gated_delta_scan.cu)".to_string()
    }

    fn forward_backward(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        alphas: &[f32],
        betas: &[f32],
        dout: &[f32],
        bh: usize,
        seq_len: usize,
        d: usize,
    ) -> Result<(Vec<f32>, GatedDeltaGrads)> {
        let res = darkforest_cuda::kernels::cuda_gated_delta_fwd_bwd_host(
            q, k, v, alphas, betas, dout, bh, seq_len, d, 64,
        )?;
        Ok((
            res.out,
            GatedDeltaGrads {
                dq: res.dq,
                dk: res.dk,
                dv: res.dv,
                dalphas: res.dalphas,
                dbetas: res.dbetas,
            },
        ))
    }
}

#[cfg(feature = "wgpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WgpuDeltaParams {
    bh: u32,
    seq_len: u32,
    d: u32,
    _pad: u32,
}

/// Portable GPU Signed Householder-Gated DeltaNet backend powered by `wgpu` + WGSL.
#[cfg(feature = "wgpu")]
pub struct WgpuGatedDeltaBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    fwd_pipeline: wgpu::ComputePipeline,
    bwd_pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    adapter_name: String,
}

#[cfg(feature = "wgpu")]
impl WgpuGatedDeltaBackend {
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
        let adapter_limits = adapter.limits();
        limits.max_storage_buffers_per_shader_stage =
            adapter_limits.max_storage_buffers_per_shader_stage.max(16);
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("darkforest_gated_delta_wgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gated_delta_scan_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("shaders/gated_delta_scan.wgsl").into(),
            ),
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
        let mut entries = Vec::with_capacity(16);
        entries.push(ro_entry(0, true));
        for b in 1..=6 {
            entries.push(ro_entry(b, false));
        }
        for b in 7..=15 {
            entries.push(rw_entry(b));
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gated_delta_bgl"),
            entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gated_delta_layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let fwd_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gated_delta_fwd"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("fwd_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bwd_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gated_delta_bwd"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("bwd_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            fwd_pipeline,
            bwd_pipeline,
            bgl,
            adapter_name,
        })
    }

    fn read_buf(&self, src: &wgpu::Buffer, n_floats: usize) -> Result<Vec<f32>> {
        let bytes = (n_floats * 4) as u64;
        let rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("delta_rb"),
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
            .map_err(|_| anyhow::anyhow!("wgpu readback channel closed"))??;
        let mapped = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        rb.unmap();
        Ok(out)
    }
}

#[cfg(feature = "wgpu")]
impl GatedDeltaBackend for WgpuGatedDeltaBackend {
    fn kind(&self) -> ComputeBackendKind {
        ComputeBackendKind::Wgpu
    }

    fn name(&self) -> String {
        format!("wgpu ({})", self.adapter_name)
    }

    fn forward_backward(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        alphas: &[f32],
        betas: &[f32],
        dout: &[f32],
        bh: usize,
        seq_len: usize,
        d: usize,
    ) -> Result<(Vec<f32>, GatedDeltaGrads)> {
        use wgpu::util::DeviceExt;
        anyhow::ensure!(d > 0 && d <= 64, "WgpuGatedDeltaBackend supports d in 1..=64");
        let n_qkv = bh * seq_len * d;
        let n_ab = bh * seq_len;
        anyhow::ensure!(
            q.len() == n_qkv && k.len() == n_qkv && v.len() == n_qkv && dout.len() == n_qkv,
            "q/k/v/dout len mismatch"
        );
        anyhow::ensure!(alphas.len() == n_ab && betas.len() == n_ab, "alphas/betas len mismatch");

        let params = WgpuDeltaParams {
            bh: bh as u32,
            seq_len: seq_len as u32,
            d: d as u32,
            _pad: 0,
        };
        let make_ro = |data: &[f32]| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            })
        };
        let make_rw = |n: usize| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: ((n * 4) as u64).max(16),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let buf_p = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buf_q = make_ro(q);
        let buf_k = make_ro(k);
        let buf_v = make_ro(v);
        let buf_a = make_ro(alphas);
        let buf_b = make_ro(betas);
        let buf_do = make_ro(dout);

        let buf_out = make_rw(n_qkv);
        let buf_mh = make_rw(bh * seq_len * d * d);
        let buf_m = make_rw(bh * d * d);
        let buf_dm = make_rw(bh * d * d);
        let buf_dq = make_rw(n_qkv);
        let buf_dk = make_rw(n_qkv);
        let buf_dv = make_rw(n_qkv);
        let buf_da = make_rw(n_ab);
        let buf_db = make_rw(n_ab);

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf_p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_q.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_k.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: buf_v.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: buf_do.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: buf_out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: buf_mh.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 9, resource: buf_m.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 10, resource: buf_dm.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 11, resource: buf_dq.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 12, resource: buf_dk.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 13, resource: buf_dv.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 14, resource: buf_da.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: buf_db.as_entire_binding() },
            ],
        });

        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gated_delta_fwd_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.fwd_pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(bh as u32, 1, 1);
        }
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gated_delta_bwd_pass"),
                timestamp_writes: None,
            });
            cp.set_pipeline(&self.bwd_pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(bh as u32, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));

        let out = self.read_buf(&buf_out, n_qkv)?;
        let dq = self.read_buf(&buf_dq, n_qkv)?;
        let dk = self.read_buf(&buf_dk, n_qkv)?;
        let dv = self.read_buf(&buf_dv, n_qkv)?;
        let dalphas = self.read_buf(&buf_da, n_ab)?;
        let dbetas = self.read_buf(&buf_db, n_ab)?;
        Ok((
            out,
            GatedDeltaGrads {
                dq,
                dk,
                dv,
                dalphas,
                dbetas,
            },
        ))
    }
}

#[cfg(feature = "wgpu")]
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WgpuSgemmParams {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
}

/// Portable GPU 16x16 shared-memory tiled SGEMM backend (`shaders/sgemm_tiled.wgsl`).
#[cfg(feature = "wgpu")]
pub struct WgpuMatmulBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
    pub adapter_name: String,
}

#[cfg(feature = "wgpu")]
impl WgpuMatmulBackend {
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
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("darkforest_sgemm_wgpu"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))?;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sgemm_tiled_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/sgemm_tiled.wgsl").into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sgemm_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("sgemm_tiled"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        Ok(Self {
            device,
            queue,
            pipeline,
            bgl,
            adapter_name,
        })
    }

    pub fn sgemm(&self, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
        use wgpu::util::DeviceExt;
        anyhow::ensure!(a.len() == m * k && b.len() == k * n, "sgemm shape mismatch");
        let params = WgpuSgemmParams {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            _pad: 0,
        };
        let buf_p = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let buf_a = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(a),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let buf_b = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(b),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let out_bytes = (m * n * 4) as u64;
        let buf_c = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let buf_rb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: out_bytes.max(16),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: buf_p.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buf_b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: buf_c.as_entire_binding() },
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
            cp.set_pipeline(&self.pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups(((n + 15) / 16) as u32, ((m + 15) / 16) as u32, 1);
        }
        enc.copy_buffer_to_buffer(&buf_c, 0, &buf_rb, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        let slice = buf_rb.slice(..out_bytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| anyhow::anyhow!("wgpu sgemm readback channel closed"))??;
        let mapped = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        buf_rb.unmap();
        Ok(out)
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use super::*;

    fn next_rand(state: &mut u64) -> f32 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) as f32) / 16_777_216.0) * 2.0 - 1.0
    }

    #[test]
    fn wgpu_sgemm_matches_cpu_reference() {
        let Ok(mm) = WgpuMatmulBackend::new() else {
            eprintln!("[skip] no wgpu adapter available");
            return;
        };
        let mut s = 0x1234_5678u64;
        let (m, n, k) = (37, 53, 41);
        let a: Vec<f32> = (0..m * k).map(|_| next_rand(&mut s)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| next_rand(&mut s)).collect();
        let mut ref_c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += a[i * k + p] * b[p * n + j];
                }
                ref_c[i * n + j] = acc;
            }
        }
        let gpu_c = mm.sgemm(&a, &b, m, n, k).unwrap();
        let max_diff = ref_c
            .iter()
            .zip(gpu_c.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        eprintln!("wgpu sgemm adapter={} (37x53x41) max_abs_diff={max_diff:.2e}", mm.adapter_name);
        assert!(max_diff < 1e-4, "wgpu sgemm mismatch: {max_diff}");
    }

    #[test]
    fn wgpu_gated_delta_fwd_bwd_matches_cpu_reference() {
        let Ok(mut gpu) = WgpuGatedDeltaBackend::new() else {
            eprintln!("[skip] no wgpu adapter available");
            return;
        };
        let mut s = 0xDEAD_BEEFu64;
        let (bh, seq_len, d) = (2, 16, 16);
        let q: Vec<f32> = (0..bh * seq_len * d).map(|_| next_rand(&mut s)).collect();
        let k: Vec<f32> = (0..bh * seq_len * d).map(|_| next_rand(&mut s)).collect();
        let v: Vec<f32> = (0..bh * seq_len * d).map(|_| next_rand(&mut s)).collect();
        let dout: Vec<f32> = (0..bh * seq_len * d).map(|_| next_rand(&mut s)).collect();
        let alphas: Vec<f32> = (0..bh * seq_len)
            .map(|_| 0.75 + 0.2 * next_rand(&mut s).abs())
            .collect();
        let betas: Vec<f32> = (0..bh * seq_len)
            .map(|_| 0.5 + 1.3 * next_rand(&mut s).abs()) // Signed Householder (beta > 1)!
            .collect();

        let (out_c, gc) =
            gated_delta_scan_bwd_cpu(&q, &k, &v, &alphas, &betas, &dout, bh, seq_len, d).unwrap();
        let (out_g, gg) = gpu
            .forward_backward(&q, &k, &v, &alphas, &betas, &dout, bh, seq_len, d)
            .unwrap();

        let max_d = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
        };
        let d_out = max_d(&out_c, &out_g);
        let d_q = max_d(&gc.dq, &gg.dq);
        let d_k = max_d(&gc.dk, &gg.dk);
        let d_v = max_d(&gc.dv, &gg.dv);
        let d_a = max_d(&gc.dalphas, &gg.dalphas);
        let d_b = max_d(&gc.dbetas, &gg.dbetas);
        eprintln!(
            "wgpu gated_delta adapter={} out={d_out:.2e} dq={d_q:.2e} dk={d_k:.2e} dv={d_v:.2e} da={d_a:.2e} db={d_b:.2e}",
            gpu.name()
        );
        assert!(d_out < 1e-3 && d_q < 1e-3 && d_k < 1e-3 && d_v < 1e-3 && d_a < 1e-3 && d_b < 1e-3);
    }
}

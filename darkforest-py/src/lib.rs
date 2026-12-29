//! Python bindings for the Dark Forest runtime.
//!
//! The product goal is not to clone every PyTorch feature blindly, but to ship
//! a smaller, faster, more opinionated ML engine for the workloads we actually
//! need: tight CUDA control, explicit device residency, deterministic training,
//! and a predictable Rust core.

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use std::collections::HashMap;

#[cfg(feature = "python")]
#[pyfunction]
fn version() -> PyResult<String> {
    Ok(env!("CARGO_PKG_VERSION").to_string())
}

#[cfg(feature = "python")]
#[pyfunction]
fn product_name() -> PyResult<String> {
    Ok("Dark Forest".to_string())
}

#[cfg(feature = "python")]
#[pyfunction]
fn status() -> PyResult<String> {
    Ok(
        "production: compiled Rust & CUDA engine for circuit-level QEC, quantum hardware physics, and static-graph AI"
            .to_string(),
    )
}

#[cfg(feature = "python")]
#[pyfunction]
fn has_cuda() -> bool {
    cfg!(feature = "cuda")
}

#[cfg(feature = "python")]
#[pyfunction]
fn smoke_test() -> PyResult<String> {
    use darkforest_core::autograd::Value;
    use darkforest_core::tensor::Tensor;

    let a = Value::leaf(
        Tensor::from_vec(vec![1.0, -1.0, 2.0], vec![3]).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("tensor init failed: {e}"))
        })?,
    );
    let b = Value::leaf(
        Tensor::from_vec(vec![0.5, 1.5, -0.5], vec![3]).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("tensor init failed: {e}"))
        })?,
    );

    let loss = a
        .add(&b)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("op failed: {e}")))?
        .sum()
        .map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("sum failed: {e}"))
        })?;
    loss.backward();

    let grad_a = a.grad();
    let grad_b = b.grad();
    let loss_val = loss.tensor().get(0);

    Ok(format!(
        "loss={loss_val:.6}, grad_a={grad_a:?}, grad_b={grad_b:?}"
    ))
}

#[cfg(feature = "python")]
#[pyfunction]
fn benchmark_matrix_step(steps: usize, rows: usize, cols: usize) -> PyResult<HashMap<String, f64>> {
    use darkforest_core::autograd::Value;
    use darkforest_core::tensor::Tensor;
    #[cfg(not(feature = "cuda"))]
    use std::time::Instant;

    if rows == 0 || cols == 0 || steps == 0 {
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(
            "steps, rows, and cols must all be > 0",
        ));
    }

    let device = {
        #[cfg(feature = "cuda")]
        {
            darkforest_core::tensor::Device::Cuda(0)
        }
        #[cfg(not(feature = "cuda"))]
        {
            darkforest_core::tensor::Device::Cpu
        }
    };

    let a_vec: Vec<f32> = (0..rows * cols)
        .map(|idx| ((idx as f32) + 1.0) % 7.0 - 3.0)
        .collect();
    let b_vec: Vec<f32> = (0..cols * rows)
        .map(|idx| (((idx as f32) + 2.0) % 9.0) - 4.0)
        .collect();

    let a_tensor =
        Tensor::from_vec_device(a_vec, vec![rows, cols], device.clone()).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("a tensor init failed: {e}"))
        })?;
    let b_tensor =
        Tensor::from_vec_device(b_vec, vec![cols, rows], device.clone()).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("b tensor init failed: {e}"))
        })?;

    // Warmup (5 iterations)
    for _ in 0..5 {
        let a = Value::leaf(a_tensor.clone());
        let b = Value::leaf(b_tensor.clone());
        let out = a.matmul(&b).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("matmul failed: {e}"))
        })?;
        let loss = out.sum().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("sum failed: {e}"))
        })?;
        loss.backward();
        let _ = darkforest_core::cuda_sync();
    }

    #[cfg(feature = "cuda")]
    let timer = darkforest_core::CudaEventTimer::new().map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
            "CudaEventTimer init failed: {e}"
        ))
    })?;

    let mut samples = Vec::with_capacity(steps);
    for _ in 0..steps {
        let a = Value::leaf(a_tensor.clone());
        let b = Value::leaf(b_tensor.clone());

        #[cfg(feature = "cuda")]
        timer.start().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("timer start failed: {e}"))
        })?;
        #[cfg(not(feature = "cuda"))]
        let start = Instant::now();

        let out = a.matmul(&b).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("matmul failed: {e}"))
        })?;
        let loss = out.sum().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("sum failed: {e}"))
        })?;
        loss.backward();

        #[cfg(feature = "cuda")]
        let elapsed_ms = timer.stop_and_elapsed_ms().map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("timer stop failed: {e}"))
        })?;
        #[cfg(not(feature = "cuda"))]
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        samples.push(elapsed_ms);
    }

    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let median = {
        let mut sorted = samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 0 {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        } else {
            sorted[mid]
        }
    };

    let mut result = HashMap::new();
    result.insert("steps".to_string(), steps as f64);
    result.insert("rows".to_string(), rows as f64);
    result.insert("cols".to_string(), cols as f64);
    result.insert("mean_ms".to_string(), mean);
    result.insert("median_ms".to_string(), median);
    result.insert(
        "min_ms".to_string(),
        samples.iter().copied().fold(f64::INFINITY, f64::min),
    );
    result.insert(
        "max_ms".to_string(),
        samples.iter().copied().fold(f64::NEG_INFINITY, f64::max),
    );
    Ok(result)
}

#[cfg(feature = "python")]
#[pyfunction]
fn cuda_sync() -> PyResult<()> {
    darkforest_core::cuda_sync()
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("cuda_sync failed: {e}")))
}

#[cfg(feature = "python")]
#[pyclass(name = "StaticGPT2")]
pub struct PyStaticGPT2 {
    inner: darkforest_core::engine::StaticGPT2,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStaticGPT2 {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, n_heads, n_layers, d_ff, seq_len, lr=3e-4))]
    fn new(
        vocab_size: usize,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        d_ff: usize,
        seq_len: usize,
        lr: f32,
    ) -> PyResult<Self> {
        let inner = darkforest_core::engine::StaticGPT2::new(
            vocab_size, d_model, n_heads, n_layers, d_ff, seq_len, lr,
        )
        .map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Failed to initialize StaticGPT2: {e}"
            ))
        })?;
        Ok(PyStaticGPT2 { inner })
    }

    /// Run one complete training step (forward -> loss -> backward -> AdamW update).
    /// Returns the scalar cross-entropy loss value.
    fn step(&mut self, input_tokens: Vec<usize>, target_tokens: Vec<usize>) -> PyResult<f32> {
        self.inner
            .step(&input_tokens, &target_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("step failed: {e}")))
    }

    /// Run one training step captured or replayed via CUDA Graphs for minimum launch overhead.
    fn step_graph(&mut self, input_tokens: Vec<usize>, target_tokens: Vec<usize>) -> PyResult<f32> {
        self.inner
            .step_graph(&input_tokens, &target_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("step_graph failed: {e}")))
    }

    /// Run one evaluation / validation step: forward pass and cross-entropy loss calculation without backward or optimizer update.
    fn eval_step(&mut self, input_tokens: Vec<usize>, target_tokens: Vec<usize>) -> PyResult<f32> {
        self.inner
            .eval_step(&input_tokens, &target_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("eval_step failed: {e}")))
    }

    /// Run forward inference pass returning full unnormalized logits matrix `[seq_len, vocab_size]` as a 1D list.
    fn forward(&mut self, input_tokens: Vec<usize>) -> PyResult<Vec<f32>> {
        self.inner
            .forward(&input_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("forward failed: {e}")))
    }

    /// Run forward inference pass returning only the last token position logits `[vocab_size]`.
    fn forward_last_logits(&mut self, input_tokens: Vec<usize>) -> PyResult<Vec<f32>> {
        self.inner
            .forward_last_logits(&input_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("forward_last_logits failed: {e}")))
    }

    /// Predict the greedy next-token index (argmax of last token logits).
    fn predict(&mut self, input_tokens: Vec<usize>) -> PyResult<usize> {
        self.inner
            .predict(&input_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("predict failed: {e}")))
    }

    /// Autoregressive text generation using the pre-allocated static execution graph.
    #[pyo3(signature = (prompt_tokens, max_new_tokens, temperature=1.0, top_k=50, top_p=0.9))]
    fn generate(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> PyResult<Vec<usize>> {
        let cfg = darkforest_core::engine::SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
            min_tokens: 0,
        };
        self.inner
            .generate(&prompt_tokens, max_new_tokens, &cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("generate failed: {e}")))
    }

    /// Fast autoregressive generation using KV cache and zero-allocation decode loop.
    #[pyo3(signature = (prompt_tokens, max_new_tokens, temperature=1.0, top_k=50, top_p=0.9))]
    fn generate_fast(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> PyResult<Vec<usize>> {
        let cfg = darkforest_core::engine::SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
            min_tokens: 0,
        };
        self.inner
            .generate_fast(&prompt_tokens, max_new_tokens, &cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("generate_fast failed: {e}")))
    }


    /// Save all model weights, moment buffers, and optimizer state to a flat binary checkpoint file.
    fn save_checkpoint(&self, path: String) -> PyResult<()> {
        self.inner
            .save_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("save_checkpoint failed: {e}")))
    }

    /// Restore all model weights, moment buffers, and optimizer state from a checkpoint file.
    fn load_checkpoint(&mut self, path: String) -> PyResult<()> {
        self.inner
            .load_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("load_checkpoint failed: {e}")))
    }

    /// Reset AdamW moment accumulators (m and v) to zero across all weights.
    fn reset_moments(&mut self) -> PyResult<()> {
        self.inner
            .reset_moments()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("reset_moments failed: {e}")))
    }

    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr()
    }

    #[setter]
    fn set_lr(&mut self, lr: f32) {
        self.inner.set_lr(lr);
    }

    #[getter]
    fn max_grad_norm(&self) -> Option<f32> {
        self.inner.max_grad_norm()
    }

    #[setter]
    fn set_max_grad_norm(&mut self, max_norm: Option<f32>) {
        self.inner.set_max_grad_norm(max_norm);
    }

    #[getter]
    fn bf16(&self) -> bool {
        self.inner.is_bf16()
    }

    fn set_bf16(&mut self, enabled: bool) -> PyResult<()> {
        self.inner.set_bf16(enabled).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("set_bf16 failed: {e}"))
        })
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.inner.step_count()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    #[getter]
    fn n_heads(&self) -> usize {
        self.inner.n_heads()
    }

    #[getter]
    fn n_layers(&self) -> usize {
        self.inner.n_layers()
    }

    #[getter]
    fn d_ff(&self) -> usize {
        self.inner.d_ff()
    }

    #[getter]
    fn seq_len(&self) -> usize {
        self.inner.seq_len()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticGPT2(vocab_size={}, d_model={}, n_heads={}, n_layers={}, d_ff={}, seq_len={}, lr={}, step_count={})",
            self.inner.vocab_size(),
            self.inner.d_model(),
            self.inner.n_heads(),
            self.inner.n_layers(),
            self.inner.d_ff(),
            self.inner.seq_len(),
            self.inner.lr(),
            self.inner.step_count(),
        )
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StaticLoRAConfig")]
#[derive(Clone)]
pub struct PyStaticLoRAConfig {
    pub inner: darkforest_core::engine::StaticLoRAConfig,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStaticLoRAConfig {
    #[new]
    #[pyo3(signature = (rank=8, alpha=16.0, target_modules=None, qlora_nf4=false, block_size=64))]
    fn new(
        rank: usize,
        alpha: f32,
        target_modules: Option<Vec<String>>,
        qlora_nf4: bool,
        block_size: usize,
    ) -> Self {
        let targets = target_modules.unwrap_or_else(|| vec!["wq".to_string(), "wv".to_string()]);
        Self {
            inner: darkforest_core::engine::StaticLoRAConfig {
                rank,
                alpha,
                target_modules: targets,
                qlora_nf4,
                block_size,
            },
        }
    }

    #[getter]
    fn rank(&self) -> usize {
        self.inner.rank
    }

    #[getter]
    fn alpha(&self) -> f32 {
        self.inner.alpha
    }

    #[getter]
    fn scaling(&self) -> f32 {
        self.inner.scaling()
    }

    #[getter]
    fn qlora_nf4(&self) -> bool {
        self.inner.qlora_nf4
    }

    #[getter]
    fn target_modules(&self) -> Vec<String> {
        self.inner.target_modules.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticLoRAConfig(rank={}, alpha={}, scaling={}, qlora_nf4={}, targets={:?})",
            self.inner.rank,
            self.inner.alpha,
            self.inner.scaling(),
            self.inner.qlora_nf4,
            self.inner.target_modules
        )
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StaticLoRAGPT2")]
pub struct PyStaticLoRAGPT2 {
    inner: darkforest_core::engine::StaticLoRAGPT2,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStaticLoRAGPT2 {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, n_heads, n_layers, d_ff, seq_len, lr=3e-4, rank=8, alpha=16.0, qlora=false))]
    fn new(
        vocab_size: usize,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        d_ff: usize,
        seq_len: usize,
        lr: f32,
        rank: usize,
        alpha: f32,
        qlora: bool,
    ) -> PyResult<Self> {
        let base = darkforest_core::engine::StaticGPT2::new(
            vocab_size, d_model, n_heads, n_layers, d_ff, seq_len, lr,
        )
        .map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Failed to initialize base StaticGPT2 for LoRA: {e}"
            ))
        })?;
        let config = darkforest_core::engine::StaticLoRAConfig {
            rank,
            alpha,
            target_modules: vec!["wq".to_string(), "wv".to_string()],
            qlora_nf4: qlora,
            block_size: 64,
        };
        let inner = darkforest_core::engine::StaticLoRAGPT2::new(base, config).map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                "Failed to initialize StaticLoRAGPT2: {e}"
            ))
        })?;
        Ok(PyStaticLoRAGPT2 { inner })
    }

    /// Run one parameter-efficient fine-tuning step.
    fn step(&mut self, input_tokens: Vec<usize>, target_tokens: Vec<usize>) -> PyResult<f32> {
        self.inner
            .step(&input_tokens, &target_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("LoRA step failed: {e}")))
    }

    /// Run one validation / evaluation step.
    fn eval_step(&mut self, input_tokens: Vec<usize>, target_tokens: Vec<usize>) -> PyResult<f32> {
        self.inner
            .eval_step(&input_tokens, &target_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("LoRA eval_step failed: {e}")))
    }

    /// Autoregressive generation using the fine-tuned LoRA model.
    #[pyo3(signature = (prompt_tokens, max_new_tokens, temperature=1.0, top_k=50, top_p=0.9))]
    fn generate(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> PyResult<Vec<usize>> {
        let cfg = darkforest_core::engine::SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
            min_tokens: 0,
        };
        self.inner
            .generate(&prompt_tokens, max_new_tokens, &cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("LoRA generate failed: {e}")))
    }

    /// Fast autoregressive generation using KV cache and zero-allocation decode loop.
    #[pyo3(signature = (prompt_tokens, max_new_tokens, temperature=1.0, top_k=50, top_p=0.9))]
    fn generate_fast(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> PyResult<Vec<usize>> {
        let cfg = darkforest_core::engine::SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty: 1.0,
            stop_tokens: Vec::new(),
            min_tokens: 0,
        };
        self.inner
            .generate_fast(&prompt_tokens, max_new_tokens, &cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("LoRA generate_fast failed: {e}")))
    }


    fn merge_weights(&mut self) -> PyResult<()> {
        self.inner
            .merge_weights()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("merge_weights failed: {e}")))
    }

    #[getter]
    fn is_merged(&self) -> bool {
        self.inner.is_merged()
    }

    #[getter]
    fn total_base_params(&self) -> usize {
        self.inner.total_base_params()
    }

    #[getter]
    fn trainable_lora_params(&self) -> usize {
        self.inner.trainable_lora_params()
    }

    #[getter]
    fn trainable_fraction(&self) -> f32 {
        self.inner.trainable_fraction()
    }

    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr()
    }

    #[setter]
    fn set_lr(&mut self, lr: f32) {
        self.inner.set_lr(lr);
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.inner.step_count()
    }

    fn save_lora_checkpoint(&self, path: String) -> PyResult<()> {
        self.inner
            .save_lora_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("save_lora_checkpoint failed: {e}")))
    }

    fn load_lora_checkpoint(&mut self, path: String) -> PyResult<()> {
        self.inner
            .load_lora_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("load_lora_checkpoint failed: {e}")))
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticLoRAGPT2(rank={}, alpha={}, base_params={}, trainable_lora_params={}, trainable_fraction={:.3}%)",
            self.inner.config.rank,
            self.inner.config.alpha,
            self.inner.total_base_params(),
            self.inner.trainable_lora_params(),
            self.inner.trainable_fraction(),
        )
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "EngineConfig")]
#[derive(Clone)]
pub struct PyEngineConfig {
    pub inner: darkforest_core::engine::EngineConfig,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyEngineConfig {
    #[staticmethod]
    fn gpt2_124m() -> Self {
        Self { inner: darkforest_core::engine::EngineConfig::gpt2_124m() }
    }
    #[staticmethod]
    fn small() -> Self {
        Self { inner: darkforest_core::engine::EngineConfig::small() }
    }
    #[staticmethod]
    fn micro(vocab_size: usize, seq_len: usize) -> Self {
        Self { inner: darkforest_core::engine::EngineConfig::micro(vocab_size, seq_len) }
    }
    #[new]
    #[pyo3(signature = (vocab_size=50257, d_model=768, n_heads=12, n_layers=12, d_ff=3072, seq_len=128, lr=3e-4, max_grad_norm=None, lora_rank=None, lora_alpha=16.0, qlora=false))]
    fn new(
        vocab_size: usize,
        d_model: usize,
        n_heads: usize,
        n_layers: usize,
        d_ff: usize,
        seq_len: usize,
        lr: f32,
        max_grad_norm: Option<f32>,
        lora_rank: Option<usize>,
        lora_alpha: f32,
        qlora: bool,
    ) -> Self {
        let lora = lora_rank.map(|r| {
            darkforest_core::engine::StaticLoRAConfig::new(r, lora_alpha).with_qlora(qlora)
        });
        Self {
            inner: darkforest_core::engine::EngineConfig {
                vocab_size,
                d_model,
                n_heads,
                n_layers,
                d_ff,
                seq_len,
                lr,
                max_grad_norm,
                weight_decay: 0.01,
                lora,
            },
        }
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "Engine")]
pub struct PyEngine {
    inner: darkforest_core::engine::Engine,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyEngine {
    #[new]
    fn new(config: PyEngineConfig) -> PyResult<Self> {
        let inner = darkforest_core::engine::Engine::new(config.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Engine init failed: {e}")))?;
        Ok(PyEngine { inner })
    }

    #[staticmethod]
    fn from_checkpoint(config: PyEngineConfig, path: String) -> PyResult<Self> {
        let inner = darkforest_core::engine::Engine::from_checkpoint(config.inner, std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("Failed to load engine from checkpoint: {e}")))?;
        Ok(PyEngine { inner })
    }

    fn step(&mut self, input_tokens: Vec<usize>, target_tokens: Vec<usize>) -> PyResult<f32> {
        self.inner.step(&input_tokens, &target_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("step failed: {e}")))
    }

    fn eval_step(&mut self, input_tokens: Vec<usize>, target_tokens: Vec<usize>) -> PyResult<f32> {
        self.inner.eval_step(&input_tokens, &target_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("eval_step failed: {e}")))
    }

    fn forward(&mut self, input_tokens: Vec<usize>) -> PyResult<Vec<f32>> {
        self.inner.forward(&input_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("forward failed: {e}")))
    }

    fn predict(&mut self, input_tokens: Vec<usize>) -> PyResult<usize> {
        self.inner.predict(&input_tokens)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("predict failed: {e}")))
    }

    #[pyo3(signature = (prompt_tokens, max_new_tokens, temperature=1.0, top_k=50, top_p=0.9, repetition_penalty=1.0, stop_tokens=None))]
    fn generate(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        stop_tokens: Option<Vec<usize>>,
    ) -> PyResult<Vec<usize>> {
        let cfg = darkforest_core::engine::SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            stop_tokens: stop_tokens.unwrap_or_default(),
            min_tokens: 0,
        };
        self.inner.generate(&prompt_tokens, max_new_tokens, &cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("generate failed: {e}")))
    }

    #[pyo3(signature = (prompt_tokens, max_new_tokens=None, temperature=1.0, top_k=50, top_p=0.9, repetition_penalty=1.0, stop_tokens=None, max_tokens=None))]
    fn generate_fast(
        &mut self,
        prompt_tokens: Vec<usize>,
        max_new_tokens: Option<usize>,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        repetition_penalty: f32,
        stop_tokens: Option<Vec<usize>>,
        max_tokens: Option<usize>,
    ) -> PyResult<Vec<usize>> {
        let n = max_new_tokens.or(max_tokens).unwrap_or(64);
        let cfg = darkforest_core::engine::SamplerConfig {
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            stop_tokens: stop_tokens.unwrap_or_default(),
            min_tokens: 0,
        };
        self.inner.generate_fast(&prompt_tokens, n, &cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("generate_fast failed: {e}")))
    }

    fn save_checkpoint(&self, path: String) -> PyResult<()> {
        self.inner.save_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("save_checkpoint failed: {e}")))
    }

    fn load_checkpoint(&mut self, path: String) -> PyResult<()> {
        self.inner.load_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("load_checkpoint failed: {e}")))
    }

    fn load_safetensors(&mut self, path: String) -> PyResult<()> {
        self.inner.load_safetensors(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("load_safetensors failed: {e}")))
    }

    fn save_safetensors(&self, path: String) -> PyResult<()> {
        self.inner.save_safetensors(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("save_safetensors failed: {e}")))
    }

    fn save_lora_checkpoint(&self, path: String) -> PyResult<()> {
        self.inner.save_lora_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("save_lora_checkpoint failed: {e}")))
    }

    fn load_lora_checkpoint(&mut self, path: String) -> PyResult<()> {
        self.inner.load_lora_checkpoint(std::path::Path::new(&path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("load_lora_checkpoint failed: {e}")))
    }

    fn merge_lora(&mut self) -> PyResult<()> {
        self.inner.merge_lora()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("merge_lora failed: {e}")))
    }

    #[getter]
    fn is_lora(&self) -> bool {
        self.inner.is_lora()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    fn d_model(&self) -> usize {
        self.inner.d_model()
    }

    #[getter]
    fn n_layers(&self) -> usize {
        self.inner.n_layers()
    }

    #[getter]
    fn n_heads(&self) -> usize {
        self.inner.n_heads()
    }

    #[getter]
    fn seq_len(&self) -> usize {
        self.inner.seq_len()
    }

    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr()
    }

    #[setter]
    fn set_lr(&mut self, lr: f32) {
        self.inner.set_lr(lr);
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.inner.step_count()
    }

    fn summary(&self) -> String {
        self.inner.summary()
    }

    fn __repr__(&self) -> String {
        self.inner.summary()
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "Tensor")]
#[derive(Clone)]
pub struct PyTensor {
    pub(crate) inner: darkforest_core::tensor::Tensor,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyTensor {
    #[new]
    #[pyo3(signature = (data, shape=None))]
    fn new(data: Vec<f32>, shape: Option<Vec<usize>>) -> PyResult<Self> {
        let shape = shape.unwrap_or_else(|| vec![data.len()]);
        let inner = darkforest_core::tensor::Tensor::from_vec(data, shape)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[staticmethod]
    fn zeros(shape: Vec<usize>) -> Self {
        PyTensor {
            inner: darkforest_core::tensor::Tensor::zeros(shape),
        }
    }

    #[staticmethod]
    fn ones(shape: Vec<usize>) -> Self {
        PyTensor {
            inner: darkforest_core::tensor::Tensor::ones(shape),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (shape, std=1.0))]
    fn randn(shape: Vec<usize>, std: f32) -> Self {
        PyTensor {
            inner: darkforest_core::tensor::Tensor::randn(shape, std),
        }
    }

    #[staticmethod]
    fn from_list(data: Vec<f32>, shape: Vec<usize>) -> PyResult<Self> {
        let inner = darkforest_core::tensor::Tensor::from_vec(data, shape)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[staticmethod]
    fn from_list_i64(data: Vec<i64>, shape: Vec<usize>) -> PyResult<Self> {
        let inner = darkforest_core::tensor::Tensor::from_slice_i64(&data, shape)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[getter]
    fn shape(&self) -> Vec<usize> {
        self.inner.shape.clone()
    }

    fn size(&self) -> Vec<usize> {
        self.inner.shape.clone()
    }

    #[getter]
    fn stride(&self) -> Vec<isize> {
        self.inner.strides.clone()
    }

    fn strides(&self) -> Vec<isize> {
        self.inner.strides.clone()
    }

    #[getter]
    fn storage_offset(&self) -> usize {
        self.inner.storage_offset
    }

    #[getter]
    fn dtype(&self) -> String {
        self.inner.dtype.to_string()
    }

    #[getter]
    fn device(&self) -> String {
        self.inner.device.to_string()
    }

    fn version(&self) -> usize {
        self.inner.version()
    }

    fn is_contiguous(&self) -> bool {
        self.inner.is_contiguous()
    }

    fn numel(&self) -> usize {
        self.inner.numel()
    }

    fn ndim(&self) -> usize {
        self.inner.ndim()
    }

    fn to_list(&self) -> Vec<f32> {
        self.inner.to_vec()
    }

    fn to_list_i64(&self) -> PyResult<Vec<i64>> {
        self.inner
            .to_vec_i64()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))
    }

    fn get(&self, flat_idx: usize) -> f32 {
        self.inner.get(flat_idx)
    }

    fn set(&self, flat_idx: usize, val: f32) {
        self.inner.set(flat_idx, val);
    }

    fn add_inplace_(&mut self, scalar: f32) -> PyResult<()> {
        self.inner
            .add_inplace_(scalar)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))
    }

    #[getter]
    fn requires_grad(&self) -> bool {
        self.inner.requires_grad
    }

    #[setter]
    fn set_requires_grad(&mut self, req: bool) {
        self.inner.set_requires_grad(req);
    }

    fn requires_grad_(&mut self, req: bool) {
        self.inner.set_requires_grad(req);
    }

    #[getter]
    fn grad(&self) -> Option<PyTensor> {
        self.inner.grad().map(|g| PyTensor { inner: g })
    }

    fn zero_grad(&self) {
        self.inner.zero_grad();
    }

    #[pyo3(signature = (gradient=None, retain_graph=false))]
    fn backward(&self, gradient: Option<&PyTensor>, retain_graph: bool) -> PyResult<()> {
        let grad = gradient.map(|g| g.inner.clone());
        self.inner
            .backward(grad, retain_graph)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))
    }

    fn detach(&self) -> Self {
        PyTensor {
            inner: self.inner.detach(),
        }
    }

    #[pyo3(signature = (size, stride, storage_offset=None))]
    fn as_strided(
        &self,
        size: Vec<usize>,
        stride: Vec<isize>,
        storage_offset: Option<usize>,
    ) -> PyResult<Self> {
        let inner = self
            .inner
            .as_strided(size, stride, storage_offset)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn transpose(&self, dim0: usize, dim1: usize) -> PyResult<Self> {
        let inner = self
            .inner
            .transpose(dim0, dim1)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn permute(&self, dims: Vec<usize>) -> PyResult<Self> {
        let inner = self
            .inner
            .permute(&dims)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[pyo3(signature = (dim=None))]
    fn squeeze(&self, dim: Option<i64>) -> PyResult<Self> {
        let inner = self
            .inner
            .squeeze(dim)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn unsqueeze(&self, dim: i64) -> PyResult<Self> {
        let inner = self
            .inner
            .unsqueeze(dim)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[pyo3(signature = (dim, start, end, step=1))]
    fn slice(&self, dim: usize, start: usize, end: usize, step: usize) -> PyResult<Self> {
        let inner = self
            .inner
            .slice(dim, start, end, step)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn expand(&self, shape: Vec<usize>) -> PyResult<Self> {
        let inner = self
            .inner
            .expand(&shape)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn view(&self, shape: Vec<usize>) -> PyResult<Self> {
        let inner = self
            .inner
            .view(shape)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn reshape(&self, shape: Vec<usize>) -> PyResult<Self> {
        let inner = self
            .inner
            .reshape(shape)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[pyo3(signature = (start_dim=0, end_dim=-1))]
    fn flatten(&self, start_dim: i64, end_dim: i64) -> PyResult<Self> {
        let inner = self
            .inner
            .flatten(start_dim, end_dim)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn contiguous(&self) -> PyResult<Self> {
        let inner = self
            .inner
            .contiguous()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn flip(&self, dims: Vec<usize>) -> PyResult<Self> {
        let inner = self
            .inner
            .flip(&dims)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn has_internal_overlap(&self) -> bool {
        self.inner.has_internal_overlap()
    }

    fn to_dtype(&self, dtype: &str) -> PyResult<Self> {
        let dt = match dtype.to_lowercase().as_str() {
            "float32" | "f32" => darkforest_core::tensor::DType::F32,
            "float16" | "f16" => darkforest_core::tensor::DType::F16,
            "bfloat16" | "bf16" => darkforest_core::tensor::DType::BF16,
            "int64" | "i64" => darkforest_core::tensor::DType::I64,
            "int32" | "i32" => darkforest_core::tensor::DType::I32,
            "bool" => darkforest_core::tensor::DType::Bool,
            _ => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "Unknown dtype {}",
                    dtype
                )))
            }
        };
        let inner = self
            .inner
            .to_dtype(dt)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn add(&self, other: &PyTensor) -> PyResult<Self> {
        let inner = self
            .inner
            .add(&other.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn sub(&self, other: &PyTensor) -> PyResult<Self> {
        let inner = self
            .inner
            .sub(&other.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn mul(&self, other: &PyTensor) -> PyResult<Self> {
        let inner = self
            .inner
            .mul(&other.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn div(&self, other: &PyTensor) -> PyResult<Self> {
        let inner = self
            .inner
            .div(&other.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn neg(&self) -> PyResult<Self> {
        let inner = self
            .inner
            .neg()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn relu(&self) -> PyResult<Self> {
        let inner = self
            .inner
            .relu()
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn matmul(&self, other: &PyTensor) -> PyResult<Self> {
        let inner = self
            .inner
            .matmul(&other.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[pyo3(signature = (dims=None, keepdim=false))]
    fn sum(&self, dims: Option<Vec<usize>>, keepdim: bool) -> PyResult<Self> {
        let inner = self
            .inner
            .sum(dims.as_deref(), keepdim)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    #[pyo3(signature = (dims=None, keepdim=false))]
    fn mean(&self, dims: Option<Vec<usize>>, keepdim: bool) -> PyResult<Self> {
        let inner = self
            .inner
            .mean(dims.as_deref(), keepdim)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn log_softmax(&self, dim: isize) -> PyResult<Self> {
        let inner = self
            .inner
            .log_softmax(dim)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn cross_entropy(&self, target: &PyTensor) -> PyResult<Self> {
        let inner = self
            .inner
            .cross_entropy(&target.inner)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(e.to_string()))?;
        Ok(PyTensor { inner })
    }

    fn __add__(&self, other: &PyTensor) -> PyResult<Self> {
        self.add(other)
    }

    fn __sub__(&self, other: &PyTensor) -> PyResult<Self> {
        self.sub(other)
    }

    fn __mul__(&self, other: &PyTensor) -> PyResult<Self> {
        self.mul(other)
    }

    fn __truediv__(&self, other: &PyTensor) -> PyResult<Self> {
        self.div(other)
    }

    fn __matmul__(&self, other: &PyTensor) -> PyResult<Self> {
        self.matmul(other)
    }

    fn __neg__(&self) -> PyResult<Self> {
        self.neg()
    }

    fn __repr__(&self) -> String {
        format!("{}", self.inner)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "SGD")]
pub struct PySGD {
    inner: darkforest_core::nn::TapeSGD,
}

#[cfg(feature = "python")]
#[pymethods]
impl PySGD {
    #[new]
    #[pyo3(signature = (lr=0.01, momentum=0.0, weight_decay=0.0))]
    fn new(lr: f32, momentum: f32, weight_decay: f32) -> Self {
        Self {
            inner: darkforest_core::nn::TapeSGD::new(lr, momentum, weight_decay),
        }
    }

    fn step(&mut self, params: Vec<PyRef<PyTensor>>) {
        let raw_params: Vec<darkforest_core::tensor::Tensor> =
            params.iter().map(|p| p.inner.clone()).collect();
        self.inner.step(&raw_params);
    }

    fn zero_grad(&self, params: Vec<PyRef<PyTensor>>) {
        for p in &params {
            p.inner.zero_grad();
        }
    }

    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[setter]
    fn set_lr(&mut self, lr: f32) {
        self.inner.lr = lr;
    }

    #[getter]
    fn momentum(&self) -> f32 {
        self.inner.momentum
    }

    #[setter]
    fn set_momentum(&mut self, m: f32) {
        self.inner.momentum = m;
    }

    #[getter]
    fn weight_decay(&self) -> f32 {
        self.inner.weight_decay
    }

    #[setter]
    fn set_weight_decay(&mut self, wd: f32) {
        self.inner.weight_decay = wd;
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "AdamW")]
pub struct PyAdamW {
    inner: darkforest_core::nn::TapeAdamW,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyAdamW {
    #[new]
    #[pyo3(signature = (lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01))]
    fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> Self {
        Self {
            inner: darkforest_core::nn::TapeAdamW::new(lr, beta1, beta2, eps, weight_decay),
        }
    }

    fn step(&mut self, params: Vec<PyRef<PyTensor>>) {
        let raw_params: Vec<darkforest_core::tensor::Tensor> =
            params.iter().map(|p| p.inner.clone()).collect();
        self.inner.step(&raw_params);
    }

    fn zero_grad(&self, params: Vec<PyRef<PyTensor>>) {
        for p in &params {
            p.inner.zero_grad();
        }
    }

    #[getter]
    fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[setter]
    fn set_lr(&mut self, lr: f32) {
        self.inner.lr = lr;
    }

    #[getter]
    fn weight_decay(&self) -> f32 {
        self.inner.weight_decay
    }

    #[setter]
    fn set_weight_decay(&mut self, wd: f32) {
        self.inner.weight_decay = wd;
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "no_grad")]
pub struct PyNoGrad {
    prev: bool,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyNoGrad {
    #[new]
    fn new() -> Self {
        Self { prev: true }
    }

    fn __enter__(&mut self) {
        self.prev = darkforest_core::autograd::set_grad_enabled(false);
    }

    fn __exit__(
        &mut self,
        _exc_type: &Bound<'_, PyAny>,
        _exc_val: &Bound<'_, PyAny>,
        _exc_tb: &Bound<'_, PyAny>,
    ) {
        darkforest_core::autograd::set_grad_enabled(self.prev);
    }
}

#[cfg(feature = "python")]
#[pyfunction]
fn learn_quantum_hardware_json(dataset_json: &str, epochs: usize) -> PyResult<String> {
    let dataset: darkforest_core::quantum::HardwareDataset = serde_json::from_str(dataset_json)
        .map_err(|e| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "invalid HardwareDataset JSON: {e}"
            ))
        })?;
    let report =
        darkforest_core::quantum::learn_hardware_physics_from_dataset(&dataset, epochs).map_err(
            |e| {
                PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
                    "quantum hardware learning failed: {e}"
                ))
            },
        )?;
    serde_json::to_string_pretty(&report).map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
            "failed to serialize DiscoveredPhysicsReport: {e}"
        ))
    })
}

#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn synthesize_decoupling_gate_json(
    ws: f32,
    we: f32,
    g_swap: f32,
    gs: f32,
    ge: f32,
    gate_name: &str,
    slices: usize,
    dt: f32,
    distortion_decay_r: f32,
    epochs: usize,
) -> PyResult<String> {
    let pulse = darkforest_core::quantum::synthesize_non_markovian_gate(
        ws,
        we,
        g_swap,
        gs,
        ge,
        gate_name,
        slices,
        dt,
        distortion_decay_r,
        epochs,
    )
    .map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
            "non-Markovian gate synthesis failed: {e}"
        ))
    })?;
    serde_json::to_string_pretty(&pulse).map_err(|e| {
        PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!(
            "failed to serialize SynthesizedGatePulse: {e}"
        ))
    })
}

#[cfg(feature = "python")]
#[pyclass(name = "CircuitDem")]
#[derive(Clone)]
pub struct PyCircuitDem {
    inner: darkforest_core::quantum::CompiledCircuitDem,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyCircuitDem {
    #[staticmethod]
    #[pyo3(signature = (path, prior="willow", base_p=0.003))]
    fn from_stim_file(path: &str, prior: &str, base_p: f64) -> PyResult<Self> {
        let params = match prior.to_ascii_lowercase().as_str() {
            "willow" => Some(darkforest_core::quantum::CircuitNoiseParams::willow_prior(base_p)),
            "si1000" => Some(darkforest_core::quantum::CircuitNoiseParams::si1000(base_p)),
            "circuit" | "embedded" | "none" => None,
            other => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "unknown prior '{other}' (expected willow, si1000, or circuit)"
                )))
            }
        };
        let inner = darkforest_core::quantum::try_compile_dem_from_stim_file(
            std::path::Path::new(path),
            params,
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (stim_text, prior="willow", base_p=0.003))]
    fn from_stim_str(stim_text: &str, prior: &str, base_p: f64) -> PyResult<Self> {
        let params = match prior.to_ascii_lowercase().as_str() {
            "willow" => Some(darkforest_core::quantum::CircuitNoiseParams::willow_prior(base_p)),
            "si1000" => Some(darkforest_core::quantum::CircuitNoiseParams::si1000(base_p)),
            "circuit" | "embedded" | "none" => None,
            other => {
                return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                    "unknown prior '{other}' (expected willow, si1000, or circuit)"
                )))
            }
        };
        let inner = darkforest_core::quantum::try_compile_dem_from_stim_str(stim_text, params)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(Self { inner })
    }

    fn save_json(&self, path: &str) -> PyResult<()> {
        self.inner
            .save_json(std::path::Path::new(path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))
    }

    #[staticmethod]
    fn load_json(path: &str) -> PyResult<Self> {
        let inner = darkforest_core::quantum::CompiledCircuitDem::load_json(std::path::Path::new(path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(Self { inner })
    }

    #[getter]
    fn distance(&self) -> usize {
        self.inner.distance
    }
    #[getter]
    fn rounds(&self) -> usize {
        self.inner.rounds
    }
    #[getter]
    fn num_detectors(&self) -> usize {
        self.inner.num_detectors
    }
    #[getter]
    fn num_hyperedges(&self) -> usize {
        self.inner.hyperedges.len()
    }
    fn __repr__(&self) -> String {
        format!(
            "CircuitDem(d={}, rounds={}, detectors={}, hyperedges={})",
            self.inner.distance,
            self.inner.rounds,
            self.inner.num_detectors,
            self.inner.hyperedges.len()
        )
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "QecDecoder")]
pub struct PyQecDecoder {
    inner: darkforest_core::quantum::ProductionQecDecoder,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyQecDecoder {
    #[staticmethod]
    #[pyo3(signature = (dem, mode="realtime"))]
    fn from_dem(dem: &PyCircuitDem, mode: &str) -> PyResult<Self> {
        let m = darkforest_core::quantum::DecodeMode::from_name(mode)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{e}")))?;
        Ok(Self {
            inner: darkforest_core::quantum::ProductionQecDecoder::from_dem(dem.inner.clone(), m),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, prior="willow", base_p=0.003, mode="realtime"))]
    fn from_stim_file(path: &str, prior: &str, base_p: f64, mode: &str) -> PyResult<Self> {
        let dem = PyCircuitDem::from_stim_file(path, prior, base_p)?;
        Self::from_dem(&dem, mode)
    }

    #[staticmethod]
    #[pyo3(signature = (stim_text, prior="willow", base_p=0.003, mode="realtime"))]
    fn from_stim_str(stim_text: &str, prior: &str, base_p: f64, mode: &str) -> PyResult<Self> {
        let dem = PyCircuitDem::from_stim_str(stim_text, prior, base_p)?;
        Self::from_dem(&dem, mode)
    }

    #[staticmethod]
    #[pyo3(signature = (path, mode="realtime"))]
    fn from_dem_json(path: &str, mode: &str) -> PyResult<Self> {
        let m = darkforest_core::quantum::DecodeMode::from_name(mode)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{e}")))?;
        let inner = darkforest_core::quantum::ProductionQecDecoder::from_dem_json(
            std::path::Path::new(path),
            m,
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(Self { inner })
    }

    #[getter]
    fn num_detectors(&self) -> usize {
        self.inner.dem.num_detectors
    }

    #[getter]
    fn num_observables(&self) -> usize {
        self.inner.dem.num_observables
    }

    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    #[pyo3(signature = (syndrome, seed=0))]
    fn decode_shot_multi(&self, syndrome: Vec<bool>, seed: u64) -> u64 {
        self.inner.decode_shot_multi(&syndrome, seed)
    }

    fn decode_batch_b8_multi(&mut self, det_bytes: &[u8], n_shots: usize) -> PyResult<Vec<u64>> {
        let (masks, _tel) = self
            .inner
            .decode_batch_b8_multi(det_bytes, n_shots)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(masks)
    }

    #[getter]
    fn bytes_per_shot(&self) -> usize {
        self.inner.dem.bytes_per_shot
    }

    #[getter]
    fn mode(&self) -> &str {
        self.inner.mode.as_str()
    }

    fn set_mode(&mut self, mode: &str) -> PyResult<()> {
        let m = darkforest_core::quantum::DecodeMode::from_name(mode)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("{e}")))?;
        self.inner.set_mode(m);
        Ok(())
    }

    fn calibrate_b8(&mut self, det_bytes: &[u8], n_shots: usize) -> PyResult<()> {
        self.inner
            .calibrate_from_b8(det_bytes, n_shots)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))
    }

    #[pyo3(signature = (syndrome, seed=0))]
    fn decode_shot(&self, syndrome: Vec<bool>, seed: u64) -> bool {
        self.inner.decode_shot(&syndrome, seed)
    }

    #[pyo3(signature = (shot_bytes, seed=0))]
    fn decode_shot_b8(&self, shot_bytes: &[u8], seed: u64) -> PyResult<bool> {
        self.inner
            .decode_shot_b8(shot_bytes, seed)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))
    }

    #[pyo3(signature = (syndrome, soft_det_llrs, seed=0))]
    fn decode_shot_soft(&self, syndrome: Vec<bool>, soft_det_llrs: Vec<f64>, seed: u64) -> bool {
        self.inner.decode_shot_soft(&syndrome, &soft_det_llrs, seed)
    }

    fn decode_batch_b8(&mut self, det_bytes: &[u8], n_shots: usize) -> PyResult<Vec<bool>> {
        let (preds, _tel) = self
            .inner
            .decode_batch_b8(det_bytes, n_shots)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(preds)
    }

    fn decode_batch_b8_cuda(&mut self, det_bytes: &[u8], n_shots: usize) -> PyResult<Vec<bool>> {
        #[cfg(feature = "cuda")]
        {
            let (preds, _tel) = self
                .inner
                .decode_batch_b8_cuda(det_bytes, n_shots)
                .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
            Ok(preds)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (det_bytes, n_shots);
            Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(
                "darkforest was built without CUDA support",
            ))
        }
    }

    fn save_weights(&self, path: &str) -> PyResult<()> {
        self.inner
            .save_weights(std::path::Path::new(path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))
    }

    fn load_weights(&mut self, path: &str) -> PyResult<()> {
        self.inner
            .load_weights(std::path::Path::new(path))
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))
    }

    fn telemetry(&self) -> HashMap<String, f64> {
        let t = &self.inner.last_telemetry;
        let mut m = HashMap::new();
        m.insert("shots_decoded".to_string(), t.shots_decoded as f64);
        m.insert("mean_us".to_string(), t.mean_us);
        m.insert("p50_us".to_string(), t.p50_us);
        m.insert("p95_us".to_string(), t.p95_us);
        m.insert("p99_us".to_string(), t.p99_us);
        m.insert("bp_conv_rate".to_string(), t.bp_conv_rate);
        m
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "StreamingQecDecoder")]
pub struct PyStreamingQecDecoder {
    inner: darkforest_core::quantum::StreamingQecDecoder,
}

#[cfg(feature = "python")]
#[pymethods]
impl PyStreamingQecDecoder {
    #[staticmethod]
    #[pyo3(signature = (dem, window_rounds=None, commit_rounds=None))]
    fn from_dem(
        dem: &PyCircuitDem,
        window_rounds: Option<usize>,
        commit_rounds: Option<usize>,
    ) -> PyResult<Self> {
        let mut cfg = darkforest_core::quantum::StreamingConfig::for_distance(dem.inner.distance);
        if let Some(w) = window_rounds {
            cfg.window_rounds = w;
        }
        if let Some(f) = commit_rounds {
            cfg.commit_rounds = f;
        }
        let inner = darkforest_core::quantum::StreamingQecDecoder::from_dem(&dem.inner, cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (decoder, window_rounds=None, commit_rounds=None))]
    fn from_decoder(
        decoder: &PyQecDecoder,
        window_rounds: Option<usize>,
        commit_rounds: Option<usize>,
    ) -> PyResult<Self> {
        let mut cfg =
            darkforest_core::quantum::StreamingConfig::for_distance(decoder.inner.dem.distance);
        if let Some(w) = window_rounds {
            cfg.window_rounds = w;
        }
        if let Some(f) = commit_rounds {
            cfg.commit_rounds = f;
        }
        let inner = darkforest_core::quantum::StreamingQecDecoder::from_decoder(&decoder.inner, cfg)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(Self { inner })
    }

    #[getter]
    fn dets_per_round(&self) -> usize {
        self.inner.dets_per_round
    }

    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    fn push_round(&mut self, round_det_bits: Vec<bool>) -> PyResult<Option<HashMap<String, f64>>> {
        let chunk = self
            .inner
            .push_round(&round_det_bits)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(chunk.map(|c| {
            let mut m = HashMap::new();
            m.insert("start_round".to_string(), c.start_round as f64);
            m.insert("committed_rounds".to_string(), c.committed_rounds as f64);
            m.insert("logical_flip_delta".to_string(), if c.logical_flip_delta { 1.0 } else { 0.0 });
            m.insert("latency_us".to_string(), c.latency_us);
            m.insert("defects_in_window".to_string(), c.defects_in_window as f64);
            m
        }))
    }

    fn push_round_soft(
        &mut self,
        round_det_bits: Vec<bool>,
        round_soft_llrs: Vec<f64>,
    ) -> PyResult<Option<HashMap<String, f64>>> {
        let chunk = self
            .inner
            .push_round_soft(&round_det_bits, &round_soft_llrs)
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
        Ok(chunk.map(|c| {
            let mut m = HashMap::new();
            m.insert("start_round".to_string(), c.start_round as f64);
            m.insert("committed_rounds".to_string(), c.committed_rounds as f64);
            m.insert("logical_flip_delta".to_string(), if c.logical_flip_delta { 1.0 } else { 0.0 });
            m.insert("latency_us".to_string(), c.latency_us);
            m.insert("defects_in_window".to_string(), c.defects_in_window as f64);
            m
        }))
    }

    fn flush(&mut self) -> HashMap<String, f64> {
        let c = self.inner.flush();
        let mut m = HashMap::new();
        m.insert("start_round".to_string(), c.start_round as f64);
        m.insert("committed_rounds".to_string(), c.committed_rounds as f64);
        m.insert("logical_flip_delta".to_string(), if c.logical_flip_delta { 1.0 } else { 0.0 });
        m.insert("latency_us".to_string(), c.latency_us);
        m.insert("defects_in_window".to_string(), c.defects_in_window as f64);
        m
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn telemetry(&self) -> HashMap<String, f64> {
        let t = self.inner.telemetry();
        let mut m = HashMap::new();
        m.insert("rounds_ingested".to_string(), t.rounds_ingested as f64);
        m.insert("rounds_committed".to_string(), t.rounds_committed as f64);
        m.insert("commits".to_string(), t.commits as f64);
        m.insert("total_logical_flips".to_string(), t.total_logical_flips as f64);
        m.insert("mean_commit_us".to_string(), t.mean_commit_us);
        m.insert("mean_per_round_us".to_string(), t.mean_per_round_us);
        m.insert("p95_per_round_us".to_string(), t.p95_per_round_us);
        m.insert("moving_defect_rate".to_string(), t.moving_defect_rate);
        m
    }
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (q, k, v, alphas, betas, dout, bh, seq_len, d_head, chunk_size=64))]
#[allow(clippy::too_many_arguments)]
fn gated_delta_fwd_bwd(
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alphas: Vec<f32>,
    betas: Vec<f32>,
    dout: Vec<f32>,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
) -> PyResult<HashMap<String, pyo3::PyObject>> {
    use pyo3::IntoPy;
    Python::with_gil(|py| {
        #[cfg(feature = "cuda")]
        {
            let res = darkforest_core::cuda_gated_delta_fwd_bwd_host(
                &q, &k, &v, &alphas, &betas, &dout, bh, seq_len, d_head, chunk_size,
            )
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
            let mut m = HashMap::new();
            m.insert("out".to_string(), res.out.into_py(py));
            m.insert("dq".to_string(), res.dq.into_py(py));
            m.insert("dk".to_string(), res.dk.into_py(py));
            m.insert("dv".to_string(), res.dv.into_py(py));
            m.insert("dalphas".to_string(), res.dalphas.into_py(py));
            m.insert("dbetas".to_string(), res.dbetas.into_py(py));
            m.insert("fwd_us".to_string(), res.fwd_us.into_py(py));
            m.insert("bwd_us".to_string(), res.bwd_us.into_py(py));
            m.insert("vram_bytes".to_string(), res.vram_bytes.into_py(py));
            return Ok(m);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = chunk_size;
            let t0 = std::time::Instant::now();
            let (out, grads) = darkforest_core::engine::gated_delta_scan_bwd_cpu(
                &q, &k, &v, &alphas, &betas, &dout, bh, seq_len, d_head,
            )
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
            let tot_us = t0.elapsed().as_secs_f32() * 1e6;
            let mut m = HashMap::new();
            m.insert("out".to_string(), out.into_py(py));
            m.insert("dq".to_string(), grads.dq.into_py(py));
            m.insert("dk".to_string(), grads.dk.into_py(py));
            m.insert("dv".to_string(), grads.dv.into_py(py));
            m.insert("dalphas".to_string(), grads.dalphas.into_py(py));
            m.insert("dbetas".to_string(), grads.dbetas.into_py(py));
            m.insert("fwd_us".to_string(), (tot_us * 0.4).into_py(py));
            m.insert("bwd_us".to_string(), (tot_us * 0.6).into_py(py));
            m.insert("vram_bytes".to_string(), 0usize.into_py(py));
            Ok(m)
        }
    })
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (q_ptr, k_ptr, v_ptr, alphas_ptr, betas_ptr, out_ptr, bh, seq_len, d_head, chunk_size=64, use_tf32=false))]
#[allow(clippy::too_many_arguments)]
fn gated_delta_wy_fwd_pooled(
    q_ptr: u64,
    k_ptr: u64,
    v_ptr: u64,
    alphas_ptr: u64,
    betas_ptr: u64,
    out_ptr: u64,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> PyResult<(i32, usize)> {
    #[cfg(feature = "cuda")]
    {
        return darkforest_core::cuda_gated_delta_wy_fwd_pooled(
            q_ptr, k_ptr, v_ptr, alphas_ptr, betas_ptr, out_ptr,
            bh, seq_len, d_head, chunk_size, use_tf32,
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")));
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q_ptr, k_ptr, v_ptr, alphas_ptr, betas_ptr, out_ptr, bh, seq_len, d_head, chunk_size, use_tf32);
        Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("CUDA feature not enabled"))
    }
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (slot, dout_ptr, dq_ptr, dk_ptr, dv_ptr, dalphas_ptr, dbetas_ptr, bh, seq_len, d_head, chunk_size=64, use_tf32=false))]
#[allow(clippy::too_many_arguments)]
fn gated_delta_wy_bwd_pooled(
    slot: i32,
    dout_ptr: u64,
    dq_ptr: u64,
    dk_ptr: u64,
    dv_ptr: u64,
    dalphas_ptr: u64,
    dbetas_ptr: u64,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    {
        return darkforest_core::cuda_gated_delta_wy_bwd_pooled(
            slot, dout_ptr, dq_ptr, dk_ptr, dv_ptr, dalphas_ptr, dbetas_ptr,
            bh, seq_len, d_head, chunk_size, use_tf32,
        )
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")));
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (slot, dout_ptr, dq_ptr, dk_ptr, dv_ptr, dalphas_ptr, dbetas_ptr, bh, seq_len, d_head, chunk_size, use_tf32);
        Err(PyErr::new::<pyo3::exceptions::PyRuntimeError, _>("CUDA feature not enabled"))
    }
}

#[cfg(feature = "python")]
#[pyfunction]
fn gated_delta_wy_release_slot(slot: i32) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    {
        darkforest_core::cuda_gated_delta_wy_release_slot(slot);
        return Ok(());
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = slot;
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyfunction]
fn gated_delta_wy_release_pool() -> PyResult<()> {
    #[cfg(feature = "cuda")]
    {
        darkforest_core::cuda_gated_delta_wy_release_pool();
        return Ok(());
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(())
    }
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (q, k, v, alphas, betas, dout, bh, seq_len, d_head, chunk_size=64, use_tf32=false))]
#[allow(clippy::too_many_arguments)]
fn gated_delta_wy_fwd_bwd(
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alphas: Vec<f32>,
    betas: Vec<f32>,
    dout: Vec<f32>,
    bh: usize,
    seq_len: usize,
    d_head: usize,
    chunk_size: usize,
    use_tf32: bool,
) -> PyResult<HashMap<String, pyo3::PyObject>> {
    use pyo3::IntoPy;
    Python::with_gil(|py| {
        #[cfg(feature = "cuda")]
        {
            let res = darkforest_core::cuda_gated_delta_wy_fwd_bwd_host(
                &q, &k, &v, &alphas, &betas, &dout, bh, seq_len, d_head, chunk_size, use_tf32,
            )
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
            let mut m = HashMap::new();
            m.insert("out".to_string(), res.out.into_py(py));
            m.insert("dq".to_string(), res.dq.into_py(py));
            m.insert("dk".to_string(), res.dk.into_py(py));
            m.insert("dv".to_string(), res.dv.into_py(py));
            m.insert("dalphas".to_string(), res.dalphas.into_py(py));
            m.insert("dbetas".to_string(), res.dbetas.into_py(py));
            m.insert("fwd_us".to_string(), res.fwd_us.into_py(py));
            m.insert("bwd_us".to_string(), res.bwd_us.into_py(py));
            m.insert("vram_bytes".to_string(), res.vram_bytes.into_py(py));
            return Ok(m);
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (chunk_size, use_tf32);
            let t0 = std::time::Instant::now();
            let (out, grads) = darkforest_core::engine::gated_delta_scan_bwd_cpu(
                &q, &k, &v, &alphas, &betas, &dout, bh, seq_len, d_head,
            )
            .map_err(|e| PyErr::new::<pyo3::exceptions::PyRuntimeError, _>(format!("{e}")))?;
            let tot_us = t0.elapsed().as_secs_f32() * 1e6;
            let mut m = HashMap::new();
            m.insert("out".to_string(), out.into_py(py));
            m.insert("dq".to_string(), grads.dq.into_py(py));
            m.insert("dk".to_string(), grads.dk.into_py(py));
            m.insert("dv".to_string(), grads.dv.into_py(py));
            m.insert("dalphas".to_string(), grads.dalphas.into_py(py));
            m.insert("dbetas".to_string(), grads.dbetas.into_py(py));
            m.insert("fwd_us".to_string(), (tot_us * 0.4).into_py(py));
            m.insert("bwd_us".to_string(), (tot_us * 0.6).into_py(py));
            m.insert("vram_bytes".to_string(), 0usize.into_py(py));
            Ok(m)
        }
    })
}

#[cfg(feature = "python")]
#[pymodule]
fn _darkforest_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(product_name, m)?)?;
    m.add_function(wrap_pyfunction!(status, m)?)?;
    m.add_function(wrap_pyfunction!(has_cuda, m)?)?;
    m.add_function(wrap_pyfunction!(smoke_test, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_matrix_step, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_sync, m)?)?;
    m.add_function(wrap_pyfunction!(learn_quantum_hardware_json, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_decoupling_gate_json, m)?)?;
    m.add_function(wrap_pyfunction!(gated_delta_fwd_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(gated_delta_wy_fwd_bwd, m)?)?;
    m.add_function(wrap_pyfunction!(gated_delta_wy_fwd_pooled, m)?)?;
    m.add_function(wrap_pyfunction!(gated_delta_wy_bwd_pooled, m)?)?;
    m.add_function(wrap_pyfunction!(gated_delta_wy_release_slot, m)?)?;
    m.add_function(wrap_pyfunction!(gated_delta_wy_release_pool, m)?)?;
    m.add_class::<PyTensor>()?;
    m.add_class::<PySGD>()?;
    m.add_class::<PyAdamW>()?;
    m.add_class::<PyNoGrad>()?;
    m.add_class::<PyStaticGPT2>()?;
    m.add_class::<PyStaticLoRAConfig>()?;
    m.add_class::<PyStaticLoRAGPT2>()?;
    m.add_class::<PyEngineConfig>()?;
    m.add_class::<PyEngine>()?;
    m.add_class::<PyCircuitDem>()?;
    m.add_class::<PyQecDecoder>()?;
    m.add_class::<PyStreamingQecDecoder>()?;
    Ok(())
}


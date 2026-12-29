"""Dark Forest Python package.

This wrapper exposes the compiled Rust extension with a stable import surface
while keeping the core runtime under the Rust crate.
"""

import os
from importlib import import_module

cuda_roots = [
    os.environ.get("CUDA_HOME"),
    os.environ.get("CUDA_PATH"),
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
    r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6",
]

for cuda_root in cuda_roots:
    if not cuda_root:
        continue
    for dll_dir in (
        os.path.join(cuda_root, "bin"),
        os.path.join(cuda_root, "bin", "x64"),
        os.path.join(cuda_root, "lib"),
        os.path.join(cuda_root, "lib", "x64"),
    ):
        if os.path.isdir(dll_dir):
            try:
                os.add_dll_directory(dll_dir)
            except OSError:
                pass
            if dll_dir not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")

_darkforest_py = import_module("darkforest._darkforest_py")

version = _darkforest_py.version
product_name = _darkforest_py.product_name
status = _darkforest_py.status
has_cuda = _darkforest_py.has_cuda
smoke_test = _darkforest_py.smoke_test
benchmark_matrix_step = _darkforest_py.benchmark_matrix_step
cuda_sync = _darkforest_py.cuda_sync
learn_quantum_hardware_json = _darkforest_py.learn_quantum_hardware_json
synthesize_decoupling_gate_json = _darkforest_py.synthesize_decoupling_gate_json
gated_delta_fwd_bwd = _darkforest_py.gated_delta_fwd_bwd
gated_delta_wy_fwd_bwd = _darkforest_py.gated_delta_wy_fwd_bwd
gated_delta_wy_fwd_pooled = _darkforest_py.gated_delta_wy_fwd_pooled
gated_delta_wy_bwd_pooled = _darkforest_py.gated_delta_wy_bwd_pooled
gated_delta_wy_release_slot = _darkforest_py.gated_delta_wy_release_slot
gated_delta_wy_release_pool = _darkforest_py.gated_delta_wy_release_pool
Tensor = getattr(_darkforest_py, "Tensor", None)
SGD = getattr(_darkforest_py, "SGD", None)
AdamW = getattr(_darkforest_py, "AdamW", None)
no_grad = getattr(_darkforest_py, "no_grad", None)
StaticGPT2 = _darkforest_py.StaticGPT2
StaticLoRAConfig = _darkforest_py.StaticLoRAConfig
StaticLoRAGPT2 = _darkforest_py.StaticLoRAGPT2
EngineConfig = getattr(_darkforest_py, "EngineConfig", None)
Engine = getattr(_darkforest_py, "Engine", None)
CircuitDem = getattr(_darkforest_py, "CircuitDem", None)
QecDecoder = getattr(_darkforest_py, "QecDecoder", None)
StreamingQecDecoder = getattr(_darkforest_py, "StreamingQecDecoder", None)

if Tensor is not None:
    def tensor_numpy(self):
        import numpy as np
        return np.array(self.to_list(), dtype=np.float32).reshape(self.shape)

    @classmethod
    def tensor_from_numpy(cls, arr):
        import numpy as np
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        return cls.from_list(arr_f32.flatten().tolist(), list(arr.shape))

    Tensor.numpy = tensor_numpy
    Tensor.from_numpy = tensor_from_numpy

__version__ = version()
__product_name__ = product_name()
__status__ = status()

__all__ = [
    "version",
    "product_name",
    "status",
    "has_cuda",
    "smoke_test",
    "benchmark_matrix_step",
    "cuda_sync",
    "learn_quantum_hardware_json",
    "synthesize_decoupling_gate_json",
    "gated_delta_fwd_bwd",
    "gated_delta_wy_fwd_bwd",
    "gated_delta_wy_fwd_pooled",
    "gated_delta_wy_bwd_pooled",
    "gated_delta_wy_release_slot",
    "gated_delta_wy_release_pool",
    "Tensor",
    "SGD",
    "AdamW",
    "no_grad",
    "StaticGPT2",
    "StaticLoRAConfig",
    "StaticLoRAGPT2",
    "EngineConfig",
    "Engine",
    "CircuitDem",
    "QecDecoder",
    "StreamingQecDecoder",
    "__version__",
    "__product_name__",
    "__status__",
]



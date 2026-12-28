# Dark Forest
 
**A quantum error decoder, written in Rust and CUDA, that holds its own against Google's best on Google's own hardware data. No neural training. No logical labels.**
 
[![CI](https://github.com/hallow-mk3/Dark-Forest/actions/workflows/ci.yml/badge.svg)](https://github.com/hallow-mk3/Dark-Forest/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/hallow-mk3/Dark-Forest)](https://github.com/hallow-mk3/Dark-Forest/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
 
## The result
 
270,000 held-out shots from Google's 105-qubit Willow processor. Logical error rate, lower is better.
 
| Code distance / run | **Dark Forest** | Google Libra | Verdict | Time per shot |
|---|---|---|---|---|
| d=3, q10_7 X, r30 | **16.65%** | 18.50% | **Win** | 62.7 µs |
| d=3, q10_7 Z, r30 | **13.98%** | 14.42% | **Win** | 62.5 µs |
| d=3, q10_7 X, r10 | 4.94% | 4.94% | Tie | 16.2 µs |
| d=3, q6_7 X, r30 | 24.43% | 24.37% | Tie | 63.2 µs |
| d=5, q6_7 X, r30 | 9.18% | 9.31% | Tie | 822 µs |
| d=7, q6_7 X, r30 | 5.43% | 5.29% | Tie | 3.08 ms |
 
**2 significant wins, 4 statistical ties, 0 losses.** These are `max` mode numbers, tuned for accuracy. A faster `realtime` mode trades some accuracy for speed (d=7: 5.69% at 636 µs).
 
## Check it yourself
 
```bash
git clone https://github.com/hallow-mk3/Dark-Forest
cd Dark-Forest
cargo run --release -p darkforest-core --bin darkforest_cli -- \
  qec-bench data/google_willow_d3 --mode max
```
 
Don't trust the table. Run it, and [open an issue](https://github.com/hallow-mk3/Dark-Forest/issues) if your numbers differ.
 
## Use it from your stack
 
```python
import darkforest
 
dem = darkforest.CircuitDem.from_stim_file(
    "data/google_willow_d3/circuit_ideal.stim", prior="willow", base_p=0.003)
dec = darkforest.QecDecoder.from_dem(dem, mode="realtime")
dec.calibrate_b8(open("data/google_willow_d3/detection_events.b8", "rb").read(), 1000)
```
 
Python SDK, C99 library and standalone CLI for Linux, macOS and Windows. [Download a release](https://github.com/hallow-mk3/Dark-Forest/releases).
 
## More than a decoder
 
The same core also runs:
 
- **Long-context AI kernels.** Signed Householder-Gated DeltaNet runs forward and backward 82× to 211× faster than PyTorch 2.11 (RTX 5070 Laptop, sequence lengths that fit in VRAM). [Paper](docs/HOUSEHOLDER_DELTANET_PAPER.md)
- **Differentiable quantum physics.** Lindblad adjoints and pulse compilation in microseconds, tested in simulation. [Paper](docs/QUANTUM_PAPER.md)
- **Self-healing QEC.** Syndromes drive pulse corrections in a closed loop, so far in simulation only.
 
## Go deeper
 
[QEC paper](docs/DARK_FOREST_QEC_PAPER.md) · [All benchmarks](docs/BENCHMARKS.md) · [Contributing](CONTRIBUTING.md)
 
**Wanted:** access to a real QPU for closed-loop validation, and help with faster decoding at d ≥ 9.
 
MIT licensed.
 

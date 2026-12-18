# Runtime environment

Recommended native model environment: Linux, Python 3.10, PyTorch 2.10.0,
torchvision 0.25.0, CUDA 12.8-compatible NVIDIA drivers and GPU kernels,
transformers 4.57.5, bfloat16-capable GPUs (the reference training used H20).
Install a matching CUDA PyTorch build before `requirements.txt`.

Wan requires the real FlashAttention-2 varlen interface, tested originally
with flash-attn 2.8.3. The adapter explicitly uses FA2 and does not silently
fall back to an unmasked attention implementation. Cosmos uses its bundled
native attention dispatch. Its dense two-way path can select FlashAttention-2;
other native backends (FlashAttention-3 or NATTEN) are optional and require
hardware-compatible builds. No sparse-attention variant is enabled here.
The bundled dispatch performs shape/backend checks and fails if the needed
kernel is unavailable. NATTEN/FA3 are not installed by the common requirements.

Additional direct dependencies needed by native model utilities are listed in
`requirements.txt`. Triton is supplied with the Linux CUDA PyTorch build.
Use an isolated environment rather than mixing unrelated training stacks.
No external experiment service, model registry, remote filesystem, online
logging, or credentials are required by the entry points. Model, VAE and text
tokenizer assets must exist locally. The Bash wrappers put native source on
PYTHONPATH and disable online model lookups.

Run `scripts/check_environment.py` for both backbones before loading weights.
It checks actual module imports, API availability, GPU visibility and required
local paths; it does not allocate a full model or guarantee sufficient VRAM.
The 14B/16B students plus full teachers are intended for distributed FSDP
training. The supplied one-clip-per-rank recipe was used with 32 H20 GPUs;
using fewer GPUs changes batch size and may need more memory per GPU.

A full GPU smoke run and numerical reproduction with licensed weights and
training videos remain necessary on the target Linux environment. CPU source
checks cannot validate CUDA ABI compatibility, peak VRAM, distributed I/O
throughput, or training convergence.

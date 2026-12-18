<div align="center">

# PhysEvent: Learning Physical Dynamics from Privileged Event Observations

**Shuo Zhang**<sup>1,\*</sup>, **Tianlin Zhang**<sup>2,†</sup>, **Guiqin Zhao**<sup>2</sup>, **Hengtong Hu**<sup>2</sup>, **Biyang Liu**<sup>2</sup>, **Jianxin Huang**<sup>2</sup>,<br>
**Yifei Qian**<sup>2</sup>, **Fengxiang Yang**<sup>2</sup>, **Yang Cai**<sup>2</sup>, **Kongming Liang**<sup>1,†</sup>, **Zhanyu Ma**<sup>1</sup>

<sup>1</sup> Beijing University of Posts and Telecommunications &nbsp;&nbsp; <sup>2</sup> Team Matrix<br>
<sup>\*</sup> Work done during internship at Team Matrix. &nbsp;&nbsp; <sup>†</sup> Corresponding authors.

<!-- Update the arXiv link once your arXiv ID is announced -->
[![arXiv](https://img.shields.io/badge/arXiv-Coming%20Soon-b31b1b.svg)](https://arxiv.org)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C.svg)](https://pytorch.org/)

<img src="assets/teaser.png" width="95%" alt="PhysEvent Overview and Benchmark Results"/>

</div>

---

## Overview

**PhysEvent** is a privileged-observation on-policy distillation framework for physically plausible image-to-video (I2V) generation. During training, a frozen teacher model receives sparse **key physical event frames** (e.g., contact, release, separation) as privileged observations and provides interaction-aware denoising targets along the student's own rollout trajectories. At inference time, the student requires **only the initial frame and text prompt**—with zero inference-time overhead, no keyframe planner, and no teacher required.

This repository provides the official **event-conditioned on-policy distillation (OPD) training** and **first-frame I2V inference** code for two video generation backbones:

- **Wan2.1-I2V-14B** with a frozen **VACE-SFT** privileged teacher.
- **Cosmos 3 Nano 16B** with a frozen **Cosmos keyframe-SFT** privileged teacher.

<div align="center">
<img src="assets/framework.png" width="95%" alt="PhysEvent Training Framework"/>
</div>

> **Release Scope:** Model weights, training videos, event annotations, tokenizer assets, and benchmark outputs are not bundled in this repository. All paths in `configs/` are placeholders to replace with your local assets. **Teacher SFT training is not included in this OPD release.**

---

## Main Results

Single-frame image-to-video (I2V) results reported in the paper on **Physics-IQ Verified** and **Morpheus**:

| Model | Physics-IQ Verified ↑ | Morpheus ↑ |
|---|---:|---:|
| CogVideoX-5B | 31.8 ± 1.5 | 0.3208 |
| Wan2.1-I2V-14B (Base) | 33.0 ± 3.7 | 0.4436 |
| **PhysEvent (Wan2.1-14B)** | **43.0 ± 1.4** | **0.6252** |
| Cosmos 3 Nano 16B (Base) | 43.4 ± 0.9 | 0.7228 |
| StrucPhysVideo-TI2V | 45.5 ± 0.4 | — |
| **PhysEvent (Cosmos 3 Nano 16B)** | **49.6 ± 0.6** | **0.8157** |

---

## Repository Structure

```text
.
├── physevent/
│   ├── common/          # transition loss, state sampling, video data, local checkpoints
│   ├── wan/             # native Wan/VACE condition adapters, training and inference
│   └── cosmos/          # native Cosmos condition adapters, training and inference
├── third_party/         # required native Wan and Cosmos model source & structural configs
├── configs/             # local training and inference recipes (wan.toml, cosmos.toml)
├── scripts/
│   ├── train_wan.sh     # torchrun training entry point for Wan2.1-I2V-14B
│   ├── train_cosmos.sh  # torchrun training entry point for Cosmos 3 Nano
│   ├── infer_wan.sh     # I2V inference entry point for Wan2.1-I2V-14B
│   ├── infer_cosmos.sh  # I2V inference entry point for Cosmos 3 Nano
│   ├── prepare_manifest.py   # event-to-window mapping and data validation
│   └── check_environment.py  # dependency and local-path checks
├── docs/
│   ├── DATA.md          # local manifest and event-frame schema
│   ├── METHOD.md        # algorithm and implementation map
│   └── ENVIRONMENT.md   # kernel requirements and runtime environment
└── requirements.txt
```

---

## Installation & Environment

Use **Linux**, **Python 3.10**, NVIDIA GPUs supporting `bfloat16`, and a CUDA installation matching PyTorch. The reference environment uses **PyTorch 2.10.0**, **torchvision 0.25.0**, **transformers 4.57.5**, and **FlashAttention 2.8.3** (see [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md) for full details).

Create an isolated virtual environment, install the CUDA-matched PyTorch build, and then install shared dependencies and FlashAttention:

```bash
python -m venv .venv
source .venv/bin/activate
# Install torch==2.10.0 and torchvision==0.25.0 with the CUDA build matching your host.
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
```

The required Wan and Cosmos Python model source is bundled under `third_party/`, so no external checkout is needed. Do not replace those modules with another backbone implementation without checking numerical parity.

Validate your environment and local asset paths before training:

```bash
export PYTHONPATH="$PWD:$PWD/third_party${PYTHONPATH:+:$PYTHONPATH}"
python scripts/check_environment.py --config configs/wan.toml --backbone wan
python scripts/check_environment.py --config configs/cosmos.toml --backbone cosmos
```

> The checks reject missing local assets and never download weights or data automatically. For each backbone, provide its licensed Base model and its corresponding trained privileged teacher (the two teachers use different architectures and are not interchangeable).

---

## Data Preparation

See [`docs/DATA.md`](docs/DATA.md) for the complete training manifest and event-frame annotation schema.

- Validate an existing training manifest:
  ```bash
  python scripts/prepare_manifest.py validate --input /path/to/train_windows.jsonl
  ```
- Map raw offline event annotations to 49-frame training windows:
  ```bash
  python scripts/prepare_manifest.py map \
    --input /path/to/windows.jsonl \
    --annotations /path/to/events.jsonl \
    --output /path/to/train_windows.jsonl
  ```

---

## Training

1. Edit [`configs/wan.toml`](configs/wan.toml) and [`configs/cosmos.toml`](configs/cosmos.toml) with your local model, tokenizer, and manifest paths.
2. Prepare the same explicitly sampled windows and event-frame annotations for both students (do not include evaluation examples in the training manifest).
3. Launch training via `torchrun`:

```bash
# Single-node (8 GPUs)
NPROC_PER_NODE=8 bash scripts/train_wan.sh
NPROC_PER_NODE=8 bash scripts/train_cosmos.sh
```

Each rank uses **one clip per update** with **no gradient accumulation** (global batch size equals total GPU count). The reference 32-GPU setup uses 4 nodes × 8 GPUs; run on each node with its corresponding `NODE_RANK` (`0`–`3`):

```bash
NNODES=4 NODE_RANK=0 NPROC_PER_NODE=8 RDZV_ENDPOINT=host:29500 \
  bash scripts/train_cosmos.sh
```

**Protocol summary:** 49 frames at 16 fps, 1280×720, 10 detached ODE rollout steps, shift `5`, CFG `4.5`, 2 supervised states sampled without replacement from each half of the rollout, AdamW (`lr=2e-5`, `betas=(0.9, 0.95)`, `eps=1e-6`, `weight_decay=0`, `grad_clip=0.1`), 300-step cosine schedule with 1 warmup step. See [`docs/METHOD.md`](docs/METHOD.md) for implementation details.

### Checkpointing & Resume

Checkpoints are saved under `outputs/<run>/checkpoints/` in distributed DCP format with atomic `_COMPLETE.json` markers:

```bash
bash scripts/train_wan.sh --resume outputs/wan_event_opd/checkpoints/iter_000000025
```

Resume requires the same configuration, manifest, and world size, and restores optimizer, scheduler, data cursor, supervision-state sampler, and RNG state.

---

## Inference

Provide an initial frame image along with UTF-8 positive and negative prompt text files (read verbatim after trimming surrounding whitespace; no automatic prompt rewriting):

```bash
# Wan2.1-I2V-14B student
NPROC_PER_NODE=8 bash scripts/infer_wan.sh \
  --checkpoint outputs/wan_event_opd/checkpoints/iter_000000100 \
  --image /path/to/first_frame.png \
  --prompt-file /path/to/positive.txt \
  --negative-prompt-file /path/to/negative.txt \
  --output outputs/wan_generated.mp4 --seed 42

# Cosmos 3 Nano student
NPROC_PER_NODE=8 bash scripts/infer_cosmos.sh \
  --checkpoint outputs/cosmos_event_opd/checkpoints/iter_000000100 \
  --image /path/to/first_frame.png \
  --prompt-file /path/to/positive.txt \
  --negative-prompt-file /path/to/negative.txt \
  --output outputs/cosmos_generated.mp4 --seed 42
```

- Omit `--checkpoint` to run inference with the Base checkpoint from the config.
- Neither inference entry point loads the teacher, training manifest, or event frames.
- Default generation settings: `121` frames (`4k+1`), `24` fps, `35` UniPC steps, shift `10`, CFG `6` (overridable via `--num-frames`, `--fps`, `--steps`, `--shift`, `--guidance`).

---

## Citation

If you find **PhysEvent** useful in your research, please consider citing our paper (update the `arXiv` ID once announced):

```bibtex
@article{zhang2026physevent,
  title={PhysEvent: Learning Physical Dynamics from Privileged Event Observations},
  author={Zhang, Shuo and Zhang, Tianlin and Zhao, Guiqin and Hu, Hengtong and Liu, Biyang and Huang, Jianxin and Qian, Yifei and Yang, Fengxiang and Cai, Yang and Liang, Kongming and Ma, Zhanyu},
  journal={arXiv preprint arXiv:2612.XXXXX},
  year={2026}
}
```

---

## License & Acknowledgements

- Original **PhysEvent** code (`physevent/`, `scripts/`, `configs/`, `docs/`) is released under the [Apache License 2.0](LICENSE).
- Bundled third-party components under `third_party/` remain subject to their respective upstream licenses and copyright notices:
  - `third_party/wan/`: Copyright Alibaba Wan Team Authors (Apache-2.0).
  - `third_party/cosmos_framework/`: Copyright NVIDIA CORPORATION & AFFILIATES (NVIDIA Open Model License / `OpenMDW-1.1`).
- Please ensure you comply with the respective model and dataset licenses when downloading pretrained weights ([Wan2.1](https://github.com/Wan-Video/Wan2.2), [NVIDIA Cosmos 3](https://arxiv.org/abs/2606.02800)) and benchmarks ([Physics-IQ Verified](https://github.com/google-deepmind/physics-IQ-benchmark), Morpheus).

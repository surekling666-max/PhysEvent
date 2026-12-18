# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import torch

def build_sigma_schedule(
    num_steps: int,
    shift: float,
    num_train_timesteps: float,
    device: torch.device,
) -> list[float]:
    """Shifted sigma schedule, identical to ``FixedStepSampler._build_t_list``."""
    sigma_max = 1.0
    sigma_min = 1.0 / num_train_timesteps
    sigmas = torch.linspace(sigma_max, sigma_min, num_steps, device=device)
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    return sigmas.tolist() + [0.0]


def _advance_latents(
    latents: list[torch.Tensor],
    velocity: list[torch.Tensor],
    *,
    sigma_cur: float,
    sigma_next: float,
    sample_type: str,
    seeds: list[int],
    step_idx: int,
) -> list[torch.Tensor]:
    """One sampler transition, shared by the recording and the fused loops.

    Extracted so the two loops cannot drift: ``FixedStepSampler`` semantics live here once --
    the ODE Euler update, the SDE re-noise (whose eps stream is derived from ``seeds`` and
    ``step_idx``), and the final-step ``sigma_next == 0`` special case that returns x0 directly.
    Duplicating this in a second loop is exactly the silent divergence the module docstring warns
    about, so both callers go through this function.
    """
    if sigma_next <= 0:
        return [x - sigma_cur * v for x, v in zip(latents, velocity)]
    if sample_type == "ode":
        return [x + (sigma_next - sigma_cur) * v for x, v in zip(latents, velocity)]
    new_latents = []
    for i, (x, v) in enumerate(zip(latents, velocity)):
        x0_pred = x - sigma_cur * v
        torch.manual_seed(seeds[i] + step_idx)
        eps_fresh = torch.randn_like(x0_pred)
        new_latents.append((1.0 - sigma_next) * x0_pred + sigma_next * eps_fresh)
    return new_latents


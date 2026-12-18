# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Closed-form per-step KL between student and teacher transitions.

For a fixed-step sampler the transition at step j is (conditionally) Gaussian
with a mean determined by the velocity prediction:

  - ODE (deterministic Euler): mu(x_j) = x_j + (sigma_next - sigma_cur) * v.
    Degenerate transition — following DiffusionOPD, the per-step loss is the
    squared mean discrepancy ``0.5 * ||mu_s - mu_t||^2``.
  - SDE (re-noise): mu(x_j) = (1 - sigma_next) * x0_pred with
    ``x0_pred = x_j - sigma_cur * v`` and transition std ``sigma_next``.
    The Gaussian KL between two equal-variance transitions is
    ``||mu_s - mu_t||^2 / (2 * sigma_next^2)``.

The final step (``sigma_next == 0``) is deterministic in both modes and falls
back to the ``0.5 * ||mu_s - mu_t||^2`` form.
"""

from __future__ import annotations

import torch


def transition_mean(
    latent: torch.Tensor,
    velocity: torch.Tensor,
    sigma_cur: float,
    sigma_next: float,
    sample_type: str,
) -> torch.Tensor:
    """Implied next-state mean of one fixed-step transition.

    Args:
        latent: Flat latent x_j for one sample, shape (D,).
        velocity: Velocity prediction v(x_j, t_j), same shape.
        sigma_cur: Current sigma (sigma_j).
        sigma_next: Next sigma (sigma_{j+1}); 0.0 on the final step.
        sample_type: ``"ode"`` or ``"sde"``.
    """
    if sigma_next > 0:
        if sample_type == "ode":
            return latent + (sigma_next - sigma_cur) * velocity
        # SDE: re-noise the predicted x0 to sigma_next.
        x0_pred = latent - sigma_cur * velocity
        return (1.0 - sigma_next) * x0_pred
    # Final step is deterministic: jump to predicted x0.
    return latent - sigma_cur * velocity


def step_kl_from_velocities(
    *,
    latents: list[torch.Tensor],
    v_student: list[torch.Tensor],
    v_teacher: list[torch.Tensor],
    sigma_cur: float,
    sigma_next: float,
    sample_type: str,
) -> torch.Tensor:
    """Per-step KL loss for one trajectory step.

    Both velocity lists are evaluated at the same recorded state ``latents``;
    ``v_student`` carries gradients, ``v_teacher`` is detached.

    Returns:
        Scalar tensor: per-sample squared transition-mean discrepancy (mean
        over feature dims, following DiffusionOPD), averaged over the batch,
        with the ODE (``0.5``) or SDE (``1 / (2 * sigma_next^2)``) scaling.
    """
    assert len(v_student) == len(v_teacher) == len(latents)
    kl_per_sample = []
    for x, v_s, v_t in zip(latents, v_student, v_teacher):
        mu_s = transition_mean(x.float(), v_s.float(), sigma_cur, sigma_next, sample_type)
        mu_t = transition_mean(x.float(), v_t.float(), sigma_cur, sigma_next, sample_type)
        delta = mu_s - mu_t
        sq = delta.pow(2).mean()
        if sample_type == "sde" and sigma_next > 0:
            kl_per_sample.append(sq / (2.0 * max(sigma_next * sigma_next, 1e-8)))
        else:
            kl_per_sample.append(0.5 * sq)
    return torch.stack(kl_per_sample).mean()

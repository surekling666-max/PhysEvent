# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Native Cosmos CFG velocity and detached on-policy state collection."""
from __future__ import annotations
from typing import Any
from dataclasses import dataclass
import torch
from physevent.common.sampling import build_sigma_schedule,_advance_latents
from physevent.common.objective import State

def compute_cfg_velocity(
    model,
    *,
    net: torch.nn.Module | None,
    noise_x: list[torch.Tensor],
    timestep: torch.Tensor,
    cond_tokens: list[list[int]],
    uncond_tokens: list[list[int]],
    sequence_plans: Any,
    gen_data_clean: Any,
    guidance: float,
    skip_text_tokens_for_cfg: bool = False,
) -> list[torch.Tensor]:
    """CFG-combined velocity for one sampling step.

    Replicates the ``velocity_fn`` closure in
    ``OmniMoTModel.generate_samples_from_batch`` (including the dp_shard
    MAX-reduce of the CFG decision) as a free function, so it can be driven
    with either the student net (``net=None``) or a teacher net.

    Args:
        model: The OmniMoTModel providing ``_get_velocity`` /
            ``_run_classifier_free_guidance`` and the parallel meshes.
        net: Backbone to score with; ``None`` uses ``model.net`` (student).
        noise_x: Flat latents per sample, len == B, each shape (D,).
        timestep: Shape (1, 1) — scalar timestep shared across the batch.
        guidance: CFG weight; 1.0 disables guidance.
    """
    torch.compiler.cudagraph_mark_step_begin()

    assert timestep.ndim == 2, f"timestep must be 2D, got {timestep.shape}"
    assert timestep.shape == (1, 1), f"timestep must be (1, 1), got {timestep.shape}"
    timestep = timestep.repeat(len(noise_x), 1)

    def _single_velocity_fn(tokens: list[list[int]], skip_text_tokens: bool) -> list[torch.Tensor]:
        return model._get_velocity(
            net=net,
            noise_x=noise_x,
            timestep=timestep,
            text_tokens=tokens,
            sequence_plans=sequence_plans,
            gen_data_clean=gen_data_clean,
            skip_text_tokens=skip_text_tokens,
        )

    local_needs_cfg = guidance != 1.0

    dp_shard_group = None
    if (
        model.parallel_dims is not None
        and model.parallel_dims.dp_shard_mesh is not None
        and torch.distributed.is_initialized()
        and model.parallel_dims.dp_shard_mesh.size() > 1
    ):
        dp_shard_group = model.parallel_dims.dp_shard_mesh.get_group()

    if dp_shard_group is not None:
        cfg_flag = torch.tensor(
            [1 if local_needs_cfg else 0],
            device=model.tensor_kwargs["device"],
            dtype=torch.int32,
        )
        torch.distributed.all_reduce(cfg_flag, op=torch.distributed.ReduceOp.MAX, group=dp_shard_group)
        any_needs_cfg = bool(cfg_flag.item())
    else:
        any_needs_cfg = local_needs_cfg

    if not any_needs_cfg:
        return _single_velocity_fn(cond_tokens, False)

    cond_v, uncond_v = model._run_classifier_free_guidance(
        cond_tokens=cond_tokens,
        uncond_tokens=uncond_tokens,
        skip_text_tokens_for_cfg=skip_text_tokens_for_cfg,
        single_velocity_fn=_single_velocity_fn,
    )

    if not local_needs_cfg:
        # This rank did not need CFG; the uncond forward only kept the FSDP
        # all-gather stream aligned with peers. Return the cond branch.
        return cond_v

    return [u_i + guidance * (c_i - u_i) for c_i, u_i in zip(cond_v, uncond_v)]


@dataclass
class Trajectory:
    states: list
    cond_tokens: list
    uncond_tokens: list
    plans: list
    clean: object


@torch.no_grad()
def collect(model,batch,seed,steps,shift,guidance):
    plans,clean,cond,uncond,latents=model._prepare_inference_data(batch,[seed],False)
    if len(latents)!=1 or len(plans)!=1:
        raise ValueError("The released training protocol uses one clip per rank")
    if plans[0].condition_frame_indexes_vision != [0]:
        raise ValueError("Student may condition on the first frame only")
    schedule=build_sigma_schedule(steps,shift,1000,latents[0].device)
    states=[]
    for index,(sigma,next_sigma) in enumerate(zip(schedule[:-1],schedule[1:])):
        states.append(State(latents[0].detach().clone(),sigma,next_sigma,index))
        velocity=compute_cfg_velocity(model,net=None,noise_x=latents,
            timestep=torch.tensor(sigma*1000,device=latents[0].device).reshape(1,1),
            cond_tokens=cond,uncond_tokens=uncond,sequence_plans=plans,gen_data_clean=clean,guidance=guidance)
        latents=_advance_latents(latents,velocity,sigma_cur=sigma,sigma_next=next_sigma,
                                sample_type="ode",seeds=[seed],step_idx=index)
    return Trajectory(states,cond,uncond,plans,clean)

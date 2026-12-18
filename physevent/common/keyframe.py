# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""关键帧特权教师 OPD 的纯张量工具（方案A）。

只依赖 torch，便于在 CPU 上单测。约定：

* 单样本、仅视觉模态：Cosmos 的 flat latent 就是 ``[1,C,T,H,W]``（或 ``[C,T,H,W]``）的 ``reshape(-1)``。
* 条件帧索引是 latent 时间索引；像素帧 ``p`` 映射到 ``(p-1)//tcf+1``，首帧 0 映射到 0，
  与关键帧教师 SFT（``keyframe_conditioning.pixel_frame_to_latent_index``）一致。
* 学生只以首帧为条件；教师额外以事件关键帧为条件。Cosmos 会把条件帧的 velocity 置零，
  所以"仅教师条件化"的关键帧 latent 用解析真值目标 ``(x_sigma - x0) / sigma``：在 ODE
  转移均值下它恰好把该帧送到真值 latent，其余生成位置沿用教师 velocity。
"""

from __future__ import annotations

from collections.abc import Iterable

import torch


def pixel_to_latent_index(frame_index: int, temporal_compression_factor: int = 4) -> int:
    """因果 VAE 的像素帧到 latent 帧映射：首帧独立，其后每组覆盖 ``tcf`` 帧。"""
    if frame_index <= 0:
        return 0
    return (int(frame_index) - 1) // temporal_compression_factor + 1


def keyframe_latent_indexes(
    pixel_positions: Iterable[int], num_latent_frames: int, temporal_compression_factor: int = 4
) -> list[int]:
    """中间事件关键帧（像素位置）对应的去重、升序 latent 索引；首帧不在其中。"""
    latents = sorted({pixel_to_latent_index(int(p), temporal_compression_factor) for p in pixel_positions})
    if any(not 1 <= index < num_latent_frames for index in latents):
        raise ValueError(f"keyframe latents {latents} fall outside [1, {num_latent_frames})")
    return latents


def frame_mask(latent_shape: tuple[int, ...], frames: Iterable[int], device=None) -> torch.Tensor:
    """与 latent 同形（``[C,T,H,W]`` 或 ``[1,C,T,H,W]``）的布尔掩码，``frames`` 所列 latent 时间帧为 True。"""
    shape = tuple(int(size) for size in latent_shape)
    if len(shape) not in (4, 5) or (len(shape) == 5 and shape[0] != 1):
        raise ValueError(f"expected a [C,T,H,W] or [1,C,T,H,W] vision latent, got shape {shape}")
    num_frames = shape[-3]
    per_frame = torch.zeros(num_frames, dtype=torch.bool, device=device)
    selected = sorted(set(int(f) for f in frames))
    if any(not 0 <= f < num_frames for f in selected):
        raise ValueError(f"condition frames {selected} fall outside [0, {num_frames})")
    if selected:
        per_frame[torch.tensor(selected, device=device)] = True
    return per_frame.view(*([1] * (len(shape) - 3)), num_frames, 1, 1).expand(shape)


def teacher_input_latent(
    latent_flat: torch.Tensor, clean_flat: torch.Tensor, teacher_condition_mask_flat: torch.Tensor
) -> torch.Tensor:
    """教师输入：教师条件帧换成干净真值 latent，其余位置保持学生当前状态。"""
    return torch.where(teacher_condition_mask_flat, clean_flat.to(latent_flat.dtype), latent_flat)


def privileged_target_velocity(
    latent_flat: torch.Tensor,
    teacher_velocity_flat: torch.Tensor,
    clean_flat: torch.Tensor,
    keyframe_mask_flat: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """方案A的 FP32 监督目标：关键帧 latent 用 ``(x-x0)/sigma``，其余用教师 velocity。"""
    if not sigma > 0:
        raise ValueError(f"supervised states must have sigma > 0, got {sigma}")
    x = latent_flat.float()
    oracle = (x - clean_flat.float()) / float(sigma)
    target = torch.where(keyframe_mask_flat, oracle, teacher_velocity_flat.float())
    if not torch.isfinite(target).all():
        raise ValueError("privileged target contains non-finite values")
    return target


def split_step_kl(
    v_student_flat: torch.Tensor,
    v_target_flat: torch.Tensor,
    keyframe_mask_flat: torch.Tensor,
    sigma_cur: float,
    sigma_next: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把 ODE 逐步 KL 拆成关键帧与其余位置两部分，两者之和等于 ``step_kl_from_velocities``。

    ODE 的转移均值（含末步 ``sigma_next=0``）统一为 ``x + (sigma_next-sigma_cur)*v``，因此差值只取决于
    velocity 之差；归一化与原损失相同，都是对全部元素取均值再乘 0.5。
    """
    delta = (float(sigma_next) - float(sigma_cur)) * (v_student_flat.float() - v_target_flat.float())
    squared = delta.pow(2)
    count = squared.numel()
    keyframe = 0.5 * squared[keyframe_mask_flat].sum() / count
    other = 0.5 * squared[~keyframe_mask_flat].sum() / count
    return keyframe, other

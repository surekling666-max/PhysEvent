# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations
import contextlib, hashlib
from dataclasses import dataclass
import torch
from .loss import step_kl_from_velocities
from .sampling import _advance_latents, build_sigma_schedule

@dataclass
class State:
    latent: torch.Tensor
    sigma: float
    next_sigma: float
    step_index: int = -1


class SupervisionSampler:
    """从rollout前后半段各均匀无放回取样；随机流按更新号与rank确定且可恢复审计。"""

    def __init__(self, global_seed, rank, rollout_steps=10, split_index=5, per_half=2):
        if rollout_steps != 10 or split_index != 5 or per_half != 2:
            raise ValueError("关键帧OPD首版固定10步、前后各5步并各抽2个")
        self.global_seed = int(global_seed)
        self.rank = int(rank)
        self.rollout_steps = int(rollout_steps)
        self.split_index = int(split_index)
        self.per_half = int(per_half)
        self.last_round = 0
        self.last_seed = None
        self.last_indices = []
        self.last_sigmas = []
        self.last_next_sigmas = []

    def _draw(self, round_index):
        sample_seed = seed_for(self.global_seed, round_index, self.rank, "supervision_states")
        generator = torch.Generator(device="cpu").manual_seed(sample_seed)
        first = torch.randperm(self.split_index, generator=generator)[: self.per_half].tolist()
        second_size = self.rollout_steps - self.split_index
        second_order = torch.randperm(second_size, generator=generator)[: self.per_half].tolist()
        second = [self.split_index + i for i in second_order]
        return sample_seed, sorted(first + second)

    def select(self, states, round_index):
        if len(states) != self.rollout_steps or round_index <= 0:
            raise ValueError("监督抽样要求完整10步轨迹和正更新号")
        if self.last_round and round_index != self.last_round + 1:
            raise ValueError("监督抽样更新号不连续；恢复时必须先加载sampler状态")
        sample_seed, indices = self._draw(round_index)
        selected = [states[i] for i in indices]
        self.last_round = int(round_index)
        self.last_seed = int(sample_seed)
        self.last_indices = list(indices)
        self.last_sigmas = [float(state.sigma) for state in selected]
        self.last_next_sigmas = [float(state.next_sigma) for state in selected]
        return selected, self.state_dict()

    def state_dict(self):
        return dict(
            global_seed=self.global_seed,
            rank=self.rank,
            rollout_steps=self.rollout_steps,
            split_index=self.split_index,
            per_half=self.per_half,
            last_round=self.last_round,
            last_seed=self.last_seed,
            last_indices=list(self.last_indices),
            last_sigmas=list(self.last_sigmas),
            last_next_sigmas=list(self.last_next_sigmas),
        )

    def load_state_dict(self, state):
        policy = ("global_seed", "rank", "rollout_steps", "split_index", "per_half")
        if any(int(state[key]) != getattr(self, key) for key in policy):
            raise ValueError("监督状态抽样策略或rank与checkpoint不一致")
        last_round = int(state["last_round"])
        indices = list(map(int, state["last_indices"]))
        if last_round:
            expected_seed, expected_indices = self._draw(last_round)
            if int(state["last_seed"]) != expected_seed or indices != expected_indices:
                raise ValueError("监督状态抽样checkpoint与确定性序列不一致")
        elif state["last_seed"] is not None or indices:
            raise ValueError("未抽样状态包含意外历史")
        sigmas = list(map(float, state["last_sigmas"]))
        next_sigmas = list(map(float, state["last_next_sigmas"]))
        if len(sigmas) != len(indices) or len(next_sigmas) != len(indices):
            raise ValueError("监督状态抽样checkpoint的sigma记录长度不符")
        self.last_round = last_round
        self.last_seed = state["last_seed"]
        self.last_indices = indices
        self.last_sigmas = sigmas
        self.last_next_sigmas = next_sigmas


def seed_for(global_seed, round_index, rank, purpose="rollout"):
    key = f"{global_seed}:{round_index}:{rank}:{purpose}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)


def tensor_hash(tensor):
    raw = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(str((raw.dtype, tuple(raw.shape))).encode())
    h.update(raw.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def rollout(predict, initial_noise, steps, shift, training_timesteps=1000):
    sigmas = build_sigma_schedule(steps, shift, training_timesteps, initial_noise.device)
    states = []
    latent = initial_noise.detach().clone()
    with torch.no_grad():
        for step_index, (sigma, next_sigma) in enumerate(zip(sigmas[:-1], sigmas[1:])):
            states.append(State(latent.detach().clone(), sigma, next_sigma, step_index))
            velocity = predict(latent, sigma)
            if velocity.shape != latent.shape or not torch.isfinite(velocity).all():
                raise ValueError("学生rollout预测形状错误或包含非有限值")
            latent = _advance_latents(
                [latent],
                [velocity.detach()],
                sigma_cur=sigma,
                sigma_next=next_sigma,
                sample_type="ode",
                seeds=[0],
                step_idx=len(states) - 1,
            )[0]
    return states, latent.detach()


def default_student_backward(student, state, target, loss_fn, count):
    """默认单次前向+单次反传（供简单可测的学生与回归测试使用）。"""
    predicted = student(state.latent.detach().clone(), state.sigma)
    if predicted.shape != state.latent.shape or not torch.isfinite(predicted).all():
        raise ValueError("学生预测形状或有限性错误")
    loss = loss_fn(predicted)
    (loss / count).backward()
    return float(loss.detach()), predicted.detach()


def score_and_backward(student, teacher, states, timer=None, after_backward=None, student_backward=None):
    """教师no_grad，学生每步反传；调用者一整轮后才进行唯一一次optimizer.step。
    student_backward默认单次反传；生产用适配器的CFG两分支分相反传以降显存，二者数值等价。"""
    phase = timer.phase if timer else lambda _: contextlib.nullcontext()
    student_backward = student_backward or default_student_backward
    count = len(states)
    if not count:
        raise ValueError("没有监督状态")
    losses, details = [], []
    for state in states:
        with phase("teacher_forward"), torch.no_grad():
            target = teacher(state.latent.detach().clone(), state.sigma).detach()
        if target.shape != state.latent.shape or not torch.isfinite(target).all():
            raise ValueError("教师预测形状或NaN/Inf错误")

        def loss_fn(output, _target=target, _state=state):
            return step_kl_from_velocities(
                latents=[_state.latent],
                v_student=[output],
                v_teacher=[_target],
                sigma_cur=_state.sigma,
                sigma_next=_state.next_sigma,
                sample_type="ode",
            )

        with phase("student_backward"):
            loss_value, predicted = student_backward(student, state, target, loss_fn, count)
            if after_backward:
                after_backward()
        if predicted.shape != target.shape:
            raise ValueError("教师学生预测坐标形状不匹配")
        residual = (predicted.float() - target.float()).square().mean()
        losses.append(loss_value)
        details.append(
            dict(
                step_index=state.step_index,
                sigma=state.sigma,
                sigma_next=state.next_sigma,
                delta_sigma=state.next_sigma - state.sigma,
                raw_velocity_mse=float(residual),
                loss=loss_value,
                effective_weight=0.5 * (state.next_sigma - state.sigma) ** 2 / count,
            )
        )
    return sum(losses) / count, details


# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from __future__ import annotations
import contextlib, functools, json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from physevent.common.data import vace_frames

def import_native():
    from wan.configs import WAN_CONFIGS
    from wan.modules import attention
    configure_attention_backend(attention)
    return WAN_CONFIGS

@dataclass(frozen=True)
class Conditions:
    conditional: dict
    unconditional: dict
    kind: str


def configure_attention_backend(attention):
    """Use the native FlashAttention-2 interface；不改注意力数学、mask或原生forward。"""
    if not getattr(attention, "FLASH_ATTN_2_AVAILABLE", False):
        raise RuntimeError("关键帧OPD需要可用FlashAttention-2；不回退FA3或无padding-mask的SDPA")
    backend = getattr(attention, "flash_attn", None)
    if not callable(getattr(backend, "flash_attn_varlen_func", None)):
        raise RuntimeError("FlashAttention-2变长序列接口不可用")
    attention.FLASH_ATTN_3_AVAILABLE = False
    return dict(backend="flash-attn2", version=getattr(backend, "__version__", "unknown"), fa3_enabled=False)


def fsdp_native(tree, vace, trainable, device, control):
    """rank0读取完整CPU权重，其余meta；block逐个分片，root保持FP32时间编码。"""
    import_native()
    from wan.modules.model import WanModel, rope_params
    from wan.modules.vace_model import VaceWanModel


    cls = VaceWanModel if vace else WanModel
    with contextlib.nullcontext():
        raw_config = cls.load_config(str(tree))
        if dist.get_rank() == 0:
            model, loading = cls.from_pretrained(
                str(tree), torch_dtype=torch.float32, local_files_only=True, output_loading_info=True
            )
            if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise ValueError(f"原生模型未完整加载：{loading}")
        else:
            with torch.device("meta"):
                model = cls.from_config(raw_config)
    d = model.dim // model.num_heads
    # RoPE不是registered buffer；meta初始化后需用原公式在CPU重建，不能to_empty后留下meta。
    model.freqs = torch.cat(
        [rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)), rope_params(1024, 2 * (d // 6))], dim=1
    )
    model.requires_grad_(trainable).eval()
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.p:
            raise ValueError("首版不接受随机dropout前向")
    count = sum(p.numel() for p in model.parameters())
    return wrap_fsdp_model(model, trainable, device), count


def wrap_fsdp_model(model, trainable, device):
    """独立可测的分片策略；时间编码保留FP32，VACE分支也逐block分片。"""
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import MixedPrecision, ShardingStrategy

    def initialize(module):
        if any(p.is_meta for p in module.parameters(recurse=False)):
            module.to_empty(device=device, recurse=False)

    def wrap(module, mixed):
        return FSDP(
            module,
            device_id=device,
            param_init_fn=initialize,
            sync_module_states=True,
            use_orig_params=True,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=mixed,
            limit_all_gathers=True,
        )

    mixed = MixedPrecision(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=None, cast_forward_inputs=False
    )
    for name in ("blocks", "vace_blocks"):
        if not hasattr(model, name):
            continue
        blocks = getattr(model, name)
        for i, block in enumerate(blocks):
            if trainable:
                block = checkpoint_wrapper(block, checkpoint_impl=CheckpointImpl.NO_REENTRANT, preserve_rng_state=True)
            blocks[i] = wrap(block, mixed)
    # 原生time_embedding显式运行FP32；不能让根FSDP将其权重整体转为BF16。
    model = wrap(
        model,
        MixedPrecision(param_dtype=None, reduce_dtype=torch.float32, buffer_dtype=None, cast_forward_inputs=False),
    )
    model.eval()
    return model


def pixels(image, device):
    return (
        torch.from_numpy(np.asarray(image.convert("RGB")).copy())
        .permute(2, 0, 1)
        .to(device)
        .float()
        .div(255.0)
        .sub(0.5)
        .div(0.5)
    )


class NativeConditionEncoder:
    """仅接收公开首帧/文本与独立VACE灰帧条件；辅助网络不参与训练。"""

    def __init__(self, tree, device, data_config):
        configs = import_native()
        from wan.modules.clip import CLIPModel
        from wan.modules.t5 import T5EncoderModel
        from wan.modules.tokenizers import HuggingfaceTokenizer
        from wan.modules.vae import WanVAE
        from wan.vace import WanVace

        cfg = configs["i2v-14B"]
        self.device, self.data = device, data_config
        self.token_check = HuggingfaceTokenizer(str(Path(tree) / cfg.t5_tokenizer), seq_len=None, clean="whitespace")
        self.text = T5EncoderModel(
            text_len=cfg.text_len,
            dtype=cfg.t5_dtype,
            device=torch.device("cpu"),
            checkpoint_path=str(Path(tree) / cfg.t5_checkpoint),
            tokenizer_path=str(Path(tree) / cfg.t5_tokenizer),
        )
        self.vae = WanVAE(vae_pth=str(Path(tree) / cfg.vae_checkpoint), device=torch.device("cpu"))
        self.clip = CLIPModel(
            dtype=cfg.clip_dtype,
            device=torch.device("cpu"),
            checkpoint_path=str(Path(tree) / cfg.clip_checkpoint),
            tokenizer_path=str(Path(tree) / cfg.clip_tokenizer),
        )
        # 只借用已验证的编码方法，避免构造又一份17B VACE权重。
        self.vace_encoder = WanVace.__new__(WanVace)
        self.vace_encoder.vae = self.vae
        self.vace_encoder.vae_stride = cfg.vae_stride
        self.num_frames = int(data_config.num_frames)
        self.height, self.width = int(data_config.height), int(data_config.width)
        if (self.num_frames - 1) % 4 or self.height % 16 or self.width % 16:
            raise ValueError("Expected 4k+1 frames and spatial sizes divisible by 16")
        self.latent_shape = (16, (self.num_frames-1)//4+1, self.height//8, self.width//8)
        self.seq_len = self.latent_shape[1]*self.latent_shape[2]*self.latent_shape[3]//4
        self.timestep_scale = cfg.num_train_timesteps

    def _vae_device(self, device):
        self.vae.model.to(device)
        self.vae.mean = self.vae.mean.to(device)
        self.vae.std = self.vae.std.to(device)
        self.vae.scale = [self.vae.mean, 1.0 / self.vae.std]

    @torch.no_grad()
    def text_context(self, prompt, negative=""):
        for text in (prompt, negative):
            count = self.token_check(text, add_special_tokens=True, truncation=False).shape[1]
            if count > 512:
                raise ValueError(f"文本超过512 token：{count}，禁止截断")
        # CPU T5避免与DiT训练激活竞争设备内存；单个编码器供两种模型使用。
        return (
            self.text([prompt], torch.device("cpu"))[0].to(self.device),
            self.text([negative], torch.device("cpu"))[0].to(self.device),
        )

    @torch.no_grad()
    def prepare_student_condition(self, first_frame, context, null_context):
        image = pixels(first_frame, self.device)
        if image.shape != (3, self.height, self.width):
            raise ValueError("首帧必须经过统一720p空间处理")
        self.clip.model.to(self.device)
        try:
            clip = self.clip.visual([image[:, None]])
        finally:
            self.clip.model.cpu()
        mask = torch.ones(1, self.num_frames, self.height//8, self.width//8, device=self.device)
        mask[:, 1:] = 0
        mask = torch.cat([mask[:, :1].repeat(1, 4, 1, 1), mask[:, 1:]], dim=1)
        mask = mask.view(1, self.latent_shape[1], 4, self.height//8, self.width//8).transpose(1, 2)[0]
        self._vae_device(self.device)
        try:
            public_video = torch.cat([image[:, None], torch.zeros(3, self.num_frames-1, self.height, self.width, device=self.device)], dim=1)
            latent = self.vae.encode([public_video])[0]
        finally:
            self._vae_device(torch.device("cpu"))
        if latent.shape != self.latent_shape:
            raise ValueError("Wan VAE坐标不符")
        y = torch.cat([mask, latent])
        common = dict(clip_fea=clip, seq_len=self.seq_len, y=[y])
        return Conditions(dict(common, context=[context]), dict(common, context=[null_context]), "wan")

    @torch.no_grad()
    def prepare_vace_condition(self, supplied_frames, masks, context, null_context):
        if len(supplied_frames) != self.num_frames or len(masks) != self.num_frames:
            raise ValueError("VACE条件时间长度错误")
        # 上游已经把非提供位置灰化；本接口不接收完整GT视频。
        frames = torch.stack([pixels(im, self.device) for im in supplied_frames], dim=1)
        mask = torch.stack([pixels(im, self.device) for im in masks], dim=1)[:1].add(1).div(2)
        self._vae_device(self.device)
        try:
            z0 = self.vace_encoder.vace_encode_frames([frames], [None], masks=[mask])
            m0 = self.vace_encoder.vace_encode_masks([mask], [None])
            z = self.vace_encoder.vace_latent(z0, m0)
        finally:
            self._vae_device(torch.device("cpu"))
        if z[0].shape != (96, *self.latent_shape[1:]):
            raise ValueError(f"VACE编码坐标错误：{z[0].shape}")
        common = dict(seq_len=self.seq_len, vace_context=z, vace_context_scale=1.0)
        return Conditions(dict(common, context=[context]), dict(common, context=[null_context]), "vace")

    def for_sample(self, sample, use_vace):
        context, null = self.text_context(sample["row"]["prompt"])
        student = self.prepare_student_condition(sample["frames"][0], context, null)
        if use_vace:
            frames, masks = vace_frames(sample["frames"], sample["positions"])
            teacher = self.prepare_vace_condition(frames, masks, context, null)
        else:
            teacher = student
        return student, teacher


    @torch.no_grad()
    def decode(self, latent):
        self._vae_device(self.device)
        try:
            return self.vae.decode([latent])[0].cpu()
        finally:
            self._vae_device(torch.device("cpu"))


class VelocityAdapter:
    def __init__(self, model, guidance=4.5, frozen=False):
        self.model, self.guidance, self.frozen = model, guidance, frozen
        self.calls = 0

    def _forward_once(self, latent, timestep, kwargs):
        return self.model([latent], t=timestep, **kwargs)[0]

    def predict_velocity(self, latent, sigma, condition):
        # 仅用于no_grad场景：学生rollout（外层no_grad）、冻结教师、reference_check；带梯度训练走cfg_split_backward。
        if not 0 <= sigma <= 1 or latent.ndim != 4 or latent.shape[0] != 16:
            raise ValueError("sigma或监督latent坐标不符")
        grad_context = torch.no_grad() if self.frozen else contextlib.nullcontext()
        with grad_context, torch.autocast("cuda", dtype=torch.bfloat16):
            timestep = torch.tensor([sigma * 1000.0], device=latent.device, dtype=torch.float32)
            cond = self._forward_once(latent, timestep, condition.conditional)
            self.calls += 1
            null = self._forward_once(latent, timestep, condition.unconditional)
            self.calls += 1
            output = null + self.guidance * (cond - null)
        return output.detach() if self.frozen else output

    def make_cfg_backward(self, condition):
        """返回score_and_backward使用的学生反传策略；闭包捕获本适配器与该样本条件。"""
        if self.frozen:
            raise ValueError("冻结教师不参与反传")

        def strategy(_student, state, _target, loss_fn, count):
            return self._cfg_split_backward(state, loss_fn, count, condition)

        return strategy

    def _cfg_split_backward(self, state, loss_fn, count, condition):
        """CFG两分支分相反传：一次只驻留一支带梯度计算图，峰值激活由2×降到~1×。
        链式法则线性：∂L/∂θ = ∂L/∂cond·∂cond/∂θ + ∂L/∂null·∂null/∂θ，两相各算一项并在.grad累加，
        与单次(loss/count).backward()逐位等价；不改sigma、Euler、转移损失、归一化或每轮一次更新。"""
        latent = state.latent.detach().clone()
        timestep = torch.tensor([state.sigma * 1000.0], device=latent.device, dtype=torch.float32)
        g = self.guidance
        # 相A：cond带梯度，null取值(no_grad)。
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                null_value = self._forward_once(latent, timestep, condition.unconditional)
            self.calls += 1
            cond = self._forward_once(latent, timestep, condition.conditional)
            self.calls += 1
            output_a = null_value + g * (cond - null_value)
            if output_a.shape != state.latent.shape or not torch.isfinite(output_a).all():
                raise ValueError("学生CFG输出形状或有限性错误")
            loss_a = loss_fn(output_a)
        (loss_a / count).backward()
        cond_value = cond.detach()
        # 相B：null带梯度，cond取相A已算值；输出与相A逐位相同，故loss相同、梯度互补。
        with torch.autocast("cuda", dtype=torch.bfloat16):
            null = self._forward_once(latent, timestep, condition.unconditional)
            self.calls += 1
            output_b = null + g * (cond_value - null)
            loss_b = loss_fn(output_b)
        (loss_b / count).backward()
        return float(loss_a.detach()), output_a.detach()

    def bind(self, condition):
        return functools.partial(self.predict_velocity, condition=condition)

    @torch.no_grad()
    def reference_check(self, latent, condition, rtol, atol):
        """用原生forward和显式CFG表达式独立对照适配层；不另外分配14B模型。"""
        before = latent.clone()
        actual = self.predict_velocity(latent, 0.5, condition)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = self.model([before.clone()], t=torch.tensor([500.0], device=latent.device), **condition.conditional)[0]
            b = self.model([before.clone()], t=torch.tensor([500.0], device=latent.device), **condition.unconditional)[
                0
            ]
            expected = b + self.guidance * (a - b)
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
        if not torch.equal(before, latent):
            raise ValueError("适配层修改了学生状态")
        return dict(max_abs_error=float((actual - expected).abs().max()), native_forward_unchanged=True)


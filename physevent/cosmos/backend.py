"""Local Cosmos 3 Nano construction and native sequence-packing adapter."""
from __future__ import annotations
import copy, dataclasses
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import attrs
import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from cosmos_framework.configs.base.defaults.model_config import OmniMoTModelConfig
from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.data.vfm.joint_dataloader import JointDataLoader,custom_collate_fn
from cosmos_framework.data.vfm.sequence_packing import SequencePlan
from cosmos_framework.model.vfm.omni_mot_model import OmniMoTModel
from cosmos_framework.model.vfm.vlm.qwen3_vl.utils import tokenize_caption
from physevent.common.checkpoint import load_weights


def _overlay(obj, changes):
    for key,value in changes.items():
        current=getattr(obj,key)
        if isinstance(value,dict) and attrs.has(type(current)):
            _overlay(current,value)
        else:
            setattr(obj,key,OmegaConf.create(value,flags={"allow_objects":True})
                    if isinstance(value,dict) else copy.deepcopy(value))


def model_config(cfg,training=True,world_size=1):
    """Construct the native Nano configuration without allocating model weights."""
    native=copy.deepcopy(OmniMoTModelConfig())
    values=copy.deepcopy(NANO_MODEL_CONFIG)
    # LazyDict mappings are converted to ordinary dictionaries before overlay.
    values=OmegaConf.to_container(OmegaConf.create(values,flags={"allow_objects":True}),resolve=False)
    _overlay(native,values)
    native.ema.enabled=False
    native.compile.enabled=False
    native.activation_checkpointing.mode="full" if training else "none"
    native.parallelism.data_parallel_shard_degree=world_size
    native.parallelism.cfg_parallel_shard_degree=1
    native.parallelism.context_parallel_shard_degree=1
    native.parallelism.enable_inference_mode=False
    native.diffusion_expert_config.load_weights_from_pretrained=False
    # The structural JSON belongs to source code, not a checkpoint or tokenizer.
    json_file=Path(__file__).resolve().parents[2]/"third_party/cosmos_framework/model/vfm/vlm/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
    native.vlm_config.model_instance.config.base_config.json_file=str(json_file)
    native.vlm_config.tokenizer.pretrained_model_name=cfg["model"]["text_tokenizer"]
    native.vlm_config.pretrained_weights.enabled=False
    native.tokenizer=OmegaConf.create(dict(
        _target_="cosmos_framework.model.vfm.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface",
        bucket_name="",object_store_credential_path_pretrained=None,
        vae_path=cfg["model"]["vae"],chunk_duration=93,keep_decoder_cache=False,
        encode_chunk_frames={"256":68,"480":24,"720":12},
        encode_exact_durations=None,use_streaming_encode=False,
        spatial_compression_factor=16,temporal_compression_factor=4))
    return native


def build_model(cfg,training=True):
    """Use the native Nano network, tokenizers, FSDP and attention implementation."""
    native=model_config(cfg,training,dist.get_world_size())
    model=OmniMoTModel(native)
    load_weights(model.net,cfg["model"]["student"])
    model.eval()
    return model


def build_teacher(model,path):
    teacher=model.build_net(dtype=model.precision)
    teacher.requires_grad_(False).eval()
    load_weights(teacher,path)
    return teacher


def pack_single_sample(sample):
    shim=SimpleNamespace(buffers=[deque()],dataloaders=[iter([custom_collate_fn([sample])])],
        _MULTI_ITEM_KEYS=JointDataLoader._MULTI_ITEM_KEYS,_FLATTEN_LIST_KEYS=JointDataLoader._FLATTEN_LIST_KEYS)
    single=JointDataLoader._get_next_sample(shim,0)
    single["dataset_name"]="local"
    batch={};JointDataLoader._update_output_batch(shim,batch,single)
    return batch


def make_batch(model, frames, prompt, fps, uuid="sample", source_fps=None, source_frames=None, negative=None):
    """Pack a single video; student always has condition_frame_indexes_vision=[0]."""
    video=torch.from_numpy(np.stack([np.asarray(im.convert("RGB")) for im in frames])).permute(3,0,1,2)
    height,width=video.shape[-2:]
    source_fps=source_fps or fps
    source_frames=source_frames or list(range(len(frames)))
    tokens=tokenize_caption(prompt,model.vlm_tokenizer,is_video=True,use_system_prompt=False)
    if len(tokens)>1024:
        raise ValueError("Training caption exceeds the native 1024-token limit")
    sample=dict(__key__=uuid,__url__="local",fps=float(source_fps),
        n_orig_video_frames=source_frames[-1]+1,chunk_index=0,
        frame_start=source_frames[0],frame_end=source_frames[-1],num_frames=len(frames),
        video=video,num_multiplier=source_fps/fps,conditioning_fps=float(fps),
        padding_mask=torch.zeros(1,height,width),image_size=torch.tensor([height,width,height,width]).float(),
        ai_caption=prompt,sampled_caption_style="prompt",text_token_ids=torch.tensor(tokens),
        sequence_plan=SequencePlan(has_text=True,has_vision=True,condition_frame_indexes_vision=[0]))
    batch=pack_single_sample(sample)
    if negative is not None:
        batch["neg_ai_caption"]=[negative]
    return move_to_device(batch,model.tensor_kwargs["device"])


def move_to_device(item,device):
    if torch.is_tensor(item):return item.to(device)
    if isinstance(item,dict):return {k:move_to_device(v,device) for k,v in item.items()}
    if isinstance(item,list):return [move_to_device(v,device) for v in item]
    if isinstance(item,tuple):return tuple(move_to_device(v,device) for v in item)
    return item

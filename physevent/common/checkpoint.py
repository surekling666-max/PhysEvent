"""Collective, local DCP checkpoints with atomic completion markers."""
from __future__ import annotations
import json, os, random
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (get_model_state_dict, set_model_state_dict,
    get_optimizer_state_dict, set_optimizer_state_dict, StateDictOptions)
from .runtime import atomic_json


def model_dir(path):
    path=Path(path).resolve()
    if (path/"model"/".metadata").is_file():
        return path/"model"
    if (path/".metadata").is_file():
        return path
    raise FileNotFoundError(f"Expected local DCP .metadata under {path} or its model/ subdirectory")


def load_weights(model, path):
    current=get_model_state_dict(model)
    request={"net."+k:v for k,v in current.items()}
    dcp.load(request,checkpoint_id=str(model_dir(path)))
    set_model_state_dict(model,{k.removeprefix("net."):v for k,v in request.items()},
                         options=StateDictOptions(strict=True))


def save(output, step, model, optimizer, scheduler, stream, sampler, cfg):
    root=Path(output)/"checkpoints"
    name=f"iter_{step:09d}"
    stage=root/(name+".incomplete");final=root/name
    if dist.get_rank()==0:
        root.mkdir(parents=True,exist_ok=True)
        if stage.exists() or final.exists():
            raise FileExistsError("Checkpoint destination already exists; choose a new output directory")
        stage.mkdir()
    dist.barrier()
    dcp.save({"net."+k:v for k,v in get_model_state_dict(model).items()},checkpoint_id=str(stage/"model"))
    dcp.save({"optimizer":get_optimizer_state_dict(model,optimizer)},checkpoint_id=str(stage/"optimizer"))
    replay=dict(step=step,world=dist.get_world_size(),cfg=cfg,stream=stream.state_dict(),
                sampler=sampler.state_dict(),scheduler=scheduler.state_dict(),
                python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    torch.save(replay,stage/f"rank_{dist.get_rank():05d}.pt")
    dist.barrier()
    if dist.get_rank()==0:
        atomic_json(stage/"_COMPLETE.json",dict(step=step,world=dist.get_world_size()))
        os.replace(stage,final)
        (root/"latest_checkpoint.txt.tmp").write_text(name+"\n")
        os.replace(root/"latest_checkpoint.txt.tmp",root/"latest_checkpoint.txt")
    dist.barrier()


def resume(path, model, optimizer, scheduler, stream, sampler, cfg):
    path=Path(path)
    if not (path/"_COMPLETE.json").is_file():
        raise ValueError("Refusing an incomplete checkpoint")
    state=torch.load(path/f"rank_{dist.get_rank():05d}.pt",map_location="cpu",weights_only=False)
    if state["world"] != dist.get_world_size() or state["cfg"] != cfg:
        raise ValueError("Exact resume requires unchanged configuration and world size")
    load_weights(model,path)
    opt={"optimizer":get_optimizer_state_dict(model,optimizer)}
    dcp.load(opt,checkpoint_id=str(path/"optimizer"))
    set_optimizer_state_dict(model,optimizer,opt["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    stream.load_state_dict(state["stream"]);sampler.load_state_dict(state["sampler"])
    random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"]);torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"]

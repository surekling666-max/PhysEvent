"""Local distributed setup, deterministic seeds and auditable configuration."""
from __future__ import annotations
import argparse, hashlib, json, math, os, random
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
try:
    import tomllib
except ImportError:
    import tomli as tomllib


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True)
    p.add_argument("--resume", default=None, help="Complete local checkpoint directory")
    return p


def load_config(path):
    with open(path,"rb") as handle:
        cfg = tomllib.load(handle)
    if cfg["training"]["rollout_steps"] != 10:
        raise ValueError("The released training protocol uses ten rollout steps")
    if cfg["data"]["num_frames"] != 49 or (cfg["data"]["height"],cfg["data"]["width"]) != (720,1280):
        raise ValueError("The training adapters implement 49-frame 720p windows")
    if cfg["data"]["fps"] != 16:
        raise ValueError("The released training windows use 16 fps")
    return cfg


def initialize(seed):
    import numpy as np
    import torch
    import torch.distributed as dist
    local = int(os.environ.get("LOCAL_RANK",0))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl",timeout=timedelta(hours=2))
    rank, world = dist.get_rank(),dist.get_world_size()
    random.seed(seed+rank); np.random.seed(seed+rank); torch.manual_seed(seed+rank)
    torch.cuda.manual_seed_all(seed+rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda",local), rank, world


def lr_multiplier(step, cycle=300, warmup=1):
    if step < warmup:
        return step/warmup
    return .5*(1+math.cos(math.pi*min(1.,(step-warmup)/(cycle-warmup))))


def data_config(cfg):
    return SimpleNamespace(**cfg["data"])


def atomic_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
    os.replace(tmp,path)


def record_run(output, cfg):
    import torch, torch.distributed as dist
    if dist.get_rank()==0:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        atomic_json(output/"config.json",cfg)
        atomic_json(output/"environment.json",dict(torch=torch.__version__,cuda=torch.version.cuda,
                    world_size=dist.get_world_size(),gpu=torch.cuda.get_device_name()))
    dist.barrier()


def check_finite(value, device, label):
    import torch, torch.distributed as dist
    flag=torch.tensor(int(not math.isfinite(float(value))),device=device)
    dist.all_reduce(flag,op=dist.ReduceOp.MAX)
    if flag.item():
        raise FloatingPointError("Non-finite "+label+" on at least one rank")


def append_metrics(output, record):
    import torch.distributed as dist
    records=[None]*dist.get_world_size()
    dist.all_gather_object(records,record)
    if dist.get_rank()==0:
        with (Path(output)/"metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(records,sort_keys=True)+"\n")
        print(json.dumps(records),flush=True)

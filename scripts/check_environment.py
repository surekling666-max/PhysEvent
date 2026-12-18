#!/usr/bin/env python
"""Check dependencies and local asset paths without loading model weights."""
from __future__ import annotations
import argparse, importlib, importlib.util, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"third_party")]
from physevent.common.runtime import load_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",required=True);p.add_argument("--backbone",choices=["wan","cosmos"],required=True)
    p.add_argument("--inference-only",action="store_true")
    a=p.parse_args();cfg=load_config(a.config);errors=[]
    for module in ["torch","torchvision","transformers","diffusers","numpy","PIL","einops","flash_attn",
                   "easydict","ftfy","safetensors","imageio","omegaconf","hydra","webdataset"]:
        try:importlib.import_module(module)
        except Exception as exc:errors.append(f"{module}: {type(exc).__name__}: {exc}")
    try:
        import torch
        if not torch.cuda.is_available():errors.append("A CUDA GPU is required for model execution")
        if a.backbone=="cosmos" and tuple(map(int,torch.__version__.split('+')[0].split('.')[:2]))<(2,10):
            errors.append("Native Cosmos source targets PyTorch 2.10 or newer; use the documented version")
    except ImportError:pass
    required=["student"]+([] if a.inference_only else ["teacher"])
    if a.backbone=="cosmos":required += ["vae","text_tokenizer"]
    for key in required:
        path=Path(cfg["model"][key])
        if not path.exists():errors.append(f"Missing local model asset [{key}]: {path}")
    if not a.inference_only:
        for key in ["root","manifest"]:
            if not Path(cfg["data"][key]).exists():errors.append("Missing local data "+key)
    # Import actual backends to expose native dependency/API mismatches early.
    try:importlib.import_module(f"physevent.{a.backbone}."+("native" if a.backbone=="wan" else "backend"))
    except Exception as exc:errors.append(f"Native model import: {type(exc).__name__}: {exc}")
    print(json.dumps(dict(backbone=a.backbone,ok=not errors,errors=errors),indent=2))
    raise SystemExit(bool(errors))


if __name__=="__main__":main()

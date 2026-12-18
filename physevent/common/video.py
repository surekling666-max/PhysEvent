"""Save generated tensors as videos; contains no example media."""
from pathlib import Path
import numpy as np
import torch
import imageio.v2 as imageio


def save_video(video, path, fps):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    video=video.detach().float().cpu()
    if video.ndim==5:
        if video.shape[0]!=1:raise ValueError("Expected one generated video")
        video=video[0]
    if video.ndim!=4 or video.shape[0]!=3:
        raise ValueError(f"Expected C,T,H,W RGB output, got {video.shape}")
    frames=video.clamp(-1,1).add(1).mul(127.5).round().byte().permute(1,2,3,0).numpy()
    imageio.mimwrite(str(path),frames,fps=fps,codec="libx264",macro_block_size=1)

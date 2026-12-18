"""First-image and explicit positive/negative text inputs only."""
import argparse
from pathlib import Path

def parse_args(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument("--config",required=True)
    p.add_argument("--checkpoint",help="Optional local trained DCP; otherwise load Base from config")
    p.add_argument("--image",required=True)
    p.add_argument("--prompt-file",required=True)
    p.add_argument("--negative-prompt-file")
    p.add_argument("--output",required=True)
    p.add_argument("--seed",type=int,default=42)
    for name,typ in [("num-frames",int),("steps",int),("fps",float),("shift",float),("guidance",float)]:
        p.add_argument("--"+name,type=typ)
    args=p.parse_args()
    args.prompt=Path(args.prompt_file).read_text().strip()
    args.negative=Path(args.negative_prompt_file).read_text().strip() if args.negative_prompt_file else ""
    if not args.prompt:raise ValueError("Positive prompt file is empty")
    return args


def settings(args,cfg):
    values=dict(cfg["inference"])
    for key in list(values):
        v=getattr(args,key,None)
        if v is not None:values[key]=v
    if values["num_frames"]<1 or (values["num_frames"]-1)%4:
        raise ValueError("num_frames must be 4k+1")
    return values

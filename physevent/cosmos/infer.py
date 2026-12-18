"""Native Cosmos I2V sampling; no teacher or event frame is loaded at inference."""
from PIL import Image
import torch
import torch.distributed as dist
from physevent.common.inference_args import parse_args,settings
from physevent.common.runtime import initialize,load_config,atomic_json
from physevent.common.data import crop_and_resize
from physevent.common.video import save_video


def main():
    args=parse_args(__doc__);cfg=load_config(args.config);sample=settings(args,cfg)
    if args.checkpoint:cfg["model"]["student"]=args.checkpoint
    _,rank,_=initialize(args.seed)
    try:
        from .backend import build_model,make_batch
        model=build_model(cfg,training=False)
        d=cfg["data"]
        first=crop_and_resize(Image.open(args.image).convert("RGB"),d["height"],d["width"])
        # Future pixels are placeholders, never a reference video or teacher input.
        frames=[first]+[Image.new("RGB",first.size) for _ in range(sample["num_frames"]-1)]
        batch=make_batch(model,frames,args.prompt,sample["fps"],negative=args.negative)
        with torch.no_grad():
            result=model.generate_samples_from_batch(batch,seed=[args.seed],num_steps=sample["steps"],
                guidance=sample["guidance"],shift=sample["shift"],has_negative_prompt=True,
                normalize_cfg=False,upsample_task=None)
            if rank==0:
                video=model.decode(result["vision"][0])
                save_video(video,args.output,sample["fps"])
                atomic_json(args.output+".json",dict(backbone="cosmos",seed=args.seed,settings=sample,
                    prompt=args.prompt,negative_prompt=args.negative,checkpoint=cfg["model"]["student"]))
        dist.barrier()
    finally:dist.destroy_process_group()


if __name__=="__main__":main()

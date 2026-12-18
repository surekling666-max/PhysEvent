"""Native Wan I2V UniPC sampling from a first image and two prompt files."""
from types import SimpleNamespace
from pathlib import Path
import torch
import torch.distributed as dist
from PIL import Image
from physevent.common.inference_args import parse_args,settings
from physevent.common.runtime import initialize,load_config,atomic_json
from physevent.common.data import crop_and_resize
from physevent.common.checkpoint import load_weights
from physevent.common.video import save_video


def main():
    args=parse_args(__doc__);cfg=load_config(args.config);sample=settings(args,cfg)
    device,rank,_=initialize(args.seed)
    try:
        from .native import fsdp_native,NativeConditionEncoder,VelocityAdapter
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
        model,_=fsdp_native(Path(cfg["model"]["student"]),False,False,device,None)
        if args.checkpoint:load_weights(model,args.checkpoint)
        data=dict(cfg["data"]);data["num_frames"]=sample["num_frames"]
        encoder=NativeConditionEncoder(cfg["model"]["student"],device,SimpleNamespace(**data))
        image=crop_and_resize(Image.open(args.image).convert("RGB"),data["height"],data["width"])
        positive,negative=encoder.text_context(args.prompt,args.negative)
        condition=encoder.prepare_student_condition(image,positive,negative)
        predictor=VelocityAdapter(model,sample["guidance"],frozen=True).bind(condition)
        generator=torch.Generator(device=device).manual_seed(args.seed)
        latent=torch.randn(encoder.latent_shape,generator=generator,device=device,dtype=torch.float32)
        scheduler=FlowUniPCMultistepScheduler(num_train_timesteps=1000,shift=1,use_dynamic_shifting=False)
        scheduler.set_timesteps(sample["steps"],device=device,shift=sample["shift"])
        with torch.no_grad():
            for timestep in scheduler.timesteps:
                velocity=predictor(latent,float(timestep)/1000.)
                latent=scheduler.step(velocity.unsqueeze(0),timestep,latent.unsqueeze(0),
                                      return_dict=False,generator=generator)[0].squeeze(0)
            if rank==0:
                save_video(encoder.decode(latent),args.output,sample["fps"])
                atomic_json(args.output+".json",dict(backbone="wan",seed=args.seed,settings=sample,
                    prompt=args.prompt,negative_prompt=args.negative,checkpoint=args.checkpoint or cfg["model"]["student"]))
        dist.barrier()
    finally:dist.destroy_process_group()


if __name__=="__main__":main()

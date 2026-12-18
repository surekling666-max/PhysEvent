"""Wan I2V student distilled from a frozen event-conditioned VACE teacher."""
from __future__ import annotations
from pathlib import Path
import torch
import torch.distributed as dist
from physevent.common import checkpoint as C
from physevent.common.data import DataStream, read_manifest
from physevent.common.objective import SupervisionSampler, rollout, score_and_backward, seed_for
from physevent.common.runtime import (parser,load_config,initialize,lr_multiplier,data_config,
    record_run,check_finite,append_metrics)


def main():
    args=parser(__doc__).parse_args()
    cfg=load_config(args.config); t=cfg["training"]
    device,rank,world=initialize(t["seed"])
    try:
        from .native import fsdp_native,NativeConditionEncoder,VelocityAdapter
        student,_=fsdp_native(Path(cfg["model"]["student"]),False,True,device,None)
        teacher,_=fsdp_native(Path(cfg["model"]["teacher"]),True,False,device,None)
        encoder=NativeConditionEncoder(cfg["model"]["student"],device,data_config(cfg))
        student_adapter=VelocityAdapter(student,t["guidance"])
        teacher_adapter=VelocityAdapter(teacher,t["guidance"],frozen=True)
        optimizer=torch.optim.AdamW(student.parameters(),lr=t["lr"],betas=tuple(t["betas"]),
                         eps=t["eps"],weight_decay=t["weight_decay"],foreach=False)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda i:lr_multiplier(i,t["lr_cycle"],t["warmup"]))
        stream=DataStream(read_manifest(cfg["data"]["manifest"]),data_config(cfg),rank,world)
        sampler=SupervisionSampler(t["seed"],rank)
        start=C.resume(args.resume,student,optimizer,scheduler,stream,sampler,cfg) if args.resume else 0
        record_run(cfg["output"],cfg)
        for step in range(start+1,t["max_iter"]+1):
            sample=stream.next()
            student_cond,teacher_cond=encoder.for_sample(sample,use_vace=True)
            generator=torch.Generator(device=device).manual_seed(seed_for(t["seed"],step,rank))
            noise=torch.randn(16,13,90,160,device=device,dtype=torch.float32,generator=generator)
            states,_=rollout(student_adapter.bind(student_cond),noise,t["rollout_steps"],t["shift"])
            selected,selection=sampler.select(states,step)
            optimizer.zero_grad(set_to_none=True)
            loss,details=score_and_backward(student_adapter.bind(student_cond),teacher_adapter.bind(teacher_cond),
                        selected,student_backward=student_adapter.make_cfg_backward(student_cond))
            check_finite(loss,device,"loss")
            norm=student.clip_grad_norm_(t["grad_clip"])
            check_finite(norm,device,"gradient norm")
            if any(p.grad is not None for p in teacher.parameters()):
                raise RuntimeError("Frozen teacher unexpectedly acquired gradients")
            lr=optimizer.param_groups[0]["lr"]
            optimizer.step();scheduler.step()
            append_metrics(cfg["output"],dict(iter=step,rank=rank,uuid=sample["row"]["uuid"],
                event_positions=sample["positions"],loss=loss,grad_norm=float(norm),lr=lr,
                supervision=selection,states=details,rejected=sample["rejected"]))
            if step%t["save_every"]==0 or step==t["max_iter"]:
                C.save(cfg["output"],step,student,optimizer,scheduler,stream,sampler,cfg)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()

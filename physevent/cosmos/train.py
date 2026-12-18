"""Cosmos on-policy event distillation with its native privileged-frame teacher."""
from __future__ import annotations
import dataclasses
import torch
import torch.distributed as dist
from physevent.common import checkpoint as C
from physevent.common.data import DataStream,read_manifest
from physevent.common.objective import SupervisionSampler,seed_for
from physevent.common.keyframe import (keyframe_latent_indexes,frame_mask,teacher_input_latent,
                                     privileged_target_velocity)
from physevent.common.loss import step_kl_from_velocities
from physevent.common.runtime import (parser,load_config,initialize,lr_multiplier,data_config,
                                     record_run,check_finite,append_metrics)


def main():
    args=parser(__doc__).parse_args();cfg=load_config(args.config);t=cfg["training"]
    device,rank,world=initialize(t["seed"])
    try:
        from .backend import build_model,build_teacher,make_batch
        from .rollout import collect,compute_cfg_velocity
        model=build_model(cfg,training=True)
        teacher=build_teacher(model,cfg["model"]["teacher"])
        keys=cfg["model"]["trainable_keys"]
        parameters=[]
        for name,p in model.net.named_parameters():
            p.requires_grad_(any(key in name for key in keys))
            if p.requires_grad:parameters.append(p)
        if not parameters:raise ValueError("No generation parameters selected")
        optimizer=torch.optim.AdamW(parameters,lr=t["lr"],betas=tuple(t["betas"]),eps=t["eps"],
                                    weight_decay=t["weight_decay"],fused=True)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda i:lr_multiplier(i,t["lr_cycle"],t["warmup"]))
        stream=DataStream(read_manifest(cfg["data"]["manifest"]),data_config(cfg),rank,world)
        sampler=SupervisionSampler(t["seed"],rank)
        start=C.resume(args.resume,model.net,optimizer,scheduler,stream,sampler,cfg) if args.resume else 0
        record_run(cfg["output"],cfg)
        for step in range(start+1,t["max_iter"]+1):
            sample=stream.next();row=sample["row"]
            caption=row["prompt"].strip().rstrip(".")+"."
            batch=make_batch(model,sample["frames"],caption,cfg["data"]["fps"],uuid=row["uuid"],
                             source_fps=row["source_fps"],source_frames=row["source_frames"])
            trajectory=collect(model,batch,seed_for(t["seed"],step,rank)%2**32,
                               t["rollout_steps"],t["shift"],t["guidance"])
            selected,selection=sampler.select(trajectory.states,step)
            clean=trajectory.clean.x0_tokens_vision[0];clean_flat=clean.reshape(-1)
            events=keyframe_latent_indexes(sample["positions"],clean.shape[-3],4)
            teacher_plan=dataclasses.replace(trajectory.plans[0],condition_frame_indexes_vision=[0]+events)
            first=frame_mask(tuple(clean.shape),[0],device).reshape(-1)
            teacher_mask=frame_mask(tuple(clean.shape),[0]+events,device).reshape(-1)
            event_mask=teacher_mask & ~first
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for state in selected:
                timestep=torch.tensor(state.sigma*1000,device=device).reshape(1,1)
                with torch.no_grad():
                    teacher_velocity=compute_cfg_velocity(model,net=teacher,
                        noise_x=[teacher_input_latent(state.latent,clean_flat,teacher_mask)],timestep=timestep,
                        cond_tokens=trajectory.cond_tokens,uncond_tokens=trajectory.uncond_tokens,
                        sequence_plans=[teacher_plan],gen_data_clean=trajectory.clean,guidance=t["guidance"])[0]
                    target=privileged_target_velocity(state.latent,teacher_velocity,clean_flat,event_mask,state.sigma)
                student_velocity=compute_cfg_velocity(model,net=None,noise_x=[state.latent],timestep=timestep,
                    cond_tokens=trajectory.cond_tokens,uncond_tokens=trajectory.uncond_tokens,
                    sequence_plans=trajectory.plans,gen_data_clean=trajectory.clean,guidance=t["guidance"])
                loss=step_kl_from_velocities(latents=[state.latent],v_student=student_velocity,v_teacher=[target],
                    sigma_cur=state.sigma,sigma_next=state.next_sigma,sample_type="ode")
                (loss/len(selected)).backward();losses.append(float(loss.detach()))
            loss=sum(losses)/len(losses);check_finite(loss,device,"loss")
            norm=torch.nn.utils.clip_grad_norm_(parameters,t["grad_clip"],foreach=True)
            if hasattr(norm,"full_tensor"):norm=norm.full_tensor()
            check_finite(norm,device,"gradient norm")
            if any(p.grad is not None for p in teacher.parameters()):raise RuntimeError("Teacher gradient leak")
            lr=optimizer.param_groups[0]["lr"]
            optimizer.step();scheduler.step()
            append_metrics(cfg["output"],dict(iter=step,rank=rank,uuid=row["uuid"],loss=loss,lr=lr,
                grad_norm=float(norm),event_positions=sample["positions"],event_latents=events,
                supervision=selection,rejected=sample["rejected"]))
            if step%t["save_every"]==0 or step==t["max_iter"]:
                C.save(cfg["output"],step,model.net,optimizer,scheduler,stream,sampler,cfg)
    finally:
        dist.destroy_process_group()


if __name__=="__main__":main()

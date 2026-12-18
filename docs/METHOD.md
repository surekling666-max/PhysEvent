# Method and implementation map

The student starts from Base, while the privileged teacher is frozen. A
complete ten-step student ODE trajectory is collected under `no_grad`.
Two states from steps 0–4 and two from steps 5–9 are sampled uniformly without
replacement using a rank/update-specific deterministic RNG. Each selected
state is detached. Teacher outputs are detached, and the student is evaluated
at the same student-visited state. The four state losses are averaged into
one optimizer update; there is no gradient through the rollout.

For x at sigma s, an ODE step has mean mu = x + (s_next-s) v. The implemented
transition discrepancy is 0.5 mean((mu_student-mu_teacher)^2), equivalently
0.5 (s_next-s)^2 mean((v_student-v_teacher)^2). The deterministic final step
uses x-s v. This objective is not a nonsingular probabilistic KL between
Dirac distributions, and it is not a ground-truth noise/velocity SFT target.
The native loss helper retains its historical `step_kl` name.

- `physevent/common/loss.py`: original transition-mean discrepancy.
- `physevent/common/objective.py`: shared state selection and Wan loss loop.
- `physevent/common/sampling.py`: original shifted sigma grid and Euler update.
- `physevent/wan/native.py`: original native I2V/VACE conditioning and CFG.
- `physevent/cosmos/rollout.py`: original native Cosmos CFG path and on-policy states.
- `physevent/cosmos/train.py`: teacher-only event condition and target correction.

## Wan

The student is Wan I2V and takes first-image CLIP/VAE conditioning plus text.
The VACE teacher takes a sparse 49-frame video in which only frame zero and
event positions contain pixels; other positions are filled with gray. Its
mask is black at supplied positions and white elsewhere. The VACE encoder
produces its native 96-channel context. Both student and teacher predict on
the student's same 16-channel latent state. Teacher auxiliary encoders are
not substituted for student encoders; both paths use the shared frozen Wan
text/VAE coordinate system. Student/teacher assets must match that convention.
The two CFG branch gradients are accumulated in two phases, preserving the
exact chain rule while keeping only one gradient-bearing graph at a time.

## Cosmos

The student sequence plan conditions on latent frame [0]. The teacher plan
additionally conditions on the latent positions corresponding to event RGB
frames. The causal temporal mapping is 0 -> 0 and p>0 -> (p-1)//4+1. Duplicate
latent indices are merged. The teacher's conditioned positions receive clean
video latents; all other teacher positions retain the student's current state.

Native Cosmos returns zero velocity at its clean conditioned frames. At
**teacher-only event positions** the target is therefore replaced with
(x_student-x_clean)/sigma. At every other position it uses the native teacher
velocity. The first conditioned frame is not included in this correction.
The discrepancy is averaged over **all latent coordinates**, not just the
event mask. This architecture-specific correction is retained from the
experimental implementation and is not silently applied to Wan.

Clean GT video is encoded to construct teacher conditions. Student rollout
initialization uses pure noise outside first-frame conditions; it does not
start from a noised GT trajectory. The release is the on-policy Event method,
not the GT-noised/off-policy ablation, SFT, or SFT-plus-event-loss training.

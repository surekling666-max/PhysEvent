# Local data and event-frame format

No real data or annotations are included. Supply legally obtained source
videos and a JSONL file with one entry per preselected training window.
The **same ordered manifest** must be used for controlled backbone comparisons.
Fields:

| Field | Meaning |
|---|---|
| `uuid` | Unique training-window identifier |
| `video` | Local path, relative to `[data].root` or absolute |
| `prompt` | The frozen training caption for this window |
| `source_fps` | Source video frame rate, finite and positive |
| `source_frames` | Exactly 49 strictly increasing zero-based source-video frame indices |
| `keyframes` | List of objects with `position`, a zero-based index into those 49 sampled frames |

`source_frames` is explicit: do not confuse a source frame number, a sampled
window position, seconds, or a VAE latent index. Sample windows at 16 fps
before preparing the manifest; decoding uses the listed frames without
seeking approximately. Preserve source provenance and train/validation splits
outside this repository. Preprocessing cover-resizes and
center-crops all frames consistently to 1280×720. It does not edit content.

Use at most three extra event positions, keep them at least six sampled
frames from the ends and six sampled frames apart. A clip with no usable
event is retained with `keyframes=[]`. Do not filter clips merely to force
event availability. Physical event annotations must be created independently
of evaluation scores.

If you already have a prepared manifest, validate it:

```bash
python scripts/prepare_manifest.py validate --input /path/to/train_windows.jsonl
```

Alternatively, pass a window JSONL containing the fields above except
`keyframes`, plus an annotation JSONL. Each annotation entry has `uuid` and
`events`; each event has `source_frame`, `confidence` and `usable`. Optionally
include `event_id`. Annotation frame numbers must already be mapped back to
the **original source video**, using the actual annotation sampling table.
The utility never guesses that table.

```bash
python scripts/prepare_manifest.py map \
  --input /path/to/windows.jsonl --annotations /path/to/events.jsonl \
  --output /path/to/train_windows.jsonl
```

The mapper requires usable events with confidence >=0.6, maps to the nearest
sampled source frame (ties to earlier positions), retains the middle support,
selects by descending confidence with deterministic tie breaks, enforces the
six-frame gap, and keeps at most three. Output event positions are sorted.
The utility reports missing annotations and retains those windows without
extra frames. It does not infer or generate annotations.

Training retains the source decoder and shot-cut filtering convention:
maximum adjacent grayscale-thumbnail difference 40; up to eight deterministic
replacement attempts; read-failure ceiling 2% and content-rejection ceiling
25% after 200 attempts. Rejections are written with each update. Investigate
unexpected rejection rates instead of silently changing the sample set.

Wan model directories use native Diffusers-style transformer weights and
config, with the usual T5, CLIP, VAE and tokenizer auxiliary assets. Cosmos
Base and keyframe-SFT paths must contain native training DCP tensors named
`net.*`; pass a DCP directory or an iteration directory with `model/`. A
Diffusers export is a different format and is not accepted by the local
Cosmos DCP loader. The native VAE is Wan2.2, 48-channel, 4×16×16 compression.

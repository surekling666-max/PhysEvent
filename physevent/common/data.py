"""Local, explicitly sampled video windows shared by both backbones."""
from __future__ import annotations
import hashlib, json, random, math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image

def crop_and_resize(img, target_h: int, target_w: int):
    """Cover-scale then centre-crop, matching diffsynth's ImageCropAndResize (operators.py:104-113).

    Reimplemented rather than imported because ``import diffsynth`` pulls in the whole package, which
    would make this dataset untestable outside the training image. torchvision is used when available
    so the resampling matches upstream bit for bit; at 1280x720 -> 1280x720 the scale is exactly 1 and
    both paths are no-ops.
    """
    from PIL import Image  # noqa: PLC0415

    w, h = img.size
    scale = max(target_w / w, target_h / h)
    new_hw = (round(h * scale), round(w * scale))
    try:
        import torchvision.transforms.functional as tvf  # noqa: PLC0415

        img = tvf.resize(img, new_hw, interpolation=tvf.InterpolationMode.BILINEAR)
        return tvf.center_crop(img, (target_h, target_w))
    except ImportError:
        if new_hw != (h, w):
            img = img.resize((new_hw[1], new_hw[0]), Image.BILINEAR)
        w, h = img.size
        left, top = int(round((w - target_w) / 2.0)), int(round((h - target_h) / 2.0))
        return img.crop((left, top, left + target_w, top + target_h))


def shot_cut_score(frames: list) -> float:
    """Largest mean absolute grey change between adjacent sampled frames, on a 0-255 scale.

    Computed on a 64x36 thumbnail so it costs nothing. A hard cut lands far above ordinary motion,
    which the earlier probe measured at 0.4 to 5.7 grey levels per frame.
    """
    import numpy as np  # noqa: PLC0415

    small = [np.asarray(f.convert("L").resize((64, 36)), dtype=np.float32) for f in frames]
    return float(max(abs(b - a).mean() for a, b in zip(small, small[1:]))) if len(small) > 1 else 0.0


def read_manifest(path, num_frames=49):
    path = Path(path).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = set()
    for row in rows:
        if row["uuid"] in ids:
            raise ValueError("Duplicate sample id: " + row["uuid"])
        ids.add(row["uuid"])
        frames = row["source_frames"]
        if (len(frames) != num_frames or any(type(i) is not int or i < 0 for i in frames)
                or any(b <= a for a, b in zip(frames, frames[1:]))):
            raise ValueError("source_frames must be strictly increasing absolute frame indices")
        if not isinstance(row["prompt"], str) or not row["prompt"].strip():
            raise ValueError("Empty training prompt")
        if not (math.isfinite(float(row["source_fps"])) and float(row["source_fps"]) > 0):
            raise ValueError("Invalid source_fps")
        positions = [k["position"] for k in row.get("keyframes", [])]
        if any(type(position) is not int for position in positions):
            raise ValueError("Event positions must be integer sampled-window indices")
        duration = (frames[-1]-frames[0])/float(row["source_fps"])
        if abs(duration-(num_frames-1)/16.) > 1./float(row["source_fps"])+1e-6:
            raise ValueError("Window sampling duration is inconsistent with 16 fps")
        if positions != sorted(set(positions)) or any(not 6 <= p < num_frames - 6 for p in positions):
            raise ValueError("Event positions must be unique, sorted, and within the middle support")
        if len(positions) > 3 or any(b-a < 6 for a,b in zip(positions,positions[1:])):
            raise ValueError("At most three event frames, at least six sampled frames apart")
        if not row.get("video") or "://" in row["video"]:
            raise ValueError("video must be a local file path")
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def decode_frames(row, cfg):
    import imageio.v2 as imageio
    path = Path(row["video"])
    if not path.is_absolute():
        path = Path(cfg.root) / path
    wanted = row["source_frames"]
    reader = imageio.get_reader(str(path))
    got = {}
    try:
        for index, array in enumerate(reader):
            if index in wanted:
                got[index] = crop_and_resize(Image.fromarray(array), cfg.height, cfg.width)
            if index >= wanted[-1]:
                break
    finally:
        reader.close()
    if len(got) != len(wanted):
        raise ValueError("Video did not decode all explicitly requested frames")
    return [got[index] for index in wanted]


def vace_frames(frames, positions):
    if any(not 0 < p < len(frames) for p in positions):
        raise ValueError("Event frame outside video window")
    given = {0, *positions}
    conditions = [image.copy() if i in given else Image.new("RGB", image.size, (128,128,128))
                  for i,image in enumerate(frames)]
    masks = [Image.new("RGB", image.size, (0,0,0) if i in given else (255,255,255))
             for i,image in enumerate(frames)]
    return conditions, masks


class DataStream:
    """Deterministic rank partition; checkpointable cursor and filtering counts."""
    def __init__(self, rows, cfg, rank, world):
        self.rows, self.config, self.rank, self.world = rows, cfg, rank, world
        self.cursor, self.epoch, self.order = 0, -1, []
        self.counts = Counter()
        self.identity = hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()

    def state_dict(self):
        return dict(cursor=self.cursor, epoch=self.epoch, order=self.order,
                    counts=dict(self.counts), identity=self.identity, rank=self.rank, world=self.world)

    def load_state_dict(self, state):
        if (state["identity"],state["rank"],state["world"]) != (self.identity,self.rank,self.world):
            raise ValueError("Resume requires the same data manifest and distributed topology")
        self.cursor, self.epoch, self.order = state["cursor"], state["epoch"], state["order"]
        self.counts = Counter(state["counts"])

    def next(self):
        slot = self.cursor * self.world + self.rank
        epoch, offset = divmod(slot,len(self.rows))
        if epoch != self.epoch:
            self.epoch, self.order = epoch, list(range(len(self.rows)))
            random.Random(f"{self.config.seed}:{epoch}").shuffle(self.order)
        rejected = []
        for attempt in range(self.config.io_attempts):
            row = self.rows[self.order[(offset+attempt)%len(self.rows)]]
            self.counts["attempts"] += 1
            try:
                frames = decode_frames(row,self.config)
                cut = shot_cut_score(frames)
            except Exception as exc:
                self.counts["read_failure"] += 1
                rejected.append(dict(uuid=row["uuid"], reason="read_failure", error=str(exc)))
                self._check_rate("read_failure",.02)
                continue
            if cut > self.config.shot_cut_threshold:
                self.counts["shot_cut"] += 1
                rejected.append(dict(uuid=row["uuid"], reason="shot_cut", score=cut))
                self._check_rate("shot_cut",.25)
                continue
            self.cursor += 1
            return dict(row=row,frames=frames,positions=[k["position"] for k in row.get("keyframes",[])],
                        rejected=rejected,epoch=epoch)
        raise RuntimeError(f"No valid sample after {self.config.io_attempts} attempts: {rejected}")

    def _check_rate(self, kind, limit):
        if self.counts["attempts"] > 200 and self.counts[kind]/self.counts["attempts"] > limit:
            raise RuntimeError(f"Dataset {kind} rate exceeded {limit}: {dict(self.counts)}")

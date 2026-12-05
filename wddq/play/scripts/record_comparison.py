"""Record the same run-forward rollout with the reference loop and with the speed-ups.

    python -m wddq.play.scripts.record_comparison --seconds 20 --new 2:4:2

Writes old.mp4 / new.mp4 (one generated frame per video frame) and meta.json with the measured
frame rates to $WDDQ_OUT_DIR/comparison/, for a side-by-side video at real speed.
"""

import argparse
import glob
import json
import math
import os
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from wddq.paths import DATA_DIR
from wddq.play.engine import KEYS, Engine, load_start_frame
from wddq.pretrained import load_world_model

p = argparse.ArgumentParser()
p.add_argument("--seconds", type=float, default=20)
p.add_argument("--old", default="1:10:4", help="group:model_steps:decoder_steps of the reference loop")
p.add_argument("--new", default="2:4:2")
p.add_argument("--frame", default="", help="start image; default: pick an outdoor frame from the eval episodes")
p.add_argument("--pick", type=int, default=0, help="which outdoor candidate to start from (see candidates.jpg)")
p.add_argument("--jump-every", type=int, default=0, help="hold jump for 4 ticks every N ticks (0 = never)")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
out_dir = Path(os.environ.get("WDDQ_OUT_DIR", "out")) / "comparison"
out_dir.mkdir(parents=True, exist_ok=True)


def outdoor_candidates(n=8):
    """Frames with open sky in the upper part and a lit lower part, at most two per episode."""
    scored = []
    for video in sorted(glob.glob(f"{DATA_DIR}/*/*/frames.mp4")):
        if Path(video).stat().st_size < 1_000_000:
            continue
        per_episode = []
        with av.open(video) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i < 200 or i % 60:
                    continue
                img = frame.to_ndarray(format="rgb24").astype(np.int16)
                top, bottom = img[:140], img[180:300]
                r, g, b = top[..., 0], top[..., 1], top[..., 2]
                sky = ((b > 140) & (b > r + 15) & (b >= g - 5)).mean()
                if bottom.mean() > 60 and 0.3 < sky < 0.95:
                    per_episode.append((float(sky), video, i, img.astype(np.uint8)))
        per_episode.sort(key=lambda c: -c[0])
        picked = []
        for c in per_episode:  # keep candidates at least 600 frames apart
            if all(abs(c[2] - q[2]) > 600 for q in picked):
                picked.append(c)
            if len(picked) == 2:
                break
        scored += picked
    scored.sort(key=lambda c: -c[0])
    return scored[:n]


if args.frame:
    start = load_start_frame(Path(args.frame))
else:
    cands = outdoor_candidates()
    assert cands, "no outdoor frame found"
    tiles = [cv2.resize(c[3], (320, 180)) for c in cands] + [np.zeros((180, 320, 3), np.uint8)] * (8 - len(cands))
    for i, t in enumerate(tiles[: len(cands)]):
        cv2.putText(t, str(i), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    sheet = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:8], 1)], 0)
    cv2.imwrite(str(out_dir / "candidates.jpg"), sheet[..., ::-1])
    for i, c in enumerate(cands):
        print(f"candidate {i}: sky {c[0]:.2f} {c[1]} @ {c[2]}", flush=True)
    start = cands[min(args.pick, len(cands) - 1)][3]

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
engine = Engine(model)
click = np.zeros(2, dtype=bool)
mouse = np.zeros(2, dtype=np.float32)


def record(cfg, n_frames, warmup):
    engine.group, engine.steps, engine.ae_steps = map(int, cfg.split(":"))
    engine.reset(start)
    for _ in range(warmup):
        engine.push(np.array([k == "forward" for k in KEYS]), click, mouse)
    torch.manual_seed(args.seed)
    engine.reset(start)
    frames = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tick = 0
    while len(frames) < n_frames:
        held = {"forward", "sprint"}
        if args.jump_every and tick % args.jump_every < 4:
            held.add("jump")
        frames += engine.push(np.array([k in held for k in KEYS]), click, mouse)  # frames arrive on the CPU
        tick += 1
    fps = len(frames) / (time.perf_counter() - t0)
    print(f"{cfg}: {fps:.2f} fps over {len(frames)} frames, peak VRAM "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    return frames, fps


def write(name, frames):
    with av.open(str(out_dir / name), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.options = {"crf": "10", "preset": "slow"}
        for f in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        container.mux(stream.encode())


# Reference loop first: optimize() changes the model in place.
old_frames, old_fps = record(args.old, math.ceil(args.seconds * 4.5), warmup=4)
old_vram = torch.cuda.max_memory_allocated() / 2**30
write("old.mp4", old_frames)

engine.encoder_state = None
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
engine.optimize(cast=True, compile_mode="reduce-overhead", fast_memory=True, pred_mode="reduce-overhead")
new_frames, new_fps = record(args.new, math.ceil(args.seconds * 20), warmup=24)
print(f"compile + recording {time.perf_counter() - t0:.0f}s", flush=True)
write("new.mp4", new_frames)

meta = dict(gpu=torch.cuda.get_device_name(0), old=args.old, new=args.new, old_fps=old_fps, new_fps=new_fps,
            old_vram_gb=old_vram, new_vram_gb=torch.cuda.max_memory_allocated() / 2**30, seconds=args.seconds)
(out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
cv2.imwrite(str(out_dir / "start.jpg"), start[..., ::-1])
print(json.dumps(meta), flush=True)

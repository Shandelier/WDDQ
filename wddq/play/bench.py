"""Headless speed test of the play engine: walk forward and turn, report fps per setting.

    python -m wddq.play.bench --frames-dir start_frames --configs 1:4:2,2:4:2,4:4:2 --out bench.jpg

A config is group:model_steps:decoder_steps. --stock runs the reference loop without the speed-ups.
"""

import os

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/wddq-inductor"))

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from wddq.play.engine import KEYS, Engine, load_start_frame
from wddq.pretrained import HF_REPO, load_world_model

parser = argparse.ArgumentParser()
parser.add_argument("--frames-dir", default="start_frames")
parser.add_argument("--configs", default="1:4:2,2:4:2,4:4:2,4:10:2,1:10:4")
parser.add_argument("--n", type=int, default=48)
parser.add_argument("--stock", action="store_true")
parser.add_argument("--out", default="bench.jpg")
args = parser.parse_args()

device = torch.device("cuda")
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
t0 = time.perf_counter()
model = load_world_model(HF_REPO, device=device)
model.precompute_caches(device=device, dtype=torch.bfloat16)
print(f"load {time.perf_counter() - t0:.1f}s", flush=True)

engine = Engine(model)
start = load_start_frame(sorted(Path(args.frames_dir).glob("*.png"))[0])
keybd = np.array([k == "forward" for k in KEYS], dtype=bool)
click = np.zeros(2, dtype=bool)


def run(n, collect=None):
    engine.reset(start)
    engine.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}
    torch.cuda.synchronize()
    t = time.perf_counter()
    for i in range(n):
        mouse = np.array([0.0, 3.0 if i >= n // 2 else 0.0], dtype=np.float32)  # then turn right
        frames = engine.push(keybd, click, mouse)
        if collect is not None:
            collect.extend(frames)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n


if not args.stock:
    t0 = time.perf_counter()
    engine.optimize(cast=True, compile_mode="reduce-overhead", fast_memory=True, pred_mode="reduce-overhead")
    run(12)
    print(f"compile + warm-up {time.perf_counter() - t0:.0f}s", flush=True)
engine.profile = True

frames = []
for cfg in args.configs.split(","):
    engine.group, engine.steps, engine.ae_steps = map(int, cfg.split(":"))
    run(8)
    collect = [] if not frames else None
    sec = run(args.n, collect)
    if collect:
        frames = collect
    tm, n = engine.timing, engine.timing["frames"]
    print(f"{cfg:>8}: {1 / sec:5.1f} fps | {sec * 1e3:5.1f} ms/frame (memory {1e3 * tm['pred'] / n:.1f} + model "
          f"{1e3 * tm['diff'] / n:.1f} + decoder {1e3 * tm['ae'] / n:.1f}) | peak VRAM "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)

picks = [start] + [frames[i] for i in np.linspace(0, len(frames) - 1, 5).round().astype(int)]
sheet = np.concatenate([np.concatenate(picks[:3], 1), np.concatenate(picks[3:], 1)], 0)
cv2.imwrite(args.out, sheet[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
print("wrote", args.out)

"""Does the play engine fit a smaller graphics card? Cap PyTorch's GPU memory and play.

    python -m wddq.play.scripts.vram_cap_test --cap-gb 7.0

The cap limits what PyTorch may allocate (torch.cuda.set_per_process_memory_fraction); the CUDA
context comes on top (see the nvidia-smi line). Uses the play server's default settings
(group 2, 4 model steps, 2 decoder steps). Also reports peak system RAM, compile included.
"""

import argparse
import os
import resource
import subprocess
import threading
import time

import numpy as np
import torch

from wddq.play.engine import KEYS, Engine
from wddq.pretrained import load_world_model

p = argparse.ArgumentParser()
p.add_argument("--cap-gb", type=float, default=7.0)
p.add_argument("--n", type=int, default=120)
args = p.parse_args()


def _rss_gb(pid):
    try:
        return int(open(f"/proc/{pid}/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, ValueError, IndexError):
        return 0.0


peak = {"self": 0.0, "all": 0.0}


def _sample():  # ru_maxrss is not trustworthy in every sandbox, so sample /proc as well
    while True:
        peak["self"] = max(peak["self"], _rss_gb("self"))
        peak["all"] = max(peak["all"], sum(_rss_gb(d) for d in os.listdir("/proc") if d.isdigit()))
        time.sleep(0.5)


threading.Thread(target=_sample, daemon=True).start()

dev = torch.device("cuda")
total = torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(args.cap_gb * 2**30 / total)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
engine = Engine(model, steps=4, ae_steps=2, group=2)
t0 = time.perf_counter()
engine.optimize(cast=True, compile_mode="reduce-overhead", fast_memory=True, pred_mode="reduce-overhead")
start = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
keys = np.array([k == "forward" for k in KEYS], dtype=bool)
click = np.zeros(2, dtype=bool)


def play(n):
    torch.cuda.synchronize()
    t = time.perf_counter()
    frames = 0
    for i in range(n):
        frames += len(engine.push(keys, click, np.array([0.0, 3.0 if i % 40 > 20 else 0.0], dtype=np.float32)))
    torch.cuda.synchronize()
    return frames / (time.perf_counter() - t)


engine.reset(start)
play(24)  # compiles
print(f"cap {args.cap_gb} GB | compile + warm-up {time.perf_counter() - t0:.0f}s", flush=True)
engine.reset(start)
fps = play(args.n)
smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
kb = lambda who: resource.getrusage(who).ru_maxrss / 2**20
rss = (f"sampled: this process {peak['self']:.1f}, all processes {peak['all']:.1f}; "
       f"ru_maxrss: self {kb(resource.RUSAGE_SELF):.1f}, largest child {kb(resource.RUSAGE_CHILDREN):.1f}")
print(f"RESULT cap {args.cap_gb} GB | {fps:.1f} fps | torch allocated peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
      f"reserved peak {torch.cuda.max_memory_reserved() / 2**30:.2f} GB | nvidia-smi {smi} | "
      f"peak RAM in GB: {rss}", flush=True)

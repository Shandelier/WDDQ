"""Check that the fast temporal-memory path reproduces the stock rollout, then time it compiled."""

import glob
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

from wddq.play.engine import Engine
from wddq.dataset.action_tokenizer import ActionTokenizer
from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR
from wddq.pretrained import load_world_model

N = int(sys.argv[1]) if len(sys.argv) > 1 else 16
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
ep = sorted(Path(f).parent for f in glob.glob(f"{DATA_DIR}/*/*/frames.mp4") if Path(f).stat().st_size > 1e6)[0]
s = 1000
gt = read_frames(ep / "frames.mp4", start=s, stop=s + 1)
tok = ActionTokenizer()
acts = [tok.encode(json.loads(line)) for line in open(ep / "actions.jsonl")][s : s + N]


def rollout(engine, label, seed=0):
    torch.manual_seed(seed)
    engine.profile = True
    engine.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}
    engine.reset(gt[0])
    out = []
    for i, a in enumerate(acts):
        if i == 8:
            engine.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}
        out += engine.push(*a)
    tm, n = engine.timing, max(engine.timing["frames"], 1)
    print(f"[{label}] pred {1e3 * tm['pred'] / n:.1f} diff {1e3 * tm['diff'] / n:.1f} ae {1e3 * tm['ae'] / n:.1f} ms/frame "
          f"| alloc {torch.cuda.memory_allocated() / 2**30:.2f} GB peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    return np.stack(out).astype(np.float32)


def cmp(a, b, label):
    mse = ((a - b) ** 2).mean(axis=(1, 2, 3))
    ps = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-6))
    print(f"   {label}: PSNR per frame {np.round(ps[[0, 3, 4, 7, 8, -1]], 1).tolist()} (frames 1,4,5,8,9,last)", flush=True)


ref = rollout(Engine(model), "stock")
ref2 = rollout(Engine(model), "stock again (same seed)")
cmp(ref, ref2, "stock vs stock (determinism floor)")

eng = Engine(model)
eng.optimize(cast=False, fast_memory=True)
fast = rollout(eng, "fast memory, eager")
cmp(ref, fast, "stock vs fast-memory")
eng.encoder_state = None
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

for pred_mode in ("reduce-overhead", "default"):
    try:
        eng.optimize(cast=True, compile_mode="reduce-overhead" if pred_mode == "reduce-overhead" else None,
                     fast_memory=True, pred_mode=pred_mode)
        rollout(eng, f"compiling pred={pred_mode} (warm-up)")
        out = rollout(eng, f"compiled pred={pred_mode}")
        cmp(ref, out, "stock vs compiled")
        break
    except Exception:
        traceback.print_exc()
for g in (2, 4):
    eng.group = g
    rollout(eng, f"compiled, group={g} (warm-up)")
    rollout(eng, f"compiled, group={g}")

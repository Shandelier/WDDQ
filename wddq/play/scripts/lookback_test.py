"""Does the model remember what it looked at? Stand still, turn away, turn back, compare.

    python -m wddq.play.scripts.lookback_test

The predictor's temporal memory is one recurrent state per token position on the screen. When the
camera turns, a screen position shows another part of the world, so nothing ties a memory to the
place it describes. This script tests, with the released weights and no training, whether keeping
the memory on a 360-degree ring of columns (indexed by view direction) helps the model redraw a
view it has already seen. Memory variants:

  screen    stock: memory indexed by screen position
  amnesia   stock, but all memory is wiped at the far point (what a return with no memory looks like)
  pano_in   ring memory, window moved to the view the predictor gets as input
  pano_out  ring memory, window moved to the view the predictor has to predict

The world is static (no walking), so after the return the picture should match the start.

Result (2026-12-05, A10, 4 outdoor scenes x 2 seeds, LPIPS of the returned view against the model's
own view before the turn): 60 degrees: screen 0.288, amnesia 0.441, pano_in 0.370, pano_out 0.404;
120 degrees: screen 0.512, amnesia 0.619, pano_in 0.573, pano_out 0.593. So the released weights do
carry coarse information about views that left the screen (screen beats amnesia), and moving the
memory with the camera breaks the convention they learned (blurry frames). A ring memory would have
to be trained in. Not measured: a no-turn control for how much the view drifts by itself.
"""

import os
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR
from wddq.play.engine import Engine
from wddq.pretrained import load_world_model

PX_PER_DEG = 4.8  # measured, see measure_camera_scale.py
TOKEN_DEG = 32 / PX_PER_DEG  # one latent column is 32 pixels wide
COLS = round(360 / TOKEN_DEG)  # 54 columns for a full turn
RATE = 5.0  # degrees per tick
SCENES = [("c10/00040", 4180), ("c10/00040", 2100), ("c08/00300", 5640), ("c08/00300", 2640)]
SEEDS = (0, 1)
AMPLITUDES = (60, 120)
MODES = ("screen", "amnesia", "pano_in", "pano_out")
STILL_BEFORE, STILL_AFTER = 8, 4

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
engine = Engine(model, steps=10, ae_steps=2, group=4)
engine.optimize(cast=True, fast_memory=True)
loss_fn = lpips.LPIPS(net="alex", verbose=False).to(dev)
H, W, NA = model.H, model.W, model.predictor.n_action_tokens
keys, click = np.zeros(18, dtype=bool), np.zeros(2, dtype=bool)


class Ring:
    """Per-layer memory and conv state for every view direction; the engine's own state is the
    window of W columns the camera currently faces."""

    def __init__(self):
        self.S = [torch.zeros(H, COLS, *layer.step_memory.shape[1:], device=dev) for layer in engine.gdn_layers]
        self.C = None
        self.col = 0

    def reset(self):
        for s in self.S:
            s.zero_()
        self.C = [torch.zeros(H, COLS, *c.shape[1:], device=dev, dtype=c.dtype) for c in engine.conv_states]
        self.col = 0

    def move(self, col):
        if col == self.col:
            return
        old = (self.col + torch.arange(W, device=dev)) % COLS
        new = (col + torch.arange(W, device=dev)) % COLS
        for i, layer in enumerate(engine.gdn_layers):
            for ring, state in ((self.S[i], layer.step_memory), (self.C[i], engine.conv_states[i])):
                window = state[NA:].view(H, W, *state.shape[1:])
                ring[:, old] = window
                window.copy_(ring[:, new])
        self.col = col


ring = Ring()


@torch.no_grad()
def rollout(start, amplitude, mode, seed):
    leg = int(amplitude / RATE)
    plan = [0.0] * STILL_BEFORE + [RATE] * leg + [-RATE] * leg + [0.0] * STILL_AFTER
    torch.manual_seed(seed)
    engine.reset(start)
    ring.reset()
    frames, yaw = [], 0.0
    for t, step in enumerate(plan):
        if mode == "pano_out" and t % 4 == 3:  # the predictor runs inside this push: face the predicted view
            ring.move(round((yaw + step) / TOKEN_DEG))
        out = engine.push(keys, click, np.array([0.0, step], dtype=np.float32))
        yaw += step
        frames += out
        if out and mode == "pano_in":
            ring.move(round(yaw / TOKEN_DEG))
        if out and mode == "amnesia" and t + 1 == STILL_BEFORE + leg:
            for layer, conv in zip(engine.gdn_layers, engine.conv_states):
                layer.step_memory.zero_()
                conv.zero_()
    return frames, STILL_BEFORE + leg - 1


def shift_x(a, b):
    """Horizontal offset of b against a (pixels): b[:, x + dx] shows what a[:, x] shows."""
    ga = cv2.GaussianBlur(cv2.cvtColor(a[:288], cv2.COLOR_RGB2GRAY), (0, 0), 2)
    gb = cv2.GaussianBlur(cv2.cvtColor(b[:288], cv2.COLOR_RGB2GRAY), (0, 0), 2)
    search = 64
    res = cv2.matchTemplate(gb, ga[:, search : 640 - search], cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, _) = cv2.minMaxLoc(res)
    return x - search, score


@torch.no_grad()
def lp(a, b):
    ta = torch.from_numpy(np.ascontiguousarray(a)).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1
    tb = torch.from_numpy(np.ascontiguousarray(b)).to(dev).permute(2, 0, 1)[None].float() / 127.5 - 1
    return loss_fn(ta, tb).item()


def aligned_lp(a, b):
    dx, score = shift_x(a, b)
    if dx >= 0:
        return lp(a[:, : 640 - dx], b[:, dx:]), dx, score
    return lp(a[:, -dx:], b[:, : 640 + dx]), dx, score


out_dir = Path(os.environ.get("WDDQ_OUT_DIR", "out")) / "lookback"
out_dir.mkdir(parents=True, exist_ok=True)
rows = {}
for amplitude in AMPLITUDES:
    for si, (episode, s) in enumerate(SCENES):
        start = read_frames(Path(DATA_DIR) / episode / "frames.mp4", start=s, stop=s + 1)[0]
        sheet = []
        for mode in MODES:
            for seed in SEEDS:
                frames, far = rollout(start, amplitude, mode, seed)
                still, final = frames[STILL_BEFORE - 1], frames[-1]
                a_gt, dx, score = aligned_lp(start, final)
                a_gen, _, _ = aligned_lp(still, final)
                rows.setdefault((amplitude, mode), []).append(
                    dict(gt=lp(start, final), gen=lp(still, final), a_gt=a_gt, a_gen=a_gen, dx=dx, score=score))
                if seed == 0:
                    tiles = [start, still, frames[far], final]
                    tiles = [cv2.putText(cv2.resize(t, (320, 180)), label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                         (255, 255, 0), 2)
                             for t, label in zip(tiles, ("real start", "before turn", f"turned {amplitude}", mode + ": back"))]
                    sheet.append(np.concatenate(tiles, 1))
        cv2.imwrite(str(out_dir / f"amp{amplitude}_scene{si}.jpg"), np.concatenate(sheet, 0)[..., ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"done amplitude {amplitude} scene {si} ({episode}@{s})", flush=True)

print("\nLPIPS of the view after the return (lower = closer to the start view); mean over "
      f"{len(SCENES)} scenes x {len(SEEDS)} seeds. 'aligned' first removes a leftover horizontal offset.")
for amplitude in AMPLITUDES:
    for mode in MODES:
        r = rows[(amplitude, mode)]
        m = lambda k: float(np.mean([x[k] for x in r]))
        print(f"turn {amplitude:3d} deg | {mode:8} | vs real start {m('gt'):.3f} (aligned {m('a_gt'):.3f}) | "
              f"vs own view before the turn {m('gen'):.3f} (aligned {m('a_gen'):.3f}) | "
              f"offset {np.mean([abs(x['dx']) for x in r]):.0f} px, match {m('score'):.2f}", flush=True)
print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB; contact sheets in {out_dir}")

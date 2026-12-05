"""How far the picture moves on screen per degree of camera rotation.

    python -m wddq.play.scripts.measure_camera_scale

The play page shifts the last frame by the mouse movement the model has not rendered yet
(camera reprojection), so it needs pixels per degree. Rolls the model out with a constant
yaw or pitch per tick and measures the frame-to-frame shift by template matching.

Result (2026-12-05, four outdoor scenes): yaw 4.75 px per degree (4.5-5.25; one scene did not
respond), pitch 5.0. Positive yaw moves the picture left, positive pitch moves it up.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR
from wddq.play.engine import Engine
from wddq.pretrained import load_world_model

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
engine = Engine(model, steps=10, ae_steps=4, group=1)
engine.optimize(cast=True)

# Outdoor frames with distant scenery (episode, frame index); GUI screens and walls would not move.
starts = [("c10/00040", 4180), ("c10/00040", 2100), ("c10/03000", 2520), ("c08/00300", 5640)]
keys, click = np.zeros(18, dtype=bool), np.zeros(2, dtype=bool)
SEARCH = 56


def shift(a, b):
    """Where the centre of frame a went in frame b (dx, dy in pixels) and the match score.
    Generated frames differ in fine detail, so match a large blurred patch instead of phases."""
    ga = cv2.GaussianBlur(cv2.cvtColor(a[:288], cv2.COLOR_RGB2GRAY), (0, 0), 2)
    gb = cv2.GaussianBlur(cv2.cvtColor(b[:288], cv2.COLOR_RGB2GRAY), (0, 0), 2)
    patch = ga[SEARCH : 288 - SEARCH, 160:480]
    area = gb[:, 160 - SEARCH : 480 + SEARCH]
    res = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return x - SEARCH, y - SEARCH, score


for axis, name in ((1, "yaw"), (0, "pitch")):
    for deg in ((2.0, 4.0) if name == "yaw" else (2.0,)):
        estimates = []
        for episode, s in starts:
            start = read_frames(Path(DATA_DIR) / episode / "frames.mp4", start=s, stop=s + 1)[0]
            torch.manual_seed(0)
            engine.reset(start)
            mouse = np.zeros(2, dtype=np.float32)
            mouse[axis] = deg
            frames = []
            for _ in range(10):
                frames += engine.push(keys, click, mouse)
            # skip the first ticks (the response builds up); measure over 2 ticks to halve the rounding error
            pairs = [shift(a, b) for a, b in zip(frames[3:-2], frames[5:])]
            dx, dy = np.median([p[0] for p in pairs]) / 2, np.median([p[1] for p in pairs]) / 2
            score = float(np.mean([p[2] for p in pairs]))
            per_deg = abs(dx if name == "yaw" else dy) / deg
            estimates.append(per_deg)
            print(f"{name} {deg:+.0f} deg/tick from {episode}@{s}: x {dx:+.1f} px/tick, y {dy:+.1f} px/tick, "
                  f"match {score:.2f} -> {per_deg:.2f} px per degree", flush=True)
        print(f"== {name} {deg:+.0f} deg/tick: median {np.median(estimates):.2f} px per degree", flush=True)
print("reference: a 70 degree vertical field of view at 360 px gives 257 px focal length = 4.49 px per degree")

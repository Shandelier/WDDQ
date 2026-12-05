"""What happens when the picture is edited from outside ("ten apples appear") and the model plays on?

    python -m wddq.play.scripts.inject_test --images /cache/prompt_test

The folder holds original.png and edited versions of it (any other *.png). The model has no text
input, so a prompt is emulated by an image editor: the edited frame replaces what the model sees.
Two ways:

  start    the game starts from the edited frame (the memory is empty)
  inject   the game runs 1 s on the original frame, then the edited frame replaces the context
           (the memory still describes the scene without the new object)

After that the same moves for every run: stand, walk forward, turn away, turn back, stand.

Result (2026-12-05, one outdoor scene, one seed): ten apples painted on the grass turn into red
flowers within a second and stay through the walk and the look-away (fewer of them when injected
into a running game). A realistic armoured knight is already garbled by the autoencoder in the
first frame, becomes a pink blocky bush or a dark figure, and is gone after a second of walking.
The model pulls foreign content towards the nearest thing it knows from Minecraft.
"""

import argparse
import os
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from wddq.play.engine import KEYS, Engine, load_start_frame
from wddq.pretrained import load_world_model

p = argparse.ArgumentParser()
p.add_argument("--images", default="/cache/prompt_test")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
engine = Engine(model, steps=10, ae_steps=4, group=1)
engine.optimize(cast=True, fast_memory=True)

STILL = 20
PLAN = ([("still", set(), 0.0)] * 20 + [("walk", {"forward"}, 0.0)] * 20 + [("turn away", set(), -5.0)] * 12
        + [("turn back", set(), 5.0)] * 12 + [("still again", set(), 0.0)] * 16)
MARKS = {0: "first frame", 19: "stood 1 s", 39: "walked 1 s", 51: "turned 60 away", 63: "turned back", 79: "end"}
click = np.zeros(2, dtype=bool)


def act(held, yaw):
    return engine.push(np.array([k in held for k in KEYS]), click, np.array([0.0, yaw], dtype=np.float32))


@torch.no_grad()
def inject(frame):
    """Swap what the model sees for `frame`, at a chunk boundary; the temporal memory is left as it is."""
    assert engine.t % model.pt == 0
    obs = model.autoencoder.encode(torch.from_numpy(frame)[None, None].to(dev), shift=True)[:, 0]
    ctx = obs.unsqueeze(1).float()
    engine.context = ctx.lerp(torch.randn_like(ctx), engine.context_noise)
    _, engine.ae_state = model.autoencoder.decode_streaming(obs, solver_steps=engine.ae_steps, state=None)
    engine._noise_ae_context()
    engine._clear_chunk()


def red(frame):  # share of strongly red pixels above the hotbar and hearts, in percent
    f = frame[:300].astype(np.int16)
    return 100 * float(((f[..., 0] > 140) & (f[..., 1] < 80) & (f[..., 2] < 80)).mean())


def label(img, text):
    img = cv2.resize(img, (320, 180))
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 4)
    cv2.putText(img, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    return img


folder = Path(args.images)
original = load_start_frame(folder / "original.png")
edits = sorted(f for f in folder.glob("*.png") if f.name != "original.png")
runs = [("original", "start", original)] + [(f.stem, mode, load_start_frame(f)) for f in edits for mode in ("start", "inject")]
out_dir = Path(os.environ.get("WDDQ_OUT_DIR", "out")) / "prompt_test"
out_dir.mkdir(parents=True, exist_ok=True)
sheet = []
for name, mode, image in runs:
    torch.manual_seed(args.seed)
    engine.reset(original if mode == "inject" else image)
    frames = []
    if mode == "inject":
        for _ in range(STILL):
            act(set(), 0.0)
        inject(image)
    for _, held, yaw in PLAN:
        frames += act(held, yaw)
    with av.open(str(out_dir / f"{name}_{mode}.mp4"), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.options = {"crf": "16"}
        for f in [image] * 10 + frames:  # half a second of the input picture first
            container.mux(stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        container.mux(stream.encode())
    print(f"{name:10} {mode:6} | red pixels %: input {red(image):.2f} | "
          + " | ".join(f"{text} {red(frames[i]):.2f}" for i, text in MARKS.items()), flush=True)
    sheet.append(np.concatenate([label(image, f"{name} / {mode}: input")]
                                + [label(frames[i], text) for i, text in MARKS.items()], 1))
cv2.imwrite(str(out_dir / "sheet.jpg"), np.concatenate(sheet, 0)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
print("wrote", out_dir)

"""Record a short run together with what the networks computed on every tick, for an overlay
that shows how the model works.

    python -m wddq.play.scripts.record_internals --seconds 5 --config 1:4:4 --name preview

Runs the engine without compilation so that forward hooks see every network call, and saves to
$WDDQ_OUT_DIR/internals/<name>.npz:

  frames      [T, 360, 640, 3]         the generated picture
  keys, mouse [T, 18], [T, 2]          the input of each tick (mouse = pitch, yaw in degrees)
  pred        [G, 12, 20, 32]          the predictor's guess of the next latent (G = generations)
  write       [G, 28, 256]             per layer and token: size of the memory update, |k| * |u|
  forget      [G, 28, 256]             per layer and token: 1 - decay
  mem_norm    [C, 28, 256]             size of the memory after every committed chunk
  denoise     [G, steps + 1, 12, 20, 32]   the latent before each solver step, then the result
  decode      [T, ae_steps + 1, 90, 160, 3]  the picture before each decoder step, then the result
  gen_tick    [G]                      tick at which each generation ran

and for every tick in --detail-ticks (group 1 only), at 360 x 640:

  detail_decode   [K, ae_steps + 1, 360, 640, 3]  the picture before each decoder step, then the frame
  detail_denoise  [K, steps + 1, 360, 640, 3]     each denoising step of the latent, decoded to a picture
                                                  with the same start noise as the real frame (the last
                                                  one equals the frame)

Token order in write / forget / mem_norm: 16 action tokens, then 12 x 20 screen positions row by row.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR
from wddq.play.engine import KEYS, Engine
from wddq.pretrained import load_world_model

p = argparse.ArgumentParser()
p.add_argument("--seconds", type=float, default=5)
p.add_argument("--config", default="1:4:4", help="group:model_steps:decoder_steps")
p.add_argument("--scene", default="c10/00040@4180", help="episode@frame of the start picture")
p.add_argument("--moves", default="weave", choices=("weave", "run", "turn"),
               help="weave: run with gentle camera sweeps and short strafes; run: straight; turn: 60-degree turns")
p.add_argument("--detail-ticks", default="", help="ticks to save at full size, e.g. 100,160 (for a freeze frame)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--name", default="preview")
args = p.parse_args()
group, steps, ae_steps = map(int, args.config.split(":"))

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
ae = model.autoencoder
engine = Engine(model, steps=steps, ae_steps=ae_steps, group=group)
engine.optimize(cast=True, fast_memory=True)  # no compilation: hooks must see every call

calls = {"pred": [], "write": [], "forget": [], "denoise": [], "decode": [], "full": [], "noise": []}
detail = {int(x) for x in args.detail_ticks.split(",") if x}
assert not detail or group == 1, "detail ticks need group 1"
flags = {"detail": False, "muted": False}


def on_predictor(_mod, _args, _kwargs, out):
    preds, _, factors = out
    calls["pred"].append(preds[0, 0].float().cpu())
    write, forget = [], []
    for (decay, k, u), _conv in factors:
        write.append((k.float().norm(dim=-1) * u.float().norm(dim=-1)).mean(-1))
        forget.append((1 - decay.float()).mean((1, 2)))
    calls["write"].append(torch.stack(write).cpu())
    calls["forget"].append(torch.stack(forget).cpu())


def on_diffuser(_mod, _args, kwargs, out):
    x, t = kwargs["inputs_BtHWC"].float(), kwargs["t_Bt"].float()
    calls["denoise"].append(x[0, 0].cpu())
    if abs(t.item() - 1 / steps) < 1e-4:  # last step: add the result
        calls["denoise"].append((x - t.view(1, 1, 1, 1, 1) * out[0].float())[0, 0].cpu())


def small(x_BHWC):
    img = ae.unnormalize_frames(x_BHWC.float(), to_uint8=False).clamp(0, 1)
    return (F.interpolate(img.permute(0, 3, 1, 2), size=(90, 160), mode="area")[0].permute(1, 2, 0) * 255).byte().cpu()


def on_decoder(_mod, _args, kwargs, _out):
    if flags["muted"]:
        return
    x = ae.spatial_unpad(kwargs["inputs_BHWC"])
    calls["decode"].append(small(x))
    if flags["detail"]:
        if not calls["noise"]:
            calls["noise"].append(x.float().clone())
        calls["full"].append(ae.unnormalize_frames(x.float(), to_uint8=True)[0].cpu())


model.predictor.register_forward_hook(on_predictor, with_kwargs=True)
model.diffuser.register_forward_hook(on_diffuser, with_kwargs=True)
ae.decoder.register_forward_hook(on_decoder, with_kwargs=True)

episode, s = args.scene.split("@")
start = read_frames(Path(DATA_DIR) / episode / "frames.mp4", start=int(s), stop=int(s) + 1)[0]
n = int(args.seconds * 20) // 4 * 4


def action(t):
    held = {"forward", "sprint"} if t >= 10 else set()
    yaw = 0.0
    if args.moves == "turn":
        if t % 40 in (30, 31):
            held.add("jump")
        yaw = 3.0 if 40 <= t % 100 < 60 else -3.0 if 75 <= t % 100 < 90 else 0.0
    else:
        if t >= 10 and t % 30 in (20, 21):
            held.add("jump")
        if args.moves == "weave":
            c = t % 120  # sweeps cancel out, so the path stays roughly straight
            yaw = 1.0 if 30 <= c < 50 else -1.0 if 70 <= c < 90 else 0.0
            if 100 <= c < 106:
                held.add("left" if (t // 120) % 2 == 0 else "right")
    return np.array([k in held for k in KEYS]), np.array([0.0, yaw], dtype=np.float32)


torch.manual_seed(args.seed)
engine.reset(start)
for v in calls.values():
    v.clear()
out = {k: [] for k in ("frames", "keys", "mouse", "pred", "write", "forget", "mem_norm", "denoise", "decode", "gen_tick")}
extra = {"detail_ticks": [], "detail_decode": [], "detail_denoise": []}
click = np.zeros(2, dtype=bool)
for t in range(n):
    keys, mouse = action(t)
    flags["detail"] = t in detail
    before = dict(engine.ae_state)  # the decoder's view of the previous frame
    frames = engine.push(keys, click, mouse)
    if flags["detail"]:
        extra["detail_ticks"].append(t)
        extra["detail_decode"].append(torch.stack(calls["full"] + [torch.from_numpy(frames[0])]).numpy())
        flags["muted"] = True
        with torch.no_grad():
            shown = [ae.decode_streaming(model.normalize_outputs(x[None, None].to(dev))[:, 0], solver_steps=ae_steps,
                                         state=before, start_xt_BHWC=calls["noise"][0], unnormalize=True,
                                         to_uint8=True)[0][0].cpu() for x in calls["denoise"]]
        flags["muted"] = False
        extra["detail_denoise"].append(torch.stack(shown).numpy())
        print(f"detail tick {t}: last denoise picture differs from the frame by "
              f"{(shown[-1].float() - torch.from_numpy(frames[0]).float()).abs().mean():.2f} of 255", flush=True)
    out["keys"].append(keys)
    out["mouse"].append(mouse)
    if frames:
        out["gen_tick"].append(t)
        for k in ("pred", "write", "forget"):
            out[k].append(calls[k][0].numpy())
        assert len(calls["denoise"]) == steps + 1 and len(calls["decode"]) == ae_steps * len(frames), \
            (len(calls["denoise"]), len(calls["decode"]))
        out["denoise"].append(torch.stack(calls["denoise"]).numpy())
        for i, frame in enumerate(frames):
            tiles = calls["decode"][i * ae_steps : (i + 1) * ae_steps]
            final = torch.from_numpy(frame).to(dev).float().permute(2, 0, 1)[None]
            final = F.interpolate(final, size=(90, 160), mode="area")[0].permute(1, 2, 0).byte().cpu()
            out["decode"].append(torch.stack(tiles + [final]).numpy())
            out["frames"].append(frame)
        for v in calls.values():
            v.clear()
    if engine.t % model.pt == 0:  # a chunk was just committed to the memory
        out["mem_norm"].append(torch.stack([layer.step_memory.flatten(1).norm(dim=1) for layer in engine.gdn_layers]).cpu().numpy())

path = Path(os.environ.get("WDDQ_OUT_DIR", "out")) / "internals"
path.mkdir(parents=True, exist_ok=True)
arrays = {k: np.stack(v) for k, v in out.items()}
if detail:
    arrays.update({k: np.stack(v) for k, v in extra.items()})
for k in ("pred", "denoise", "write", "forget", "mem_norm"):
    arrays[k] = arrays[k].astype(np.float16)
np.savez_compressed(path / f"{args.name}.npz", key_names=np.array(KEYS), config=np.array([group, steps, ae_steps]),
                    start=start, **arrays)
import cv2

strip = np.concatenate([cv2.resize(f, (160, 90)) for f in arrays["frames"][:: max(1, n // 8)][:8]], 1)
cv2.imwrite(str(path / f"{args.name}_strip.jpg"), strip[..., ::-1])
print({k: v.shape for k, v in arrays.items()}, flush=True)
print("wrote", path / f"{args.name}.npz", flush=True)

"""Quality and speed of rollout configs, replaying real gameplay actions.

    python -m wddq.play.scripts.eval_quality --configs 1:10:4,4:10:4,4:4:2 --segments 6 --frames 32 --tag base

A config is group:model_steps:decoder_steps. Each segment starts from a real frame and
replays the recorded actions; generated frames are scored against the real next frames
(PSNR, LPIPS). Rollouts are stochastic, so only compare averages over segments.
"""

import argparse
import glob
import json
import os
import random
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch

from wddq.dataset.action_tokenizer import ActionTokenizer
from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR
from wddq.play.engine import Engine
from wddq.pretrained import load_world_model

p = argparse.ArgumentParser()
p.add_argument("--configs", default="1:10:4,4:10:4,4:4:2,4:4:1,4:2:1")
p.add_argument("--segments", type=int, default=6)
p.add_argument("--frames", type=int, default=32)
p.add_argument("--data", default=str(DATA_DIR), help="episodes from download_eval_episodes")
p.add_argument("--out-dir", default=os.environ.get("WDDQ_OUT_DIR", "out"))
p.add_argument("--opt", default="", help="comma list: cast, compile=<mode>")
p.add_argument("--tag", default="run")
p.add_argument("--video", type=int, default=1, help="write a comparison video of segment 0")
args = p.parse_args()

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
engine = Engine(model)
opts = dict(o.split("=") if "=" in o else (o, True) for o in args.opt.split(",") if o)
engine.optimize(cast=bool(opts.get("cast")), compile_mode=opts.get("compile"),
                fast_memory=bool(opts.get("fast")), pred_mode=opts.get("pred"))
engine.profile = True
loss_fn = lpips.LPIPS(net="alex", verbose=False).to(dev)
tok = ActionTokenizer()

# ---- pick active segments -----------------------------------------------------
episodes = sorted(Path(f).parent for f in glob.glob(f"{args.data}/*/*/frames.mp4") if Path(f).stat().st_size > 1_000_000)
assert episodes, f"no episodes under {args.data}"
rng = random.Random(0)
segments = []
while len(segments) < args.segments:
    ep = episodes[len(segments) % len(episodes)]
    acts = [json.loads(line) for line in open(ep / "actions.jsonl")]
    for _ in range(50):
        s = rng.randrange(200, len(acts) - args.frames - 2)
        win = acts[s : s + args.frames]
        active = sum(1 for a in win if a.get("forward") or any(a.get("camera", [0, 0]))) / len(win)
        if active >= 0.6:
            break
    gt = read_frames(ep / "frames.mp4", start=s, stop=s + args.frames + 1)
    enc = [tok.encode(a) for a in win]
    segments.append((f"{ep.parent.name}/{ep.name}@{s}", gt, enc))
print("segments:", [s[0] for s in segments], flush=True)


def psnr(a, b):
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
    return 10 * np.log10(255.0**2 / np.maximum(mse, 1e-6))


@torch.no_grad()
def lp(a, b):
    ta = torch.from_numpy(a).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
    tb = torch.from_numpy(b).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
    return loss_fn(ta, tb).flatten().cpu().numpy()


results, videos = [], {}
for cfg in args.configs.split(","):
    group, steps, ae_steps = map(int, cfg.split(":"))
    engine.group, engine.steps, engine.ae_steps = group, steps, ae_steps
    ps, ls, ls_shift = [], [], []
    for si, (name, gt, enc) in enumerate(segments):
        torch.manual_seed(si)
        if si == 1:  # segment 0 is warm-up for timing (compilation, caches)
            engine.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}
        engine.reset(gt[0])
        out = []
        for a in enc:
            out += engine.push(*a)
        out = np.stack(out)
        ps.append(psnr(out, gt[1:]))
        ls.append(lp(out, gt[1:]))
        ls_shift.append(lp(out, gt[:-1]).mean())
        if si == 0:
            videos[cfg] = out
    tm, n = engine.timing, max(engine.timing["frames"], 1)
    ps, ls = np.stack(ps), np.stack(ls)
    h = args.frames // 2
    row = dict(
        cfg=cfg, psnr=float(ps.mean()), lpips=float(ls.mean()),
        lpips_first=float(ls[:, :h].mean()), lpips_second=float(ls[:, h:].mean()),
        lpips_if_shifted=float(np.mean(ls_shift)),
        ms_frame=1e3 * (tm["pred"] + tm["diff"] + tm["ae"]) / n,
        ms_pred=1e3 * tm["pred"] / n, ms_diff=1e3 * tm["diff"] / n, ms_ae=1e3 * tm["ae"] / n,
    )
    row["fps"] = 1e3 / row["ms_frame"]
    results.append(row)
    print(
        f"{cfg:>9} | PSNR {row['psnr']:.2f} | LPIPS {row['lpips']:.3f} (1st half {row['lpips_first']:.3f}, "
        f"2nd {row['lpips_second']:.3f}; shifted {row['lpips_if_shifted']:.3f}) | {row['ms_frame']:.0f} ms/frame = "
        f"{row['fps']:.1f} fps (pred {row['ms_pred']:.0f} diff {row['ms_diff']:.0f} ae {row['ms_ae']:.0f})",
        flush=True,
    )

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
meta = dict(gpu=torch.cuda.get_device_name(0), opt=args.opt, segments=args.segments, frames=args.frames,
            vram_gb=torch.cuda.max_memory_allocated() / 2**30, results=results)
(out_dir / f"quality_{args.tag}.json").write_text(json.dumps(meta, indent=1))
print("peak VRAM GB", round(meta["vram_gb"], 2))

if args.video:
    import av

    tiles = [("real", segments[0][1][1:])] + list(videos.items())
    cols = 3 if len(tiles) > 4 else 2
    rows = -(-len(tiles) // cols)
    with av.open(str(out_dir / f"compare_{args.tag}.mp4"), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 480 * cols, 270 * rows, "yuv420p"
        stream.options = {"crf": "20"}
        for t in range(args.frames):
            canvas = np.zeros((270 * rows, 480 * cols, 3), np.uint8)
            for i, (label, frames) in enumerate(tiles):
                im = cv2.resize(frames[t], (480, 270), interpolation=cv2.INTER_AREA)
                cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                r, c = divmod(i, cols)
                canvas[r * 270 : (r + 1) * 270, c * 480 : (c + 1) * 480] = im
            for _ in range(3):  # slow playback 3x so differences are visible
                container.mux(stream.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")))
        container.mux(stream.encode())
    print("wrote", out_dir / f"compare_{args.tag}.mp4")

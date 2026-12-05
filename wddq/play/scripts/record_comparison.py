"""Record the same run with the reference loop and with the speed-ups.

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

from wddq.dataset.action_tokenizer import ActionTokenizer
from wddq.paths import DATA_DIR
from wddq.play.engine import KEYS, Engine, load_start_frame
from wddq.pretrained import load_world_model

p = argparse.ArgumentParser()
p.add_argument("--seconds", type=float, default=20)
p.add_argument("--old", default="1:10:4", help="group:model_steps:decoder_steps of the reference loop")
p.add_argument("--new", default="2:4:2")
p.add_argument("--frame", default="", help="start image, then hold forward + sprint; default: replay a recorded outdoor run")
p.add_argument("--picks", default="0", help="recorded runs to replay, e.g. 0,1,2 (see candidates.jpg)")
p.add_argument("--hold", default="", help="instead of replaying the player, hold forward + sprint and tap jump "
               "every N ticks; comma list of N, 0 = never jump")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
out_dir = Path(os.environ.get("WDDQ_OUT_DIR", "out")) / "comparison"
out_dir.mkdir(parents=True, exist_ok=True)


def run_candidates(n_ticks, n=8):
    """Moments where the recorded player keeps running forward for the whole clip, outdoors."""
    cands = []
    for video in sorted(glob.glob(f"{DATA_DIR}/*/*/frames.mp4")):
        if Path(video).stat().st_size < 1_000_000:
            continue
        acts = [json.loads(line) for line in open(Path(video).parent / "actions.jsonl")]
        busy = np.array([bool(a.get("inventory") or a.get("ESC")) for a in acts], dtype=np.float32)
        fwd = np.array([bool(a.get("forward")) for a in acts], dtype=np.float32) - 10 * busy
        csum = np.concatenate([[0], np.cumsum(fwd)])
        starts = np.arange(200, len(acts) - n_ticks - 2, 20)
        if not len(starts):
            continue
        frac = (csum[starts + n_ticks] - csum[starts]) / n_ticks
        picked = {}
        for j in np.argsort(-frac):  # best windows, at least 300 ticks apart
            if all(abs(int(starts[j]) - q) > 300 for q in picked):
                picked[int(starts[j])] = float(frac[j])
            if len(picked) == 6:
                break
        with av.open(video) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i > max(picked):
                    break
                if i not in picked:
                    continue
                img = frame.to_ndarray(format="rgb24")
                top, bottom = img[:140].astype(np.int16), img[180:300]
                r, g, b = top[..., 0], top[..., 1], top[..., 2]
                sky = float(((b > 140) & (b > r + 15) & (b >= g - 5)).mean())
                if sky > 0.15 and bottom.mean() > 60:
                    cands.append((picked[i], sky, video, i, img, acts[i : i + n_ticks]))
    cands.sort(key=lambda c: -c[0])
    return cands[:n]


n_new = math.ceil(args.seconds * 20)
tok = ActionTokenizer()
forward = np.array([k in ("forward", "sprint") for k in KEYS])
if args.frame:
    runs = [("custom", load_start_frame(Path(args.frame)),
             [(forward, np.zeros(2, dtype=bool), np.zeros(2, dtype=np.float32))] * n_new)]
else:
    cands = run_candidates(n_new)
    assert cands, "no outdoor running segment found"
    tiles = [cv2.resize(c[4], (320, 180)) for c in cands] + [np.zeros((180, 320, 3), np.uint8)] * (8 - len(cands))
    for i in range(len(cands)):
        cv2.putText(tiles[i], str(i), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    sheet = np.concatenate([np.concatenate(tiles[:4], 1), np.concatenate(tiles[4:8], 1)], 0)
    cv2.imwrite(str(out_dir / "candidates.jpg"), sheet[..., ::-1])
    for i, c in enumerate(cands):
        print(f"candidate {i}: forward {c[0]:.2f} sky {c[1]:.2f} {c[2]} @ {c[3]}", flush=True)
    # replay what the player did from that frame on
    runs = []
    for i in (i for i in map(int, args.picks.split(",")) if i < len(cands)):
        if not args.hold:
            runs.append((f"pick{i}", cands[i][4], [tok.encode(a) for a in cands[i][5]]))
        for every in map(int, args.hold.split(",")) if args.hold else ():
            held = [{"forward", "sprint"} | ({"jump"} if every and t % every < 2 else set()) for t in range(n_new)]
            runs.append((f"pick{i}_hold{every}", cands[i][4],
                         [(np.array([k in h for k in KEYS]), np.zeros(2, dtype=bool), np.zeros(2, dtype=np.float32))
                          for h in held]))

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
engine = Engine(model)


def record(start, actions, cfg, n_frames, warmup):
    engine.group, engine.steps, engine.ae_steps = map(int, cfg.split(":"))
    engine.reset(start)
    for a in actions[:warmup]:
        engine.push(*a)
    torch.manual_seed(args.seed)
    engine.reset(start)
    frames = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for a in actions:
        frames += engine.push(*a)  # frames arrive on the CPU, so this is the delivered rate
        if len(frames) >= n_frames:
            break
    fps = len(frames) / (time.perf_counter() - t0)
    print(f"{cfg}: {fps:.2f} fps over {len(frames)} frames, peak VRAM "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
    return frames, fps


def write(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
        stream.options = {"crf": "10", "preset": "slow"}
        for f in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        container.mux(stream.encode())


# Reference loop first: optimize() changes the model in place.
old = {}
for name, start, actions in runs:
    frames, old[name] = record(start, actions, args.old, math.ceil(args.seconds * 4.5), warmup=4)
    write(out_dir / name / "old.mp4", frames)
    cv2.imwrite(str(out_dir / name / "start.jpg"), start[..., ::-1])
old_vram = torch.cuda.max_memory_allocated() / 2**30

engine.encoder_state = None
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
engine.optimize(cast=True, compile_mode="reduce-overhead", fast_memory=True, pred_mode="reduce-overhead")
for name, start, actions in runs:
    frames, new_fps = record(start, actions, args.new, n_new, warmup=24)
    write(out_dir / name / "new.mp4", frames)
    meta = dict(gpu=torch.cuda.get_device_name(0), old=args.old, new=args.new, old_fps=old[name], new_fps=new_fps,
                old_vram_gb=old_vram, new_vram_gb=torch.cuda.max_memory_allocated() / 2**30, seconds=args.seconds)
    (out_dir / name / "meta.json").write_text(json.dumps(meta, indent=1))
    print(name, json.dumps(meta), flush=True)

"""Save a few 640x360 Minecraft start frames from the public VPT contractor recordings.

    python -m wddq.play.scripts.fetch_start_frames --out start_frames --clips 3

Downloads a few short gameplay clips (the same public dataset the model was trained on)
and keeps one frame from several moments of each.
"""

import argparse
from pathlib import Path

import cv2
import requests

INDEX = "https://openaipublic.blob.core.windows.net/minecraft-rl/snapshots/all_10xx_Jun_29.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("start_frames"))
    parser.add_argument("--clips", type=int, default=3)
    parser.add_argument("--first", type=int, default=200, help="index of the first clip to use")
    parser.add_argument("--stride", type=int, default=977, help="gap between chosen clips")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    index = requests.get(INDEX, timeout=(5, 60)).json()
    base = index["basedir"].rstrip("/")
    tmp = args.out / "_clip.mp4"
    for n in range(args.clips):
        rel = index["relpaths"][(args.first + n * args.stride) % len(index["relpaths"])]
        print("downloading", rel)
        with requests.get(f"{base}/{rel}", stream=True, timeout=(5, 120)) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        vc = cv2.VideoCapture(str(tmp))
        total = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))
        for j, frac in enumerate((0.15, 0.5, 0.85)):
            vc.set(cv2.CAP_PROP_POS_FRAMES, int(total * frac))
            ok, frame = vc.read()
            if not ok:
                continue
            frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            name = args.out / f"clip{n}_{j}.png"
            cv2.imwrite(str(name), frame)
            print("  saved", name)
        vc.release()
    tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

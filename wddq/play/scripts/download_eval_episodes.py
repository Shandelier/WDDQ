"""Download a few VPT episodes (640x360 frames.mp4 + actions.jsonl) for eval_quality.

    python -m wddq.play.scripts.download_eval_episodes
"""

import argparse
from pathlib import Path

from wddq.dataset.contractor_utils import ContractorDownloader
from wddq.paths import DATA_DIR

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=str(DATA_DIR))
parser.add_argument("--episodes", default="c10:40,c10:1700,c10:3000,c08:300,c08:1200,c08:2500",
                    help="version:index pairs into the contractor index")
args = parser.parse_args()

by_version = {}
for item in args.episodes.split(","):
    version, idx = item.split(":")
    by_version.setdefault(version, []).append(int(idx))

for version, idxs in by_version.items():
    dl = ContractorDownloader(Path(args.out), version=version, null_action_exclude_threshold=3)
    for idx in idxs:
        if idx >= len(dl):
            print("no such index", version, idx)
            continue
        ep = dl.episode(idx)
        frames = ep.filepaths["frames"]
        if ep.is_complete() and frames.stat().st_size > 1_000_000:
            print("have", ep.dirpath)
            continue
        if ep.dirpath.exists():
            ep.remove_all()
        ep = dl.download(idx)
        if not ep.download_successful():
            print("FAILED", version, idx)
            ep.remove_all()
            continue
        ep.postprocess()
        ep.rewrite_frames()
        ep.cleanup()
        print("ok", ep.dirpath, f"frames.mp4 {frames.stat().st_size / 1e6:.1f} MB")

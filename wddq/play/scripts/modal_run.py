"""Run a wddq module from this checkout on a Modal GPU.

    modal run wddq/play/scripts/modal_run.py --module wddq.play.scripts.eval_quality --args "--configs 1:10:4,4:4:2"

Weights (HF cache), episodes and outputs live on the Volume `wddq-cache` under /cache.
Fetch outputs with: modal volume get wddq-cache out/<file> .
"""

import shlex
import subprocess
from pathlib import Path

import modal

# Modal re-imports this file inside the container as /root/modal_run.py, where the
# checkout is already mounted at /opt/WDDQ.
_here = Path(__file__).resolve()
REPO = _here.parents[3] if len(_here.parents) > 3 else Path("/opt/WDDQ")
app = modal.App("wddq-play")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.13.0", "torchvision", index_url="https://download.pytorch.org/whl/cu129")
    .pip_install(
        "av", "einops", "flash-linear-attention", "huggingface_hub", "lpips", "numpy",
        "opencv-python-headless", "Pillow", "pydantic", "requests", "safetensors", "tqdm",
        "wandb[media]", "aiohttp",
    )
    .env({
        "HF_HOME": "/cache/hf",
        "WDDQ_DATA_DIR": "/cache/data",
        "WDDQ_OUT_DIR": "/cache/out",
        "PYTHONPATH": "/opt/WDDQ",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_dir(str(REPO), "/opt/WDDQ", ignore=[".git", "**/__pycache__", "data", "runs", "out", "*.mp4"])
)

vol = modal.Volume.from_name("wddq-cache", create_if_missing=True)


@app.function(gpu="A10", image=image, volumes={"/cache": vol}, timeout=3 * 3600, cpu=4, memory=24 * 1024)
def run(module: str, args: str = ""):
    import os

    os.makedirs("/cache/out", exist_ok=True)
    proc = subprocess.run(["python", "-m", module, *shlex.split(args)], cwd="/opt/WDDQ")
    vol.commit()
    return proc.returncode


@app.local_entrypoint()
def main(module: str, args: str = "", gpu: str = ""):
    fn = run.with_options(gpu=gpu) if gpu else run
    print("exit code", fn.remote(module, args))

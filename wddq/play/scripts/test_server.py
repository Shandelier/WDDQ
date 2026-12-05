"""End-to-end test of wddq.play.server without a browser: a websocket client holds W and
turns the mouse, and we measure the frame rate and pacing the browser would see."""

import asyncio
import glob
import json
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
import cv2
import numpy as np

from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR

d = Path("/tmp/start_frames")
d.mkdir(exist_ok=True)
ep = sorted(Path(f).parent for f in glob.glob(f"{DATA_DIR}/*/*/frames.mp4") if Path(f).stat().st_size > 1e6)[0]
for i, s in enumerate((1000, 3000)):
    cv2.imwrite(str(d / f"{i}.png"), read_frames(ep / "frames.mp4", start=s, stop=s + 1)[0][..., ::-1])


async def wait_status(ws, pred, timeout):
    t_end = time.time() + timeout
    while time.time() < t_end:
        msg = await ws.receive(timeout=timeout)
        if msg.type == aiohttp.WSMsgType.TEXT:
            m = json.loads(msg.data)
            if m.get("state", "").startswith("error"):
                raise RuntimeError(m["state"])
            if pred(m):
                return m
        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
            raise RuntimeError("socket closed")
    raise TimeoutError


async def main():
    proc = subprocess.Popen([sys.executable, "-m", "wddq.play.server", "--frames-dir", str(d), "--port", "8765"])
    try:
        async with aiohttp.ClientSession() as session:
            for _ in range(120):
                try:
                    ws = await session.ws_connect("http://127.0.0.1:8765/ws")
                    break
                except aiohttp.ClientError:
                    await asyncio.sleep(1)
            t0 = time.time()
            await wait_status(ws, lambda m: m.get("state") == "ready", 1500)
            print(f"server ready after {time.time() - t0:.0f}s", flush=True)
            configs = ((1, 4, 1), (2, 4, 2), (4, 4, 2), (4, 10, 2), (1, 10, 4))
            for group, steps, ae in configs[1:2] if "--quick" in sys.argv else configs:
                await ws.send_json({"cfg": {"group": group, "steps": steps, "ae_steps": ae}})
                await wait_status(ws, lambda m: m.get("state") == "ready" and m.get("group") == group, 60)

                async def hold():
                    while True:
                        await ws.send_json({"k": ["forward"], "b": [0, 0], "dx": 4, "dy": 0, "play": True})
                        await asyncio.sleep(0.016)

                task = asyncio.create_task(hold())
                times, status, t_end = [], {}, time.time() + 9
                while time.time() < t_end:
                    msg = await ws.receive(timeout=20)
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        times.append(time.time())
                    elif msg.type == aiohttp.WSMsgType.TEXT:
                        status = json.loads(msg.data)
                task.cancel()
                await ws.send_json({"k": [], "b": [0, 0], "play": False})
                await asyncio.sleep(0.6)
                t = np.array([x for x in times if x > t_end - 6])
                gaps = np.diff(t) * 1e3
                print(f"group {group} steps {steps}+{ae}: {len(t) / 6:.1f} fps delivered | gap ms median {np.median(gaps):.0f} "
                      f"p95 {np.percentile(gaps, 95):.0f} max {gaps.max():.0f} | server says {status.get('ms')} ms/frame "
                      f"(memory {status.get('ms_pred')} model {status.get('ms_diff')} decoder {status.get('ms_ae')}) "
                      f"vram {status.get('vram_gb')} GB", flush=True)
            # Stop the server while a client is still connected: it must exit and free the GPU.
            proc.terminate()
            t0 = time.time()
            try:
                await asyncio.to_thread(proc.wait, 30)
                print(f"server exited {time.time() - t0:.1f}s after SIGTERM (code {proc.returncode})", flush=True)
            except subprocess.TimeoutExpired:
                print("FAILED: server still running 30s after SIGTERM", flush=True)
                raise SystemExit(1)
    finally:
        if proc.poll() is None:
            proc.kill()


asyncio.run(main())

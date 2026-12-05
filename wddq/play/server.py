"""Play the WDDQ Minecraft world model live in a browser.

    python -m wddq.play.server --frames-dir start_frames --port 8765

Open http://localhost:8765, click the picture to capture the mouse, play.
Generation runs in wddq/play/engine.py (compiled networks, see optimize()). Three threads:
a sampler turns keyboard/mouse state into one action per 1/20 s tick, the model thread
turns actions into frames, and a sender paces frames out to the browser.
"""

import os

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.expanduser("~/.cache/wddq-inductor"))

import argparse
import asyncio
import json
import queue
import struct
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from aiohttp import WSMsgType, web

from wddq.play.engine import CAMERA_SCALER, KEYS, Engine, load_start_frame
from wddq.pretrained import HF_REPO, load_world_model

TICK = 0.05  # the model's clock: 20 frames per second of game time


class Game:
    def __init__(self, args):
        self.args = args
        self.frame_paths = sorted(
            p
            for p in Path(args.frames_dir).iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        )
        if not self.frame_paths:
            raise SystemExit(f"no start images in {args.frames_dir}")
        self.lock = threading.Lock()
        self.held = set()  # keys held right now
        self.latched = set()  # keys pressed at any point since the last tick
        self.buttons = [False, False]
        self.buttons_latched = [False, False]
        self.dx = 0.0
        self.dy = 0.0
        self.playing = False
        self.sens = 0.5
        self.consumed = [0.0, 0.0]  # raw mouse pixels already turned into actions (x, y)
        self.max_deg = 10.0
        self.pending_reset = 0  # index of start frame to load, or None
        self.pending_cfg = {"group": args.group, "steps": args.steps, "ae_steps": args.ae_steps}
        self.group = args.group
        self.actions = queue.Queue()
        self.frames = queue.Queue()
        self.epoch = 0  # bumped on reset so stale actions/frames are dropped
        self.frame_period = TICK
        self.clients = set()
        self.loop = None
        self.status = {"state": "loading model"}
        self.sent_times = []

    # ---- asyncio thread --------------------------------------------------------
    def on_input(self, msg: dict):
        with self.lock:
            if "k" in msg:
                self.held = {k for k in msg["k"] if k in KEYS}
                self.latched |= self.held
            if "b" in msg:
                self.buttons = [bool(msg["b"][0]), bool(msg["b"][1])]
                for i in range(2):
                    self.buttons_latched[i] |= self.buttons[i]
            self.dx += float(msg.get("dx", 0.0))
            self.dy += float(msg.get("dy", 0.0))
            if "play" in msg:
                self.playing = bool(msg["play"])
            if "reset" in msg:
                self.pending_reset = int(msg["reset"]) % len(self.frame_paths)
            if "cfg" in msg:
                self.pending_cfg.update(msg["cfg"])

    def _broadcast(self, payload):
        for ws, q in list(self.clients):
            if q.full():
                q.get_nowait()  # drop the oldest frame, keep latency low
            q.put_nowait(payload)

    def send(self, payload):
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._broadcast, payload)

    def send_frame(self, frame_HWC: np.ndarray, tag=None):
        """A frame goes out as 16 bytes (two float64: the mouse movement in pixels that this
        frame already reflects) followed by the JPEG. The page shifts the picture by whatever
        the player has moved since (camera reprojection)."""
        ok, jpg = cv2.imencode(".jpg", frame_HWC[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            self.send(struct.pack("<2d", *(tag or tuple(self.consumed))) + jpg.tobytes())

    def set_status(self, **status):
        self.status = status
        self.send(json.dumps(status))

    # ---- sampler thread: input state -> one action per tick ---------------------
    def _take_action(self):
        with self.lock:
            pressed = self.latched | self.held
            self.latched = set(self.held)
            buttons = [a or b for a, b in zip(self.buttons, self.buttons_latched)]
            self.buttons_latched = list(self.buttons)
            dx, dy, self.dx, self.dy = self.dx, self.dy, 0.0, 0.0
            self.consumed[0] += dx
            self.consumed[1] += dy
            tag = tuple(self.consumed)
            sens, max_deg = self.sens, self.max_deg
        keybd = np.array([k in pressed for k in KEYS], dtype=bool)
        click = np.array(buttons, dtype=bool)
        # training data: camera = [dy, dx] * CAMERA_SCALER (pitch, yaw in degrees per frame)
        cam = np.array([dy, dx], dtype=np.float32) * CAMERA_SCALER * sens
        return keybd, click, np.clip(cam, -max_deg, max_deg), tag

    def run_sampler(self):
        last = 0.0
        while True:
            now = time.perf_counter()
            # Never queue more than one group ahead: if the GPU falls behind, time slows
            # down instead of input lag growing.
            if self.playing and self.clients and now - last >= TICK and self.actions.qsize() < self.group:
                self.actions.put((self.epoch, self._take_action()))
                last = now
            else:
                time.sleep(0.002)

    # ---- sender thread: pace frames out -----------------------------------------
    def run_sender(self):
        next_t = 0.0
        while True:
            epoch, frame, tag = self.frames.get()
            if epoch != self.epoch:
                continue
            now = time.perf_counter()
            if next_t > now:
                time.sleep(next_t - now)
            self.send_frame(frame, tag)
            now = time.perf_counter()
            next_t = max(next_t, now - self.frame_period) + self.frame_period
            self.sent_times = [t for t in self.sent_times if now - t < 2.0] + [now]

    # ---- model thread -------------------------------------------------------------
    def run_model(self):
        try:
            self._run_model()
        except Exception as e:  # show the failure in the browser instead of dying silently
            self.set_status(state=f"error: {type(e).__name__}: {e}")
            raise

    def _run_model(self):
        args = self.args
        device = torch.device("cuda")
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        model = load_world_model(args.weights, device=device)
        model.precompute_caches(device=device, dtype=torch.bfloat16)
        engine = Engine(model)
        if not args.stock:
            self.set_status(state="compiling networks (first start takes a few minutes)")
            engine.optimize(cast=True, compile_mode="reduce-overhead", fast_memory=True,
                            pred_mode="reduce-overhead")
            engine.reset(load_start_frame(self.frame_paths[0]))
            zero = (np.zeros(18, bool), np.zeros(2, bool), np.zeros(2, np.float32))
            for _ in range(12):  # compiles every graph, including the chunk-end memory update
                engine.push(*zero)
        engine.profile = True
        last_done, start_name, tags = time.perf_counter(), "", []

        while True:
            with self.lock:
                reset, self.pending_reset = self.pending_reset, None
                cfg, self.pending_cfg = self.pending_cfg, {}
            if "steps" in cfg:
                engine.steps = max(1, min(50, int(cfg["steps"])))
            if "ae_steps" in cfg:
                engine.ae_steps = max(1, min(20, int(cfg["ae_steps"])))
            if "sens" in cfg:
                self.sens = float(cfg["sens"])
            if "group" in cfg and int(cfg["group"]) in (1, 2, 4) and reset is None:
                reset = self.frame_paths.index(Path(start_name)) if start_name else 0
                cfg["_group_reset"] = True  # the group can only change between chunks
            if reset is not None:
                self.epoch += 1
                if "group" in cfg and int(cfg["group"]) in (1, 2, 4):
                    engine.group = self.group = int(cfg["group"])
                frame = load_start_frame(self.frame_paths[reset])
                start_name = str(self.frame_paths[reset])
                engine.reset(frame)
                tags.clear()
                engine.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}
                self.frame_period = TICK
                self.send_frame(frame)
                self.set_status(state="ready", start=self.frame_paths[reset].name, group=engine.group,
                                steps=engine.steps, ae_steps=engine.ae_steps)

            try:
                epoch, action = self.actions.get(timeout=0.05)
            except queue.Empty:
                last_done = time.perf_counter()
                continue
            if epoch != self.epoch:
                continue
            frames = engine.push(*action[:3])
            tags.append(action[3])
            if not frames:
                continue
            now = time.perf_counter()
            period = min(max((now - last_done) / len(frames), TICK), 1.0)
            self.frame_period = 0.8 * self.frame_period + 0.2 * period
            last_done = now
            for f, tag in zip(frames, tags[-len(frames):]):
                self.frames.put((self.epoch, f, tag))
            tags.clear()
            tm = engine.timing
            if tm["frames"] >= 12:
                n = tm["frames"]
                self.set_status(
                    state="playing",
                    frame=engine.t,
                    fps=round(max(len(self.sent_times) - 1, 0) / 2.0, 1),
                    ms=round(1e3 * (tm["pred"] + tm["diff"] + tm["ae"]) / n, 1),
                    ms_pred=round(1e3 * tm["pred"] / n, 1),
                    ms_diff=round(1e3 * tm["diff"] / n, 1),
                    ms_ae=round(1e3 * tm["ae"] / n, 1),
                    vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    group=engine.group, steps=engine.steps, ae_steps=engine.ae_steps,
                )
                engine.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}


async def ws_handler(request):
    game: Game = request.app["game"]
    ws = web.WebSocketResponse(max_msg_size=1 << 20)
    await ws.prepare(request)
    q = asyncio.Queue(maxsize=3)
    client = (ws, q)
    game.clients.add(client)
    await ws.send_str(json.dumps({"frames": [p.name for p in game.frame_paths], **game.status}))

    async def pump():
        while True:
            payload = await q.get()
            if isinstance(payload, bytes):
                await ws.send_bytes(payload)
            else:
                await ws.send_str(payload)

    pump_task = asyncio.create_task(pump())
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                game.on_input(json.loads(msg.data))
    finally:
        pump_task.cancel()
        game.clients.discard(client)
        if not game.clients:
            game.on_input({"play": False, "k": [], "b": [0, 0]})
    return ws


async def index(request):
    return web.Response(text=PAGE, content_type="text/html")


PAGE = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>WDDQ play</title>
<style>
  body{margin:0;background:#111;color:#ddd;font:14px/1.4 system-ui,sans-serif;display:flex;flex-direction:column;align-items:center}
  #wrap{position:relative;margin-top:12px}
  canvas{width:min(96vw,1280px);aspect-ratio:16/9;background:#000;display:block;cursor:pointer}
  #hint{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:22px;background:#0008;pointer-events:none;text-align:center}
  #bar{display:flex;gap:18px;flex-wrap:wrap;align-items:center;padding:10px;max-width:1280px}
  #stat{font:600 18px ui-monospace,monospace;color:#8f8;min-width:420px}
  label{display:flex;gap:6px;align-items:center}
  small{color:#888;max-width:1280px;padding:0 10px 14px}
  button,select{font:inherit}
</style></head><body>
<div id="wrap"><canvas id="c" width="640" height="360"></canvas><div id="hint">connecting…</div></div>
<div id="bar">
  <span id="stat">–</span>
  <label>start <select id="start"></select></label>
  <button id="reset">Reset (R)</button>
  <label>reaction <select id="group">
    <option value="1">every frame (lowest lag)</option>
    <option value="2">every 2 frames</option>
    <option value="4">every 4 frames (fastest)</option></select></label>
  <label>model steps <input id="steps" type="range" min="2" max="12" value="4"><b id="stepsv">4</b></label>
  <label>decoder steps <input id="ae" type="range" min="1" max="4" value="2"><b id="aev">2</b></label>
  <label>mouse <input id="sens" type="range" min="0.1" max="2" step="0.1" value="0.5"><b id="sensv">0.5</b></label>
  <label><input id="warp" type="checkbox" checked> smooth camera</label>
</div>
<small>Click the picture to play, Esc to release the mouse (generation pauses). WASD move · Space jump · Shift sprint · C sneak · E inventory · 1–9 hotbar · left click attack · right click use · R reset. "Smooth camera" shifts the last picture by the mouse movement the model has not drawn yet, at the display refresh rate.
The game runs at 20 ticks per second; below 20 fps it slows down. "Reaction" trades input lag for speed: the model generates frames in chunks of four, and regenerating the chunk less often is cheaper. Changing it restarts the scene.</small>
<script>
const KEYMAP={KeyW:'forward',KeyS:'back',KeyA:'left',KeyD:'right',Space:'jump',ShiftLeft:'sprint',KeyC:'sneak',KeyE:'inventory',KeyQ:'ESC'};
for(let i=1;i<=9;i++)KEYMAP['Digit'+i]='hotbar.'+i;
const $=id=>document.getElementById(id);
const c=$('c'),ctx=c.getContext('2d'),hint=$('hint'),stat=$('stat');
const held=new Set();let btn=[0,0],dx=0,dy=0,ws,locked=false,dirty=false,busy='connecting…';
// Camera reprojection: the model answers 20 times a second and a few frames late. Every frame says how
// much mouse movement it already contains (tag); the rest (cum - tag) is applied here by shifting the
// last picture on every display refresh, so looking around follows the mouse immediately.
// PX_PER_DEG is measured on the model (scripts/measure_camera_scale.py): yaw 4.75, pitch 5.0 px per degree.
const PX_PER_DEG=4.8,DEG_PER_MOUSE_PX=0.15,MAX_SHIFT=110,HUD=[228,319,184,41];
let bmp=null,tagX=0,tagY=0,cumX=0,cumY=0,sync=true,chain=Promise.resolve(),drawn='';
function draw(){requestAnimationFrame(draw);if(!bmp)return;
  let sx=0,sy=0;
  if(locked&&$('warp').checked){const k=DEG_PER_MOUSE_PX*(+$('sens').value)*PX_PER_DEG;
    sx=Math.round(Math.max(-MAX_SHIFT,Math.min(MAX_SHIFT,-(cumX-tagX)*k)));
    sy=Math.round(Math.max(-MAX_SHIFT,Math.min(MAX_SHIFT,-(cumY-tagY)*k)))}
  const key=bmp.id+':'+sx+':'+sy;if(key===drawn)return;drawn=key;
  ctx.drawImage(bmp,0,0);if(!sx&&!sy)return;
  ctx.drawImage(bmp,sx,sy);
  if(sx>0)ctx.drawImage(bmp,0,0,1,360,0,sy,sx,360);      // stretch the border into the uncovered strip
  if(sx<0)ctx.drawImage(bmp,639,0,1,360,640+sx,sy,-sx,360);
  if(sy>0)ctx.drawImage(bmp,0,0,640,1,0,0,640,sy);
  if(sy<0)ctx.drawImage(bmp,0,359,640,1,0,360+sy,640,-sy);
  ctx.drawImage(bmp,...HUD,...HUD)}                        // hotbar and hearts stay where they are
requestAnimationFrame(draw);let frameId=0;
function send(o){if(ws&&ws.readyState===1)ws.send(JSON.stringify(o))}
function flush(force){if(!locked&&!force)return;if(!dirty&&dx===0&&dy===0&&!force)return;
  send({k:[...held],b:btn,dx,dy,play:locked});dx=0;dy=0;dirty=false}
setInterval(()=>flush(false),16);
function setHint(){hint.style.display=locked?'none':'flex';hint.textContent=busy||'click to play'}
function connect(){
  ws=new WebSocket((location.protocol==='https:'?'wss://':'ws://')+location.host+'/ws');ws.binaryType='arraybuffer';sync=true;
  ws.onmessage=async e=>{
    if(typeof e.data==='string'){const m=JSON.parse(e.data);
      if(m.frames){const s=$('start');s.innerHTML='';m.frames.forEach((f,i)=>s.add(new Option(f,i)))}
      if(m.state){busy=(m.state==='ready'||m.state==='playing')?'':m.state;setHint();
        if(m.group){$('group').value=m.group;$('steps').value=m.steps;$('stepsv').textContent=m.steps;$('ae').value=m.ae_steps;$('aev').textContent=m.ae_steps}
        stat.textContent=m.fps!==undefined?`${m.fps} fps · ${m.ms} ms/frame (memory ${m.ms_pred} + model ${m.ms_diff} + decoder ${m.ms_ae}) · ${m.vram_gb} GB`:m.state}
    }else{const buf=e.data;chain=chain.then(async()=>{const v=new DataView(buf),tx=v.getFloat64(0,true),ty=v.getFloat64(8,true);
      const b=await createImageBitmap(new Blob([buf.slice(16)],{type:'image/jpeg'}));b.id=++frameId;if(bmp)bmp.close();
      bmp=b;tagX=tx;tagY=ty;if(sync){cumX=tx+dx;cumY=ty+dy;sync=false}}).catch(()=>{})}};
  ws.onclose=()=>{busy='disconnected, retrying…';setHint();setTimeout(connect,1500)};
}
connect();
c.addEventListener('click',()=>{if(!locked&&!busy)c.requestPointerLock()});
document.addEventListener('pointerlockchange',()=>{locked=document.pointerLockElement===c;
  if(!locked){held.clear();btn=[0,0]}setHint();flush(true)});
document.addEventListener('mousemove',e=>{if(locked){dx+=e.movementX;dy+=e.movementY;cumX+=e.movementX;cumY+=e.movementY}});
document.addEventListener('mousedown',e=>{if(!locked)return;if(e.button===0)btn[0]=1;if(e.button===2)btn[1]=1;dirty=true;flush(true);e.preventDefault()});
document.addEventListener('mouseup',e=>{if(!locked)return;if(e.button===0)btn[0]=0;if(e.button===2)btn[1]=0;dirty=true});
document.addEventListener('contextmenu',e=>e.preventDefault());
function doReset(){send({reset:+$('start').value})}
document.addEventListener('keydown',e=>{
  if(e.code==='KeyR'&&!e.repeat){doReset();return}
  if(!locked)return;const k=KEYMAP[e.code];if(k){held.add(k);dirty=true;flush(true);e.preventDefault()}});
document.addEventListener('keyup',e=>{const k=KEYMAP[e.code];if(k){held.delete(k);dirty=true}});
$('reset').onclick=doReset;
$('start').onchange=doReset;
$('group').onchange=()=>send({cfg:{group:+$('group').value}});
function slider(id,out,key){const el=$(id);el.oninput=()=>{$(out).textContent=el.value;send({cfg:{[key]:+el.value}})}}
slider('steps','stepsv','steps');slider('ae','aev','ae_steps');slider('sens','sensv','sens');
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames-dir", default="start_frames", help="folder of start images")
    parser.add_argument("--weights", default=HF_REPO, help="Hub repo id or local directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group", type=int, default=2, choices=(1, 2, 4),
                        help="regenerate the 4-frame chunk every N frames")
    parser.add_argument("--steps", type=int, default=4, help="model solver steps")
    parser.add_argument("--ae-steps", type=int, default=2, help="decoder solver steps")
    parser.add_argument("--stock", action="store_true", help="reference loop without the speed-ups (needs more than 10 GB of GPU memory)")
    args = parser.parse_args()

    game = Game(args)
    app = web.Application()
    app["game"] = game
    app.add_routes([web.get("/", index), web.get("/ws", ws_handler)])

    async def on_startup(app):
        game.loop = asyncio.get_running_loop()
        for target in (game.run_model, game.run_sampler, game.run_sender):
            threading.Thread(target=target, daemon=True).start()

    async def on_shutdown(app):
        # Ctrl+C / SIGTERM must always end the process and free the GPU, even with players
        # still connected or a worker thread in the middle of a CUDA call.
        threading.Timer(5.0, os._exit, (0,)).start()
        for ws, _ in list(game.clients):
            await ws.close(code=1001, message=b"server shutting down")

    app.on_startup.append(on_startup)
    app.on_shutdown.append(on_shutdown)
    web.run_app(app, host=args.host, port=args.port, shutdown_timeout=2.0)
    os._exit(0)  # skip interpreter teardown: daemon threads may still hold CUDA state


if __name__ == "__main__":
    main()

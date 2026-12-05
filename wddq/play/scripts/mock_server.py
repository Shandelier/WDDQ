"""GPU-free stand-in for wddq.play.server, to test the page without a model.

    python wddq/play/scripts/mock_server.py wddq/play/server.py     # then open http://127.0.0.1:8771

Serves the real page and speaks the same websocket protocol, but "renders" a synthetic world (a white
vertical bar, a red horizontal bar, a fixed HUD block) three ticks late. With "smooth camera" on, the bars
must jump by the full mouse movement at once and stay put while the late frames arrive.
"""
import asyncio, json, re, struct, sys, time
import cv2, numpy as np
from aiohttp import web, WSMsgType

src = open(sys.argv[1]).read()
PAGE = re.search(r'PAGE = r"""(.*?)"""', src, re.S).group(1)
PX_PER_DEG, DEG_PER_PX, DELAY = 4.49, 0.15, 3
BAR_WORLD = 0.0  # the bar sits straight ahead at yaw 0


def render(yaw, pitch):
    img = np.zeros((360, 640, 3), np.uint8)
    x = int(round(320 + BAR_WORLD - yaw * PX_PER_DEG)); y = int(round(120 - pitch * PX_PER_DEG))
    cv2.rectangle(img, (x - 3, 0), (x + 3, 359), (255, 255, 255), -1)
    cv2.rectangle(img, (0, y - 3), (639, y + 3), (0, 0, 255), -1)       # red horizontal bar (BGR)
    cv2.rectangle(img, (228, 319), (411, 359), (0, 200, 0), -1)          # HUD block, fixed on screen
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


async def index(request):
    return web.Response(text=PAGE, content_type="text/html")


async def ws_handler(request):
    ws = web.WebSocketResponse(); await ws.prepare(request)
    st = dict(dx=0.0, dy=0.0, play=False, sens=0.5, cx=0.0, cy=0.0, yaw=0.0, pitch=0.0)
    await ws.send_str(json.dumps({"frames": ["mock.png"], "state": "ready", "group": 2, "steps": 4, "ae_steps": 2}))
    await ws.send_bytes(struct.pack("<2d", 0.0, 0.0) + render(0, 0))
    pipeline = []

    async def ticker():
        while not ws.closed:
            await asyncio.sleep(0.05)
            if not st["play"]:
                continue
            dx, dy, st["dx"], st["dy"] = st["dx"], st["dy"], 0.0, 0.0
            st["cx"] += dx; st["cy"] += dy
            st["yaw"] += dx * DEG_PER_PX * st["sens"]; st["pitch"] += dy * DEG_PER_PX * st["sens"]
            pipeline.append((st["cx"], st["cy"], st["yaw"], st["pitch"]))
            if len(pipeline) > DELAY:  # the frame for an action shows up DELAY ticks later
                cx, cy, yaw, pitch = pipeline.pop(0)
                await ws.send_bytes(struct.pack("<2d", cx, cy) + render(yaw, pitch))

    task = asyncio.create_task(ticker())
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            m = json.loads(msg.data)
            st["dx"] += float(m.get("dx", 0)); st["dy"] += float(m.get("dy", 0))
            if "play" in m: st["play"] = bool(m["play"])
            if "cfg" in m and "sens" in m["cfg"]: st["sens"] = float(m["cfg"]["sens"])
    task.cancel()
    return ws

app = web.Application(); app.add_routes([web.get("/", index), web.get("/ws", ws_handler)])
web.run_app(app, host="127.0.0.1", port=8771)

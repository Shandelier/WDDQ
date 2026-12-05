"""Step-at-a-time WDDQ rollout with the speed-ups used by the play server.

Engine.push(action) returns the frames that became available. With group=1 it is the
stock per-frame loop of CausalDiffuser.rollout(); with group=4 the latent for a 4-frame
chunk is generated once, after all four actions are known (4x less work, more input lag).
"""

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from wddq.causaldiff.gated_delta_net import gated_delta_update
from wddq.dataset.action_tokenizer import ActionTokenizer

KEYS = ActionTokenizer.keys  # 18 keyboard actions, in model order
CAMERA_SCALER = 360.0 / 2400.0  # degrees per mouse pixel, same as the training data
W, H = 640, 360


def load_start_frame(path: Path) -> np.ndarray:
    """Any image -> 640x360 RGB uint8 (center-cropped to 16:9)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot read image {path}")
    h, w = bgr.shape[:2]
    if w * H > h * W:  # too wide
        new_w = h * W // H
        x0 = (w - new_w) // 2
        bgr = bgr[:, x0 : x0 + new_w]
    elif w * H < h * W:  # too tall
        new_h = w * H // W
        y0 = (h - new_h) // 2
        bgr = bgr[y0 : y0 + new_h]
    if bgr.shape[:2] != (H, W):
        bgr = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(bgr[..., ::-1])


def cast_big_weights(mod, dtype=torch.bfloat16):
    """Store weight matrices in bf16 so layers stop converting fp32 weights on every call."""
    for sub in mod.modules():
        if sub.__class__.__name__ == "FusedLinear" and sub.scale is not None:
            sub.weight.data = sub.weight.data * sub.scale.data.unsqueeze(1)
            sub.scale = None
    for p in mod.parameters():
        if p.ndim >= 2 and p.numel() >= 65536 and p.dtype == torch.float32:
            p.data = p.data.to(dtype)


class Engine:
    def __init__(self, model, steps=10, ae_steps=4, group=1, context_noise=0.2, ae_noise=0.2):
        self.model = model
        self.dev = model.device
        self.steps, self.ae_steps, self.group = steps, ae_steps, group
        self.context_noise, self.ae_noise = context_noise, ae_noise
        self.profile = False
        self.fast_memory = False
        self._mem_update = gated_delta_update
        self.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}

    # ---- one-off speed-ups ---------------------------------------------------
    def optimize(self, cast=True, compile_mode=None, compile_ae=True, compile_diff=True,
                 fast_memory=False, pred_mode=None):
        m = self.model
        if fast_memory and not self.fast_memory:
            n_tokens = m.predictor.n_action_tokens + m.H * m.W
            self.gdn_layers = [blk["temporal"] for blk in m.predictor.blocks]
            for layer in self.gdn_layers:
                layer.init_step_memory(n_tokens)
            self.fast_memory = True
        if pred_mode:
            assert self.fast_memory, "compiling the predictor needs fast_memory"
            m.predictor.forward = torch.compile(m.predictor.forward, mode=pred_mode)
            # one fused pass over the 3.7 GB memory instead of two (27 -> 14 ms per chunk on an A10)
            self._mem_update = torch.compile(gated_delta_update)
        if cast:
            cast_big_weights(m.predictor)
            cast_big_weights(m.diffuser)
            cast_big_weights(m.autoencoder.decoder)
        if compile_mode:
            if compile_diff:
                m.diffuser.forward = torch.compile(m.diffuser.forward, mode=compile_mode)
            if compile_ae:
                dec = m.autoencoder.decoder
                dec.forward = torch.compile(dec.forward, mode=compile_mode)

    # ---- helpers -------------------------------------------------------------
    def _tick(self):
        if self.profile:
            torch.cuda.synchronize()
        return time.perf_counter()

    def _noise_ae_context(self):
        ctx = self.ae_state["context_BHWC"]
        self.ae_state["context_BHWC"] = ctx.lerp(torch.randn_like(ctx), self.ae_noise)

    def _clear_chunk(self):
        m, dev = self.model, self.dev
        self.keybd = torch.zeros(1, m.pt, 18, device=dev, dtype=torch.bool)
        self.click = torch.zeros(1, m.pt, 2, device=dev, dtype=torch.bool)
        self.mouse = torch.zeros(1, m.pt, 2, device=dev, dtype=torch.float32)
        self.x1 = torch.randn_like(self.context)

    @torch.no_grad()
    def reset(self, frame_HWC: np.ndarray):
        m = self.model
        frame_11HWC = torch.from_numpy(frame_HWC)[None, None].to(self.dev)
        start_obs = m.autoencoder.encode(frame_11HWC, shift=True)[:, 0]
        ctx = start_obs.unsqueeze(1).float()
        self.context = ctx.lerp(torch.randn_like(ctx), self.context_noise)
        self.encoder_state = None
        if self.fast_memory:
            for layer in self.gdn_layers:
                layer.step_memory.zero_()
            self.conv_states = [
                torch.zeros(layer.step_memory.shape[0], 3 * layer.dim, layer.conv_kernel_size - 1,
                            device=self.dev, dtype=torch.bfloat16)
                for layer in self.gdn_layers
            ]
        self._clear_chunk()
        _, self.ae_state = m.autoencoder.decode_streaming(
            start_obs, solver_steps=self.ae_steps, state=None
        )
        self._noise_ae_context()
        self.t = 0

    @torch.no_grad()
    def push(self, keybd: np.ndarray, click: np.ndarray, mouse: np.ndarray) -> list:
        """Feed one action (one 1/20 s tick). Returns 0 or `group` uint8 HWC frames."""
        m = self.model
        ptr = self.t % m.pt
        self.keybd[0, ptr] = torch.from_numpy(keybd).to(self.dev)
        self.click[0, ptr] = torch.from_numpy(click).to(self.dev)
        self.mouse[0, ptr] = torch.from_numpy(mouse).to(self.dev)
        self.t += 1
        if (ptr + 1) % self.group:
            return []

        t0 = self._tick()
        last = ptr == m.pt - 1
        if self.fast_memory:
            preds, _, factors = m.predictor(
                context_BtHWC=self.context,
                keybd_BTD=self.keybd,
                click_BT2=self.click,
                mouse_BT2=self.mouse,
                keep_idx=None,
                state=[(None, c) for c in self.conv_states],
                return_state=True,
            )
            preds = preds.clone()  # compiled-graph outputs are reused by later graph runs
            if last:  # advance the memory in place: S <- decay * S + k (x) u
                for i, (layer, ((decay, k, u), conv)) in enumerate(zip(self.gdn_layers, factors)):
                    self._mem_update(layer.step_memory, decay, k, u)
                    self.conv_states[i] = conv.clone()
            del factors
            new_encoder_state = None
        else:
            # Reference path, as in CausalDiffuser.rollout(): every call builds a new
            # memory state, which is only kept after the last frame of a chunk.
            preds, _, new_encoder_state = m.predictor(
                context_BtHWC=self.context,
                keybd_BTD=self.keybd,
                click_BT2=self.click,
                mouse_BT2=self.mouse,
                keep_idx=None,
                state=self.encoder_state,
                return_state=True,
            )
        t1 = self._tick()

        endpoints = torch.linspace(1.0, 0.0, self.steps + 1, device=self.dev)
        xt = self.x1
        for i in range(self.steps):
            out, _ = m.diffuser(
                inputs_BtHWC=xt,
                preds_BtHWC=preds,
                keybd_BTD=self.keybd,
                click_BT2=self.click,
                mouse_BT2=self.mouse,
                t_Bt=endpoints[i].expand(1, 1),
            )
            xt = xt + (endpoints[i + 1] - endpoints[i]) * out
        xt = m.normalize_outputs(xt)
        t2 = self._tick()

        frames = []
        for _ in range(self.group):
            frame, self.ae_state = m.autoencoder.decode_streaming(
                xt[:, 0],
                solver_steps=self.ae_steps,
                state=self.ae_state,
                unnormalize=True,
                to_uint8=True,
            )
            self._noise_ae_context()
            frames.append(frame[0])
        frames = torch.stack(frames).cpu().numpy()
        t3 = self._tick()

        if last:  # the finished chunk becomes the context of the next one
            self.context = xt.lerp(torch.randn_like(xt), self.context_noise)
            self.encoder_state = new_encoder_state
            self._clear_chunk()
        tm = self.timing
        tm["pred"] += t1 - t0
        tm["diff"] += t2 - t1
        tm["ae"] += t3 - t2
        tm["frames"] += self.group
        return list(frames)

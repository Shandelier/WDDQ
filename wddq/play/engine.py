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

import wddq.causaldiff.gated_delta_net as _gdn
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


class _ConsumingList(list):
    """Forgets an item once read, so each layer's old memory state is freed as soon as
    that layer has produced its new one."""

    def __getitem__(self, i):
        item = super().__getitem__(i)
        super().__setitem__(i, None)
        return item


class _StatePolicy:
    keep = True


def _patch_recurrent_kernel():
    """The temporal memory is ~3.7 GB. Stock code builds a fresh copy on every frame and
    discards it on 3 frames of 4 (10.5 GB peak). Skip the copy when it would be discarded."""
    if getattr(_gdn, "_wddq_play_patched", False):
        return
    original = _gdn.fused_recurrent_gated_delta_rule

    def fused_recurrent(*args, **kwargs):
        if not _StatePolicy.keep:
            kwargs["output_final_state"] = False
        return original(*args, **kwargs)

    _gdn.fused_recurrent_gated_delta_rule = fused_recurrent
    _gdn._wddq_play_patched = True


_patch_recurrent_kernel()


class _Fast:
    enabled = False


_orig_gdn_forward = _gdn.GatedDeltaNet.forward


def _gdn_forward_fast(self, input_BTND, mod_BTD, state, return_state=True):
    """Single-step gated delta rule in plain PyTorch (same math as fla's fused_recurrent
    kernel), so the whole predictor can be compiled into one graph.

    The memory S lives in a per-layer buffer `mem_state` and is only read here:
        o = decay * S^T q + (k.q) * u,   u = beta * (v - decay * S^T k)
    The caller applies the update S <- decay * S + k (x) u in place when a chunk ends.
    Returns (decay, k, u) in place of the new memory state.
    """
    B, T, N, _ = input_BTND.shape
    if T != 1 or not _Fast.enabled:
        return _orig_gdn_forward(self, input_BTND, mod_BTD, state, return_state)
    dtype = input_BTND.dtype
    conv_state = None if state is None else state[1]

    x_BTND = self.in_norm(input_BTND) * mod_BTD[:, :, None, :]
    qkv_BTND = x_BTND @ self.qkvo_weight[:3].flatten(0, 1).to(dtype).t()
    qkv_BTD = qkv_BTND.transpose(1, 2).reshape(B * N, T, 3 * self.dim)
    if self.conv_kernel_size is not None:
        qkv_BTD, conv_state = self.conv(qkv_BTD, state=conv_state)
    q, k, v = qkv_BTD.unflatten(-1, (self.n_heads * 3, self.head_dim)).chunk(3, dim=-2)

    g, beta, scale_BTh = self.gate_proj(x_BTND.transpose(1, 2).reshape(B * N, T, -1)).chunk(3, dim=-1)
    g = -torch.sigmoid(g.float() + self.gate_bias_h).to(dtype)

    q, k, v = q[:, 0].float(), k[:, 0].float(), v[:, 0].float()  # [BN, h, d]
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * (self.head_dim**-0.5)
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    decay = g[:, 0].float().exp().unsqueeze(-1)  # [BN, h, 1]
    b = beta[:, 0].sigmoid().float().unsqueeze(-1)
    r = torch.matmul(torch.stack([q, k], dim=-2), self.mem_state)  # [BN, h, 2, d]
    u = b * (v - decay * r[..., 1, :])
    o = decay * r[..., 0, :] + (k * q).sum(-1, keepdim=True) * u
    o_BThd = o.unsqueeze(1).to(dtype)

    o_BTD = (self.head_norm(o_BThd) * scale_BTh.unsqueeze(-1)).flatten(-2, -1)
    o_BTD = o_BTD @ self.qkvo_weight[-1].to(dtype).t()
    o_BTND = o_BTD.reshape(B, N, T, -1).transpose(1, 2)
    new_state = ((decay, k, u), conv_state)
    if self.exnorm:
        post_scale = o_BTND.square().mean(dim=-1, keepdim=True).add(1).rsqrt()
        return post_scale * (input_BTND + o_BTND), new_state
    return input_BTND + o_BTND, new_state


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
        self._mem_update = lambda S, d, k, u: S.mul_(d).addcmul_(k, u)
        self.timing = {"pred": 0.0, "diff": 0.0, "ae": 0.0, "frames": 0}

    # ---- one-off speed-ups ---------------------------------------------------
    def optimize(self, cast=True, compile_mode=None, compile_ae=True, compile_diff=True,
                 fast_memory=False, pred_mode=None):
        m = self.model
        if fast_memory and not self.fast_memory:
            n_tokens = m.predictor.n_action_tokens + m.H * m.W
            self.gdn_layers = [blk["temporal"] for blk in m.predictor.blocks]
            for layer in self.gdn_layers:
                layer.register_buffer(
                    "mem_state",
                    torch.zeros(n_tokens, layer.n_heads, layer.head_dim, layer.head_dim, device=self.dev),
                    persistent=False,
                )
            _gdn.GatedDeltaNet.forward = _gdn_forward_fast
            _Fast.enabled = True
            self.fast_memory = True
        if pred_mode:
            assert self.fast_memory, "compiling the predictor needs fast_memory"
            m.predictor.forward = torch.compile(m.predictor.forward, mode=pred_mode)
            # one fused pass over the 3.7 GB memory instead of two (27 -> 14 ms per chunk on an A10)
            self._mem_update = torch.compile(lambda S, d, k, u: S.mul_(d).addcmul_(k, u))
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
                layer.mem_state.zero_()
            self.conv_states = [
                torch.zeros(layer.mem_state.shape[0], 3 * layer.dim, layer.conv_kernel_size - 1,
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
                    self._mem_update(layer.mem_state, decay.unsqueeze(-1), k.unsqueeze(-1), u.unsqueeze(-2))
                    self.conv_states[i] = conv.clone()
            del factors
            new_encoder_state = None
        else:
            # Only the last frame of a chunk needs the updated memory state
            state = self.encoder_state
            if last and state is not None:
                state, self.encoder_state = _ConsumingList(state), None
            _StatePolicy.keep = last
            try:
                preds, _, new_encoder_state = m.predictor(
                    context_BtHWC=self.context,
                    keybd_BTD=self.keybd,
                    click_BT2=self.click,
                    mouse_BT2=self.mouse,
                    keep_idx=None,
                    state=state,
                    return_state=True,
                )
            finally:
                _StatePolicy.keep = True
            del state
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

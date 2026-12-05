"""Where the pixel decoder spends its time, and how fast one decoder step gets under a few settings.

    python -m wddq.play.scripts.profile_decoder

Variants: bf16 vs fp16 activations, conv weights stored in channels-last layout, cuDNN autotuning.
Each variant reports ms per decoder step and its relative error against the eager bf16 output.

Result on an A10 (2026-12-05): no variant helps. Eager bf16 19.3 ms per step, compiled 13.3-13.6 ms
for all five; the time is spread over convolutions, linear layers, attention and norms with no
single hot spot. Starting the decoder from the previous frame instead of noise (tested separately)
made LPIPS worse at every noise level, so it is not in the engine.
"""

import copy
import glob
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from wddq.dataset.io import read_frames
from wddq.paths import DATA_DIR
from wddq.play.engine import cast_big_weights
from wddq.pretrained import load_world_model

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
model = load_world_model(device=dev)
model.precompute_caches(device=dev, dtype=torch.bfloat16)
ae = model.autoencoder
del model.predictor, model.diffuser
torch.cuda.empty_cache()

ep = sorted(Path(f).parent for f in glob.glob(f"{DATA_DIR}/*/*/frames.mp4") if Path(f).stat().st_size > 1e6)[0]
frames = read_frames(ep / "frames.mp4", start=1000, stop=1005)
with torch.no_grad():
    latent = ae.encode(torch.from_numpy(frames[1:2])[None].to(dev), shift=True)[:, 0].float()
    context = ae.spatial_pad(ae.normalize_frames(torch.from_numpy(frames[:1]).to(dev), from_uint8=True))
torch.manual_seed(0)
noise = ae.spatial_pad(torch.randn(1, ae.H, ae.W, 3, device=dev))
t = torch.tensor(1.0, device=dev)
index = torch.zeros(1, dtype=torch.long, device=dev)
print("latent", tuple(latent.shape), "context", tuple(context.shape), flush=True)
pristine = copy.deepcopy(ae.decoder)


def conv_forward_channels_last(self, input_BHWC, mod_BD):
    x = self.norm(input_BHWC)
    if mod_BD is not None:
        x = x * mod_BD[:, None, None, :]
    x = F.conv2d(x.permute(0, 3, 1, 2), self.weight_nhwc, padding=self.kernel_size // 2).permute(0, 2, 3, 1)
    x = self.down_proj(F.relu(x).square())
    if self.exnorm:
        return x.square().mean(dim=-1, keepdim=True).add(1).rsqrt() * (input_BHWC + x)
    return input_BHWC + x


def build(dtype, channels_last):
    dec = copy.deepcopy(pristine)
    dec.precompute_caches(device=dev, dtype=dtype)
    cast_big_weights(dec, dtype)
    if channels_last:
        for m in dec.modules():
            if m.__class__.__name__ == "ConvBlock":
                w = m.conv_weight.data.to(dtype).view(m.inner_dim, m.dim, m.kernel_size, m.kernel_size)
                m.register_buffer("weight_nhwc", w.contiguous(memory_format=torch.channels_last), persistent=False)
                m.forward = types.MethodType(conv_forward_channels_last, m)
    return dec


@torch.no_grad()
def run(fn, n):
    for _ in range(n):
        out, _ = fn(latents_BhwD=latent, context_BHWC=context, inputs_BHWC=noise, t_B=t, index_B=index)
    return out.float().clone()


def timed(fn, n=30):
    run(fn, 6)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = run(fn, n)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3, out


# ---- op breakdown, eager bf16 -----------------------------------------------------
dec = build(torch.bfloat16, False)
convs = [m for m in dec.modules() if m.__class__.__name__ == "ConvBlock"]
print(f"{len(convs)} conv blocks; widest conv weight {max(m.conv_weight.numel() for m in convs) / 1e6:.1f}M values; "
      f"decoder {sum(p.numel() for p in dec.parameters()) / 1e6:.0f}M parameters", flush=True)
run(dec.forward, 3)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
    run(dec.forward, 5)
    torch.cuda.synchronize()
rows = sorted(prof.key_averages(), key=lambda e: -e.self_device_time_total)[:14]
total = sum(e.self_device_time_total for e in prof.key_averages()) or 1
for e in rows:
    print(f"  op {e.key[:44]:44} {e.self_device_time_total / 5e3:7.2f} ms/step {100 * e.self_device_time_total / total:5.1f}%  x{e.count // 5}")
ms, ref = timed(dec.forward)
print(f"{'bf16 eager':44} {ms:6.2f} ms/step", flush=True)
del dec

# ---- variants ---------------------------------------------------------------------
for label, dtype, cl, bench in (
    ("bf16 compiled (current)", torch.bfloat16, False, False),
    ("bf16 compiled + channels-last weights", torch.bfloat16, True, False),
    ("fp16 compiled", torch.float16, False, False),
    ("fp16 compiled + channels-last weights", torch.float16, True, False),
    ("fp16 compiled + channels-last + cudnn tune", torch.float16, True, True),
):
    torch.backends.cudnn.benchmark = bench
    dec = build(dtype, cl)
    try:
        t0 = time.perf_counter()
        fn = torch.compile(dec.forward, mode="reduce-overhead")
        ms, out = timed(fn)
        err = ((out - ref).pow(2).mean() / ref.pow(2).mean()).sqrt().item()
        print(f"{label:44} {ms:6.2f} ms/step | rel. error vs eager bf16 {err:.4f} | finite {bool(out.isfinite().all())} "
              f"| compile {time.perf_counter() - t0:.0f}s", flush=True)
    except Exception as e:  # keep going: one failing variant should not hide the others
        print(f"{label:44} FAILED: {type(e).__name__}: {str(e)[:200]}", flush=True)
    del dec, fn
    torch.cuda.empty_cache()

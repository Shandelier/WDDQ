"""Unit check: plain-PyTorch single-step memory vs the fla Triton kernel, over 4 sequential steps."""

import time

import torch

from wddq.play import engine
from wddq.causaldiff.gated_delta_net import GatedDeltaNet

dev = torch.device("cuda")
torch.manual_seed(0)
dim, N = 1024, 256
layer = GatedDeltaNet(dim=dim, head_dim=128, conv_kernel_size=4, decay_init=(0.6, 0.999), exnorm=True).to(dev)
with torch.no_grad():  # output projection and conv are zero-initialised; randomise so the test is meaningful
    layer.qkvo_weight[-1].normal_(std=0.02)
    layer.conv.conv_weight.normal_(std=0.3)
layer.register_buffer("mem_state", torch.zeros(N, layer.n_heads, 128, 128, device=dev), persistent=False)
update = torch.compile(lambda S, d, k, u: S.mul_(d).addcmul_(k, u))

state_ref, conv_fast = None, None
with torch.no_grad():
    for step in range(4):
        x = torch.randn(1, 1, N, dim, device=dev, dtype=torch.bfloat16)
        mod = 1 + 0.1 * torch.randn(1, 1, dim, device=dev, dtype=torch.bfloat16)
        engine._Fast.enabled = False
        y_ref, state_ref = engine._orig_gdn_forward(layer, x, mod, state_ref, True)
        engine._Fast.enabled = True
        y_fast, ((decay, k, u), conv_new) = engine._gdn_forward_fast(layer, x, mod, (None, conv_fast), True)
        if step % 2 == 0:
            layer.mem_state.mul_(decay.unsqueeze(-1)).addcmul_(k.unsqueeze(-1), u.unsqueeze(-2))
        else:
            update(layer.mem_state, decay.unsqueeze(-1), k.unsqueeze(-1), u.unsqueeze(-2))
        conv_fast = conv_new
        d_out = (y_ref.float() - y_fast.float()).abs().max().item()
        d_state = (state_ref[0] - layer.mem_state).abs().max().item()
        d_conv = (state_ref[1].float() - conv_fast.float()).abs().max().item()
        print(f"step {step}: output maxdiff {d_out:.5f} (rms {y_ref.float().pow(2).mean().sqrt().item():.3f}) | "
              f"memory maxdiff {d_state:.6f} (rms {state_ref[0].pow(2).mean().sqrt().item():.4f}) | conv state maxdiff {d_conv:.5f}")

    S = torch.randn(N, 8, 128, 128, device=dev).repeat(28, 1, 1, 1)  # all 28 layers' worth, 3.7 GB
    d, k, u = torch.rand(N * 28, 8, 1, 1, device=dev), torch.randn(N * 28, 8, 128, 1, device=dev), torch.randn(N * 28, 8, 1, 128, device=dev)
    for name, fn in (("eager two-pass", lambda: S.mul_(d).addcmul_(k, u)), ("compiled one-pass", lambda: update(S, d, k, u))):
        fn(); torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        print(f"memory update, {name}: {(time.perf_counter() - t0) / 5 * 1e3:.1f} ms for all layers")

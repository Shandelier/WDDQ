"""Unit check: plain-PyTorch single-step memory vs the fla Triton kernel, over 4 sequential steps."""

import time

import torch

from wddq.causaldiff.gated_delta_net import GatedDeltaNet, gated_delta_update

dev = torch.device("cuda")
torch.manual_seed(0)
dim, N = 1024, 256
layer = GatedDeltaNet(dim=dim, head_dim=128, conv_kernel_size=4, decay_init=(0.6, 0.999), exnorm=True).to(dev)
with torch.no_grad():  # output projection and conv are zero-initialised; randomise so the test is meaningful
    layer.qkvo_weight[-1].normal_(std=0.02)
    layer.conv.conv_weight.normal_(std=0.3)
layer.init_step_memory(N)
memory = layer.step_memory
update = torch.compile(gated_delta_update)

state_ref, conv_fast = None, None
with torch.no_grad():
    for step in range(4):
        x = torch.randn(1, 1, N, dim, device=dev, dtype=torch.bfloat16)
        mod = 1 + 0.1 * torch.randn(1, 1, dim, device=dev, dtype=torch.bfloat16)
        layer.step_memory = None  # reference: fla kernel, memory passed as state
        y_ref, state_ref = layer(x, mod, state_ref, True)
        layer.step_memory = memory
        y_fast, ((decay, k, u), conv_new) = layer(x, mod, (None, conv_fast), True)
        (gated_delta_update if step % 2 == 0 else update)(memory, decay, k, u)
        conv_fast = conv_new
        d_out = (y_ref.float() - y_fast.float()).abs().max().item()
        d_state = (state_ref[0] - memory).abs().max().item()
        d_conv = (state_ref[1].float() - conv_fast.float()).abs().max().item()
        print(f"step {step}: output maxdiff {d_out:.5f} (rms {y_ref.float().pow(2).mean().sqrt().item():.3f}) | "
              f"memory maxdiff {d_state:.6f} (rms {state_ref[0].pow(2).mean().sqrt().item():.4f}) | conv state maxdiff {d_conv:.5f}")

    S = torch.randn(N, 8, 128, 128, device=dev).repeat(28, 1, 1, 1)  # all 28 layers' worth, 3.7 GB
    d, k, u = torch.rand(N * 28, 8, 1, device=dev), torch.randn(N * 28, 8, 128, device=dev), torch.randn(N * 28, 8, 128, device=dev)
    for name, fn in (("eager two-pass", lambda: gated_delta_update(S, d, k, u)), ("compiled one-pass", lambda: update(S, d, k, u))):
        fn(); torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        print(f"memory update, {name}: {(time.perf_counter() - t0) / 5 * 1e3:.1f} ms for all layers")

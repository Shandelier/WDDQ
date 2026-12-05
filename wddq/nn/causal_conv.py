"""Plain-PyTorch fallback for `causal_conv1d.causal_conv1d_fn`, used when the `causal-conv1d`
package is not installed (it needs the CUDA toolkit to build).

Implements the one function WDDQ uses, with the same semantics: a depthwise causal
convolution whose last kernel tap multiplies the current input, with streaming state
(the previous kernel_size-1 inputs).
"""

import torch
import torch.nn.functional as F


def causal_conv1d_fn(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    final_states_out=None,
    activation=None,
):
    if seq_idx is not None:
        raise NotImplementedError("seq_idx is not supported by this shim")
    B, D, L = x.shape
    W = weight.shape[1]
    if initial_states is None:
        initial_states = x.new_zeros(B, D, W - 1)
    xp = torch.cat([initial_states.to(x.dtype), x], dim=-1)
    out = F.conv1d(xp, weight.to(x.dtype).unsqueeze(1), bias, groups=D)
    if activation in ("silu", "swish"):
        out = F.silu(out)
    elif activation is not None:
        raise NotImplementedError(activation)
    if return_final_states:
        return out, xp[..., xp.shape[-1] - (W - 1) :].contiguous()
    return out

import einops as eo
import torch
import torch.nn as nn
import torch.nn.functional as F
from fla.ops import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
from pydantic import BaseModel, ConfigDict
from torch import Tensor

from wddq.nn import FusedLinear, RMSNorm, mpparam

try:
    from causal_conv1d import causal_conv1d_fn
except ImportError:  # e.g. no CUDA toolkit to build it; same operation in plain PyTorch
    from wddq.nn.causal_conv import causal_conv1d_fn


class GatedDeltaNetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    head_dim: int
    conv_kernel_size: int | None
    decay_init: tuple[float, float]


class ShortConv(nn.Module):
    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self.dim = dim
        self.kernel_size = kernel_size

        self.conv_weight = nn.Parameter(torch.zeros(dim, kernel_size))
        self.conv_weight._group = "low_rank"  # type: ignore

    def forward(self, input_BTD: Tensor, state: Tensor | None) -> tuple[Tensor, Tensor]:
        device, dtype = input_BTD.device, input_BTD.dtype

        identity_wt = torch.zeros(self.kernel_size, device=device, dtype=dtype)
        identity_wt[-1] = 1.0

        output, new_state = causal_conv1d_fn(
            input_BTD.transpose(1, 2),
            self.conv_weight.to(dtype) + identity_wt,
            initial_states=state,
            return_final_states=True,
        )
        return output.transpose(1, 2), new_state


GDNState = tuple[Tensor | None, Tensor | None]


class GatedDeltaNet(nn.Module):
    def __init__(
        self,
        dim: int,
        head_dim: int,
        conv_kernel_size: int | None,
        decay_init: tuple[float, float],
        exnorm: bool,
    ):
        assert dim % head_dim == 0
        super().__init__()
        self.dim = dim
        self.n_heads = dim // head_dim
        self.head_dim = head_dim
        self.conv_kernel_size = conv_kernel_size
        self.exnorm = exnorm

        self.in_norm = RMSNorm(dim, affine=False)
        self.qkvo_weight = mpparam(4, dim, dim)
        with torch.no_grad():
            self.qkvo_weight[-1].zero_()
        if conv_kernel_size is not None:
            self.conv = ShortConv(dim=3 * dim, kernel_size=conv_kernel_size)

        self.gate_proj = FusedLinear(dim, self.n_heads * 3)
        self.gate_proj.weight._group = "low_rank"

        inv_horizon = (1 - decay_init[0]) * (
            (1 - decay_init[1]) / (1 - decay_init[0])
        ) ** torch.linspace(0, 1, self.n_heads)
        log_decay_init = torch.log(1 - inv_horizon)
        gate_bias = torch.logit(-log_decay_init, eps=1e-5)
        self.gate_bias_h = nn.Parameter(gate_bias)
        self.gate_bias_h._group = "scalar"  # type: ignore
        self.gate_bias_h._no_weight_decay = True  # type: ignore

        self.head_norm = RMSNorm(head_dim, affine=False)

    def forward(
        self,
        input_BTND: Tensor,
        mod_BTD: Tensor,
        state: GDNState | None,
        return_state: bool = True,
    ) -> tuple[Tensor, GDNState | None]:
        B, T, N, _ = input_BTND.shape
        dtype = input_BTND.dtype

        if state is not None:
            gdn_state, conv_state = state
        else:
            gdn_state, conv_state = None, None

        x_BTND = self.in_norm(input_BTND) * mod_BTD[:, :, None, :]
        qkv_BTND = x_BTND @ self.qkvo_weight[:3].flatten(0, 1).to(dtype).t()
        if self.conv_kernel_size is not None:
            qkv_BTD, conv_state = self.conv(
                eo.rearrange(qkv_BTND, "B T N D -> (B N) T D"), state=conv_state
            )
        else:
            qkv_BTD = eo.rearrange(qkv_BTND, "B T N D -> (B N) T D")
        assert qkv_BTD.shape == (B * N, T, 3 * self.dim)

        q_BThd, k_BThd, v_BThd = eo.rearrange(
            qkv_BTD, "Bn Tb (h3 d) -> Bn Tb h3 d", h3=self.n_heads * 3, d=self.head_dim
        ).chunk(3, dim=-2)

        g_BTh, beta_BTh, scale_BTh = self.gate_proj(
            eo.rearrange(x_BTND, "B T N D -> (B N) T D")
        ).chunk(3, dim=-1)
        g_BTh = -F.sigmoid(g_BTh.float() + self.gate_bias_h).to(dtype)

        if T == 1:
            o_BThd, gdn_state = fused_recurrent_gated_delta_rule(
                q=q_BThd,
                k=k_BThd,
                v=v_BThd,
                g=g_BTh,
                beta=beta_BTh.sigmoid(),
                use_qk_l2norm_in_kernel=True,
                initial_state=gdn_state,  # type: ignore
                output_final_state=return_state,
            )
        else:
            o_BThd, gdn_state = chunk_gated_delta_rule(
                q=q_BThd,
                k=k_BThd,
                v=v_BThd,
                g=g_BTh,
                beta=beta_BTh.sigmoid(),
                use_qk_l2norm_in_kernel=True,
                initial_state=gdn_state,
                output_final_state=return_state,
            )

        o_BTD = (self.head_norm(o_BThd) * scale_BTh.unsqueeze(-1)).flatten(-2, -1)
        o_BTD = o_BTD @ self.qkvo_weight[-1].to(dtype).t()
        o_BTND = eo.rearrange(o_BTD, "(B N) T D -> B T N D", B=B, T=T)

        if self.exnorm:
            post_scale = o_BTND.square().mean(dim=-1, keepdim=True).add(1).rsqrt()
            return post_scale * (input_BTND + o_BTND), (gdn_state, conv_state)
        return input_BTND + o_BTND, (gdn_state, conv_state)


def main():
    gdn = GatedDeltaNet(
        dim=1024,
        head_dim=128,
        conv_kernel_size=4,
        decay_init=(0.6, 0.999),
        exnorm=True,
    )
    gdn.cuda()
    for name, param in gdn.named_parameters():
        print(f"{name}: {tuple(param.shape)}")
    print(f"total: {sum(p.numel() for p in gdn.parameters()):,}")

    gdn.qkvo_weight.data.normal_(0.0, 1024**-0.5)

    output, _ = gdn(
        torch.randn(1, 256, 256, 1024, device="cuda", dtype=torch.bfloat16),
        mod_BTD=torch.randn(1, 256, 1024, device="cuda", dtype=torch.bfloat16),
        state=None,
    )
    print(f"{output.shape=}, {output.std()=:.4f}")


if __name__ == "__main__":
    main()

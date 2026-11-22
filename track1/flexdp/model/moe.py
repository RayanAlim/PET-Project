"""FlexOlmo-style MoE FFN.

experts[0] = original (public) MLP, frozen.
experts[1..n] = LoRA experts sharing the public MLP's frozen base projections.
Router = SEPARATE modules: router_pub (frozen, no bias) + routers[i] (Linear(h,1,bias=True), bias = b_i).
Never a single (n+1, h) parameter: a frozen and a trainable row must not share an nn.Parameter (DP).

Gating (see NOTES.md for the verification against official code):
  softmax_mode="all_then_topk": p = softmax(all logits); keep top_k of p (no renorm unless renorm=True).
      With top_k = n+1 this is the released FlexOlmo-7x7B inference config (all experts, softmax).
  softmax_mode="topk_then_softmax": pick top_k logits, softmax over just those.
Router logits are computed in fp32 (autocast disabled) so the gate margin is precise.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from flexdp.model.lora import LoRALinear

PROJS = ("gate_proj", "up_proj", "down_proj")


@dataclass
class LoraCfg:
    rank: int = 32
    alpha: float = 64.0
    targets: List[str] = field(default_factory=lambda: list(PROJS))
    full_ffn: bool = False  # parity check: train a full FFN copy instead of LoRA


@dataclass
class GatingCfg:
    top_k: int = -1  # -1 => all experts
    softmax_mode: str = "all_then_topk"  # or "topk_then_softmax"
    renorm: bool = False
    bias_mode: str = "learned"  # learned (projected to <= bias_max after each step) | fixed | none
    bias_init: float = 0.0
    bias_max: float = 0.0


class ExpertFFN(nn.Module):
    """SwiGLU MLP whose projections are LoRA-wrapped views of the public MLP's frozen projections."""

    def __init__(self, base_mlp: nn.Module, lora: LoraCfg):
        super().__init__()
        self.act_fn = base_mlp.act_fn
        self.full_ffn = lora.full_ffn
        for name in PROJS:
            base = getattr(base_mlp, name)
            if lora.full_ffn:
                lin = nn.Linear(base.in_features, base.out_features, bias=base.bias is not None,
                                device=base.weight.device, dtype=torch.float32)
                lin.load_state_dict({k: v.float() for k, v in base.state_dict().items()})
                setattr(self, name, lin)
            elif name in lora.targets:
                setattr(self, name, LoRALinear(base, lora.rank, lora.alpha))
            else:
                setattr(self, name, base)

    def forward(self, x):
        if self.full_ffn:  # trainable fp32 copy: match its dtype (bf16 activations arrive when autocast is off)
            h = x.to(self.gate_proj.weight.dtype)
            return self.down_proj(self.act_fn(self.gate_proj(h)) * self.up_proj(h)).to(x.dtype)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class FlexMoEFFN(nn.Module):
    def __init__(self, base_mlp: nn.Module, hidden: int, expert_names: List[str],
                 lora: Union[LoraCfg, List[LoraCfg]], gating: GatingCfg):
        super().__init__()
        assert expert_names[0] == "public"
        self.expert_names = list(expert_names)
        self.n = len(expert_names)
        self.gating = gating
        dev = next(base_mlp.parameters()).device
        loras = lora if isinstance(lora, (list, tuple)) else [lora] * (self.n - 1)
        assert len(loras) == self.n - 1
        self.experts = nn.ModuleList([base_mlp] + [ExpertFFN(base_mlp, lc) for lc in loras])
        self.router_pub = nn.Linear(hidden, 1, bias=False, device=dev, dtype=torch.float32)
        self.router_pub.weight.requires_grad_(False)
        self.routers = nn.ModuleList()
        for _ in expert_names[1:]:
            r = nn.Linear(hidden, 1, bias=True, device=dev, dtype=torch.float32)
            nn.init.trunc_normal_(r.weight, std=0.002, a=-0.006, b=0.0)  # official default when unseeded
            nn.init.constant_(r.bias, gating.bias_init if gating.bias_mode != "none" else 0.0)
            if gating.bias_mode in ("fixed", "none"):
                r.bias.requires_grad_(False)
            self.routers.append(r)
        nn.init.zeros_(self.router_pub.weight)
        self.capture = False
        self.last_router_logits: Optional[torch.Tensor] = None

    def router_logits(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            return torch.cat([self.router_pub(xf)] + [r(xf) for r in self.routers], dim=-1)

    def gate_weights(self, logits):
        g = self.gating
        k = self.n if g.top_k in (-1, None) or g.top_k >= self.n else g.top_k
        if g.softmax_mode == "all_then_topk":
            p = logits.softmax(-1)
            if k < self.n:
                idx = p.topk(k, dim=-1).indices
                mask = torch.zeros_like(p).scatter(-1, idx, 1.0)
                p = p * mask
                if g.renorm:
                    p = p / p.sum(-1, keepdim=True)
            return p
        elif g.softmax_mode == "topk_then_softmax":
            idx = logits.topk(k, dim=-1).indices
            mask = torch.full_like(logits, float("-inf")).scatter(-1, idx, 0.0)
            return (logits + mask).softmax(-1)
        raise ValueError(g.softmax_mode)

    def forward(self, x):
        logits = self.router_logits(x)
        if self.capture:
            self.last_router_logits = logits.detach()
        w = self.gate_weights(logits)  # [..., E] fp32
        out = None
        for e, expert in enumerate(self.experts):
            y = expert(x) * w[..., e:e + 1].to(x.dtype)
            out = y if out is None else out + y
        return out

    @torch.no_grad()
    def project_bias(self):
        """Projection step for bias_mode=learned (b_i <= bias_max). Post-processing => DP-safe."""
        if self.gating.bias_mode == "learned":
            for r in self.routers:
                r.bias.clamp_(max=self.gating.bias_max)

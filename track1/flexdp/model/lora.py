"""LoRALinear: y = W x + (alpha/r) * B(A x).  A, B are plain nn.Linear (Opacus-compatible)."""
import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dtype=torch.float32):
        super().__init__()
        # `base` is the frozen public projection; it is SHARED (same object) with the public expert.
        self.base = base
        self.rank = rank
        self.scaling = alpha / rank
        dev = base.weight.device
        self.lora_A = nn.Linear(base.in_features, rank, bias=False, device=dev, dtype=dtype)
        self.lora_B = nn.Linear(rank, base.out_features, bias=False, device=dev, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        out = self.base(x)
        # LoRA path always in fp32 with autocast OFF: keeps Opacus' captured activations/backprops and the
        # per-sample grads in one dtype (fp32), and the adapter numerics stable under bf16 base weights.
        with torch.autocast(device_type=x.device.type, enabled=False):
            d = self.lora_B(self.lora_A(x.to(self.lora_A.weight.dtype)))
        return out + (self.scaling * d).to(out.dtype)

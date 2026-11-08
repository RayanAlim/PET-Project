"""Swap each decoder layer's MLP for a FlexMoEFFN, in place."""
from typing import List, Sequence, Union
import torch.nn as nn

from flexdp.model.lora import LoRALinear
from flexdp.model.moe import PROJS, FlexMoEFFN, GatingCfg, LoraCfg


def decoder_layers(model) -> nn.ModuleList:
    return model.model.layers


def moe_modules(model) -> List[FlexMoEFFN]:
    return [m for m in model.modules() if isinstance(m, FlexMoEFFN)]


def upcycle(model, expert_names: Sequence[str], lora: LoraCfg, gating: GatingCfg,
            layers: Union[str, Sequence[int]] = "all"):
    """expert_names[0] must be "public". Freezes ALL base params; LoRA + router_i stay trainable."""
    for p in model.parameters():
        p.requires_grad_(False)
    hidden = model.config.hidden_size
    L = decoder_layers(model)
    idx = range(len(L)) if layers == "all" else layers
    for i in idx:
        L[i].mlp = FlexMoEFFN(L[i].mlp, hidden, list(expert_names), lora, gating)
    model._flexdp_moe_layers = list(idx)
    return model


def trainable_named_parameters(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def set_trainable(model, expert_slot: int = 1, train_router: bool = True, train_lora: bool = True):
    """Make exactly expert `expert_slot`'s LoRA (and router row) trainable; everything else frozen."""
    for p in model.parameters():
        p.requires_grad_(False)
    for m in moe_modules(model):
        ex = m.experts[expert_slot]
        if train_lora:
            for proj in PROJS:
                mod = getattr(ex, proj)
                if isinstance(mod, LoRALinear):
                    mod.lora_A.weight.requires_grad_(True)
                    mod.lora_B.weight.requires_grad_(True)
                elif mod is not getattr(m.experts[0], proj):  # full-FFN copy (parity mode)
                    for q in mod.parameters():
                        q.requires_grad_(True)
        r = m.routers[expert_slot - 1]
        if train_router:
            r.weight.requires_grad_(True)
            if m.gating.bias_mode == "learned":
                r.bias.requires_grad_(True)


def add_dense_lora(model, lora: LoraCfg, layers: Union[str, Sequence[int]] = "all"):
    """Dense-LoRA mode (no MoE): LoRA directly on each base MLP projection. For PATE teachers (Track 3)
    and LiRA shadow models (Track 2). Release keys are identical to the MoE expert's lora.safetensors."""
    for p in model.parameters():
        p.requires_grad_(False)
    L = decoder_layers(model)
    idx = range(len(L)) if layers == "all" else layers
    for i in idx:
        mlp = L[i].mlp
        for proj in lora.targets:
            setattr(mlp, proj, LoRALinear(getattr(mlp, proj), lora.rank, lora.alpha))
    return model

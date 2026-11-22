"""Expert release in the shared format (docs/04 §1).

releases/<run_id>/lora.safetensors   layers.{l}.{proj}.lora_A.weight / lora_B.weight
                                     (full-FFN parity mode: layers.{l}.{proj}.weight [+ .bias])
releases/<run_id>/router.safetensors layers.{l}.router.weight [1,h], layers.{l}.router.bias [1]
releases/<run_id>/meta.json
public_routers/<slug>.safetensors    layers.{l}.router_pub.weight [1,h]
                                     + layers.{l}.input_sqnorm [1]  (public scale constant; proposal)
"""
import json, os
import torch
from safetensors.torch import save_file, load_file

from flexdp.model.lora import LoRALinear
from flexdp.model.moe import PROJS
from flexdp.model.upcycle import moe_modules


def model_slug(base_model_id: str) -> str:
    return base_model_id.replace("/", "__")


def expert_state(model, slot: int):
    lora, router = {}, {}
    for l, m in enumerate(moe_modules(model)):
        ex = m.experts[slot]
        for proj in PROJS:
            mod = getattr(ex, proj)
            if isinstance(mod, LoRALinear):
                lora[f"layers.{l}.{proj}.lora_A.weight"] = mod.lora_A.weight.detach().float().cpu().contiguous()
                lora[f"layers.{l}.{proj}.lora_B.weight"] = mod.lora_B.weight.detach().float().cpu().contiguous()
            elif mod is not getattr(m.experts[0], proj):
                for k, v in mod.state_dict().items():
                    lora[f"layers.{l}.{proj}.{k}"] = v.detach().float().cpu().contiguous()
        r = m.routers[slot - 1]
        router[f"layers.{l}.router.weight"] = r.weight.detach().float().cpu().contiguous()
        router[f"layers.{l}.router.bias"] = r.bias.detach().float().cpu().contiguous()
    return lora, router


def release_expert(model, slot: int, out_dir: str, meta: dict):
    os.makedirs(out_dir, exist_ok=True)
    lora, router = expert_state(model, slot)
    save_file(lora, os.path.join(out_dir, "lora.safetensors"))
    save_file(router, os.path.join(out_dir, "router.safetensors"))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return out_dir


def save_public_router(r_pub_scaled: torch.Tensor, input_sqnorm: torch.Tensor, path: str, meta: dict):
    """r_pub_scaled: [L,h] rows exactly as placed in router_pub; input_sqnorm: [L]."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    t = {}
    for l in range(r_pub_scaled.shape[0]):
        t[f"layers.{l}.router_pub.weight"] = r_pub_scaled[l].unsqueeze(0).float().contiguous()
        t[f"layers.{l}.input_sqnorm"] = input_sqnorm[l].reshape(1).float().contiguous()
    save_file(t, path, metadata={k: str(v) for k, v in meta.items()})


def load_public_router(path: str):
    t = load_file(path)
    L = len([k for k in t if k.endswith("router_pub.weight")])
    r_pub = torch.cat([t[f"layers.{l}.router_pub.weight"] for l in range(L)], 0)
    sq = torch.cat([t[f"layers.{l}.input_sqnorm"] for l in range(L)], 0) if f"layers.0.input_sqnorm" in t else None
    return r_pub, sq

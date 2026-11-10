"""load_merged / load_standalone: build an (N+1)-expert MoE from releases. Merge = concatenation."""
import json, os
from typing import List, Optional, Sequence
import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

from flexdp.model.lora import LoRALinear
from flexdp.model.moe import PROJS, GatingCfg, LoraCfg
from flexdp.model.upcycle import moe_modules, upcycle
from flexdp.merge.release import load_public_router


def read_meta(d):
    with open(os.path.join(d, "meta.json")) as f:
        return json.load(f)


def lora_cfg_from_meta(meta) -> LoraCfg:
    lc = meta.get("lora", {})
    return LoraCfg(rank=lc.get("rank", 32), alpha=lc.get("alpha", 64), targets=lc.get("targets", list(PROJS)),
                   full_ffn=lc.get("full_ffn", False))


def load_base(base_model_id, dtype=torch.float32, device="cpu", revision=None):
    m = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, revision=revision)
    return m.to(device).eval()


@torch.no_grad()
def attach_releases(model, public_router_path: Optional[str], release_dirs: Sequence[str], slots=None):
    """Load router_pub and each release into its slot (slot k = release_dirs[k-1] by default)."""
    mods = moe_modules(model)
    if public_router_path is not None:
        r_pub, _ = load_public_router(public_router_path)
        for l, m in enumerate(mods):
            m.router_pub.weight.copy_(r_pub[l:l + 1])
    for k, d in enumerate(release_dirs):
        slot = slots[k] if slots else k + 1
        lora = load_file(os.path.join(d, "lora.safetensors"))
        router = load_file(os.path.join(d, "router.safetensors"))
        for l, m in enumerate(mods):
            ex = m.experts[slot]
            for proj in PROJS:
                mod = getattr(ex, proj)
                if isinstance(mod, LoRALinear):
                    mod.lora_A.weight.copy_(lora[f"layers.{l}.{proj}.lora_A.weight"])
                    mod.lora_B.weight.copy_(lora[f"layers.{l}.{proj}.lora_B.weight"])
                elif mod is not getattr(m.experts[0], proj):
                    mod.load_state_dict({kk.split(f"layers.{l}.{proj}.")[1]: v for kk, v in lora.items()
                                         if kk.startswith(f"layers.{l}.{proj}.")})
            r = m.routers[slot - 1]
            r.weight.copy_(router[f"layers.{l}.router.weight"])
            r.bias.copy_(router[f"layers.{l}.router.bias"])
    return model


def check_public_router(public_router_path, metas, release_dirs):
    """Every release must have been trained against the identical public router (bit-exact)."""
    from flexdp.data.loaders import file_sha256
    if public_router_path is None:
        return
    have = file_sha256(public_router_path)
    for m, d in zip(metas, release_dirs):
        want = (m.get("router_init") or {}).get("public_router_sha256")
        if want is not None and want != have:
            raise ValueError(f"release {d} was trained against public router sha256 {want[:12]}..., "
                             f"but {public_router_path} has {have[:12]}...; merge would not be consistent")


def load_merged(base_model_id: str, public_router_path: str, release_dirs: List[str], top_k: int = -1,
                softmax_mode: str = "all_then_topk", renorm: bool = False, dtype=torch.float32,
                device="cpu", base_model=None, revision=None):
    """Returns an HF causal LM with (len(release_dirs)+1)-expert FlexMoEFFN layers, all frozen.
    Router-logit capture: `with flexdp.eval.hooks.capture_router_logits(model) as cap: ...`."""
    metas = [read_meta(d) for d in release_dirs]
    check_public_router(public_router_path, metas, release_dirs)
    names = ["public"] + [m.get("owner", f"expert{i+1}") for i, m in enumerate(metas)]
    model = base_model if base_model is not None else load_base(base_model_id, dtype, device, revision)
    gating = GatingCfg(top_k=top_k, softmax_mode=softmax_mode, renorm=renorm, bias_mode="fixed")
    upcycle(model, names, [lora_cfg_from_meta(m) for m in metas], gating)
    attach_releases(model, public_router_path, release_dirs)
    for p in model.parameters():
        p.requires_grad_(False)
    model.flexdp_expert_names = names
    return model.to(device).eval()


def load_standalone(base_model_id: str, public_router_path: str, release_dir: str, **kw):
    """The owner's two-expert training-time model (public + this expert)."""
    return load_merged(base_model_id, public_router_path, [release_dir], **kw)

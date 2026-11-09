"""Dev-level eval for Track 1 gating (Track 2's harness is authoritative).
 - held-out perplexity per domain (token-weighted)
 - per-layer routing: fraction of domain-d tokens whose top-1 expert is d's expert (public -> slot 0),
   plus the full top-1 distribution [L, E] per domain (paper Fig. 2)."""
import math
import torch

from flexdp.data.loaders import batches
from flexdp.eval.hooks import capture_router_logits
from flexdp.model.upcycle import moe_modules
from flexdp.train.losses import token_nll_sum


@torch.no_grad()
def eval_domain(model, ds, pad_id, batch_size=8, expected_expert=None, device="cpu", amp=False):
    model.eval()
    is_moe = len(moe_modules(model)) > 0
    nll, cnt, dist, mass = 0.0, 0.0, None, None
    for ids, attn in batches(ds, batch_size, pad_id):
        ids, attn = ids.to(device), attn.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            if is_moe:
                with capture_router_logits(model) as cap:
                    out = model(input_ids=ids, attention_mask=attn)
                    rl = cap.logits()  # [L,B,T,E]
                top1 = rl.argmax(-1)  # [L,B,T]
                E = rl.shape[-1]
                m = attn.bool().unsqueeze(0).expand_as(top1)
                oh = torch.nn.functional.one_hot(top1, E).float() * m.unsqueeze(-1)
                d = oh.sum((1, 2)).cpu()  # [L,E]
                dist = d if dist is None else dist + d
                gw = torch.stack([mm.gate_weights(rl[l]) for l, mm in enumerate(moe_modules(model))])  # [L,B,T,E]
                gm = (gw * attn.bool().unsqueeze(0).unsqueeze(-1)).sum((1, 2)).cpu()  # [L,E]
                mass = gm if mass is None else mass + gm
            else:
                out = model(input_ids=ids, attention_mask=attn)
        s, c = token_nll_sum(out.logits, ids, attn)
        nll += s; cnt += c
    res = {"ppl": math.exp(nll / max(cnt, 1)), "nll": nll / max(cnt, 1), "tokens": cnt}
    if dist is not None:
        dist = dist / dist.sum(-1, keepdim=True)
        res["routing_dist"] = dist.tolist()  # [L][E]
        mass = mass / mass.sum(-1, keepdim=True)  # gate weights sum to 1 per token (all-expert softmax) => per-token mean
        res["gate_mass"] = mass.tolist()  # [L][E] mean gate weight per expert
        if expected_expert is not None:
            acc = dist[:, expected_expert]
            res["routing_acc_per_layer"] = acc.tolist()
            res["routing_acc_mean"] = acc.mean().item()
            res["gate_mass_mean"] = mass[:, expected_expert].mean().item()
    return res


def eval_model(model, domains: dict, pad_id, expert_names=None, **kw):
    """domains: {name: DocDataset}. expert slot for domain = index in expert_names (public -> 0)."""
    out = {}
    for name, ds in domains.items():
        exp = None
        if expert_names is not None:
            exp = expert_names.index(name) if name in expert_names else None
        out[name] = eval_domain(model, ds, pad_id, expected_expert=exp, **kw)
    return out

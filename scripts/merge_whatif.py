"""Merge-time diagnostics on already-released experts (CPU-sized, no training). EXPLORATORY: it looks at owner
held-out data of a NON-private (R0) run, so nothing here may be used to pick hyperparameters for DP runs.

  1. How far training moved each owner's router row and bias from the hidden-mean init.
  2. Mean router logit per expert, per domain, in the merged model.
  3. What-if merges that only edit routers (post-processing of released artifacts):
       trained            as released
       trained_b-2        trained rows, bias -2 on every owner expert
       init               hidden-mean init rows (recomputed here from --n_init router_init docs), bias 0
       init_b-2           init rows, bias -2
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import load_docs, make_collate
from flexdp.eval.hooks import capture_router_logits
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.load import load_base, load_merged, read_meta
from flexdp.model.router_init import compute_router_vectors
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import load_public_router, read_public_router_meta, tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--releases", nargs="+", required=True)
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--n_init", type=int, default=300)
ap.add_argument("--n_eval", type=int, default=120)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--out", default=None)
a = ap.parse_args()
tok, pad = tokenizer_for(a.base)
col = make_collate(pad)
owners = [read_meta(d)["owner"] for d in a.releases]
names = ["public"] + owners
PUB = f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]"
ev = {"public": load_docs(PUB, "heldout", tok, 256, max_docs=a.n_eval, sample_seed=0)}
for o in owners:
    ev[o] = load_docs(f"jsonl:{a.data}/{o}", "heldout", tok, 256, max_docs=a.n_eval, sample_seed=0)

# ---- init rows, recomputed from the router_init docs with the base model
base = load_base(a.base, torch.float32, "cpu").eval()
r_pub, sq = load_public_router(a.public_router)
scales = float(read_public_router_meta(a.public_router).get("router_init_scale", 1.0)) / sq
init = {}
for o in owners:
    ds = load_docs(f"jsonl:{a.data}/{o}", "router_init", tok, 256, max_docs=a.n_init, sample_seed=0)
    mu = compute_router_vectors(base, (col([ds[j] for j in range(i, min(i + a.bs, len(ds)))]) for i in range(0, len(ds), a.bs)))
    init[o] = mu * scales.unsqueeze(1)                                  # [L,h], scaled like the trainer does
del base
model = load_merged(a.base, a.public_router, a.releases)
mods = moe_modules(model)
trained = {o: (torch.stack([m.routers[i].weight[0].clone() for m in mods]), torch.stack([m.routers[i].bias[0].clone() for m in mods]))
           for i, o in enumerate(owners)}
out = {"owners": owners, "n_eval": a.n_eval, "n_init": a.n_init}
cos = torch.nn.functional.cosine_similarity
r = lambda t: [round(float(v), 3) for v in t]
print("== router drift during training (per layer, every 3rd layer shown)")
for o in owners:
    w, b = trained[o]
    d_tr, d_in = w - r_pub, init[o] - r_pub
    print(f"{o:5s} bias                         ", r(b[::3]))
    print(f"{o:5s} |r - r_pub| trained / init   ", r((d_tr.norm(dim=1) / d_in.norm(dim=1))[::3]))
    print(f"{o:5s} cos(r - r_pub: trained, init)", r(cos(d_tr, d_in, dim=1)[::3]))
    out[f"drift_{o}"] = {"bias": r(b), "norm_ratio": r(d_tr.norm(dim=1) / d_in.norm(dim=1)), "cos": r(cos(d_tr, d_in, dim=1))}
if len(owners) == 2:
    a_, b_ = owners
    print("cos(r_a - r_b: trained, init)      ", r(cos(trained[a_][0] - trained[b_][0], init[a_] - init[b_], dim=1)[::3]))


def set_routers(rows, bias):
    with torch.no_grad():
        for i, o in enumerate(owners):
            for l, m in enumerate(mods):
                m.routers[i].weight.copy_(rows[o][l].unsqueeze(0))
                m.routers[i].bias.fill_(float(bias[o][l]) if torch.is_tensor(bias[o]) else float(bias[o]))


variants = {"trained": ({o: trained[o][0] for o in owners}, {o: trained[o][1] for o in owners}),
            "trained_b-2": ({o: trained[o][0] for o in owners}, {o: -2.0 for o in owners}),
            "init": (init, {o: 0.0 for o in owners}),
            "init_b-2": (init, {o: -2.0 for o in owners})}
print("\n== mean router logit minus the public logit, merged model as released (mean over layers and tokens)")
set_routers(*variants["trained"])
for d, ds in ev.items():
    tot, n = 0, 0
    with torch.no_grad():
        for i in range(0, len(ds), a.bs):
            ids, attn = col([ds[j] for j in range(i, min(i + a.bs, len(ds)))])
            with capture_router_logits(model) as cap:
                model(input_ids=ids, attention_mask=attn); rl = cap.logits()
            g = (rl - rl[..., :1]) * attn.bool()[None, :, :, None]
            tot = tot + g.sum((1, 2)); n += attn.sum().item()
    gap = tot / n                                                        # [L,E]
    print(f"on {d:7s} tokens:", {nm: round(float(gap[:, e].mean()), 3) for e, nm in enumerate(names)})
    out[f"logit_gap_on_{d}"] = {nm: r(gap[:, e]) for e, nm in enumerate(names)}

print(f"\n== what-if merges ({a.n_eval} held-out docs per domain, fp32): ppl | top-1 share of the right expert | gate mass on it")
for v, (rows, bias) in variants.items():
    set_routers(rows, bias)
    out[v] = {}
    line = f"{v:12s}"
    for d, ds in ev.items():
        res = eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=names.index(d))
        dist = torch.tensor(res["routing_dist"]).mean(0)
        out[v][d] = {"ppl": res["ppl"], "acc": res["routing_acc_mean"], "mass": res["gate_mass_mean"], "top1_dist": r(dist),
                     "mass_dist": r(torch.tensor(res["gate_mass"]).mean(0))}
        line += f" | {d} ppl {res['ppl']:.3f} acc {res['routing_acc_mean']:.2f} mass {res['gate_mass_mean']:.2f} top1 {r(dist)}"
    print(line, flush=True)
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)

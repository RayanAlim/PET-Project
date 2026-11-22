"""Inference-time gating what-if on already-released experts (CPU-sized, no training). EXPLORATORY: it looks at owner
held-out data of NON-private (R0) runs, so nothing here may be used to pick hyperparameters for DP runs.

For each set of releases, evaluate the merged model under
  soft   softmax over all experts, all active (how the experts were trained; the default merge)
  hard   top-1 routing: the highest-logit expert gets weight 1
and report ppl, top-1 share and gate mass of the right expert per domain.

  python scripts/gating_whatif.py --public_router P --set learned=REL_RESP,REL_GEN --set fixed=REL_RESP,REL_GEN --out X.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import load_docs
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.load import load_merged, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--set", action="append", required=True, help="name=release_dir[,release_dir...]")
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--n_eval", type=int, default=120)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--out", default=None)
a = ap.parse_args()
tok, pad = tokenizer_for(a.base)
out = {"n_eval": a.n_eval}
r = lambda t: [round(float(v), 3) for v in t]
for spec in a.set:
    name, rels = spec.split("=", 1)
    rels = rels.split(",")
    owners = [read_meta(d)["owner"] for d in rels]
    names = ["public"] + owners
    ev = {"public": load_docs(f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]", "heldout", tok, 256, max_docs=a.n_eval, sample_seed=0)}
    for o in ("resp", "gen"):  # both owners' text, also for a standalone model
        ev[o] = load_docs(f"jsonl:{a.data}/{o}", "heldout", tok, 256, max_docs=a.n_eval, sample_seed=0)
    model = load_merged(a.base, a.public_router, rels)
    for mode, (k, sm) in {"soft": (-1, "all_then_topk"), "hard": (1, "topk_then_softmax")}.items():
        for m in moe_modules(model):
            m.gating.top_k, m.gating.softmax_mode = k, sm
        key = f"{name}/{mode}"; out[key] = {}
        line = f"{key:22s}"
        for d, ds in ev.items():
            exp = names.index(d) if d in names else None
            res = eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=exp)
            dist = torch.tensor(res["routing_dist"]).mean(0)
            out[key][d] = {"ppl": res["ppl"], "top1_dist": r(dist), "mass_dist": r(torch.tensor(res["gate_mass"]).mean(0))}
            line += f" | {d} ppl {res['ppl']:.3f} top1 {r(dist)}"
        print(line, flush=True)
    del model
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)

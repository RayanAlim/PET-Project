"""What does an expert cost on public text at a FIXED gate weight?

For each release (one expert), load base + expert, replace the router by a constant: r_i <- r_pub (gap 0) and
b_i <- logit(w), so the expert gets gate weight w on every token of every layer. Evaluate public perplexity.
Separates "how harmful is this expert off-domain per unit of gate weight" from "how much weight does its router
give it". Post-processing of released parameters, public eval text only.

  python scripts/fixed_gate_whatif.py --public_router P --set name=REL [--set ...] --ws 0.1,0.25,0.5 --out X.json
"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import load_docs
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.load import load_merged
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--set", action="append", required=True, help="name=release_dir")
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--ws", default="0.1,0.25,0.5")
ap.add_argument("--n_eval", type=int, default=48)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--out", default=None)
a = ap.parse_args()
tok, pad = tokenizer_for(a.base)
pub = load_docs(f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]", "heldout", tok, 256, max_docs=a.n_eval, sample_seed=0)
out = {"n_eval": a.n_eval, "results": {}}
for spec in a.set:
    name, rel = spec.split("=", 1)
    model = load_merged(a.base, a.public_router, [rel])
    mods = moe_modules(model)
    out["results"][name] = {"release": rel}
    line = f"{name:22s}"
    for w in [float(x) for x in a.ws.split(",")]:
        with torch.no_grad():
            for m in mods:
                m.routers[0].weight.copy_(m.router_pub.weight)
                m.routers[0].bias.fill_(math.log(w / (1 - w)))
        res = eval_domain(model, pub, pad, batch_size=a.bs, expected_expert=0)
        mass = float(torch.tensor(res["gate_mass"]).mean(0)[1])
        out["results"][name][f"w={w:g}"] = {"public_ppl": res["ppl"], "expert_mass": round(mass, 3)}
        line += f" | w={w:g} ppl {res['ppl']:.3f} (mass {mass:.3f})"
    print(line, flush=True)
    del model
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)

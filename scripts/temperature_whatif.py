"""Merge-time router temperature what-if on already-released experts (CPU-sized, no training). EXPLORATORY.

For expert i the gate depends on the gap g_i = (r_i - r_pub) . x + b_i. This script replaces it by tau * g_i, i.e.
r_i <- r_pub + tau * (r_i - r_pub) and b_i <- tau * b_i(q), with b_i(q) the public-quantile bias at one common q
(flexdp/merge/calibrate.py). Both steps use the released rows and public text only (post-processing). tau = 1 is the
released behaviour, tau -> infinity is top-1 routing. Owner held-out numbers are reported for the write-up; a rule that
picks (tau, q) must look at public data only.

  python scripts/temperature_whatif.py --public_router P --releases REL_RESP,REL_GEN --taus 1,2,4,8 --qs 0.99,0.9999 --out X.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import load_docs
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.calibrate import public_gaps, quantile_bias, set_bias
from flexdp.merge.load import load_merged, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--releases", required=True)
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--owners_eval", default="resp,gen")
ap.add_argument("--taus", default="1,2,4,8")
ap.add_argument("--qs", default="0.99,0.9999")
ap.add_argument("--n_eval", type=int, default=48)
ap.add_argument("--n_cal", type=int, default=96)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--out", default=None)
a = ap.parse_args()
tok, pad = tokenizer_for(a.base)
rels = a.releases.split(",")
names = ["public"] + [read_meta(d)["owner"] for d in rels]
pub = f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]"
ev = {"public": load_docs(pub, "heldout", tok, 256, max_docs=a.n_eval, sample_seed=0)}
for o in a.owners_eval.split(","):
    ev[o] = load_docs(f"jsonl:{a.data}/{o}", "heldout", tok, 256, max_docs=a.n_eval, sample_seed=0)
cal = load_docs(pub, "train", tok, 256, max_docs=a.n_cal, sample_seed=0)
model = load_merged(a.base, a.public_router, rels)
mods = moe_modules(model)
w0 = [[r.weight.detach().clone() for r in m.routers] for m in mods]
gaps = public_gaps(model, cal, pad, batch_size=a.bs)  # [L, tokens, n], tau = 1, no bias
r3 = lambda t: [round(float(v), 3) for v in t]
out = {"releases": rels, "n_eval": a.n_eval, "n_cal": a.n_cal, "results": {}}
for q in [float(x) for x in a.qs.split(",")]:
    b = quantile_bias(gaps, q)
    for tau in [float(x) for x in a.taus.split(",")]:
        with torch.no_grad():
            for m, ws in zip(mods, w0):
                for r, w in zip(m.routers, ws):
                    r.weight.copy_(m.router_pub.weight + tau * (w - m.router_pub.weight))
        set_bias(mods, tau * b)
        key = f"q={q:g} tau={tau:g}"; out["results"][key] = {}
        line = f"{key:18s}"
        for d, ds in ev.items():
            res = eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=names.index(d) if d in names else None)
            mass = r3(torch.tensor(res["gate_mass"]).mean(0))
            out["results"][key][d] = {"ppl": res["ppl"], "mass_dist": mass, "top1_dist": r3(torch.tensor(res["routing_dist"]).mean(0))}
            line += f" | {d} ppl {res['ppl']:.3f} mass {mass}"
        print(line, flush=True)
        if a.out:
            json.dump(out, open(a.out, "w"), indent=1)

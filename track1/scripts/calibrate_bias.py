"""Public-data bias calibration for released experts (merge-time post-processing). EXPLORATORY evaluation on R0 runs.

Idea: an owner's router bias should make PUBLIC tokens stay on the public expert. That can be set from public data
alone, per layer, with no privacy cost (post-processing of the released router row):

    gap_{i,l}(x) = r_{i,l} . x - r_pub,l . x          on public tokens x, hidden states of the BASE model
    b_{i,l}      = min(0, -quantile_q(gap_{i,l}) - margin)

so that at every layer at most (1-q) of public tokens prefer expert i over the public expert. It needs only the public
calibration docs and the release itself, so each owner (or the merger) can do it independently.

For each set of releases: evaluate the merged model as released, then with calibrated biases for each q, under
soft gating (softmax over all experts) and hard gating (top-1 expert gets weight 1).
Calibration docs come from the public TRAIN split; evaluation uses held-out docs. q values here are a first look, not a
choice: any value used in DP runs has to be fixed on public or surrogate data.

  python scripts/calibrate_bias.py --public_router P --set learned=REL_RESP,REL_GEN --q 0.99 0.999 --out X.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import batches, eval_sample_seed, load_docs
from flexdp.eval.hooks import capture_router_logits
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.load import load_merged, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--set", action="append", required=True, help="name=release_dir[,release_dir...]")
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--q", type=float, nargs="+", default=[0.99, 0.999])
ap.add_argument("--soft_margin", type=float, default=2.0, help="extra margin tried under soft gating (0 is always tried)")
ap.add_argument("--n_cal", type=int, default=300)
ap.add_argument("--n_eval", type=int, default=500)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--out", default=None)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dev == "cuda"
tok, pad = tokenizer_for(a.base)
PUB = f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]"
r3 = lambda t: [round(float(v), 3) for v in t]
out = {"args": vars(a)}
OFF = -30.0  # bias that switches an expert off (gate weight ~1e-13), so hidden states equal the base model's


def set_gating(model, mode):
    k, sm = {"soft": (-1, "all_then_topk"), "hard": (1, "topk_then_softmax")}[mode]
    for m in moe_modules(model):
        m.gating.top_k, m.gating.softmax_mode = k, sm


def set_bias(mods, bias):  # bias [L, n_owners]
    with torch.no_grad():
        for l, m in enumerate(mods):
            for i, r in enumerate(m.routers):
                r.bias.fill_(float(bias[l, i]))


for spec in a.set:
    name, rels = spec.split("=", 1)
    rels = rels.split(",")
    owners = [read_meta(d)["owner"] for d in rels]
    names = ["public"] + owners
    specs = {"public": PUB, "resp": f"jsonl:{a.data}/resp", "gen": f"jsonl:{a.data}/gen"}
    ev = {d: load_docs(s, "heldout", tok, a.seq_len, max_docs=a.n_eval, sample_seed=eval_sample_seed(s)) for d, s in specs.items()}
    cal = load_docs(PUB, "train", tok, a.seq_len, max_docs=a.n_cal, sample_seed=0)
    model = load_merged(a.base, a.public_router, rels, device=dev)
    mods = moe_modules(model)
    released = torch.tensor([[float(r.bias) for r in m.routers] for m in mods])  # [L, n]

    # ---- gaps on public calibration tokens with every owner expert switched off (= base hidden states)
    set_gating(model, "soft")
    set_bias(mods, torch.full_like(released, OFF))
    gaps = []
    with torch.no_grad():
        for ids, attn in batches(cal, a.bs, pad):
            ids, attn = ids.to(dev), attn.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                with capture_router_logits(model) as cap:
                    model(input_ids=ids, attention_mask=attn)
                    rl = cap.logits().float()                      # [L,B,T,E]
            g = (rl[..., 1:] - OFF) - rl[..., :1]                  # owner logit without its bias, minus the public logit
            gaps.append(g[:, attn.bool()].cpu())                   # [L, tokens, n]
    gaps = torch.cat(gaps, 1)
    o = out[name] = {"owners": owners, "releases": rels, "n_cal_tokens": gaps.shape[1], "released_bias_mean": r3(released.mean(0))}

    def run(tag, bias, modes=("soft", "hard")):
        set_bias(mods, bias)
        for mode in modes:
            set_gating(model, mode)
            key = f"{tag}/{mode}"; o[key] = {"bias_mean_per_owner": r3(bias.mean(0)), "bias_by_layer": [r3(b) for b in bias]}
            line = f"{name}/{key:22s}"
            for d, ds in ev.items():
                exp = names.index(d) if d in names else None
                r = eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=exp, device=dev, amp=amp)
                dist = torch.tensor(r["routing_dist"]).mean(0)
                o[key][d] = {"ppl": r["ppl"], "top1_dist": r3(dist), "mass_dist": r3(torch.tensor(r["gate_mass"]).mean(0)),
                             "public_top1_by_layer": r3(torch.tensor(r["routing_dist"])[:, 0])}
                line += f" | {d} ppl {r['ppl']:.3f} top1 {r3(dist)}"
            print(line, flush=True)

    run("released", released)
    for q in a.q:
        thr = torch.quantile(gaps, q, dim=1)                       # [L, n]
        run(f"q{q:g}", torch.clamp(-thr, max=0.0))
        if a.soft_margin:
            run(f"q{q:g}_m{a.soft_margin:g}", torch.clamp(-thr - a.soft_margin, max=0.0), modes=("soft",))
    del model
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)

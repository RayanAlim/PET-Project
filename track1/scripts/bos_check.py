"""Does the leading BOS token (Track 2 sequence format) distort router init? CPU-sized, init only, no training.

For public (C4), resp and gen docs it measures, at the MLP input of every layer:
  1. ||x|| at position 0 (BOS) vs positions >= 1, and the share of E||x||^2 that position 0 contributes
     (E||x||^2 sets the public scale s_l = c / E||x||^2).
  2. Router rows built WITH position 0 (current behaviour) vs WITHOUT it, and the 3-way / owner-vs-public routing
     accuracy and mean gate weight on the right expert for held-out tokens (positions >= 1) at init.
The base model is unchanged at init (LoRA B = 0), so base-model MLP inputs are exactly what the routers see."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import load_docs, make_collate
from flexdp.merge.load import load_base
from flexdp.model.router_init import _mlp_input_hooks, all_layers
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--n_init", type=int, default=200)
ap.add_argument("--n_eval", type=int, default=100)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--scale", type=float, default=10.0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
torch.manual_seed(0)
tok, pad = tokenizer_for(a.base)
col = make_collate(pad)
model = load_base(a.base, torch.float32, "cpu").eval()
layers = all_layers(model)
PUB = f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]"
SRC = {"public": (PUB, "train", "heldout"), "resp": (f"jsonl:{a.data}/resp", "router_init", "heldout"),
       "gen": (f"jsonl:{a.data}/gen", "router_init", "heldout")}


def run(ds, fn):
    """fn(X [L,B,T,h], attn [B,T]) for every batch."""
    store = {}
    with torch.no_grad(), _mlp_input_hooks(model, layers, lambda l, x: store.__setitem__(l, x.float())):
        for i in range(0, len(ds), a.bs):
            ids, attn = col([ds[j] for j in range(i, min(i + a.bs, len(ds)))])
            model(input_ids=ids, attention_mask=attn)
            fn(torch.stack([store[l] for l in layers]), attn)


stats = {}
for dom, (spec, init_split, _) in SRC.items():
    ds = load_docs(spec, init_split, tok, 256, max_docs=a.n_init, sample_seed=0)
    acc = {"sum_all": 0, "sum_rest": 0, "n": 0, "sq0": 0, "sq_rest": 0, "ntok_rest": 0, "norm0": 0, "norm_rest": 0, "bos_vec": 0}
    def fn(X, attn, acc=acc):
        m = attn.float()[None, :, :, None]                       # [1,B,T,1]
        rest = m.clone(); rest[:, :, 0] = 0
        acc["sum_all"] = acc["sum_all"] + ((X * m).sum(2) / m.sum(2)).sum(1)          # per-doc mean, summed over docs -> [L,h]
        acc["sum_rest"] = acc["sum_rest"] + ((X * rest).sum(2) / rest.sum(2)).sum(1)
        acc["n"] += X.shape[1]
        sq = X.pow(2).sum(-1)                                     # [L,B,T]
        acc["sq0"] = acc["sq0"] + sq[:, :, 0].sum(1)
        acc["sq_rest"] = acc["sq_rest"] + (sq * rest[..., 0]).sum((1, 2))
        acc["ntok_rest"] += rest.sum().item()
        acc["norm0"] = acc["norm0"] + sq[:, :, 0].sqrt().sum(1)
        acc["norm_rest"] = acc["norm_rest"] + (sq.sqrt() * rest[..., 0]).sum((1, 2))
        acc["bos_vec"] = acc["bos_vec"] + X[:, :, 0].sum(1)
    run(ds, fn)
    n, nt = acc["n"], acc["ntok_rest"]
    stats[dom] = {"mu_all": acc["sum_all"] / n, "mu_rest": acc["sum_rest"] / n,
                  "sq_all": (acc["sq0"] + acc["sq_rest"]) / (n + nt), "sq_rest": acc["sq_rest"] / nt,
                  "norm0": acc["norm0"] / n, "norm_rest": acc["norm_rest"] / nt, "bos_vec": acc["bos_vec"] / n,
                  "sq0_share": acc["sq0"] / (acc["sq0"] + acc["sq_rest"]), "mean_len": (n + nt) / n}
    print(f"[{dom}] n_docs={n} mean_len={(n + nt) / n:.1f}", flush=True)

r = lambda t: [round(float(v), 3) for v in t]
print("\n== norms at the MLP input, selected layers", [layers[i] for i in range(0, len(layers), max(1, len(layers) // 8))])
sel = slice(0, len(layers), max(1, len(layers) // 8))
out = {"base": a.base, "n_init": a.n_init, "n_eval": a.n_eval, "scale": a.scale}
for dom, s in stats.items():
    print(f"{dom:7s} ||x|| pos0   ", r(s["norm0"][sel]))
    print(f"{dom:7s} ||x|| pos>=1 ", r(s["norm_rest"][sel]))
    print(f"{dom:7s} pos0 share of sum ||x||^2", r(s["sq0_share"][sel]), " E||x||^2 all/rest ratio", r((s["sq_all"] / s["sq_rest"])[sel]))
    out[dom] = {"norm0": r(s["norm0"]), "norm_rest": r(s["norm_rest"]), "sq0_share": r(s["sq0_share"]),
                "sq_all_over_rest": r(s["sq_all"] / s["sq_rest"]), "mean_len": s["mean_len"]}
cos = torch.nn.functional.cosine_similarity
print("\n== router-row differences (mu_owner - mu_pub): cosine between WITH-pos0 and WITHOUT-pos0 versions; share of the WITH difference along the BOS vector")
for o in ("resp", "gen"):
    d_all = stats[o]["mu_all"] - stats["public"]["mu_all"]
    d_rest = stats[o]["mu_rest"] - stats["public"]["mu_rest"]
    bos = stats["public"]["bos_vec"]
    along = (d_all * bos).sum(-1) / bos.norm(dim=-1)
    print(f"{o:5s} cos(with, without)", r(cos(d_all, d_rest, dim=1)[sel]), " |d_with|/|d_without|", r((d_all.norm(dim=1) / d_rest.norm(dim=1))[sel]),
          " frac of |d_with| along BOS", r((along.abs() / d_all.norm(dim=1))[sel]))
    out[f"diff_{o}"] = {"cos_with_without": r(cos(d_all, d_rest, dim=1)), "norm_ratio": r(d_all.norm(dim=1) / d_rest.norm(dim=1)),
                        "frac_along_bos": r(along.abs() / d_all.norm(dim=1))}

# ---- init routing on held-out tokens (positions >= 1)
doms = ["public", "resp", "gen"]
variants = {"with_pos0": ("mu_all", "sq_all"), "without_pos0": ("mu_rest", "sq_rest")}
R = {}
for v, (mk, sk) in variants.items():
    s = a.scale / stats["public"][sk]                              # [L]
    R[v] = torch.stack([stats[d][mk] for d in doms], 1) * s[:, None, None]   # [L,3,h]
res = {v: {d: {"hit3": 0, "p3": 0, "hit2": 0, "p2": 0, "n": 0} for d in doms} for v in variants}
for di, dom in enumerate(doms):
    spec, _, ev_split = SRC[dom]
    ds = load_docs(spec, ev_split, tok, 256, max_docs=a.n_eval, sample_seed=1)
    def fn(X, attn, di=di, dom=dom):
        mk = attn.bool().clone(); mk[:, 0] = False
        for v in variants:
            lg = torch.einsum("lbth,leh->lbte", X, R[v])           # [L,B,T,3]
            c = res[v][dom]
            c["hit3"] = c["hit3"] + ((lg.argmax(-1) == di) & mk).sum((1, 2)).float()
            c["p3"] = c["p3"] + (lg.softmax(-1)[..., di] * mk).sum((1, 2))
            # two-expert view: public vs each owner (what an owner sees during training)
            others = [1, 2] if di == 0 else [di]
            h2 = p2 = 0
            for o in others:
                l2 = lg[..., [0, o]]
                want = 0 if di == 0 else 1
                h2 = h2 + ((l2.argmax(-1) == want) & mk).sum((1, 2)).float() / len(others)
                p2 = p2 + (l2.softmax(-1)[..., want] * mk).sum((1, 2)) / len(others)
            c["hit2"] = c["hit2"] + h2; c["p2"] = c["p2"] + p2
            c["n"] += mk.sum().item()
    run(ds, fn)
    print(f"[eval {dom}] done", flush=True)
print(f"\n== init routing on held-out tokens (pos >= 1), c={a.scale}, bias 0; mean over layers [min, max over layers]")
for v in variants:
    out[v] = {}
    for dom in doms:
        c = res[v][dom]; n = c["n"]
        f = lambda t: f"{(t / n).mean():.3f} [{(t / n).min():.3f}, {(t / n).max():.3f}]"
        print(f"{v:13s} {dom:7s} 3-way acc {f(c['hit3'])}  p(right) {f(c['p3'])} | vs-public acc {f(c['hit2'])}  p(right) {f(c['p2'])}")
        out[v][dom] = {k: r(c[k] / n) for k in ("hit3", "p3", "hit2", "p2")}
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)

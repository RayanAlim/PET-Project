"""Merge-time router built from class means and the PUBLIC covariance (LDA-style). EXPLORATORY evaluation on R0 runs.

Motivation: independently trained routers only learn "owner vs public", so two similar owners are confused after the
merge, while a jointly trained (oracle) router separates them much better. Can we get part of that from statistics
that a private pipeline already releases? Per layer l, with base-model hidden states x (MLP inputs):

    mu_pub, Sigma_pub   from public text                      (no privacy cost)
    mu_i                each owner's mean hidden state        (the same statistic the router init uses; in a DP recipe
                                                               it is released once through an accounted mechanism)
    LDA score           s_c(x) = x . Sigma^-1 mu_c - 1/2 mu_c . Sigma^-1 mu_c

Here the owner means are computed non-privately from the router_init split, so this is an upper bound for a DP version.

Reports
  1. token-level separability on held-out text: 3-way LDA accuracy and resp-vs-gen accuracy per layer
  2. what-if merges (soft gating), biases always set by public calibration at --q unless stated:
       released_cal      trained rows
       lda               rows r_pub + Sigma^-1 (mu_i - mu_pub), LDA bias (no calibration)
       lda_cal           same rows, public-calibrated bias
       trained+inter     trained rows + Sigma^-1 (mu_i - mean_j mu_j)   (inter-owner correction only), calibrated bias

  python scripts/lda_router_whatif.py --public_router P --releases REL_RESP REL_GEN --out X.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import batches, load_docs
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.load import load_merged, read_meta
from flexdp.merge.release import load_public_router
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--releases", nargs="+", required=True)
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--n_pub", type=int, default=400)
ap.add_argument("--n_init", type=int, default=300)
ap.add_argument("--n_eval", type=int, default=120)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--q", type=float, default=0.99)
ap.add_argument("--shrink", type=float, default=0.05, help="Sigma + shrink * tr(Sigma)/h * I")
ap.add_argument("--out", default=None)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dev == "cuda"
tok, pad = tokenizer_for(a.base)
PUB = f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]"
owners = [read_meta(d)["owner"] for d in a.releases]
names = ["public"] + owners
specs = {"public": PUB, **{o: f"jsonl:{a.data}/{o}" for o in owners}}
r3 = lambda t: [round(float(v), 3) for v in t]
OFF = -30.0

model = load_merged(a.base, a.public_router, a.releases, device=dev)
mods = moe_modules(model)
L, n = len(mods), len(owners)
r_pub = torch.stack([m.router_pub.weight[0].detach().double().cpu() for m in mods])             # [L,h]
rows0 = torch.stack([torch.stack([r.weight[0].detach().double().cpu() for r in m.routers]) for m in mods])  # [L,n,h]
bias0 = torch.tensor([[float(r.bias) for r in m.routers] for m in mods])
h = r_pub.shape[1]


def set_router(rows, bias):
    with torch.no_grad():
        for l, m in enumerate(mods):
            for i, r in enumerate(m.routers):
                r.weight.copy_(rows[l, i].to(r.weight.dtype).unsqueeze(0)); r.bias.fill_(float(bias[l, i]))


cur = {}
hooks = [m.register_forward_pre_hook(lambda mod, inp, l=l: cur.__setitem__(l, inp[0].detach())) for l, m in enumerate(mods)]


def hidden_batches(ds):
    """Yield per-layer hidden states [L, tokens, h] (float64, cpu) with all owner experts switched off (= base model)."""
    with torch.no_grad():
        for ids, attn in batches(ds, a.bs, pad):
            ids, attn = ids.to(dev), attn.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                model(input_ids=ids, attention_mask=attn)
            yield torch.stack([cur[l][attn.bool()].double().cpu() for l in range(L)])


# ---- statistics (experts off)
set_router(rows0, torch.full_like(bias0, OFF))
S1 = torch.zeros(L, h, dtype=torch.float64); S2 = torch.zeros(L, h, h, dtype=torch.float64); N = 0
pub_cal = load_docs(PUB, "train", tok, a.seq_len, max_docs=a.n_pub, sample_seed=0)
pub_x = []                                    # keep public calibration states projected later: store per-layer tokens (subsampled)
for X in hidden_batches(pub_cal):
    S1 += X.sum(1); S2 += torch.einsum("lth,ltk->lhk", X, X); N += X.shape[1]
    pub_x.append(X[:, ::4].float())           # every 4th token is enough for a 0.99 quantile
pub_x = torch.cat(pub_x, 1).double()          # [L, tokens/4, h]
mu_pub = S1 / N
Sigma = S2 / N - torch.einsum("lh,lk->lhk", mu_pub, mu_pub)
Sigma = Sigma + a.shrink * (Sigma.diagonal(dim1=1, dim2=2).mean(1))[:, None, None] * torch.eye(h, dtype=torch.float64)
mu = []
for o in owners:
    ds = load_docs(specs[o], "router_init", tok, a.seq_len, max_docs=a.n_init, sample_seed=0)
    s, c = torch.zeros(L, h, dtype=torch.float64), 0
    for X in hidden_batches(ds):
        s += X.sum(1); c += X.shape[1]
    mu.append(s / c)
mu = torch.stack(mu, 1)                                                           # [L,n,h]
P = torch.linalg.solve(Sigma, torch.cat([mu_pub[:, None], mu], 1).transpose(1, 2)).transpose(1, 2)   # [L,1+n,h] = Sigma^-1 mu_c
quad = (P * torch.cat([mu_pub[:, None], mu], 1)).sum(-1)                          # [L,1+n]  mu_c Sigma^-1 mu_c
out = {"args": vars(a), "owners": owners, "n_public_tokens": N}

# ---- 1. token-level separability on held-out text
ev = {d: load_docs(s, "heldout", tok, a.seq_len, max_docs=a.n_eval, sample_seed=0) for d, s in specs.items()}
sep = {}
for d, ds in ev.items():
    hit3 = torch.zeros(L); hit2 = torch.zeros(L); cnt = 0
    for X in hidden_batches(ds):
        s = torch.einsum("lth,lch->ltc", X, P) - 0.5 * quad[:, None, :]            # [L,tokens,1+n]
        hit3 += (s.argmax(-1) == names.index(d)).float().sum(1)
        if d in owners:
            hit2 += (s[..., 1:].argmax(-1) == owners.index(d)).float().sum(1)
        cnt += X.shape[1]
    sep[d] = {"lda3_acc_by_layer": r3(hit3 / cnt), "lda3_acc": float((hit3 / cnt).mean())}
    if d in owners:
        sep[d].update({"owner_vs_owner_acc_by_layer": r3(hit2 / cnt), "owner_vs_owner_acc": float((hit2 / cnt).mean())})
    print(f"separability on {d:7s}: 3-way LDA acc {sep[d]['lda3_acc']:.3f}" + (f", owner-vs-owner acc {sep[d]['owner_vs_owner_acc']:.3f}  by layer (every 3rd) {sep[d]['owner_vs_owner_acc_by_layer'][::3]}" if d in owners else ""), flush=True)
out["separability"] = sep
for hk in hooks:
    hk.remove()


def calibrate(rows):
    """Public-quantile bias for the given rows: b = min(0, -quantile_q((r_i - r_pub) . x)) over public tokens."""
    gap = torch.einsum("lth,lnh->ltn", pub_x, rows - r_pub[:, None])
    return torch.clamp(-torch.quantile(gap, a.q, dim=1), max=0.0).float()


lda_rows = r_pub[:, None] + (P[:, 1:] - P[:, :1])
lda_bias = (-0.5 * (quad[:, 1:] - quad[:, :1])).float()
inter = P[:, 1:] - P[:, 1:].mean(1, keepdim=True)                                 # Sigma^-1 (mu_i - mean_j mu_j)
variants = {"released": (rows0, bias0), "released_cal": (rows0, calibrate(rows0)),
            "lda": (lda_rows, lda_bias), "lda_cal": (lda_rows, calibrate(lda_rows)),
            "trained+inter": (rows0 + inter, calibrate(rows0 + inter))}
print(f"\n== what-if merges, soft gating, {a.n_eval} held-out docs per domain")
for v, (rows, bias) in variants.items():
    set_router(rows, bias)
    out[v] = {"bias_mean_per_owner": r3(bias.mean(0))}
    line = f"{v:14s}"
    for d, ds in ev.items():
        r = eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=names.index(d), device=dev, amp=amp)
        dist = torch.tensor(r["routing_dist"]).mean(0)
        out[v][d] = {"ppl": r["ppl"], "top1_dist": r3(dist), "mass_dist": r3(torch.tensor(r["gate_mass"]).mean(0))}
        line += f" | {d} ppl {r['ppl']:.3f} top1 {r3(dist)}"
    print(line, flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)

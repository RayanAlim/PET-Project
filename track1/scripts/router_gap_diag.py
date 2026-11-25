"""Router-gap diagnostics on released recipe-v4 experts (CPU, exploratory; no training, no privacy cost).

Two questions left open by the recipe-v4 run on the two-hospital data:

 (1) Related public text. The whitened router was built on C4 only and sends part of PubMed to the experts. Would a
     public sample that includes PubMed fix that? Variants of the per-owner router, all post-processing of the
     released rows with public data:
       released      the released rows and bias
       bias_mix      released rows, bias re-set (tighten only) to the q-quantile of the gap on a C4+PubMed token mix
       sigma_mix     direction re-whitened with the covariance of the C4+PubMed mix, standardised (kappa, q) on the mix
     For each: mean gate weight of the owner's expert (two-expert standalone gate, sigmoid of the gap) on held-out C4,
     PubMed and the owner's own text, and the token-level AUC of the gap, own text against PubMed.
     d (the DP estimate of mu_owner - mu_public) is recovered from the release as (Sigma_C4 + shrink*tr/h*I)(r_i - r_pub),
     up to a per-layer positive scale, which the standardisation removes.

 (2) Hospital against hospital. In the merge, how well does (gap_a - gap_b) tell owner a's text from owner b's:
     per token, per document (mean over the document's tokens), and with a causal running mean over the prefix?
     Also the three-way gate mass under per-token and prefix-mean logits.

Hidden states are the base model's router inputs (experts switched off), as in the router init. Held-out owner text is
used for measurement only; nothing here is a tuned setting of a DP run.
"""
import argparse, json
import torch
from flexdp.data.loaders import batches, load_docs
from flexdp.merge.load import load_merged, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--releases", nargs="+", required=True)
ap.add_argument("--public_spec", default="jsonl:data/track2_v2/public?train=c4[1000:],heldout=c4[:1000]")
ap.add_argument("--related_spec", default="jsonl:data/track2_v2/public?train=pubmed[1000:],heldout=pubmed[:1000]")
ap.add_argument("--owner", action="append", default=[], help="name=spec of an owner shard (held-out split is measured)")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--n_pub", type=int, default=200)
ap.add_argument("--n_eval", type=int, default=40)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--shrink", type=float, default=0.05)
ap.add_argument("--q", type=float, default=0.99)
ap.add_argument("--kappa", type=float, default=2.0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
tok, pad = tokenizer_for(a.base)
owners = [read_meta(d)["owner"] for d in a.releases]
ospec = dict(s.split("=", 1) for s in a.owner)
model = load_merged(a.base, a.public_router, a.releases, device="cpu")
mods = moe_modules(model)
L, n = len(mods), len(owners)
r_pub = torch.stack([m.router_pub.weight[0].detach().double() for m in mods])
rows0 = torch.stack([torch.stack([r.weight[0].detach().double() for r in m.routers]) for m in mods])   # [L,n,h]
bias0 = torch.tensor([[float(r.bias) for r in m.routers] for m in mods], dtype=torch.float64)       # [L,n]
h = r_pub.shape[1]
with torch.no_grad():
    for m in mods:
        for r in m.routers:
            r.bias.fill_(-30.0)                                                                      # experts off: base hidden states
cur = {}
for l, m in enumerate(mods):
    m.register_forward_pre_hook(lambda mod, inp, l=l: cur.__setitem__(l, inp[0].detach()))


@torch.no_grad()
def collect(spec, split, n_docs, keep_every=1):
    """Router inputs [L,T,h] float32 and the document index of every kept token [T]."""
    X, D, nd = [], [], 0
    for ids, attn in batches(load_docs(spec, split, tok, a.seq_len, max_docs=n_docs, sample_seed=0), a.bs, pad):
        model(input_ids=ids, attention_mask=attn)
        mask = attn.bool()
        doc = (torch.arange(ids.shape[0])[:, None] + nd).expand_as(ids)[mask]
        X.append(torch.stack([cur[l][mask].float() for l in range(L)])[:, ::keep_every]); D.append(doc[::keep_every]); nd += ids.shape[0]
    return torch.cat(X, 1), torch.cat(D)


def moments(X):
    mu = X.double().mean(1)
    S = torch.stack([torch.cov(X[l].double().T) for l in range(L)])
    return mu, S


def auc(pos, neg):
    """P(pos > neg), rank-based."""
    x = torch.cat([pos, neg]); r = torch.empty_like(x); r[x.argsort()] = torch.arange(1, len(x) + 1, dtype=x.dtype)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def gaps(X, rows, bias):                       # X [L,T,h] -> [L,T,n]
    return torch.stack([X[l].double() @ (rows[l] - r_pub[l][None]).T + bias[l][None] for l in range(L)])


c4_tr, _ = collect(a.public_spec, "train", a.n_pub, keep_every=2)
pm_tr, _ = collect(a.related_spec, "train", a.n_pub, keep_every=2)
m_ = min(c4_tr.shape[1], pm_tr.shape[1])
mix_tr = torch.cat([c4_tr[:, :m_], pm_tr[:, :m_]], 1)
n_c4_tr, n_pm_tr = c4_tr.shape[1], pm_tr.shape[1]
c4_tr = mix_tr[:, :m_]; del pm_tr                                                                     # views only: keep memory down
held = {"c4": collect(a.public_spec, "heldout", a.n_eval), "pubmed": collect(a.related_spec, "heldout", a.n_eval)}
for o in owners:
    held[o] = collect(ospec[o], "heldout", a.n_eval)
print({k: tuple(v[0].shape) for k, v in held.items()}, "train tokens c4/pubmed", n_c4_tr, n_pm_tr, flush=True)

_, S_c4 = moments(c4_tr)
_, S_mix = moments(mix_tr)
eye = torch.eye(h, dtype=torch.float64)
reg = lambda S: S + a.shrink * S.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye
d = torch.einsum("lhk,lnk->lnh", reg(S_c4), rows0 - r_pub[:, None])                                  # ~ mu_i - mu_pub, up to scale


def standardise(w, Xtr):                       # w [L,n,h] -> rows, bias with gap std kappa and q-quantile at 0 on Xtr
    rows, bias = torch.zeros_like(w), torch.zeros(L, n, dtype=torch.float64)
    for l in range(L):
        g = Xtr[l].double() @ w[l].T                                                                 # [T,n]
        k = a.kappa / g.std(0).clamp(min=1e-12)
        rows[l] = r_pub[l][None] + k[:, None] * w[l]; bias[l] = torch.clamp(-k * torch.quantile(g, a.q, dim=0), max=0.0)
    return rows, bias


variants = {"released": (rows0, bias0)}
g_mix = gaps(mix_tr, rows0, torch.zeros_like(bias0))
variants["bias_mix"] = (rows0, torch.minimum(bias0, -torch.quantile(g_mix, a.q, dim=1)))
w_mix = torch.linalg.solve(reg(S_mix), d.transpose(1, 2)).transpose(1, 2)
variants["sigma_mix"] = standardise(w_mix, mix_tr)
w_c4 = torch.linalg.solve(reg(S_c4), d.transpose(1, 2)).transpose(1, 2)
variants["recomputed_c4"] = standardise(w_c4, c4_tr)                                                 # sanity: should reproduce 'released'

out = {"args": vars(a), "owners": owners, "related": {}, "between_owners": {}}
print("\n(1) owner-expert gate weight (two-expert standalone gate), mean over layers and tokens")
for v, (rows, bias) in variants.items():
    G = {k: gaps(X, rows, bias) for k, (X, _) in held.items()}
    out["related"][v] = {}
    for i, o in enumerate(owners):
        w = {k: float(torch.sigmoid(g[..., i]).mean()) for k, g in G.items() if k in ("c4", "pubmed", o)}
        au = sum(auc(G[o][l, :, i], G["pubmed"][l, :, i]) for l in range(L)) / L
        ac = sum(auc(G[o][l, :, i], G["c4"][l, :, i]) for l in range(L)) / L
        out["related"][v][o] = {"gate": w, "auc_own_vs_pubmed": au, "auc_own_vs_c4": ac}
        print(f"{v:14s} {o:5s} c4 {w['c4']:.3f} pubmed {w['pubmed']:.3f} own {w[o]:.3f} | token AUC own vs pubmed {au:.3f}, own vs c4 {ac:.3f}", flush=True)

if n == 2:
    print("\n(2) hospital against hospital under the released routers: gap_a - gap_b, a's text positive")
    G = {o: gaps(held[o][0], rows0, bias0) for o in owners}                                          # [L,T,2]
    doc = {o: held[o][1] for o in owners}

    def prefix_mean(g, dd):                    # causal running mean within each document; g [L,T,n]
        o_ = torch.zeros_like(g)
        for i in dd.unique():
            m = dd == i
            o_[:, m] = g[:, m].cumsum(1) / torch.arange(1, int(m.sum()) + 1, dtype=g.dtype)[None, :, None]
        return o_

    def doc_mean(x, dd):                       # x [T] -> [docs]
        return torch.stack([x[dd == i].mean() for i in dd.unique()])

    P = {o: prefix_mean(G[o], doc[o]) for o in owners}
    a_, b_ = owners
    res = {}
    for name, src in (("token", G), ("prefix_mean", P)):
        res[name] = sum(auc(src[a_][l, :, 0] - src[a_][l, :, 1], src[b_][l, :, 0] - src[b_][l, :, 1]) for l in range(L)) / L
    res["document"] = sum(auc(doc_mean(G[a_][l, :, 0] - G[a_][l, :, 1], doc[a_]), doc_mean(G[b_][l, :, 0] - G[b_][l, :, 1], doc[b_])) for l in range(L)) / L
    print("AUC, mean over layers: " + ", ".join(f"{k} {v:.3f}" for k, v in res.items()))
    out["between_owners"]["auc"] = res
    for name, src in (("token", G), ("prefix_mean", P)):
        for i, o in enumerate(owners):
            p = torch.softmax(torch.cat([torch.zeros_like(src[o][..., :1]), src[o]], -1), -1).mean((0, 1))
            out["between_owners"][f"mass_{name}_{o}"] = [round(float(x), 3) for x in p]
            print(f"three-way gate mass on {o} text, {name} logits (public, {a_}, {b_}): {[round(float(x), 3) for x in p]}")
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)

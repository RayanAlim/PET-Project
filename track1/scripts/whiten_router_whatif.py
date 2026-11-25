"""Whitened router rows as POST-PROCESSING of released experts (what-if; no training, no owner statistics).

Background (NOTES.md, 2026-11-24): under DP the released router rows separate owner text from public text by about
one logit, while the experts need a gate weight below ~0.1 on public text; the router is the binding constraint.
The released row of owner i in layer l is, up to the DP-SGD walk, s_l * (noisy mean hidden state of the owner), and
the public row is s_l * mu_pub with s_l = ||r_pub||^2 / c (flexdp/model/router_init.py: layer_scales). So

    d_l = (r_i - r_pub) / s_l          is a DP estimate of  mu_i - mu_pub,

and with the PUBLIC covariance Sigma_l of base-model hidden states the LDA direction is Sigma_l^-1 d_l. Rows

    r_i' = r_pub + (Sigma_l + shrink * tr(Sigma_l)/h * I)^-1 d_l,      b_i' = min(0, -quantile_q(gap on public tokens))

A second family ("wmatch", --margins) keeps the gate the expert was TRAINED with on its own text. The expert's
LoRA update was learned at some gate weight w (FFN output = public FFN + w * update), so a router that suddenly
gives the expert a much larger weight on owner text over-applies the update. With w_l = Sigma^-1 d_l:

    G_l  = (r_i - r_pub) . (mu_pub + d_l) + b_trained      predicted owner-mean gap under the released router
    A_l  = w_l . (mu_pub + d_l)                            predicted owner-mean score in the whitened direction
    Q_l  = q-quantile of w_l . x over public tokens
    r_i' = r_pub + tau_l w_l,  tau_l = (G_l + m) / (A_l - Q_l),   b_i' = min(0, -m - tau_l Q_l)

so the predicted owner-mean gap stays G_l while the public q-quantile token sits at gap -m (gate weight sigmoid(-m)
with two experts). Layers with A_l <= Q_l (no separation in the whitened direction) keep the released row with its
public-calibrated bias. Everything is computed from released rows and public text.

Both families use only (a) the released rows, which are already outputs of accounted mechanisms, and (b) public text. That is
post-processing: no extra privacy cost, and nothing here reads owner data to BUILD the rows. Owner held-out text is
read only to report what the change would do; shrink and q must be chosen on the stand-in domain or on public data.

  python scripts/whiten_router_whatif.py --public_router P --public_spec SPEC --owner name=SPEC [--owner ...] \
      --releases REL [REL ...] --shrinks 0.01,0.05,0.2 --qs 0.99,0.999 --out X.json
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import batches, load_docs
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.load import load_merged, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--releases", nargs="+", required=True)
ap.add_argument("--public_spec", default="jsonl:data/track2_v2/public?train=c4[1000:],heldout=c4[:1000]")
ap.add_argument("--owner", action="append", default=[], help="name=spec of an owner shard (held-out split is evaluated)")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--scale", type=float, default=None, help="router_init.scale c of the releases (default: from meta.json)")
ap.add_argument("--n_pub", type=int, default=400)
ap.add_argument("--n_eval", type=int, default=48)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--shrinks", default="0.01,0.05,0.2")
ap.add_argument("--qs", default="0.99,0.999")
ap.add_argument("--kappas", default="", help="comma list: adds the 'wstd' variants (whitened direction, gap standardised on public tokens: std kappa, q-quantile at 0; the rule of router_init.whiten in the trainer)")
ap.add_argument("--margins", default="", help="comma list of m: adds the 'wmatch' variants (see docstring)")
ap.add_argument("--out", default=None)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dev == "cuda"
tok, pad = tokenizer_for(a.base)
metas = [read_meta(d) for d in a.releases]
owners = [m["owner"] for m in metas]
c = a.scale or float((metas[0].get("router_init") or {}).get("scale") or (metas[0].get("config") or {}).get("router_init", {}).get("scale"))
specs = {"public": a.public_spec, **dict(s.split("=", 1) for s in a.owner)}
names = ["public"] + owners
r3 = lambda t: [round(float(v), 3) for v in t]

model = load_merged(a.base, a.public_router, a.releases, device=dev)
mods = moe_modules(model)
L, n = len(mods), len(owners)
r_pub = torch.stack([m.router_pub.weight[0].detach().double().cpu() for m in mods])             # [L,h]
rows0 = torch.stack([torch.stack([r.weight[0].detach().double().cpu() for r in m.routers]) for m in mods])  # [L,n,h]
bias0 = torch.tensor([[float(r.bias) for r in m.routers] for m in mods])
h = r_pub.shape[1]
s = (r_pub ** 2).sum(1) / c                                                                      # [L] public scales


def set_router(rows, bias):
    with torch.no_grad():
        for l, m in enumerate(mods):
            for i, r in enumerate(m.routers):
                r.weight.copy_(rows[l, i].to(r.weight.dtype).unsqueeze(0)); r.bias.fill_(float(bias[l, i]))


# ---- public second moments of base-model hidden states (experts switched off)
cur = {}
hooks = [m.register_forward_pre_hook(lambda mod, inp, l=l: cur.__setitem__(l, inp[0].detach())) for l, m in enumerate(mods)]
set_router(rows0, torch.full_like(bias0, -30.0))
S1 = torch.zeros(L, h, dtype=torch.float64); S2 = torch.zeros(L, h, h, dtype=torch.float64); N = 0
pub_x = []
with torch.no_grad():
    for ids, attn in batches(load_docs(a.public_spec, "train", tok, a.seq_len, max_docs=a.n_pub, sample_seed=0), a.bs, pad):
        ids, attn = ids.to(dev), attn.to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            model(input_ids=ids, attention_mask=attn)
        X = torch.stack([cur[l][attn.bool()].double().cpu() for l in range(L)])
        S1 += X.sum(1); S2 += torch.einsum("lth,ltk->lhk", X, X); N += X.shape[1]
        pub_x.append(X[:, ::4].float())
for hk in hooks:
    hk.remove()
pub_x = torch.cat(pub_x, 1).double()
mu_pub = S1 / N
Sigma = S2 / N - torch.einsum("lh,lk->lhk", mu_pub, mu_pub)
tr = Sigma.diagonal(dim1=1, dim2=2).mean(1)
d = (rows0 - r_pub[:, None]) / s[:, None, None]                                                  # [L,n,h] ~ mu_i - mu_pub
print(f"public tokens {N}; c={c}; cos(r_pub, mu_pub) by layer (every 5th) {r3(torch.nn.functional.cosine_similarity(r_pub, mu_pub, dim=1)[::5])}")


def calibrate(rows, q):
    gap = torch.einsum("lth,lnh->ltn", pub_x, rows - r_pub[:, None])
    return torch.clamp(-torch.quantile(gap, q, dim=1), max=0.0).float()


def pub_gap_stats(rows):
    gap = torch.einsum("lth,lnh->ltn", pub_x, rows - r_pub[:, None])
    return gap.mean(1), gap.std(1)                                                               # [L,n] each


variants = {"released": (rows0, bias0)}
ONLY = os.environ.get("WHITEN_ONLY_MATCH") == "1"       # skip the plain 'whiten' rows (already run) to save CPU time
for q in [float(v) for v in a.qs.split(",")]:
    variants[f"released_q{q}"] = (rows0, calibrate(rows0, q))
    for g in [float(v) for v in a.shrinks.split(",")]:
        Sg = Sigma + g * tr[:, None, None] * torch.eye(h, dtype=torch.float64)
        w = torch.linalg.solve(Sg, d.transpose(1, 2)).transpose(1, 2)                            # [L,n,h]
        rows = r_pub[:, None] + w
        if not ONLY:
            variants[f"whiten_g{g}_q{q}"] = (rows, calibrate(rows, q))

for kappa in [float(v) for v in a.kappas.split(",") if v]:
    for q in [float(v) for v in a.qs.split(",")]:
        for g in [float(v) for v in a.shrinks.split(",")]:
            Sg = Sigma + g * tr[:, None, None] * torch.eye(h, dtype=torch.float64)
            w = torch.linalg.solve(Sg, d.transpose(1, 2)).transpose(1, 2)
            gap = torch.einsum("lth,lnh->ltn", pub_x, w)
            k = kappa / gap.std(1).clamp(min=1e-12)                                              # [L,n]
            variants[f"wstd_g{g}_q{q}_k{kappa}"] = (r_pub[:, None] + k[..., None] * w, torch.clamp(-k * torch.quantile(gap, q, dim=1), max=0.0).float())
margins = [float(v) for v in a.margins.split(",") if v]
if margins:
    from safetensors.torch import load_file
    b_tr = torch.zeros(L, n, dtype=torch.float64)
    for i, rel in enumerate(a.releases):
        f = os.path.join(rel, "router_trained.safetensors")
        t = load_file(f if os.path.exists(f) else os.path.join(rel, "router.safetensors"))
        for l in range(L):
            b_tr[l, i] = float(t[f"layers.{l}.router.bias"])
    mu_own = mu_pub[:, None] + d                                                                 # [L,n,h] DP estimate
    G = ((rows0 - r_pub[:, None]) * mu_own).sum(-1) + b_tr                                       # [L,n]
    out_match = {"G_by_layer": [r3(x) for x in G.T], "b_trained_mean": r3(b_tr.mean(0))}
    for q in [float(v) for v in a.qs.split(",")]:
        cal0 = calibrate(rows0, q).double()
        for g in [float(v) for v in a.shrinks.split(",")]:
            Sg = Sigma + g * tr[:, None, None] * torch.eye(h, dtype=torch.float64)
            w = torch.linalg.solve(Sg, d.transpose(1, 2)).transpose(1, 2)
            A = (w * mu_own).sum(-1)
            Q = torch.quantile(torch.einsum("lth,lnh->ltn", pub_x, w), q, dim=1)                  # [L,n]
            for m in margins:
                ok = (A - Q) > 1e-6
                tau = torch.where(ok, (G + m) / (A - Q).clamp(min=1e-6), torch.zeros_like(A)).clamp(min=0.0)
                ok = ok & (tau > 0)
                rows = torch.where(ok[..., None], r_pub[:, None] + tau[..., None] * w, rows0)
                bias = torch.where(ok, torch.clamp(-m - tau * Q, max=0.0), cal0).float()
                variants[f"wmatch_g{g}_q{q}_m{m}"] = (rows, bias)
                out_match[f"g{g}_q{q}_m{m}"] = {"layers_used": int(ok.sum()), "tau_median": float(tau[ok].median()) if ok.any() else None,
                                                "A_minus_Q_by_layer": [r3(x) for x in (A - Q).T]}
    print(f"wmatch: predicted owner-mean gap G under the released router, mean over layers {r3(G.mean(0))}; "
          + "; ".join(f"{k}: {v['layers_used']}/{L * n} layers, tau~{v['tau_median']:.3g}" for k, v in out_match.items() if isinstance(v, dict)))

ev = {dn: load_docs(sp, "heldout", tok, a.seq_len, max_docs=a.n_eval, sample_seed=0) for dn, sp in specs.items()}
set_router(rows0, torch.full_like(bias0, -30.0))
base = {dn: eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=0, device=dev, amp=amp)["ppl"] for dn, ds in ev.items()}
out = {"args": vars(a), "owners": owners, "c": c, "n_public_tokens": N, "base_ppl": base}
if margins:
    out["wmatch"] = out_match
print("base ppl " + " ".join(f"{k} {v:.3f}" for k, v in base.items()), flush=True)
for v, (rows, bias) in variants.items():
    set_router(rows, bias)
    gm, gs = pub_gap_stats(rows)
    out[v] = {"bias_mean_per_owner": r3(bias.mean(0)), "public_gap_std_mean_per_owner": r3(gs.mean(0))}
    line = f"{v:22s}"
    for dn, ds in ev.items():
        r = eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=names.index(dn) if dn in names else 0, device=dev, amp=amp)
        mass = torch.tensor(r["gate_mass"]).mean(0)
        out[v][dn] = {"ppl": r["ppl"], "mass_dist": r3(mass), "top1_dist": r3(torch.tensor(r["routing_dist"]).mean(0))}
        line += f" | {dn} {r['ppl']:.3f} ({100 * (r['ppl'] / base[dn] - 1):+.1f}%) mass {r3(mass)}"
    print(line, flush=True)
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)

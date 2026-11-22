"""Oracle-router ceiling for a merge of already-released experts. EXPLORATORY DIAGNOSTIC, NOT A RECIPE.

Question: can ANY linear token-level router separate the owners, given the experts as released?
Take the merged model, freeze everything except the owners' router rows and biases, and train those jointly with the
LM loss on a mix of public text and BOTH owners' training text. No real deployment can do this (owners never see each
other's data, and it is non-private), so the result is an upper bound for what independent training plus any merge-time
calibration could reach. It looks at owner data of NON-private (R0) runs: nothing here may be used to pick
hyperparameters for DP runs.

Reports ppl, top-1 share and gate mass per domain, before and after, under soft gating (softmax over all experts, as
trained) and hard gating (top-1 expert gets weight 1).

  python scripts/oracle_router.py --public_router P --set learned=REL_RESP,REL_GEN [--set fixed=...] --out X.json
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from flexdp.data.loaders import eval_sample_seed, load_docs, make_collate
from flexdp.eval.quick_eval import eval_domain
from flexdp.merge.load import load_merged, read_meta
from flexdp.model.upcycle import moe_modules
from flexdp.train.losses import per_sequence_loss
from flexdp.train.trainer import tokenizer_for

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="HuggingFaceTB/SmolLM2-135M")
ap.add_argument("--public_router", required=True)
ap.add_argument("--set", action="append", required=True, help="name=release_dir,release_dir")
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--seq_len", type=int, default=256)
ap.add_argument("--n_train", type=int, default=3000, help="training docs per domain for the oracle")
ap.add_argument("--n_eval", type=int, default=500)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=1e-3, help="same as the router lr used in expert training")
ap.add_argument("--free_bias", type=int, default=1, help="1: biases are trained without the <=0 clamp")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
amp = dev == "cuda"
tok, pad = tokenizer_for(a.base)
col = make_collate(pad)
PUB = f"jsonl:{a.data}/public?train=c4[1000:],heldout=c4[:1000]"
r3 = lambda t: [round(float(v), 3) for v in t]
out = {"args": vars(a), "device": dev}


def set_gating(model, mode):
    k, sm = {"soft": (-1, "all_then_topk"), "hard": (1, "topk_then_softmax")}[mode]
    for m in moe_modules(model):
        m.gating.top_k, m.gating.softmax_mode = k, sm


def evaluate(model, ev, names, tag):
    res = {}
    for mode in ("soft", "hard"):
        set_gating(model, mode)
        line = f"{tag}/{mode:4s}"
        res[mode] = {}
        for d, ds in ev.items():
            r = eval_domain(model, ds, pad, batch_size=a.bs, expected_expert=names.index(d), device=dev, amp=amp)
            dist = torch.tensor(r["routing_dist"]).mean(0)
            res[mode][d] = {"ppl": r["ppl"], "acc": r["routing_acc_mean"], "mass": r["gate_mass_mean"], "top1_dist": r3(dist),
                            "acc_per_layer": r3(r["routing_acc_per_layer"])}
            line += f" | {d} ppl {r['ppl']:.3f} top1 {r3(dist)}"
        print(line, flush=True)
    set_gating(model, "soft")
    return res


for spec in a.set:
    name, rels = spec.split("=", 1)
    rels = rels.split(",")
    owners = [read_meta(d)["owner"] for d in rels]
    names = ["public"] + owners
    specs = {"public": PUB, **{o: f"jsonl:{a.data}/{o}" for o in owners}}
    ev = {d: load_docs(s, "heldout", tok, a.seq_len, max_docs=a.n_eval, sample_seed=eval_sample_seed(s)) for d, s in specs.items()}
    tr = {d: load_docs(s, "train", tok, a.seq_len, max_docs=a.n_train, sample_seed=a.seed) for d, s in specs.items()}
    model = load_merged(a.base, a.public_router, rels, device=dev)
    mods = moe_modules(model)
    o = out[name] = {"owners": owners, "releases": rels}
    o["before"] = evaluate(model, ev, names, f"{name}/as-released")

    # ---- train only the owners' router rows (+ biases) on the mixed stream
    params = []
    for m in mods:
        for r in m.routers:
            r.weight.requires_grad_(True); r.bias.requires_grad_(True)
            params += [r.weight, r.bias]
    w0 = [p.detach().clone() for p in params]
    items = [(d, i) for d in tr for i in range(len(tr[d]))]
    g = torch.Generator().manual_seed(a.seed)
    steps = int(math.ceil(len(items) / a.bs * a.epochs))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    model.train()  # no dropout in these models; experts stay frozen (requires_grad False)
    t0, step, order = time.time(), 0, []
    while step < steps:
        if not order:
            order = torch.randperm(len(items), generator=g).tolist()
        idx, order = order[:a.bs], order[a.bs:]
        ids, attn = col([tr[d][i] for d, i in (items[j] for j in idx)])
        ids, attn = ids.to(dev), attn.to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=ids, attention_mask=attn).logits
        loss = per_sequence_loss(logits, ids, attn).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step(); step += 1
        if not a.free_bias:
            with torch.no_grad():
                for m in mods:
                    for r in m.routers:
                        r.bias.clamp_(max=0.0)
        if step % 50 == 0 or step == steps:
            print(f"{name} oracle step {step}/{steps} loss={loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
    for p in params:
        p.requires_grad_(False)
    model.eval()
    o["train"] = {"steps": steps, "final_loss": loss.item(), "seconds": time.time() - t0,
                  "bias_mean": {ow: float(torch.stack([m.routers[i].bias for m in mods]).mean()) for i, ow in enumerate(owners)},
                  "row_move_rel": float(sum((p - q).norm() for p, q in zip(params, w0)) / sum(q.norm() for q in w0))}
    o["after"] = evaluate(model, ev, names, f"{name}/oracle")
    del model, opt
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)

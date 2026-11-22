"""DP router tuning after the merge.

Why: experts are trained independently against the public expert, so their routers never learn to tell one owner from
another, and the merge of two similar owners mis-routes (NOTES.md, 2026-11-22). FlexOlmo's optional fix (paper §3.3.3)
tunes all router rows jointly after merging, on proxy public data. Here the owners' own data is used, privately:

  every round t, for each owner i (own data D_i, N_i docs, Poisson rate q_i = logical_batch / N_i):
      g_j   = gradient of doc j's mean token loss w.r.t. ALL owners' router rows (nothing else is trainable)
      G_i   = ( sum_j clip(g_j, C) + N(0, sigma_i^2 C^2 I) ) / logical_batch
  G_pub = plain mean gradient on a public batch (public data, no privacy cost)
  rows <- Adam( mean(G_1, ..., G_n, G_pub) )

Each G_i is a subsampled Gaussian mechanism on owner i's data only; the other inputs (the merged model, the current
rows, public text) are public or the output of earlier DP steps. Owner i's cost for this stage is the composition of
`steps` such mechanisms (sigma_i, q_i), and it composes with whatever the owner already spent on its expert
(`prior_history`, same RDP ledger). The released object is the tuned rows of all owners.

This is a synchronous, multi-round protocol (owners must be online together), which FlexOlmo's merge does not need.
It is an optional stage; recipes that use it must say so.

Non-negotiables kept: one doc = one sample, per-sample loss = that doc's mean token loss, Poisson sampling, one flat
clip over all trainable parameters, frozen parameters have requires_grad=False, eps comes from the accountant.
Router biases are NOT trained here: they are set afterwards from public data (flexdp/merge/calibrate.py).
"""
import math, time
import torch

from flexdp.data.loaders import make_collate
from flexdp.model.upcycle import moe_modules
from flexdp.train.dp import init_sigma_for, rdp_eps
from flexdp.train.losses import per_sequence_loss


def router_rows(model):
    """The trainable set of this stage: every owner's router weight at every layer."""
    return [r.weight for m in moe_modules(model) for r in m.routers]


def set_only_rows_trainable(model):
    for p in model.parameters():
        p.requires_grad_(False)
    rows = router_rows(model)
    for p in rows:
        p.requires_grad_(True)
    return rows


def poisson_indices(n, q, gen):
    return torch.nonzero(torch.rand(n, generator=gen) < q).flatten().tolist()


def clipped_sum(gsm, params, ds, idx, collate, clip, phys, dev, amp):
    """sum_j clip(g_j, C) over docs `idx` (clip=None: plain sum). Returns (list like params, per-sample norms, losses).
    `gsm` is an Opacus GradSampleModule in train mode whose only trainable parameters are `params`."""
    acc = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    norms, losses = [], []
    for s in range(0, len(idx), phys):
        ids, attn = collate([ds[j] for j in idx[s:s + phys]])
        ids, attn = ids.to(dev), attn.to(dev)
        gsm.zero_grad(set_to_none=True)                       # also clears grad_sample
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            logits = gsm(input_ids=ids, attention_mask=attn).logits
        lv = per_sequence_loss(logits, ids, attn)             # [b], each doc's own mean token loss
        lv.mean().backward()                                  # loss_reduction="mean" => grad_sample_j = d lv_j / d theta
        gs = []
        for p in params:
            g = p.grad_sample
            assert torch.is_tensor(g) and g.shape[0] == ids.shape[0], "missing per-sample gradient for a router row"
            gs.append(g.float())
        nrm = torch.sqrt(sum(g.flatten(1).pow(2).sum(1) for g in gs))
        f = torch.ones_like(nrm) if clip is None else (clip / (nrm + 1e-6)).clamp(max=1.0)
        for a, g in zip(acc, gs):
            a += torch.einsum("b,b...->...", f, g)
        norms += nrm.tolist(); losses += lv.detach().float().tolist()
    gsm.zero_grad(set_to_none=True)
    return acc, norms, losses


def noisy_mean(acc, n, clip, sigma, expected_bs, gen):
    """(sum + N(0, (sigma*clip)^2)) / expected_bs for a private owner; plain mean (sum / n) if sigma is None."""
    if sigma is None:
        return [a / max(1, n) for a in acc]
    return [(a + sigma * clip * torch.randn(a.shape, generator=gen).to(a.device)) / expected_bs for a in acc]


def tune_routers(model, owner_ds, public_ds, pad, rt, dev="cpu", amp=False, prior_history=None, log=print, tracker=None):
    """owner_ds: {owner: DocDataset} in the model's expert order. rt: the `router_tune` config block.
    Returns info (per-owner accounting included). The model is left in eval mode with tuned rows, all frozen."""
    from opacus import GradSampleModule
    from flexdp.train.trainer import lr_lambda
    owners = list(owner_ds)
    private = rt.get("target_eps") is not None or rt.get("noise_multiplier") is not None
    logical = int(rt.get("logical_batch", 256))
    phys = int(rt.get("physical_batch", 32))
    pub_bs = int(rt.get("public_batch", 64))
    gen = torch.Generator().manual_seed(int(rt.get("seed", 0)))
    collate = make_collate(pad)
    N = {o: len(owner_ds[o]) for o in owners}
    q = {o: min(1.0, logical / N[o]) for o in owners}
    steps = int(rt.get("steps") or math.ceil(float(rt.get("epochs", 2)) * min(N.values()) / logical))
    delta = {o: float(rt.get("delta") or min(1e-6, 1.0 / (10 * N[o]))) for o in owners}

    params = set_only_rows_trainable(model)
    start = [p.detach().clone() for p in params]
    model.train()                                             # Opacus hooks only fire in train mode (no dropout here)
    gsm = GradSampleModule(model, loss_reduction="mean")
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == len(params), "only router rows may be trainable in this stage"

    # clip norm: fixed number, or the median per-sample gradient norm on PUBLIC docs (no owner data involved)
    C = rt.get("max_grad_norm", "public_median")
    pub_order = torch.randperm(len(public_ds), generator=gen).tolist()
    if C == "public_median":
        _, pn, _ = clipped_sum(gsm, params, public_ds, pub_order[:int(rt.get("clip_calibration_docs", 64))], collate, None, phys, dev, amp)
        C = float(torch.tensor(pn).median())
        clip_source = f"median per-sample router-gradient norm on {len(pn)} public docs"
    else:
        C, clip_source = float(C), "config"

    sigma = {o: None for o in owners}
    if private:
        for o in owners:
            sigma[o] = float(rt["noise_multiplier"]) if rt.get("noise_multiplier") is not None else \
                init_sigma_for(float(rt["target_eps"]), delta[o], q[o], steps)
    opt = torch.optim.AdamW(params, lr=float(rt.get("lr", 1e-3)), weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(steps, int(float(rt.get("warmup_frac", 0.03)) * steps)))
    log(f"[router-tune] owners={owners} N={N} q={ {o: round(v, 5) for o, v in q.items()} } steps={steps} C={C:.4g} ({clip_source}) "
        f"sigma={sigma} private={private}")
    t0, pub_pos, stats = time.time(), 0, {o: {"n": 0, "clipped": 0, "empty": 0} for o in owners}
    for step in range(1, steps + 1):
        parts, rec = [], {}
        for o in owners:
            idx = poisson_indices(N[o], q[o], gen)
            if idx:
                acc, norms, losses = clipped_sum(gsm, params, owner_ds[o], idx, collate, C if private else None, phys, dev, amp)
            else:
                acc, norms, losses = [torch.zeros_like(p, dtype=torch.float32) for p in params], [], []
                stats[o]["empty"] += 1
            stats[o]["n"] += len(idx); stats[o]["clipped"] += sum(1 for v in norms if v > C)
            parts.append(noisy_mean(acc, len(idx), C, sigma[o], logical, gen))
            if losses:
                rec[f"loss_{o}"] = sum(losses) / len(losses); rec[f"gnorm_{o}"] = float(torch.tensor(norms).median())
        if pub_bs > 0:
            if pub_pos + pub_bs > len(pub_order):
                pub_order, pub_pos = torch.randperm(len(public_ds), generator=gen).tolist(), 0
            idx = pub_order[pub_pos:pub_pos + pub_bs]; pub_pos += pub_bs
            acc, _, losses = clipped_sum(gsm, params, public_ds, idx, collate, None, phys, dev, amp)
            parts.append(noisy_mean(acc, len(idx), None, None, None, None))
            rec["loss_public"] = sum(losses) / len(losses)
        for i, p in enumerate(params):
            p.grad = (sum(part[i] for part in parts) / len(parts)).to(p.dtype)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if step % int(rt.get("log_every", 10)) == 0 or step in (1, steps):
            rec["lr"] = sched.get_last_lr()[0]
            if private:
                rec.update({f"eps_{o}": rdp_eps([(sigma[o], q[o], step)], delta[o]) for o in owners})
            if tracker is not None:
                tracker.log(rec, step=step)
            log(f"[router-tune] step {step}/{steps} " + " ".join(f"{k}={v:.4g}" for k, v in rec.items()) + f" {time.time() - t0:.0f}s")
    try:
        gsm._close()                                          # drop the Opacus hooks
    except Exception:
        pass
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    prior_history = prior_history or {}
    info = {"owners": owners, "private": private, "steps": steps, "logical_batch": logical, "public_batch": pub_bs,
            "lr": float(rt.get("lr", 1e-3)), "max_grad_norm": C, "max_grad_norm_source": clip_source, "seed": int(rt.get("seed", 0)),
            "accountant": "opacus_rdp_interim", "wall_s": time.time() - t0,
            "row_move_rel": float(sum((p - s).norm() for p, s in zip(params, start)) / sum(s.norm() for s in start)),
            "trained_params": "router rows of all owner experts (weights only); biases set afterwards from public data",
            "per_owner": {}}
    for o in owners:
        prior = [tuple(h) for h in prior_history.get(o) or []]
        d = {"n_docs": N[o], "sample_rate": q[o], "delta": delta[o], "noise_multiplier": sigma[o],
             "sampled_total": stats[o]["n"], "clipped_frac": stats[o]["clipped"] / max(1, stats[o]["n"]), "empty_batches": stats[o]["empty"]}
        if private:
            hist = [(sigma[o], q[o], steps)]
            d.update({"eps_router_tuning": rdp_eps(hist, delta[o]), "accountant_history": [list(h) for h in hist],
                      # total for this owner only exists if its expert came out of an accounted mechanism too
                      "eps_total": rdp_eps(prior + hist, delta[o]) if prior else None,
                      "prior_history": [list(h) for h in prior]})
        else:
            d.update({"eps_router_tuning": float("inf"), "eps_total": float("inf")})
        info["per_owner"][o] = d
    return info

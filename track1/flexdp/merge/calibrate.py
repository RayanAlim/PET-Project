"""Public-data calibration of a released expert's router bias.

Training on owner data alone never penalises a high router logit on PUBLIC tokens, so the expert takes weight on public
text ("expert creep") and public perplexity degrades, mostly in the late layers. The bias can be set afterwards from
public data only, per layer:

    gap_l(x) = r_l . x - r_pub,l . x        on public tokens x, hidden states of the base model (expert switched off)
    b_l      = min(0, -quantile_q(gap_l))

so at most (1-q) of public tokens prefer the expert at any layer. q is chosen from a grid as the smallest value whose
standalone model keeps public perplexity within `tol_pct` of the base model, measured on public validation docs.

Tighten only (`tighten_only=True`): the calibrated bias is never looser than the bias the expert was trained under,
per layer: b_l = min(b_trained,l, -quantile_q(gap_l)). For a frozen router (recipe v4) the LoRA has only been trained
under that gate; a looser gate would route tokens to it that it never saw. Without this the property only holds when the
calibration sample and the sample the bias was built on are the same (it failed for a C4 + PubMed build, NOTES.md
2026-11-26). The reference is router_trained.safetensors when the release has one (so a re-calibration of a calibrated
release still refers to the trained bias), otherwise the bias in the release.

Privacy: the inputs are the released router rows and public text. For a DP release this is post-processing and costs
no extra epsilon. Nothing here reads owner data.
"""
import json, os, shutil
import torch
from safetensors.torch import load_file, save_file

from flexdp.data.loaders import batches
from flexdp.eval.quick_eval import eval_domain
from flexdp.model.upcycle import moe_modules

OFF = float("-inf")  # bias that switches an expert off exactly (gate weight 0): hidden states equal the base model's


def set_bias(mods, bias):
    """bias: [L, n_owner_experts]."""
    with torch.no_grad():
        for l, m in enumerate(mods):
            for i, r in enumerate(m.routers):
                r.bias.fill_(float(bias[l, i]))


@torch.no_grad()
def public_gaps(model, ds, pad_id, batch_size=16, device="cpu", amp=False):
    """(r_i - r_pub) . x for each owner expert i (no bias), on every non-pad token of `ds`, with all owner experts
    switched off so that x is the base model's MLP input. Returns [L, tokens, n] (cpu, fp32).
    Leaves the biases switched off."""
    mods = moe_modules(model)
    set_bias(mods, torch.full((len(mods), len(mods[0].routers)), OFF))
    cur = {}

    def grab(l, m):
        def hook(mod, inp):
            with torch.autocast(device_type=inp[0].device.type, enabled=False):   # fp32 like FlexMoEFFN.router_logits
                x = inp[0].detach().float()
                w = torch.cat([r.weight for r in m.routers], 0).float() - m.router_pub.weight.float()   # [n,h]
                cur[l] = (x @ w.T).float()                                                       # [B,T,n]
        return hook

    hooks = [m.register_forward_pre_hook(grab(l, m)) for l, m in enumerate(mods)]
    out = []
    try:
        for ids, attn in batches(ds, batch_size, pad_id):
            ids, attn = ids.to(device), attn.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                model(input_ids=ids, attention_mask=attn)
            out.append(torch.stack([cur[l][attn.bool()] for l in range(len(mods))]).float().cpu())
    finally:
        for h in hooks:
            h.remove()
    return torch.cat(out, 1)


def quantile_bias(gaps, q):
    """[L, tokens, n] -> [L, n], never positive."""
    return torch.clamp(-torch.quantile(gaps.float(), q, dim=1), max=0.0)  # quantile() rejects half-precision input


def calibrate_release(model, release_dir, cal_ds, val_ds, pad_id, q_grid=(0.9, 0.99, 0.999, 0.9999), tol_pct=3.0,
                      batch_size=16, device="cpu", amp=False, extra_meta=None, tighten_only=False):
    """`model` = load_merged(base, public_router, [release_dir]) (the standalone two-expert model).
    Rewrites <release_dir>/router.safetensors with the calibrated bias (the trained file is kept as
    router_trained.safetensors) and records the choice in meta.json["bias_calibration"]."""
    mods = moe_modules(model)
    assert len(mods[0].routers) == 1, "calibrate one release at a time (standalone model)"
    trained = torch.tensor([[float(m.routers[0].bias)] for m in mods])
    keep = os.path.join(release_dir, "router_trained.safetensors")
    ref, ref_src = trained, "bias in the release"
    if tighten_only and os.path.exists(keep):                   # re-calibration: refer to the bias as trained
        kt = load_file(keep)
        ref, ref_src = torch.stack([kt[f"layers.{l}.router.bias"].float().reshape(1) for l in range(len(mods))]), "router_trained.safetensors"
    kw = dict(batch_size=batch_size, device=device, amp=amp)
    gaps = public_gaps(model, cal_ds, pad_id, **kw)             # leaves the expert off
    base_ppl = eval_domain(model, val_ds, pad_id, **kw)["ppl"]
    set_bias(mods, trained)
    trained_ppl = eval_domain(model, val_ds, pad_id, **kw)["ppl"]
    tried, chosen = [], None
    for q in sorted(q_grid):
        bias = quantile_bias(gaps, q)
        if tighten_only:
            bias = torch.minimum(bias, ref)
        set_bias(mods, bias)
        ppl = eval_domain(model, val_ds, pad_id, **kw)["ppl"]
        tried.append({"q": q, "public_ppl": ppl, "public_ppl_change_pct": 100 * (ppl / base_ppl - 1), "bias_mean": float(bias.mean())})
        chosen = (q, bias, ppl)
        if ppl <= base_ppl * (1 + tol_pct / 100):
            break
    q, bias, ppl = chosen
    set_bias(mods, bias)
    rp = os.path.join(release_dir, "router.safetensors")
    if not os.path.exists(keep):
        shutil.copyfile(rp, keep)
    t = load_file(rp)
    for l in range(len(mods)):
        t[f"layers.{l}.router.bias"] = bias[l].reshape(1).float().contiguous()
    save_file(t, rp)
    info = {"method": "public_quantile", "q": q, "q_grid": list(sorted(q_grid)), "tol_pct": tol_pct,
            "met_tolerance": bool(ppl <= base_ppl * (1 + tol_pct / 100)),
            "n_cal_docs": len(cal_ds), "n_cal_tokens": int(gaps.shape[1]), "n_val_docs": len(val_ds),
            "public_ppl_base": base_ppl, "public_ppl_trained_bias": trained_ppl, "public_ppl_calibrated": ppl,
            "bias_trained_mean": float(trained.mean()), "bias_calibrated_mean": float(bias.mean()),
            "bias_calibrated_by_layer": [round(float(b), 4) for b in bias[:, 0]], "tried": tried,
            "tighten_only": bool(tighten_only),
            **({"tighten_reference": ref_src, "n_layers_kept_at_reference": int((bias >= ref).sum())} if tighten_only else {}),
            "privacy": "post-processing of the released router rows with public data only", **(extra_meta or {})}
    mp = os.path.join(release_dir, "meta.json")
    meta = json.load(open(mp))
    meta["bias_calibration"] = info
    with open(mp, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    return info


def calibrate_merge(model, release_dirs, cal_ds, val_ds, pad_id, q_grid=(0.9, 0.99, 0.999, 0.9999), tol_pct=3.0,
                    batch_size=16, device="cpu", amp=False, extra_meta=None, tighten_only=False):
    """Merge-time version: ONE q for all owners, chosen on the merged model.

    Why: `calibrate_release` picks q per owner against its own standalone model, so two owners can end up at different
    quantiles (e.g. 0.999 vs 0.99). Their biases then differ by a public-data constant that has nothing to do with the
    owners' domains, and the owner with the looser quantile takes the other's tokens after the merge (NOTES.md,
    2026-11-23). Here every owner gets b_l = min(0, -quantile_q(gap_l)) at the same q: the smallest q in the grid whose
    MERGED model keeps public perplexity within `tol_pct` of the base model.

    `model` = load_merged(base, public_router, release_dirs). Rewrites each release's router.safetensors bias (the
    previous file is kept as router_pre_merge_cal.safetensors) and records meta.json["bias_calibration_merge"].
    `tighten_only`: no owner's bias gets looser than the one in the release it came with (per layer, per owner). If the
    owners arrive at different quantiles, the tighter one stays tighter, so the biases are then NOT at one common q;
    meta records how many layers each owner kept (`n_layers_kept_at_reference`).
    Privacy: released router rows + public text only (post-processing)."""
    mods = moe_modules(model)
    n = len(mods[0].routers)
    assert n == len(release_dirs), "one release per owner expert, in the model's expert order"
    before = torch.tensor([[float(r.bias) for r in m.routers] for m in mods])
    kw = dict(batch_size=batch_size, device=device, amp=amp)
    gaps = public_gaps(model, cal_ds, pad_id, **kw)             # [L, tokens, n]; leaves the experts off
    base_ppl = eval_domain(model, val_ds, pad_id, **kw)["ppl"]
    set_bias(mods, before)
    before_ppl = eval_domain(model, val_ds, pad_id, **kw)["ppl"]
    tried, chosen = [], None
    for q in sorted(q_grid):
        bias = quantile_bias(gaps, q)
        if tighten_only:
            bias = torch.minimum(bias, before)
        set_bias(mods, bias)
        ppl = eval_domain(model, val_ds, pad_id, **kw)["ppl"]
        tried.append({"q": q, "public_ppl": ppl, "public_ppl_change_pct": 100 * (ppl / base_ppl - 1),
                      "bias_mean_per_owner": [float(b) for b in bias.mean(0)]})
        chosen = (q, bias, ppl)
        if ppl <= base_ppl * (1 + tol_pct / 100):
            break
    q, bias, ppl = chosen
    set_bias(mods, bias)
    info = {"method": "public_quantile_common_q", "q": q, "q_grid": list(sorted(q_grid)), "tol_pct": tol_pct,
            "met_tolerance": bool(ppl <= base_ppl * (1 + tol_pct / 100)), "n_owners": n,
            "merged_with": [os.path.basename(d.rstrip("/")) for d in release_dirs],
            "n_cal_docs": len(cal_ds), "n_cal_tokens": int(gaps.shape[1]), "n_val_docs": len(val_ds),
            "public_ppl_base": base_ppl, "public_ppl_merged_before": before_ppl, "public_ppl_merged_calibrated": ppl,
            "tried": tried, "tighten_only": bool(tighten_only),
            "privacy": "post-processing of the released router rows with public data only", **(extra_meta or {})}
    for i, d in enumerate(release_dirs):
        rp = os.path.join(d, "router.safetensors")
        keep = os.path.join(d, "router_pre_merge_cal.safetensors")
        if not os.path.exists(keep):
            shutil.copyfile(rp, keep)
        t = load_file(rp)
        for l in range(len(mods)):
            t[f"layers.{l}.router.bias"] = bias[l, i].reshape(1).float().contiguous()
        save_file(t, rp)
        mp = os.path.join(d, "meta.json")
        meta = json.load(open(mp))
        meta["bias_calibration_merge"] = {**info, "bias_before_mean": float(before[:, i].mean()), "bias_calibrated_mean": float(bias[:, i].mean()),
                                          **({"n_layers_kept_at_reference": int((bias[:, i] >= before[:, i]).sum())} if tighten_only else {}),
                                          "bias_calibrated_by_layer": [round(float(b), 4) for b in bias[:, i]]}
        with open(mp, "w") as f:
            json.dump(meta, f, indent=2, default=str)
    return info

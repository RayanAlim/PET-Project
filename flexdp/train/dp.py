"""DP-SGD wiring (Opacus). Same per-sequence loss as non-DP; only optimizer + sampler differ.

 - Poisson sampling (DPDataLoader), loss_reduction="mean" (our loss is the mean of per-sequence means).
 - ONE flat per-sample clip C over ALL private params jointly.
 - BatchMemoryManager splits Poisson logical batches into physical ones.
 - Empty Poisson batch: no forward; zero-length grad_samples so the optimizer still adds noise and steps.
 - R1 (incomplete by design): only LoRA in the DP optimizer; router_i trained with a separate ordinary AdamW on
   the plain summed p.grad (NOT clipped/noised). Labelled in meta.json.
 - Accountant: Opacus RDP ("opacus_rdp_interim") until Track 3's budget.py lands.
"""
import math, time
import numpy as np
import torch
from torch.utils.data import DataLoader

from flexdp.data.loaders import make_collate
from flexdp.model.upcycle import moe_modules
from flexdp.train.losses import per_sequence_loss


# Extended RDP orders: Opacus' defaults stop at alpha=63, which floors certifiable eps at ~log(1/delta)/62
# (~0.22 at delta=1e-6) -- too coarse for a small router-init budget share. Using more orders is still a valid bound.
EXT_ALPHAS = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 64)) + [int(1.15 ** k) for k in range(30, 70)]


def rdp_eps(history, delta):
    from opacus.accountants import RDPAccountant
    acc = RDPAccountant(); acc.history = list(history)
    return acc.get_epsilon(delta, alphas=EXT_ALPHAS)


def calibrate_sigma(target_eps, delta, sample_rate, steps, accountant="rdp", prior_history=()):
    """Noise multiplier for DP-SGD so that (prior mechanisms + DP-SGD) compose to target_eps under RDP.
    prior_history: [(noise_multiplier, sample_rate, steps)] e.g. the DP router init."""
    def eps_of(sig):
        return rdp_eps(list(prior_history) + [(sig, sample_rate, steps)], delta)
    if eps_of(1e3) > target_eps:
        raise ValueError("prior mechanisms alone exceed the target epsilon")
    lo, hi = 0.1, 1e3
    for _ in range(80):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if eps_of(mid) > target_eps else (lo, mid)
    return hi


def init_sigma_for(eps_init, delta, sample_rate, steps=1):
    """Noise multiplier for a (subsampled) Gaussian mechanism used `steps` times, alone reaching eps_init."""
    def eps_of(sig):
        return rdp_eps([(sig, sample_rate, steps)], delta)
    lo, hi = 0.05, 1e5
    if eps_of(hi) > eps_init:
        raise ValueError("eps_init unreachable")
    for _ in range(100):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if eps_of(mid) > eps_init else (lo, mid)
    return hi


def train_dp(cfg, model, train_ds, pad, lora_p, router_p, tracker, rdir, info, dev, amp, t0):
    from opacus import PrivacyEngine
    from opacus.utils.batch_memory_manager import BatchMemoryManager
    D, T = cfg["dp"], cfg["train"]
    if T.get("grad_checkpointing", False):
        raise ValueError("gradient checkpointing breaks Opacus per-sample grads (tests/test_per_sample_grads.py); "
                         "disable it in DP mode")
    recipe = cfg.get("recipe", "R2")
    router_private = recipe != "R1"
    priv = lora_p + (router_p if router_private else [])
    nonpriv = [] if router_private else router_p
    N = len(train_ds)
    logical = int(D.get("logical_batch", 1024))
    q = logical / N
    epochs = float(T.get("epochs", 1))
    steps = int(D.get("steps") or math.ceil(epochs / q))
    delta = float(D.get("delta") or min(1e-6, 1.0 / (10 * N)))
    C = float(D.get("max_grad_norm", 1.0))
    prior = [tuple(h) for h in info.get("router_init", {}).get("accountant_history", [])]
    acct = str(D.get("accountant", "rdp"))  # "prv" = Track 3's recommendation (flexdp/privacy/budget.py); "rdp" = the earlier runs
    cal = {"accountant": "opacus_rdp_interim"}
    if D.get("noise_multiplier") is not None:
        sigma = float(D["noise_multiplier"])
    elif acct == "prv":
        if prior:
            raise ValueError("accountant=prv expects the router init on a disjoint split (no same-split composition)")
        from flexdp.privacy.budget import calibrate_sgd
        sigma, cal = calibrate_sgd(float(D["target_eps"]), delta, q, steps)
    else:
        sigma = calibrate_sigma(float(D["target_eps"]), delta, q, steps, prior_history=prior)
    groups = [{"params": lora_p, "lr": float(T["lr"])}]
    if router_private and router_p:
        groups.append({"params": router_p, "lr": float(T.get("router_lr", T["lr"]))})
    opt = torch.optim.AdamW(groups, weight_decay=float(T.get("weight_decay", 0.0)), betas=(0.9, 0.95))
    ropt = torch.optim.AdamW(nonpriv, lr=float(T.get("router_lr", T["lr"])), betas=(0.9, 0.95)) if nonpriv else None
    g = torch.Generator().manual_seed(T.get("seed", 0))
    loader = DataLoader(train_ds, batch_size=logical, shuffle=True, collate_fn=make_collate(pad), generator=g)
    router_init_w = [p.detach().clone() for p in router_p]
    pe = PrivacyEngine(accountant="rdp", secure_mode=bool(D.get("secure_mode", False)))
    model.train()
    gs_model, dp_opt, dp_loader = pe.make_private(module=model, optimizer=opt, data_loader=loader,
                                                  noise_multiplier=sigma, max_grad_norm=C, poisson_sampling=True,
                                                  loss_reduction="mean", grad_sample_mode=D.get("grad_sample_mode", "hooks"))
    pe.accountant.history = prior + list(pe.accountant.history)  # compose DP router init (R3) into the same RDP ledger
    from flexdp.train.trainer import lr_lambda
    sched = torch.optim.lr_scheduler.LambdaLR(dp_opt.original_optimizer, lr_lambda(steps, int(T.get("warmup_frac", 0.03) * steps)))
    phys = int(D.get("physical_batch", T.get("batch_size", 8)))
    step, tokens_seen, n_phys, empty = 0, 0, 0, 0
    loss_acc = []
    print(f"[dp] N={N} q={q:.5f} steps={steps} sigma={sigma:.4f} C={C} delta={delta:.2e} recipe={recipe}", flush=True)
    while step < steps:
        with BatchMemoryManager(data_loader=dp_loader, max_physical_batch_size=phys, optimizer=dp_opt) as mm_loader:
            for ids, attn in mm_loader:
                if ids.shape[0] == 0:  # empty Poisson batch
                    empty += 1
                    for p in priv:
                        p.grad_sample = torch.zeros((0,) + tuple(p.shape), device=p.device, dtype=p.dtype)
                else:
                    ids, attn = ids.to(dev), attn.to(dev)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                        logits = gs_model(input_ids=ids, attention_mask=attn).logits
                    loss = per_sequence_loss(logits, ids, attn).mean()
                    loss.backward()
                    loss_acc.append(loss.item())
                    tokens_seen += int(attn.sum())
                n_phys += 1
                dp_opt.step()
                # Must run after EVERY physical batch: clears grad_sample; DPOptimizer keeps summed_grad while the
                # logical step is being accumulated (BatchMemoryManager skip). Non-private (R1 router) params also
                # get grad_sample from the hooks; drop it (their ordinary p.grad keeps accumulating).
                dp_opt.zero_grad(set_to_none=True)
                for p in nonpriv:
                    p.grad_sample = None
                if dp_opt._is_last_step_skipped:
                    continue
                # a real logical step happened
                if ropt is not None:
                    for p in nonpriv:
                        if p.grad is not None:
                            p.grad /= max(1, n_phys)
                    ropt.step(); ropt.zero_grad(set_to_none=True)
                sched.step()
                for m in moe_modules(model):
                    m.project_bias()
                step += 1
                n_phys = 0
                if step % T.get("log_every", 5) == 0 or step == 1:
                    eps_now = rdp_eps(pe.accountant.history, delta)
                    rec = {"loss": float(np.mean(loss_acc)) if loss_acc else float("nan"), "eps": eps_now,
                           "lr": sched.get_last_lr()[0], "tokens": tokens_seen, "tok_per_s": tokens_seen / (time.time() - t0),
                           "empty_batches": empty}
                    loss_acc = []
                    tracker.log(rec, step=step)
                    print(f"[dp] step {step}/{steps} " + " ".join(f"{k}={v:.4g}" for k, v in rec.items()), flush=True)
                if step >= steps:
                    break
    model.eval()
    info["router_update_norm"] = float(sum(((p.detach() - p0) ** 2).sum() for p, p0 in zip(router_p, router_init_w)) ** 0.5) if router_p else 0.0
    init_private = bool(prior) or bool(info.get("router_init", {}).get("private", False))  # same ledger, or a disjoint split
    eps_rdp = rdp_eps(pe.accountant.history, delta)
    eps = eps_rdp
    if cal["accountant"] == "opacus_prv":
        from flexdp.privacy.budget import sgd_eps
        eps = min(eps_rdp, sgd_eps(sigma, q, step, delta, "prv"))  # both are valid upper bounds for what ran
    info.update({"steps": step, "tokens": tokens_seen, "epochs": step * q, "wall_s": time.time() - t0,
                 "logical_batch": logical, "dp_eps": eps, "dp_eps_rdp": eps_rdp, "dp_delta": delta, "noise_multiplier": sigma, "max_grad_norm": C,
                 "sample_rate": q, "accountant": cal["accountant"], "n_train_docs": N, "calibration": cal,
                 "private_params": (["router_init"] if init_private else []) + (["lora", "router"] if router_private and router_p else ["lora"]),
                 "accountant_history": [list(h) for h in pe.accountant.history[:len(prior)]] + [[sigma, q, step]],
                 "complete": init_private and router_private,
                 "recipe_note": {"R1": "incomplete by design: router trained non-privately",
                                 "R2": "incomplete: router init non-private",
                                 "R3": "complete (no router tuning); DP init = REFERENCE impl, Track 3 to replace"}.get(recipe, "")})
    # unwrap: drop Opacus hooks so the plain model can be released/evaluated
    try:
        gs_model._close()
    except Exception:
        pass
    return model, info

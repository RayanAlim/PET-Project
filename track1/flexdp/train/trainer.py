"""Coordinated two-expert training (FlexOlmo §3.3.1) with LoRA experts; non-DP and DP share the loss code.

Trainable: LoRA A/B of expert slot 1, router_1 weight (+ bias if bias_mode=learned). Everything else frozen,
including router_pub. Loss = per-sequence mean token loss, mean over batch (flexdp.train.losses)."""
import math, os, random, time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from safetensors import safe_open
from transformers import AutoTokenizer

from flexdp.data.loaders import DocDataset, batches, eval_sample_seed, file_sha256, load_docs, make_collate, read_jsonl_rows, resolve_shard
from flexdp.eval.quick_eval import eval_model
from flexdp.merge.load import load_base
from flexdp.merge.release import load_public_router, model_slug, release_expert, save_public_router
from flexdp.model.moe import GatingCfg, LoraCfg
from flexdp.model.router_init import compute_router_vectors, midpoint_bias, set_router_rows
from flexdp.model.upcycle import (add_dense_lora, moe_modules, set_trainable, trainable_named_parameters,
                                  upcycle)
from flexdp.train.losses import per_sequence_loss
from flexdp.utils import ROOT


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def device_and_dtype(cfg):
    if torch.cuda.is_available():
        return "cuda", (torch.bfloat16 if cfg["train"].get("bf16", True) else torch.float32), cfg["train"].get("bf16", True)
    return "cpu", torch.float32, False


def tokenizer_for(base_model):
    tok = AutoTokenizer.from_pretrained(base_model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return tok, pad


def public_router_path(base_model, cfg_ri):
    return cfg_ri.get("public_router") or os.path.join(ROOT, "public_routers", f"{model_slug(base_model)}.safetensors")


def read_public_router_meta(path):
    with safe_open(path, "pt") as f:
        return f.metadata() or {}


# ------------------------------------------------------------------------------------------------
def build_public_router(cfg, tracker=None):
    """r_pub from PUBLIC docs only + the public per-layer scale constant."""
    dev, dtype, _ = device_and_dtype(cfg)
    tok, pad = tokenizer_for(cfg["base_model"])
    ri = cfg["router_init"]
    ds = load_docs(cfg["data"]["public"], "train", tok, cfg["data"]["seq_len"])
    rng = random.Random(ri.get("seed", 0))
    idx = rng.sample(range(len(ds)), min(ri.get("n_docs", 1000), len(ds)))
    sub = [ds[i] for i in idx]
    model = load_base(cfg["base_model"], dtype, dev)
    col = make_collate(pad)
    bs = cfg["train"].get("eval_batch_size", 8)
    vecs, sq = compute_router_vectors(model, (col(sub[i:i + bs]) for i in range(0, len(sub), bs)), return_stats=True)
    scale = float(ri.get("scale", 1.0))
    rows = vecs * (scale / sq).unsqueeze(1)
    path = public_router_path(cfg["base_model"], ri)
    meta = {"base_model": cfg["base_model"], "n_docs": len(sub), "router_init_scale": scale,
            "method": "public_hidden_mean", "public_shard": resolve_shard(cfg["data"]["public"]),
            "seq_len": cfg["data"]["seq_len"]}
    save_public_router(rows, sq, path, meta)
    return path, {"vecs_norm": vecs.norm(dim=1).tolist(), "input_sqnorm": sq.tolist(), **meta}


# ------------------------------------------------------------------------------------------------
def split_members(train_ds, train_spec, spec):
    """{split name: set of doc ids} for the held-out splits in `spec`, DISJOINT: a record that matches two rules goes
    to the first split listed. Every stage that reads one of these splits must take its records from here (the DP-SGD
    trainer through carve_disjoint_splits, router tuning through split_dataset), never from a rule applied on its own."""
    from flexdp.data.loaders import in_hash_split
    members = {}
    for name, rule in spec.items():
        if rule.get("file"):
            want = {r["doc_id"] for r in read_jsonl_rows(train_spec, rule["file"])}
            ids = {d for d in train_ds.doc_ids if d in want}
        else:
            ids = {d for d in train_ds.doc_ids if in_hash_split(d, int(rule["hash_mod"]), int(rule.get("keep", 0)), rule.get("id_contains"))}
        members[name] = ids
    names = list(members)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            members[b] -= members[a]
    return members


def _subset(ds, keep):
    return DocDataset([x for x, d in zip(ds.input_ids, ds.doc_ids) if keep(d)], [d for d in ds.doc_ids if keep(d)], dict(ds.meta))


def split_dataset(train_ds, train_spec, spec, name):
    """The records of held-out split `name` (same membership as carve_disjoint_splits)."""
    ids = split_members(train_ds, train_spec, spec)[name]
    return _subset(train_ds, lambda d: d in ids)


def carve_disjoint_splits(train_ds, train_spec, spec):
    """Track 3's accounting: a record is read by exactly one mechanism. `spec` names the splits that are NOT used for
    (DP-)SGD, each by a data-independent rule:
        router_init: {file: router_init}                      doc ids listed in Track 2's split file
        router_tune: {hash_mod: 11, keep: 0, id_contains: "-m-"}   hash of the record id
    Returns (training set without those records, the router-init records or None, a summary for meta.json)."""
    members = split_members(train_ds, train_spec, spec)
    summary = {name: {"rule": spec[name], "n": len(ids)} for name, ids in members.items()}
    held = set().union(*members.values()) if members else set()
    out = _subset(train_ds, lambda d: d not in held)
    init = _subset(train_ds, lambda d: d in members["router_init"]) if "router_init" in members else None
    summary["train"] = {"n": len(out), "rule": "all remaining records"}
    out.meta = {**train_ds.meta, "n_docs_after_disjoint_splits": len(out)}
    return out, init, summary


def build_two_expert_model(cfg, dev, dtype, tok, pad, train_ds, init_ds=None):
    lora = LoraCfg(**cfg["lora"])
    g = cfg["gating"]
    gating = GatingCfg(top_k=g.get("top_k_train", -1), softmax_mode=g.get("softmax_mode", "all_then_topk"),
                       renorm=g.get("renorm", False), bias_mode=g.get("bias_mode", "learned"),
                       bias_init=(0.0 if str(g.get("bias_init", 0.0)) == "midpoint" else float(g.get("bias_init", 0.0))), bias_max=float(g.get("bias_max", 0.0)))
    model = load_base(cfg["base_model"], dtype, dev)
    upcycle(model, ["public", cfg["owner"]], lora, gating)
    ri = cfg["router_init"]
    pub_path = public_router_path(cfg["base_model"], ri)
    r_pub, sq = load_public_router(pub_path)
    pmeta = read_public_router_meta(pub_path)
    scale = float(pmeta.get("router_init_scale", ri.get("scale", 1.0)))
    scales = scale / sq
    info = {"public_router": pub_path, "router_init_scale": scale, "public_router_sha256": file_sha256(pub_path)}
    if ri.get("method", "public_hidden_mean") == "public_hidden_mean":
        # S_i: n_docs owner TRAIN docs (non-private in R0-R2; Track 3's dp_router_vectors replaces this in R3)
        if init_ds is not None:
            sub_ds, idx = init_ds, None  # the router-init split was carved out of training (data.disjoint_splits)
        elif ri.get("doc_split"):
            # Track 2 ships the router-init member subset as its own file; use exactly those docs.
            want = {r["doc_id"] for r in read_jsonl_rows(cfg["data"]["train"], ri["doc_split"])}
            idx = [i for i, d in enumerate(train_ds.doc_ids) if d in want]
            if not idx:
                raise ValueError(f"no docs of split {ri['doc_split']!r} are in the training set")
        else:
            rng = random.Random(ri.get("seed", 0))
            idx = rng.sample(range(len(train_ds)), min(ri.get("n_docs", 1000), len(train_ds)))
        sub = [train_ds[i] for i in idx] if idx is not None else [sub_ds[i] for i in range(len(sub_ds))]
        col = make_collate(pad)
        bs = cfg["train"].get("eval_batch_size", 8)
        mu = compute_router_vectors(model, (col(sub[i:i + bs]) for i in range(0, len(sub), bs)))
        set_router_rows(model, r_pub, {1: mu}, scales)
        info.update({"method": "public_hidden_mean", "private": False, "n_docs": len(sub),
                     "doc_split": ri.get("doc_split"), "disjoint_from_training": init_ds is not None})
    elif ri["method"] == "dp_gauss":
        # Track 3's M_init: ONE Gaussian mechanism on the whole router-init split (disjoint from training):
        # each record's stacked per-layer mean hidden state, centred on the public mean, clipped jointly to C_init;
        # noise N(0, (z C)^2) on the sum; divided by the public m. z from the analytic Gaussian calibration.
        from flexdp.model.router_init import dp_router_vectors_reference, per_doc_stacked
        from flexdp.privacy.budget import DELTA, calibrate_router_init, gaussian_eps
        if init_ds is None:
            raise ValueError("router_init.method=dp_gauss needs data.disjoint_splits.router_init (a split disjoint from training)")
        D = cfg["dp"]
        delta = float(D.get("delta") or DELTA)
        eps_init = float(ri.get("eps", D["target_eps"]))  # disjoint split => may run at the full target (max rule)
        z = float(ri["z"]) if ri.get("z") is not None else calibrate_router_init(eps_init, delta)
        mu_pub = r_pub / scales.unsqueeze(1)  # public, unscaled
        col = make_collate(pad)
        bs = cfg["train"].get("eval_batch_size", 8)
        pub = load_docs(cfg["data"]["public"], "train", tok, cfg["data"]["seq_len"], max_docs=256)
        pv = per_doc_stacked(model, (col([pub[i] for i in range(j, min(j + bs, len(pub)))]) for j in range(0, len(pub), bs)))
        clip = float(torch.quantile((pv - mu_pub).reshape(len(pv), -1).norm(dim=1).float(), float(ri.get("clip_quantile", 0.9))))
        m = len(init_ds)
        sub = [init_ds[i] for i in range(m)]
        ov = per_doc_stacked(model, (col(sub[j:j + bs]) for j in range(0, m, bs)))
        gen = torch.Generator().manual_seed(int(ri.get("seed", 0)) + 12345)
        mu, dinfo = dp_router_vectors_reference(ov, mu_pub, clip, z, m=float(m), generator=gen)
        set_router_rows(model, r_pub, {1: mu}, scales)
        info.update(dinfo)
        info.update({"method": "dp_gauss", "private": True, "eps": gaussian_eps(z, delta) if z > 0 else float("inf"), "delta": delta,
                     "z_init": z, "C_init": clip, "m": m, "n_docs": m, "split": "router_init", "disjoint_from_training": True,
                     "calibration": "analytic Gaussian (Balle and Wang 2018)", "clip_source": "0.9-quantile of centred norms on 256 public docs"})
    elif ri["method"] == "dp_ref":
        # R3 reference: Poisson-subsampled, centred (on public mu_pub), jointly-clipped Gaussian mean.
        from flexdp.model.router_init import dp_router_vectors_reference, per_doc_stacked
        from flexdp.train.dp import init_sigma_for
        N = len(train_ds)
        q_init = min(1.0, ri.get("n_docs", 1000) / N)
        D = cfg["dp"]
        delta = float(D.get("delta") or min(1e-6, 1.0 / (10 * N)))
        eps_init = float(ri.get("eps_frac", 0.05)) * float(D["target_eps"])
        sigma_i = float(ri["sigma"]) if ri.get("sigma") else init_sigma_for(eps_init, delta, q_init)
        mu_pub = r_pub / scales.unsqueeze(1)  # public, unscaled
        col = make_collate(pad)
        bs = cfg["train"].get("eval_batch_size", 8)
        # clip from PUBLIC docs: quantile of centred stacked norms
        pub = load_docs(cfg["data"]["public"], "train", tok, cfg["data"]["seq_len"], max_docs=256)
        pv = per_doc_stacked(model, (col([pub[i] for i in range(j, min(j + bs, len(pub)))]) for j in range(0, len(pub), bs)))
        clip = float(torch.quantile((pv - mu_pub).reshape(len(pv), -1).norm(dim=1), float(ri.get("clip_quantile", 0.9))))
        gen = torch.Generator().manual_seed(int(ri.get("seed", 0)) + 12345)
        sel = (torch.rand(N, generator=gen) < q_init).nonzero().flatten().tolist()
        sub = [train_ds[i] for i in sel]
        ov = per_doc_stacked(model, (col(sub[j:j + bs]) for j in range(0, len(sub), bs))) if sub else torch.zeros(0, *mu_pub.shape)
        mu, dinfo = dp_router_vectors_reference(ov, mu_pub, clip, sigma_i, m=q_init * N, generator=gen)
        set_router_rows(model, r_pub, {1: mu}, scales)
        info.update(dinfo); info.update({"eps_init_alone": eps_init, "q_init": q_init,
                                         "accountant_history": [[sigma_i, q_init, 1]]})
    elif ri["method"] == "random":
        set_router_rows(model, r_pub, {}, scales)
        info.update({"method": "random", "private": True})
    else:
        raise ValueError(ri["method"])
    wh = ri.get("whiten")
    if wh and ri.get("method") != "random":
        # Whitened router rows: r_i = r_pub + k Sigma_pub^-1 (mu_i - mu_pub), with the PUBLIC token covariance of the
        # base model's hidden states; k and the bias standardise the gap on public tokens (std kappa, q-quantile at 0). `mu` is the owner vector of the method
        # above (non-private in R0-R2, the output of the Gaussian mechanism in R3), so this is post-processing of
        # it with public data: no further privacy cost. Meant to be used with train_router=false (the router is a
        # fixed function of the released init; DP-SGD then only updates the LoRA).
        from flexdp.model.router_init import public_token_moments, set_router_rows_and_bias, standardized_gap, whitened_direction
        col = make_collate(pad)
        bs = cfg["train"].get("eval_batch_size", 8)
        # whiten.extra_public: further PUBLIC shards (e.g. public text of a related domain) added to the sample that the
        # covariance, the gap scale and the bias quantile are computed on; n_public_docs is taken from each shard.
        pubw = []
        for sp in [cfg["data"]["public"]] + list(wh.get("extra_public") or []):
            ds_w = load_docs(sp, "train", tok, cfg["data"]["seq_len"], max_docs=int(wh.get("n_public_docs", 400)))
            pubw += [ds_w[i] for i in range(len(ds_w))]
        _, Sigma, pub_tokens = public_token_moments(model, (col([pubw[i] for i in range(j, min(j + bs, len(pubw)))]) for j in range(0, len(pubw), bs)))
        mu_pub_w = (r_pub / scales.unsqueeze(1)).double().cpu()
        w = whitened_direction(mu.double().cpu() - mu_pub_w, Sigma, float(wh.get("shrink", 0.05)))
        q = float(wh.get("q", 0.99))
        kappa = float(wh.get("kappa", 2.0))
        w, b = standardized_gap(w, pub_tokens, q, kappa, bias_max=float(cfg["gating"].get("bias_max", 0.0)))
        set_router_rows_and_bias(model, 1, r_pub.double().cpu() + w, b)
        info["whiten"] = {"shrink": float(wh.get("shrink", 0.05)), "q": q, "kappa": kappa, "n_public_docs": len(pubw), "extra_public": list(wh.get("extra_public") or []), "n_public_tokens_kept": int(pub_tokens.shape[1]),
                          "bias": b.tolist(), "row_norm_mean": float(w.norm(dim=1).mean()),
                          "note": "direction (Sigma_pub + shrink tr/h I)^-1 (mu_i - mu_pub), scaled so the gap on public tokens has std kappa and its q-quantile at 0 (bias capped at bias_max); post-processing of the init"}
        return model, info
    if str(cfg["gating"].get("bias_init")) == "midpoint" and ri.get("method") in ("public_hidden_mean", "dp_ref"):
        b = midpoint_bias(r_pub, mu * scales.unsqueeze(1), scales)  # post-processing of released r_i + public r_pub
        bmax = float(cfg["gating"].get("bias_max", 0.0))
        with torch.no_grad():
            for l, m in enumerate(moe_modules(model)):
                m.routers[0].bias.fill_(min(b[l].item(), bmax) if m.gating.bias_mode == "learned" else b[l].item())
        info["bias_init_values"] = b.tolist()
    return model, info


@torch.no_grad()
def router_gap_stats(model, ds, pad, dev, n=64, bs=8):
    """Mean over tokens of (logit_expert1 - logit_public) per layer, on up to n docs."""
    from flexdp.eval.hooks import capture_router_logits
    sub = [ds[i] for i in range(min(n, len(ds)))]
    col = make_collate(pad)
    tot, cnt = None, 0
    for i in range(0, len(sub), bs):
        ids, attn = col(sub[i:i + bs])
        ids, attn = ids.to(dev), attn.to(dev)
        with capture_router_logits(model) as cap:
            model(input_ids=ids, attention_mask=attn)
            rl = cap.logits()
        gap = (rl[..., 1] - rl[..., 0]) * attn.unsqueeze(0)
        s = gap.sum((1, 2)).cpu()
        tot = s if tot is None else tot + s
        cnt += attn.sum().item()
    return (tot / cnt).tolist()


def lr_lambda(total, warmup, final_frac=0.1):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


def train_expert(cfg, tracker, rdir):
    """Returns (model, info). Handles mode=moe (two-expert) and mode=dense (dense-LoRA)."""
    t0 = time.time()
    seed_all(cfg["train"].get("seed", 0))
    dev, dtype, amp = device_and_dtype(cfg)
    tok, pad = tokenizer_for(cfg["base_model"])
    D, T = cfg["data"], cfg["train"]
    train_ds = load_docs(D["train"], "train", tok, D["seq_len"], doc_subset=D.get("doc_subset"),
                         long_doc_policy=D.get("long_doc_policy", "truncate"), max_docs=D.get("max_train_docs"))
    info = {"data": train_ds.meta, "train_shard_hash": file_sha256(resolve_shard(D["train"]))}
    init_ds = None
    if D.get("disjoint_splits"):
        train_ds, init_ds, info["splits"] = carve_disjoint_splits(train_ds, D["train"], D["disjoint_splits"])
    if D.get("canary_manifest"):
        cm = D["canary_manifest"] if os.path.isabs(D["canary_manifest"]) else os.path.join(ROOT, D["canary_manifest"])
        info["canary_manifest_hash"] = file_sha256(cm)
    mode = cfg.get("mode", "moe")
    if mode == "moe":
        model, ri_info = build_two_expert_model(cfg, dev, dtype, tok, pad, train_ds, init_ds=init_ds)
        info["router_init"] = ri_info
        set_trainable(model, 1, train_router=cfg.get("train_router", True), train_lora=True)
        heldout = load_docs(D["train"], "heldout", tok, D["seq_len"], max_docs=64, sample_seed=eval_sample_seed(D["train"]))
        pub_heldout = load_docs(D["public"], "heldout", tok, D["seq_len"], max_docs=64, sample_seed=eval_sample_seed(D["public"]))
        info["init_gap_owner"] = router_gap_stats(model, heldout, pad, dev)
        info["init_gap_public"] = router_gap_stats(model, pub_heldout, pad, dev)
        tracker.log({"init_gap_owner_mean": float(np.mean(info["init_gap_owner"])),
                     "init_gap_public_mean": float(np.mean(info["init_gap_public"]))}, step=0)
    else:
        model = load_base(cfg["base_model"], dtype, dev)
        add_dense_lora(model, LoraCfg(**cfg["lora"]))
    named = trainable_named_parameters(model)
    router_p = [p for n, p in named if ".routers." in n]
    lora_p = [p for n, p in named if ".routers." not in n]
    info["n_trainable"] = sum(p.numel() for _, p in named)
    info["trainable_names_sample"] = [n for n, _ in named[:6]]

    if cfg.get("dp", {}).get("enabled", False):
        from flexdp.train.dp import train_dp
        model, info = train_dp(cfg, model, train_ds, pad, lora_p, router_p, tracker, rdir, info, dev, amp, t0)
        if moe_modules(model):
            info["final_gap_owner"] = router_gap_stats(model, heldout, pad, dev)
            info["final_gap_public"] = router_gap_stats(model, pub_heldout, pad, dev)
            info["final_bias"] = [m.routers[0].bias.item() for m in moe_modules(model)]
        return model, info

    groups = [{"params": lora_p, "lr": float(T["lr"])}]
    if router_p:
        groups.append({"params": router_p, "lr": float(T.get("router_lr", T["lr"]))})
    opt = torch.optim.AdamW(groups, weight_decay=float(T.get("weight_decay", 0.0)), betas=(0.9, 0.95))
    bs, accum = T["batch_size"], T.get("grad_accum", 1)
    g = torch.Generator().manual_seed(T.get("seed", 0))
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=make_collate(pad), generator=g,
                        drop_last=False, num_workers=0)
    steps_per_epoch = math.ceil(len(loader) / accum)
    total = T.get("max_steps") or int(steps_per_epoch * T.get("epochs", 1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total, int(T.get("warmup_frac", 0.03) * total)))
    if T.get("grad_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    step, micro, tokens_seen, t_last = 0, 0, 0, time.time()
    done = False
    while not done:
        for ids, attn in loader:
            ids, attn = ids.to(dev), attn.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(input_ids=ids, attention_mask=attn).logits
            loss = per_sequence_loss(logits, ids, attn).mean()
            (loss / accum).backward()
            tokens_seen += int(attn.sum())
            micro += 1
            if micro % accum:
                continue
            gn = torch.nn.utils.clip_grad_norm_([p for _, p in named], float(T.get("max_grad_norm", 1e9)))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            for m in moe_modules(model):
                m.project_bias()
            step += 1
            if step % T.get("log_every", 20) == 0 or step == 1:
                now = time.time()
                rec = {"loss": loss.item(), "lr": sched.get_last_lr()[0], "grad_norm": float(gn),
                       "tokens": tokens_seen, "tok_per_s": tokens_seen / (now - t0)}
                if moe_modules(model):
                    rec["bias_mean"] = float(np.mean([m.routers[0].bias.item() for m in moe_modules(model)]))
                tracker.log(rec, step=step)
                print(f"step {step}/{total} " + " ".join(f"{k}={v:.4g}" for k, v in rec.items()), flush=True)
            if step >= total:
                done = True
                break
    model.eval()
    info.update({"steps": step, "tokens": tokens_seen, "epochs": step / steps_per_epoch, "wall_s": time.time() - t0,
                 "logical_batch": bs * accum})
    if moe_modules(model):
        info["final_gap_owner"] = router_gap_stats(model, heldout, pad, dev)
        info["final_gap_public"] = router_gap_stats(model, pub_heldout, pad, dev)
        info["final_bias"] = [m.routers[0].bias.item() for m in moe_modules(model)]
    return model, info

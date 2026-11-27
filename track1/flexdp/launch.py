"""Config-driven launcher.

  python -m flexdp.launch configs/<x>.yaml [key.sub=value ...]

kinds:
  public_router  build public_routers/<slug>.safetensors from public docs
  train_expert   train one owner's expert (moe or dense mode, DP or not) -> releases/<run_id>/ + meta.json
  eval           evaluate base / standalone / merged models -> results.csv rows
  gate1          public_router (if missing) -> train each owner -> eval base/standalone/merged -> Gate 1 summary
  router_tune    (DP) tuning of the router rows of merged releases -> tuned release copies -> eval
Every run writes results/runs/<run_id>/meta.json and metrics.jsonl.
"""
import copy, json, os, sys, time
import numpy as np
import torch

from flexdp.utils import (ROOT, Tracker, append_result, git_commit, hardware, load_config, n_gpus, new_run_id,
                          run_dir, write_json)


def base_meta(cfg, run_id, info=None):
    info = info or {}
    dp = cfg.get("dp", {}) or {}
    T, L, G = cfg.get("train", {}), cfg.get("lora", {}), cfg.get("gating", {})
    ri = info.get("router_init", {})
    return {
        "run_id": run_id, "track": 1, "kind": cfg.get("kind"), "mode": cfg.get("mode", "moe"),
        "recipe": cfg.get("recipe", "R0"), "owner": cfg.get("owner"),
        "base_model": cfg["base_model"], "base_revision": cfg.get("base_revision"),
        "moe_layers": "all",
        "lora": {"rank": L.get("rank"), "alpha": L.get("alpha"), "targets": L.get("targets"),
                 "full_ffn": L.get("full_ffn", False)},
        "gating": {"top_k_train": G.get("top_k_train", -1), "softmax_mode": G.get("softmax_mode", "all_then_topk"),
                   "renorm": G.get("renorm", False), "bias_mode": G.get("bias_mode", "learned"),
                   "bias_init": G.get("bias_init", 0.0), "bias_max": G.get("bias_max", 0.0)},
        "router_init": {"method": ri.get("method", cfg.get("router_init", {}).get("method")),
                        "private": ri.get("private", False), "m": ri.get("m", 0), "clip": ri.get("clip"),
                        "sigma": ri.get("sigma"), "eps": ri.get("eps"), "n_docs": ri.get("n_docs"), "doc_split": ri.get("doc_split"),
                        "scale": ri.get("router_init_scale"), "public_router": ri.get("public_router"),
                        **{k: ri[k] for k in ("q_init", "eps_init_alone", "n_sampled", "frac_clipped", "accountant_history",
                                                 "public_router_sha256", "whiten") if k in ri}},
        "dp": {"enabled": dp.get("enabled", False), "eps": info.get("dp_eps", dp.get("target_eps")),
               "delta": info.get("dp_delta", dp.get("delta")), "noise_multiplier": info.get("noise_multiplier"),
               "max_grad_norm": info.get("max_grad_norm", dp.get("max_grad_norm")), "sample_rate": info.get("sample_rate"),
               "steps": info.get("steps"), "accountant": info.get("accountant"),
               "private_params": info.get("private_params")},
        "eps_total_per_owner": info.get("dp_eps", float("inf")) if dp.get("enabled") else float("inf"),
        "train": {"seq_len": cfg.get("data", {}).get("seq_len"), "tokens": info.get("tokens"),
                  "epochs": info.get("epochs"), "lr": T.get("lr"), "router_lr": T.get("router_lr"),
                  "logical_batch": info.get("logical_batch"), "seed": T.get("seed", 0), "steps": info.get("steps"),
                  "train_router": bool(cfg.get("train_router", True))},
        "data": {"train_shard": cfg.get("data", {}).get("train"), "train_shard_hash": info.get("train_shard_hash"),
                 "canary_manifest_hash": info.get("canary_manifest_hash"), "doc_subset": cfg.get("data", {}).get("doc_subset"),
                 "data_stats": info.get("data"), "standin": str(cfg.get("data", {}).get("train", "")).startswith("standin:")},
        "hyperparam_source": cfg.get("hyperparam_source", "dev defaults; non-private, stand-in data"),
        "git_commit": git_commit(), "gpu_hours": info.get("gpu_hours", 0.0), "hardware": hardware(),
        "wall_s": info.get("wall_s"), "extra": {k: v for k, v in info.items() if k.startswith(("init_gap", "final_", "router_update", "bias_init_values"))},
    }


def run_public_router(cfg):
    from flexdp.train.trainer import build_public_router
    run_id = cfg.get("run_id") or new_run_id({**cfg, "kind": "public_router"})
    rdir = run_dir(run_id)
    t0 = time.time()
    path, info = build_public_router(cfg)
    info["wall_s"] = time.time() - t0
    write_json(os.path.join(rdir, "meta.json"), {"run_id": run_id, "kind": "public_router", "path": path,
                                                  "git_commit": git_commit(), "hardware": hardware(), **info})
    print(f"public router -> {path}")
    return path


def owner_budget(cfg, info):
    """Per-owner ledger in Track 3's scheme (flexdp/privacy/budget.py). Only for runs that carve disjoint splits
    (data.disjoint_splits); earlier recipes keep their single-ledger RDP composition in meta["dp"]."""
    if not info.get("splits"):
        return None
    from flexdp.privacy.budget import DELTA, Ledger
    dp, ri = cfg.get("dp", {}) or {}, info.get("router_init", {})
    target = float(dp["target_eps"]) if dp.get("enabled") and dp.get("target_eps") is not None else float("inf")
    led = Ledger(cfg.get("owner") or "", target, float(info.get("dp_delta") or dp.get("delta") or DELTA))
    if "router_init" in info["splits"]:
        led.add("router_init", "router_init", ri.get("eps", float("inf")) if ri.get("private") else float("inf"),
                note=f"{ri.get('method')}; m={ri.get('n_docs')}")
    if dp.get("enabled"):
        led.add("dp_sgd", "train", info["dp_eps"], history=[(info["noise_multiplier"], info["sample_rate"], info["steps"])],
                note=f"accountant={info.get('accountant')}")
    else:
        led.add("sgd", "train", float("inf"), note="non-private training")
    if ((cfg.get("release") or {}).get("calibrate_bias") or {}).get("enabled"):
        led.add("bias_calibration", None, 0.0, note="public data and the released router rows only")
    if cfg.get("recipe") == "R3":  # a recipe that claims completeness must stay within its target
        led.check()
    return led.to_json()


def run_calibrate_bias(cfg, rel_dir, cb):
    """Set the release's router bias from PUBLIC data only (flexdp/merge/calibrate.py); post-processing, no owner data."""
    from flexdp.data.loaders import DocDataset, load_docs
    from flexdp.merge.calibrate import calibrate_release
    from flexdp.merge.load import load_merged
    from flexdp.train.trainer import device_and_dtype, public_router_path, tokenizer_for
    dev, dtype, amp = device_and_dtype(cfg)
    tok, pad = tokenizer_for(cfg["base_model"])
    n_cal, n_val = cb.get("n_cal", 1000), cb.get("n_val", 500)
    pub = load_docs(cfg["data"]["public"], "train", tok, cfg["data"]["seq_len"], max_docs=n_cal + n_val, sample_seed=cb.get("seed", 0))
    n_cal = min(n_cal, max(1, len(pub) - 1))
    part = lambda a, b: DocDataset(pub.input_ids[a:b], pub.doc_ids[a:b], pub.meta)
    g = cfg.get("gating", {})
    model = load_merged(cfg["base_model"], public_router_path(cfg["base_model"], cfg.get("router_init", {})), [rel_dir],
                        top_k=g.get("top_k_train", -1), softmax_mode=g.get("softmax_mode", "all_then_topk"),
                        renorm=g.get("renorm", False), dtype=dtype, device=dev)
    info = calibrate_release(model, rel_dir, part(0, n_cal), part(n_cal, len(pub)), pad, q_grid=tuple(cb.get("q_grid", (0.9, 0.99, 0.999, 0.9999))),
                             tol_pct=cb.get("tol_pct", 3.0), batch_size=cfg.get("eval", {}).get("batch_size", 16), device=dev, amp=amp,
                             extra_meta={"public_data": cfg["data"]["public"], "seed": cb.get("seed", 0)},
                             tighten_only=bool(cb.get("tighten_only", False)))
    print(f"bias calibration: q={info['q']} public ppl base {info['public_ppl_base']:.3f} trained-bias {info['public_ppl_trained_bias']:.3f} "
          f"calibrated {info['public_ppl_calibrated']:.3f} (tolerance met: {info['met_tolerance']})")
    del model
    return info


def run_calibrate_merge(cfg, rel_dirs, cb):
    """One common q for all owners, chosen on the MERGED model (flexdp/merge/calibrate.py: calibrate_merge). Rewrites
    the bias in the given release dirs (callers pass copies). Public data only."""
    from flexdp.data.loaders import DocDataset, load_docs
    from flexdp.merge.calibrate import calibrate_merge
    from flexdp.merge.load import load_merged
    from flexdp.train.trainer import device_and_dtype, public_router_path, tokenizer_for
    dev, dtype, amp = device_and_dtype(cfg)
    tok, pad = tokenizer_for(cfg["base_model"])
    n_cal, n_val = cb.get("n_cal", 1000), cb.get("n_val", 500)
    pub = load_docs(cfg["data"]["public"], "train", tok, cfg["data"]["seq_len"], max_docs=n_cal + n_val, sample_seed=cb.get("seed", 0))
    n_cal = min(n_cal, max(1, len(pub) - 1))
    part = lambda a, b: DocDataset(pub.input_ids[a:b], pub.doc_ids[a:b], pub.meta)
    mk = cfg.get("merge", {})
    model = load_merged(cfg["base_model"], public_router_path(cfg["base_model"], cfg.get("router_init", {})), rel_dirs,
                        top_k=mk.get("top_k", -1), softmax_mode=mk.get("softmax_mode", "all_then_topk"),
                        renorm=mk.get("renorm", False), dtype=dtype, device=dev)
    info = calibrate_merge(model, rel_dirs, part(0, n_cal), part(n_cal, len(pub)), pad, q_grid=tuple(cb.get("q_grid", (0.9, 0.99, 0.999, 0.9999))),
                           tol_pct=cb.get("tol_pct", 3.0), batch_size=cfg.get("eval", {}).get("batch_size", 16), device=dev, amp=amp,
                           extra_meta={"public_data": cfg["data"]["public"], "seed": cb.get("seed", 0)},
                           tighten_only=bool(cb.get("tighten_only", False)))
    print(f"merge bias calibration: common q={info['q']} merged public ppl base {info['public_ppl_base']:.3f} before "
          f"{info['public_ppl_merged_before']:.3f} calibrated {info['public_ppl_merged_calibrated']:.3f} (tolerance met: {info['met_tolerance']})")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return info


def run_merge_calibrate(cfg):
    """kind=merge_calibrate: copy the given releases to <release>-mc_<tag>, set their biases jointly, evaluate."""
    import shutil
    from flexdp.merge.load import read_meta
    releases = list(cfg["releases"])
    owners = [read_meta(r)["owner"] for r in releases]
    cb = (cfg.get("release") or {}).get("calibrate_bias") or {}
    out = []
    for rel in releases:
        dst = os.path.join(ROOT, "releases", f"{os.path.basename(rel.rstrip('/'))}-mc_{cfg.get('tag', 'mc')}")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(rel, dst)
        out.append(dst)
    run_calibrate_merge(cfg, out, cb)
    print("merge-calibrated releases -> " + " ".join(out))
    c = copy.deepcopy(cfg)
    c["eval"]["domains"] = {"public": cfg["data"]["public"], **{o: cfg["owner_shards"][o] for o in owners}, **cfg.get("eval", {}).get("extra_domains", {})}
    c["run_id"] = None
    return run_eval(c, out, tag="merge_cal_eval")


def run_train_expert(cfg):
    from flexdp.merge.release import release_expert
    from flexdp.train.trainer import train_expert
    run_id = cfg.get("run_id") or new_run_id(cfg)
    rdir = run_dir(run_id)
    tracker = Tracker(run_id, cfg, rdir)
    t0 = time.time()
    model, info = train_expert(cfg, tracker, rdir)
    info["gpu_hours"] = (time.time() - t0) / 3600 * n_gpus()
    meta = base_meta(cfg, run_id, info)
    meta["budget"] = owner_budget(cfg, info)
    if meta["budget"] is not None:
        meta["eps_total_per_owner"] = meta["budget"]["eps_total"]
        meta["data"]["splits"] = info.get("splits")
    rel_dir = os.path.join(ROOT, "releases", run_id)
    if cfg.get("mode", "moe") == "moe":
        release_expert(model, 1, rel_dir, meta)
        cb = (cfg.get("release") or {}).get("calibrate_bias") or {}
        if cb.get("enabled"):
            del model
            model = None
            meta["bias_calibration"] = run_calibrate_bias(cfg, rel_dir, cb)
    else:
        from flexdp.merge.release import save_file  # dense-LoRA release
        from flexdp.model.lora import LoRALinear
        os.makedirs(rel_dir, exist_ok=True)
        t = {}
        for l, layer in enumerate(model.model.layers):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                m = getattr(layer.mlp, proj)
                if isinstance(m, LoRALinear):
                    t[f"layers.{l}.{proj}.lora_A.weight"] = m.lora_A.weight.detach().float().cpu().contiguous()
                    t[f"layers.{l}.{proj}.lora_B.weight"] = m.lora_B.weight.detach().float().cpu().contiguous()
        save_file(t, os.path.join(rel_dir, "lora.safetensors"))
        write_json(os.path.join(rel_dir, "meta.json"), meta)
    write_json(os.path.join(rdir, "meta.json"), {**meta, "release_dir": rel_dir})
    tracker.summary({"gpu_hours": info["gpu_hours"], "wall_s": info.get("wall_s", 0)})
    tracker.finish()
    print(f"release -> {rel_dir}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rel_dir, meta


def run_eval(cfg, releases, standalone_ref=None, tag="eval", group=None):
    """Evaluate base, each standalone release and the merged model on public/owner heldout sets."""
    from flexdp.data.loaders import eval_sample_seed, load_docs
    from flexdp.eval.quick_eval import eval_model
    from flexdp.merge.load import load_base, load_merged, read_meta
    from flexdp.train.trainer import device_and_dtype, public_router_path, tokenizer_for
    dev, dtype, amp = device_and_dtype(cfg)
    tok, pad = tokenizer_for(cfg["base_model"])
    E = cfg.get("eval", {})
    n = E.get("n_docs", 500)
    domains = {d: load_docs(spec, "heldout", tok, cfg["data"]["seq_len"], max_docs=n, sample_seed=eval_sample_seed(spec))
               for d, spec in E.get("domains", {"public": cfg["data"]["public"]}).items()}
    pub = public_router_path(cfg["base_model"], cfg.get("router_init", {}))
    run_id = cfg.get("run_id") or new_run_id({"kind": tag, "tag": cfg.get("tag")})
    rdir = run_dir(run_id)
    tracker = Tracker(run_id, {**cfg, "group": group}, rdir)
    kw = dict(device=dev, batch_size=E.get("batch_size", 8), amp=amp)
    t0 = time.time()
    results = {}
    base = load_base(cfg["base_model"], dtype, dev)
    results["base"] = eval_model(base, domains, pad, **kw)
    del base
    g = cfg.get("gating", {})
    for rel in releases:
        meta = read_meta(rel)
        m = load_merged(cfg["base_model"], pub, [rel], top_k=g.get("top_k_train", -1),
                        softmax_mode=g.get("softmax_mode", "all_then_topk"), renorm=g.get("renorm", False),
                        dtype=dtype, device=dev)
        results[f"standalone_{meta['owner']}"] = eval_model(m, domains, pad, expert_names=m.flexdp_expert_names, **kw)
        del m
    if len(releases) > 1:
        mk = cfg.get("merge", {})
        m = load_merged(cfg["base_model"], pub, releases, top_k=mk.get("top_k", -1),
                        softmax_mode=mk.get("softmax_mode", "all_then_topk"), renorm=mk.get("renorm", False),
                        dtype=dtype, device=dev)
        names = m.flexdp_expert_names
        results["merged"] = eval_model(m, domains, pad, expert_names=names, **kw)
        del m
    wall = time.time() - t0
    summary = summarize(results, releases)
    write_json(os.path.join(rdir, "eval.json"), {"results": results, "summary": summary, "releases": releases})
    write_json(os.path.join(rdir, "meta.json"), {"run_id": run_id, "kind": "eval", "releases": releases,
                                                  "base_model": cfg["base_model"], "git_commit": git_commit(),
                                                  "hardware": hardware(), "wall_s": wall,
                                                  "gpu_hours": wall / 3600 * n_gpus(), "merge": cfg.get("merge", {})})
    tracker.log({k: v for k, v in flat(summary).items() if isinstance(v, (int, float))})
    tracker.finish()
    # results.csv rows
    metas = [read_meta(r) for r in releases]
    owners = [m["owner"] for m in metas]
    def row(kind, res, owner="", merged_with="", extra=None):
        r = {"run_id": run_id, "date": time.strftime("%Y-%m-%d"), "track": 1, "recipe": metas[0].get("recipe", "R0") if metas else "",
             "owner": owner, "model_kind": kind, "merged_with": merged_with, "base_model": cfg["base_model"],
             "eps": metas[0]["dp"]["eps"] if metas and metas[0]["dp"]["enabled"] else "inf", "seed": cfg.get("train", {}).get("seed", 0),
             "gpu_hours": round(wall / 3600 * n_gpus(), 4),
             "notes": f"{tag}; " + ("standin data" if str(cfg["data"].get("train", "")).startswith("standin:")
                                    else str(cfg["data"].get("release", "track2 data")))}
        for d in res:  # columns that are not in RESULTS_COLS are dropped by append_result
            r[f"ppl_{d}"] = round(res[d]["ppl"], 4)
        accs = [res[d]["routing_acc_mean"] for d in res if "routing_acc_mean" in res[d]]
        if accs:
            r["routing_acc_mean"] = round(float(np.mean(accs)), 4)
        r.update(extra or {})
        return r
    append_result(row("dense", results["base"], notes := None) if False else row("base", results["base"]))
    for o, rel in zip(owners, releases):
        append_result(row("standalone", results[f"standalone_{o}"], owner=o))
    if "merged" in results:
        append_result(row("merged", results["merged"], owner="+".join(owners), merged_with="+".join(owners),
                          extra={f"merge_gap_{o}": round(summary["merge_gap"][o], 4) for o in owners}))
    print(json.dumps(summary, indent=1))
    return results, summary


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}/"))
        else:
            out[f"{pre}{k}"] = v
    return out


def summarize(results, releases):
    from flexdp.merge.load import read_meta
    owners = [read_meta(r)["owner"] for r in releases]
    s = {"ppl": {m: {d: r["ppl"] for d, r in res.items()} for m, res in results.items()},
         "routing_acc_mean": {m: {d: r.get("routing_acc_mean") for d, r in res.items()} for m, res in results.items()
                              if m != "base"}}
    if "merged" in results:
        s["merge_gap"] = {o: results["merged"][o]["ppl"] - results[f"standalone_{o}"][o]["ppl"] for o in owners if o in results["merged"]}
        s["public_ppl_change_pct"] = 100 * (results["merged"]["public"]["ppl"] / results["base"]["public"]["ppl"] - 1)
        s["in_domain_gain_vs_base_pct"] = {o: 100 * (1 - results["merged"][o]["ppl"] / results["base"][o]["ppl"]) for o in owners if o in results["merged"]}
        acc = results["merged"]
        s["merged_routing_acc_per_layer"] = {d: acc[d].get("routing_acc_per_layer") for d in acc}
        E = len(owners) + 1
        s["uniform_acc"] = 1.0 / E
    return s


def reads_own_split(meta, D, RT, n_docs):
    """True iff router tuning read exactly the held-out split that this release's training left out: the same split
    spec (every rule, same order) and the same number of records. Only then do the stages combine by max."""
    splits = (meta.get("data") or {}).get("splits") or {}
    spec = D.get("disjoint_splits") or {}
    return bool(RT.get("split")) and RT["split"] in spec and list(spec) == [k for k in splits if k != "train"] and \
        all((splits.get(k) or {}).get("rule") == v for k, v in spec.items()) and (splits.get(RT["split"]) or {}).get("n") == n_docs


def run_router_tune(cfg):
    """Router tuning on a merge of existing releases (flexdp/train/router_tune.py; DP if router_tune.target_eps is set).
    Writes tuned COPIES of the releases (same LoRA, tuned router row, bias re-calibrated on public data), then evaluates."""
    import shutil
    from safetensors.torch import load_file, save_file
    from flexdp.data.loaders import file_sha256, load_docs, resolve_shard
    from flexdp.merge.load import load_merged, read_meta
    from flexdp.model.upcycle import moe_modules
    from flexdp.train.router_tune import tune_routers
    from flexdp.train.trainer import device_and_dtype, public_router_path, seed_all, tokenizer_for
    RT, releases, D = cfg["router_tune"], list(cfg["releases"]), cfg["data"]
    run_id = cfg.get("run_id") or new_run_id({**cfg, "kind": "router_tune", "owner": None})
    rdir = run_dir(run_id)
    tracker = Tracker(run_id, cfg, rdir)
    t0 = time.time()
    seed_all(int(RT.get("seed", 0)))
    dev, dtype, amp = device_and_dtype(cfg)
    if not RT.get("bf16", False):  # fp32 by default: per-sample gradients of this stage are only verified in fp32
        dtype, amp = torch.float32, False
    tok, pad = tokenizer_for(cfg["base_model"])
    metas = [read_meta(r) for r in releases]
    owners = [m["owner"] for m in metas]
    pub_path = public_router_path(cfg["base_model"], cfg.get("router_init", {}))
    mk = cfg.get("merge", {})
    model = load_merged(cfg["base_model"], pub_path, releases, top_k=mk.get("top_k", -1),
                        softmax_mode=mk.get("softmax_mode", "all_then_topk"), renorm=mk.get("renorm", False), dtype=dtype, device=dev)
    # each owner tunes on exactly the documents its expert was trained on (canaries included)
    owner_ds = {o: load_docs(cfg["owner_shards"][o], "train", tok, D["seq_len"], long_doc_policy=D.get("long_doc_policy", "truncate"),
                             max_docs=D.get("max_train_docs")) for o in owners}
    if RT.get("split"):  # tune on a held-out split of data.disjoint_splits: the SAME membership the DP-SGD trainer carved out
        from flexdp.train.trainer import split_dataset
        owner_ds = {o: split_dataset(ds, cfg["owner_shards"][o], D["disjoint_splits"], RT["split"]) for o, ds in owner_ds.items()}
    elif RT.get("doc_hash_mod"):  # exploratory: a hash rule applied on its own (may overlap other held-out splits; never the max rule)
        from flexdp.data.loaders import hash_subset
        owner_ds = {o: hash_subset(ds, int(RT["doc_hash_mod"]), int(RT.get("doc_hash_keep", 0)), RT.get("doc_id_contains", "-m-"))
                    for o, ds in owner_ds.items()}
    public_ds = load_docs(D["public"], "train", tok, D["seq_len"], max_docs=int(RT.get("n_public_docs", 4000)), sample_seed=int(RT.get("seed", 0)))
    if RT.get("target_eps") is not None or RT.get("noise_multiplier") is not None:
        for o, m in zip(owners, metas):  # refuse BEFORE spending anything: an R3 release may only be tuned on its own held-out split
            if m.get("recipe") == "R3" and not reads_own_split(m, D, RT, len(owner_ds[o])):
                raise ValueError(f"router tuning for an R3 release must read the release's own held-out split: {o} has splits "
                                 f"{(m.get('data') or {}).get('splits')}, tuning would read {len(owner_ds[o])} records of split "
                                 f"{RT.get('split')!r} with spec {D.get('disjoint_splits')}")
    prior = {}
    for o, m in zip(owners, metas):  # what the owner already spent on its expert, if that was an accounted mechanism
        if (m.get("dp") or {}).get("enabled"):
            prior[o] = [tuple(h) for h in (m.get("router_init") or {}).get("accountant_history", [])] + \
                       [(m["dp"]["noise_multiplier"], m["dp"]["sample_rate"], m["dp"]["steps"])]
    info = tune_routers(model, owner_ds, public_ds, pad, RT, dev=dev, amp=amp, prior_history=prior, tracker=tracker)
    info.update({"run_id": run_id, "tuning_split": ({"name": RT["split"], "disjoint_splits": D["disjoint_splits"]} if RT.get("split") else {"rule": "sha256(doc_id) % mod == keep", "mod": RT.get("doc_hash_mod"), "keep": RT.get("doc_hash_keep", 0), "id_contains": RT.get("doc_id_contains", "-m-")} if RT.get("doc_hash_mod") else "full training set"), "source_releases": [os.path.basename(r.rstrip("/")) for r in releases],
                 "train_shard_hash": {o: file_sha256(resolve_shard(cfg["owner_shards"][o])) for o in owners},
                 "public_data": D["public"], "public_router_sha256": file_sha256(pub_path),
                 "hyperparam_source": RT.get("hyperparam_source", cfg.get("hyperparam_source")), "git_commit": git_commit()})
    mods = moe_modules(model)
    tuned = []
    for i, (o, rel) in enumerate(zip(owners, releases)):
        dst = os.path.join(ROOT, "releases", f"{os.path.basename(rel.rstrip('/'))}-rt_{cfg.get('tag', 'rt')}")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(rel, dst)
        rp = os.path.join(dst, "router.safetensors")
        shutil.copyfile(rp, os.path.join(dst, "router_pre_tuning.safetensors"))
        t = load_file(rp)
        for l, m in enumerate(mods):
            t[f"layers.{l}.router.weight"] = m.routers[i].weight.detach().float().cpu().contiguous()
        save_file(t, rp)
        meta = read_meta(dst)
        meta["router_tuning"] = info
        d = info["per_owner"][o]
        same_split = reads_own_split(meta, D, RT, d["n_docs"])
        if meta.get("budget") and info["private"] and same_split:
            # Track 3's scheme: the expert was trained WITHOUT the tuning split and tuning read only that split,
            # so the stages combine by max (flexdp/privacy/budget.py)
            from flexdp.privacy.budget import Ledger
            b = meta["budget"]
            led = Ledger(o, b["target_eps"], b["delta"])
            for e in b["entries"]:
                led.add(e["name"], e["split"], e["eps"], history=e["history"], note=e["note"])
            led.add("router_tuning", "router_tune", d["eps_router_tuning"], history=d["accountant_history"],
                    note=f"n={d['n_docs']}; rows of all owners")
            if meta.get("recipe") == "R3":
                led.check()
            meta["budget"] = led.to_json()
            meta["eps_total_per_owner"] = d["eps_total"] = meta["budget"]["eps_total"]
            d["composition"] = "max over disjoint splits"
        elif d.get("eps_total") is not None and d["eps_total"] != float("inf"):
            meta["eps_total_per_owner"] = d["eps_total"]  # same split as the expert's DP-SGD: composed in RDP
            d["composition"] = "RDP composition with the expert's DP-SGD (same split)"
        elif info["private"]:
            d["composition"] = "expert not private or split not disjoint: no finite total claimed"
            if meta.get("budget"):
                meta["eps_total_per_owner"] = float("inf") if not (meta.get("dp") or {}).get("enabled") else meta["eps_total_per_owner"]
        write_json(os.path.join(dst, "meta.json"), meta)
        tuned.append(dst)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cb = (cfg.get("release") or {}).get("calibrate_bias") or {}
    cal = {}
    if cb.get("enabled") and cb.get("joint"):  # the rows changed: recompute the public-data bias, one q for all owners
        cal["joint"] = run_calibrate_merge(cfg, tuned, cb)
    elif cb.get("enabled"):                    # ... or per release against its own standalone model
        for o, dst in zip(owners, tuned):
            cal[o] = run_calibrate_bias(cfg, dst, cb)
    wall = time.time() - t0
    write_json(os.path.join(rdir, "meta.json"), {"run_id": run_id, "track": 1, "kind": "router_tune", "base_model": cfg["base_model"],
                                                  "recipe": cfg.get("recipe"), "router_tuning": info, "bias_calibration": cal,
                                                  "tuned_releases": tuned, "git_commit": git_commit(), "hardware": hardware(),
                                                  "wall_s": wall, "gpu_hours": wall / 3600 * n_gpus()})
    tracker.summary({"gpu_hours": wall / 3600 * n_gpus(), "wall_s": wall})
    tracker.finish()
    print("tuned releases -> " + " ".join(tuned))
    c = copy.deepcopy(cfg)
    c["eval"]["domains"] = {"public": D["public"], **{o: cfg["owner_shards"][o] for o in owners}, **cfg.get("eval", {}).get("extra_domains", {})}
    c["run_id"] = None
    return run_eval(c, tuned, tag="router_tune_eval", group=run_id)


def run_gate1(cfg):
    from flexdp.train.trainer import public_router_path
    group = cfg.get("group") or new_run_id({"kind": "gate1", "tag": cfg.get("tag")})
    pub = public_router_path(cfg["base_model"], cfg.get("router_init", {}))
    if not os.path.exists(pub) or cfg.get("rebuild_public_router", False):
        run_public_router(cfg)
    releases = list(cfg.get("reuse_releases", []) or [])
    for owner in cfg["owners"] if not releases else []:
        c = copy.deepcopy(cfg)
        c.update({"kind": "train_expert", "owner": owner, "group": group, "run_id": None})
        c["data"]["train"] = cfg["owner_shards"][owner]
        rel, _ = run_train_expert(c)
        releases.append(rel)
    c = copy.deepcopy(cfg)
    c["eval"]["domains"] = {"public": cfg["data"]["public"], **{o: cfg["owner_shards"][o] for o in cfg["owners"]},
                            **cfg.get("eval", {}).get("extra_domains", {})}
    c["run_id"] = None
    return run_eval(c, releases, tag="gate1_eval", group=group)


def main(argv):
    cfg = load_config(argv[0], argv[1:])
    kind = cfg["kind"]
    if kind == "public_router":
        run_public_router(cfg)
    elif kind == "train_expert":
        run_train_expert(cfg)
    elif kind == "eval":
        run_eval(cfg, cfg["releases"])
    elif kind == "gate1":
        run_gate1(cfg)
    elif kind == "router_tune":
        run_router_tune(cfg)
    elif kind == "merge_calibrate":
        run_merge_calibrate(cfg)
    else:
        raise ValueError(kind)


if __name__ == "__main__":
    main(sys.argv[1:])

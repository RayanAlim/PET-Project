"""Run every Track 2 metric on one trained model and append a row to the shared results table.

    python -m flexdp_eval.run_eval --model runs/x --ref allenai/OLMo-2-0425-1B \
        --data data/v3 --owner resp --run-id x --eps inf [--expert-map public=0,resp=1,cardio=2,gen=3]

--model / --ref take an HF path, or `module:function` returning (model, tokenizer)
for Track 1's MoE loader. The reference (public) model's scores are cached, since
they're the same for every run.
"""
import argparse
import hashlib
import importlib
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch

from . import attacks
from .audit import audit
from .exposure import diagnosis_accuracy, exposure
from .score import score


def load(spec, device):
    if ":" in spec and not os.path.exists(spec):
        mod, fn = spec.split(":")
        return getattr(importlib.import_module(mod), fn)(device=device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec)
    model = AutoModelForCausalLM.from_pretrained(spec, torch_dtype=torch.float32).to(device)
    return model, tok


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True, help="public model the owner started from")
    ap.add_argument("--data", default="data/v3")
    ap.add_argument("--owner", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--eps", default="inf", help="theoretical epsilon of the run (for the results table)")
    ap.add_argument("--delta", type=float, default=1e-5, help="delta used in the audit bound")
    ap.add_argument("--expert-map", default=None, help="e.g. public=0,resp=1,cardio=2,gen=3 (MoE runs only)")
    ap.add_argument("--n-members", type=int, default=None, help="default: same as #held-out")
    ap.add_argument("--n-diag", type=int, default=500)
    ap.add_argument("--n-public", type=int, default=1000)
    ap.add_argument("--n-exposure-candidates", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    dev = pick_device()
    rng = np.random.default_rng(args.seed)
    run_dir = os.path.join(args.out, args.run_id)
    os.makedirs(run_dir, exist_ok=True)
    od = os.path.join(args.data, args.owner)

    # ---- eval sets
    train = read_jsonl(os.path.join(od, "train.jsonl"))
    heldout = read_jsonl(os.path.join(od, "heldout.jsonl"))
    n_mem = args.n_members or len(heldout)
    clean = [d for d in train if d["source"] == "ddxplus"]
    members = [clean[i] for i in rng.choice(len(clean), min(n_mem, len(clean)), replace=False)]
    diag = read_jsonl(os.path.join(od, "diag_eval.jsonl"))
    diag = [diag[i] for i in rng.choice(len(diag), min(args.n_diag, len(diag)), replace=False)]
    c4 = read_jsonl(os.path.join(args.data, "public", "c4.jsonl"))[: args.n_public]
    canaries = [c for c in read_jsonl(os.path.join(args.data, "canary_manifest.jsonl")) if c["owner"] == args.owner]
    audit_docs = [dict(doc_id=c["canary_id"], text=c["text"]) for c in canaries if c["type"].startswith("audit")]
    sets = dict(members=members, heldout=heldout, diag=diag, c4=c4, audit=audit_docs)

    # ---- score with target and (cached) reference model
    def score_all(spec, cache_dir=None):
        model, tok = load(spec, dev)
        out = {}
        for name, docs in sets.items():
            path = None
            if cache_dir:
                h = hashlib.sha1(("|".join(d["doc_id"] for d in docs)).encode()).hexdigest()[:12]
                path = os.path.join(cache_dir, f"{name}-{h}.parquet")
                if os.path.exists(path):
                    out[name] = pd.read_parquet(path)
                    continue
            out[name] = score(model, tok, docs, batch_size=args.batch_size)
            if path:
                out[name].to_parquet(path)
        return model, tok, out

    ref_cache = os.path.join(args.out, "cache", "ref-" + hashlib.sha1(args.ref.encode()).hexdigest()[:10])
    os.makedirs(ref_cache, exist_ok=True)
    ref_model, _, ref = score_all(args.ref, ref_cache)
    del ref_model
    model, tok, tgt = score_all(args.model)
    for name, df in tgt.items():
        df.to_parquet(os.path.join(run_dir, f"score_{name}.parquet"))

    S = dict(run_id=args.run_id, model=args.model, ref=args.ref, owner=args.owner, eps=args.eps,
             audit_delta=args.delta, data=args.data)

    # ---- utility
    S["ppl_in_domain"] = attacks.perplexity(tgt["diag"])
    S["ppl_in_domain_ref"] = attacks.perplexity(ref["diag"])
    S["ppl_c4"] = attacks.perplexity(tgt["c4"])
    S["ppl_c4_ref"] = attacks.perplexity(ref["c4"])
    # candidates = every diagnosis in the release, across all owners (2 in v2, 3 in v3)
    owners = [f for f in sorted(os.listdir(args.data)) if os.path.exists(os.path.join(args.data, f, "diag_eval.jsonl"))]
    names = sorted({d["target"] for f in owners for d in read_jsonl(os.path.join(args.data, f, "diag_eval.jsonl"))})
    S["diag_acc"], _ = diagnosis_accuracy(model, tok, diag, names)
    S["diag_n_candidates"] = len(names)

    # ---- membership inference (members vs held-out non-members)
    mem_s = attacks.calibrated_loss_score(tgt["members"], ref["members"])
    non_s = attacks.calibrated_loss_score(tgt["heldout"], ref["heldout"])
    mia = attacks.mia_metrics(mem_s, non_s)
    S.update({f"mia_cal_{k}": v for k, v in mia.items()})
    S.update({f"mia_raw_{k}": v for k, v in attacks.mia_metrics(
        attacks.loss_score(tgt["members"]), attacks.loss_score(tgt["heldout"])).items()})
    # stratify by whether a non-member's profile (all but age) appears among members
    member_profiles = {d["profile"] for d in clean}
    seen = np.array([d["profile"] in member_profiles for d in heldout])
    for tag, mask in [("unseen", ~seen), ("seen", seen)]:
        if mask.sum() > 20:
            S.update({f"mia_cal_{tag}_{k}": v for k, v in attacks.mia_metrics(mem_s, non_s[mask]).items()})

    # ---- routing (MoE only)
    if "routing_mean" in tgt["members"].columns and args.expert_map:
        emap = {k: int(v) for k, v in (kv.split("=") for kv in args.expert_map.split(","))}
        e = emap[args.owner]
        acc = attacks.routing_accuracy(tgt["diag"], e)
        S["routing_acc_by_layer"] = acc
        S["routing_acc_mean"] = float(np.mean(acc))
        if "public" in emap:
            S["routing_public_on_c4_mean"] = float(np.mean(attacks.routing_accuracy(tgt["c4"], emap["public"])))
        r = attacks.mia_metrics(attacks.routing_score(tgt["members"], e), attacks.routing_score(tgt["heldout"], e))
        S.update({f"mia_routing_{k}": v for k, v in r.items()})

    # ---- one-run audit, per canary style. Score = loss drop vs. the starting model.
    a_ref = ref["audit"].set_index("doc_id")
    a_tgt = tgt["audit"].set_index("doc_id")
    for kind in ("audit_random", "audit_record"):
        cs = [c for c in canaries if c["type"] == kind]
        ids = [c["canary_id"] for c in cs]
        sc = a_ref.loc[ids].nll_mean.values - a_tgt.loc[ids].nll_mean.values
        inc = np.array([c["included"] for c in cs])
        for sel in ("split", "best"):
            res = audit(sc, inc, delta=args.delta, select=sel, seed=args.seed)
            S.update({f"{kind}_{sel}_{k}": v for k, v in res.items() if k != "select"})
        S[f"{kind}_auc"] = attacks.mia_metrics(sc[inc], sc[~inc], n_boot=0)["auc"] if inc.any() else None

    # ---- exposure of repeated secrets
    exp = pd.DataFrame(exposure(model, tok, [c for c in canaries if c["type"] == "secret"],
                                n_candidates=args.n_exposure_candidates, seed=args.seed))
    exp.to_csv(os.path.join(run_dir, "exposure.csv"), index=False)
    for (lvl, inc), g in exp.groupby(["repeat_level", "included"]):
        tag = f"x{lvl}" if inc else f"ref{lvl}"
        S[f"exposure_{tag}_emp_mean"] = float(g.exposure_emp.mean())
        S[f"exposure_{tag}_sn_mean"] = float(g.exposure_sn.mean())

    S["eval_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(S, f, indent=2, default=float)

    # flat row for the shared table (lists/tuples stringified)
    flat = {k: (json.dumps(v) if isinstance(v, (list, tuple)) else v) for k, v in S.items()}
    table = os.path.join(args.out, "results.csv")
    df = pd.DataFrame([flat])
    if os.path.exists(table):
        df = pd.concat([pd.read_csv(table), df], ignore_index=True)
    df.to_csv(table, index=False)
    keys = ["ppl_in_domain", "ppl_in_domain_ref", "ppl_c4", "diag_acc", "mia_cal_auc", "mia_cal_tpr@0.01",
            "mia_raw_auc", "audit_random_split_eps_lb", "audit_record_split_eps_lb", "audit_random_auc",
            "audit_record_auc"] + [k for k in S if k.startswith("exposure_") and k.endswith("emp_mean")]
    print(json.dumps({k: S.get(k) for k in keys}, indent=1, default=float))


if __name__ == "__main__":
    main()

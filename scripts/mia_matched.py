"""Membership inference on Track 2's saved score tables, with members and non-members matched on profile frequency.

Why: in the DDXPlus release many notes share a "profile" (everything but age). A note's loss under a trained expert
depends strongly on how often its profile occurs in the training set, whether or not that note itself was trained on.
Track 2's driver reports "unseen" (all members vs held-out notes with an unseen profile) and "seen" strata; both mix
membership with profile frequency. The matched comparison here is
    members whose profile occurs exactly once in training   vs   held-out notes whose profile never occurs in training
so both sides have zero OTHER training notes with the same profile.

Reads <track2_dir>/<run_id>/score_{members,heldout}.parquet and the cached reference scores in <track2_dir>/cache/.
Run with PYTHONPATH=external/PET-Project (uses flexdp_eval.attacks). Read-only; analysis of R0 runs.

  PYTHONPATH=external/PET-Project python scripts/mia_matched.py --track2 results/sm/<job>/results/track2 --runs RUN_ID:owner ...
"""
import argparse, collections, glob, json, os
import pandas as pd
from flexdp_eval import attacks

ap = argparse.ArgumentParser()
ap.add_argument("--track2", required=True)
ap.add_argument("--data", default="data/track2_v2")
ap.add_argument("--runs", nargs="+", required=True, help="run_id:owner")
ap.add_argument("--out", default=None)
a = ap.parse_args()
rj = lambda p: [json.loads(l) for l in open(p)]
refs = {k: [pd.read_parquet(f) for f in glob.glob(os.path.join(a.track2, "cache", "*", f"{k}-*.parquet"))] for k in ("members", "heldout")}


def ref_for(df, kind):
    for r in refs[kind]:
        if set(df.doc_id) <= set(r.doc_id):
            return r
    raise SystemExit(f"no cached reference scores cover the {kind} docs")


out, cache = {}, {}
for spec in a.runs:
    run, owner = spec.split(":")
    if owner not in cache:
        train = [d for d in rj(os.path.join(a.data, owner, "train.jsonl")) if d["source"] == "ddxplus"]
        held = rj(os.path.join(a.data, owner, "heldout.jsonl"))
        cache[owner] = (collections.Counter(d["profile"] for d in train), {d["doc_id"]: d["profile"] for d in train + held})
    cnt, prof = cache[owner]
    m = pd.read_parquet(os.path.join(a.track2, run, "score_members.parquet"))
    h = pd.read_parquet(os.path.join(a.track2, run, "score_heldout.parquet"))
    rm, rh = ref_for(m, "members"), ref_for(h, "heldout")
    sc = {}
    for kind in ("cal", "raw"):
        ms = attacks.calibrated_loss_score(m, rm) if kind == "cal" else -attacks._align(m, rm)[0].nll_mean.values
        hs = attacks.calibrated_loss_score(h, rh) if kind == "cal" else -attacks._align(h, rh)[0].nll_mean.values
        sc[kind] = (pd.Series(ms, index=attacks._align(m, rm)[0].doc_id.values), pd.Series(hs, index=attacks._align(h, rh)[0].doc_id.values))
    mk = sc["cal"][0].index.map(lambda i: cnt[prof[i]])   # copies of the profile in training (members: including itself)
    hk = sc["cal"][1].index.map(lambda i: cnt[prof[i]])
    out[run] = {"owner": owner, "mean_nll": {"members_singleton": float(m.set_index("doc_id").nll_mean[sc["cal"][0].index[mk == 1]].mean()),
                                             "heldout_unseen": float(h.set_index("doc_id").nll_mean[sc["cal"][1].index[hk == 0]].mean())}}
    print(f"== {run} ({owner}): mean NLL singleton members {out[run]['mean_nll']['members_singleton']:.4f}, unseen held-out {out[run]['mean_nll']['heldout_unseen']:.4f}")
    strata = {"all": (slice(None), slice(None)), "members_vs_unseen": (slice(None), hk == 0), "matched_singleton_vs_unseen": (mk == 1, hk == 0),
              "repeated_vs_seen": (mk >= 2, hk >= 1)}
    for kind in ("cal", "raw"):
        ms, hs = sc[kind]
        for tag, (ma, ha) in strata.items():
            x, y = ms[ma], hs[ha]
            r = attacks.mia_metrics(x.values, y.values, n_boot=200 if tag.startswith("matched") else 0)
            out[run][f"{kind}_{tag}"] = {"n_members": len(x), "n_nonmembers": len(y), **{k: v for k, v in r.items()}}
            ci = r.get("auc_ci")
            print(f"   {kind} {tag:28s} n={len(x):4d}/{len(y):4d}  AUC {r['auc']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
                  + f"  TPR@1% {r['tpr@0.01']:.3f}  TPR@0.1% {r['tpr@0.001']:.3f}")
if a.out:
    json.dump(out, open(a.out, "w"), indent=1, default=float)

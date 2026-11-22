"""Pretty-print Gate 1 eval summaries: python scripts/show_eval.py [glob]"""
import glob, json, sys, os
import numpy as np
pat = sys.argv[1] if len(sys.argv) > 1 else "results/runs/gate1_eval*/eval.json"
for f in sorted(glob.glob(pat)):
    e = json.load(open(f)); s = e["summary"]; r = e["results"]
    tag = os.path.basename(os.path.dirname(f))
    print(f"\n=== {tag}")
    doms = list(r["base"].keys())
    print(f"{'model':22s} " + " ".join(f"{d:>9s}" for d in doms) + "   routing_acc(top1 correct, per domain)")
    for m in r:
        accs = " ".join(f"{d}={r[m][d].get('routing_acc_mean', float('nan')):.2f}" + (f"(mass {r[m][d]['gate_mass_mean']:.2f})" if 'gate_mass_mean' in r[m][d] else "") for d in doms if 'routing_acc_mean' in r[m][d])
        print(f"{m:22s} " + " ".join(f"{r[m][d]['ppl']:9.3f}" for d in doms) + "   " + accs)
    if "merge_gap" in s:
        print("merge_gap:", {k: round(v, 3) for k, v in s["merge_gap"].items()},
              " public_ppl_change_pct:", round(s["public_ppl_change_pct"], 2),
              " in_domain_gain_vs_base_pct:", {k: round(v, 1) for k, v in s["in_domain_gain_vs_base_pct"].items()})
        if "merged" in r:
            for d in doms:
                dist = np.array(r["merged"][d]["routing_dist"])  # [L,E]
                print(f"  merged routing dist on {d:6s} (mean over layers, experts={['public']+[k for k in s['merge_gap']]}):",
                      np.round(dist.mean(0), 3).tolist(), " min/max acc over layers:",
                      *([round(min(r['merged'][d]['routing_acc_per_layer']), 2), round(max(r['merged'][d]['routing_acc_per_layer']), 2)] if 'routing_acc_per_layer' in r['merged'][d] else ['n/a (no expert for this domain)']))

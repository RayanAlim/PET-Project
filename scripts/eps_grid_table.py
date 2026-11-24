"""Markdown tables for the recipe-v3 DP grid on Track 2 data v2 (dev model), one block per eps.

Reads results/results.csv, results/runs/*/meta.json and the Track 2 harness csv of each job. Nothing is recomputed.
  python scripts/eps_grid_table.py 8 4 1
"""
import csv, glob, json, statistics as st, sys

eps_list = sys.argv[1:] or ["8", "4", "1"]
rows = list(csv.DictReader(open("results/results.csv")))
t2 = {}
for p in glob.glob("results/sm/*/results/track2/results.csv"):
    for r in csv.DictReader(open(p)):
        t2[r["run_id"]] = r
f = lambda v, n=3: "" if v in ("", None) else f"{float(v):.{n}f}"
mean = lambda v: st.mean(v) if isinstance(v, list) else v

print("### Mechanisms\n| eps target | owner | DP-SGD sigma | q | steps | eps DP-SGD (PRV) | init sigma | eps init | clipped at init | eps total (max over disjoint splits) |\n|---|---|---|---|---|---|---|---|---|---|")
metas = {}
for e in eps_list:
    for o in ("resp", "gen"):
        ds = sorted(d for d in glob.glob(f"results/runs/train_expert_{o}_R3_t2_dp_v3_e{e}_*") if "-" in d)
        if not ds:
            continue
        m = json.load(open(ds[-1] + "/meta.json")); metas[(e, o)] = m; dp = m["dp"]; b = m.get("budget") or {}
        ri = m.get("router_init") or {}
        print(f"| {e} | {o} | {dp['noise_multiplier']:.4f} | {dp['sample_rate']:.5f} | {dp['steps']} | {dp['eps']:.4f} | {ri.get('sigma', 0):.3f} | {ri.get('eps', 0):.4f} | "
              f"{ri.get('frac_clipped', 0):.3f} | {b.get('eps_total', 0):.4f} |")

print("\n### Utility (500 held-out docs per domain)\n| eps | model | public | resp | gen | PubMed | routing acc |\n|---|---|---|---|---|---|---|")
for e in eps_list:
    for kind, lab in (("gate1_eval_t2_dp_v3_e", "per-release bias"), ("merge_cal_eval_t2_dp_v3_e", "one quantile"), ("router_tune_eval_dp_e", "after DP router tuning")):
        rs = [r for r in rows if r["run_id"].startswith(f"{kind}{e}_")]
        base = next((r for r in rs if r["model_kind"] == "base"), None)
        for r in rs:
            if r["model_kind"] == "base" and kind != "gate1_eval_t2_dp_v3_e":
                continue
            if r["model_kind"] == "standalone" and kind == "merge_cal_eval_t2_dp_v3_e":
                continue
            pc = "" if r["model_kind"] == "base" else f" ({(float(r['ppl_public']) / float(base['ppl_public']) - 1) * 100:+.1f}%)"
            name = "base" if r["model_kind"] == "base" else f"{r['model_kind']} {r['owner']}, {lab}"
            print(f"| {e} | {name} | {f(r['ppl_public'])}{pc} | {f(r['ppl_resp'])} | {f(r['ppl_gen'])} | {f(r['ppl_pubmed'])} | {f(r['routing_acc_mean'])} |")

print("\n### Router gap (mean over layers, owner / public) and public calibration per release\n| eps | owner | init | final | q | met 3% | public ppl base / trained bias / calibrated |\n|---|---|---|---|---|---|---|")
for (e, o), m in metas.items():
    x = m.get("extra") or {}; c = m.get("bias_calibration") or {}
    print(f"| {e} | {o} | {mean(x['init_gap_owner']):.2f} / {mean(x['init_gap_public']):.2f} | {mean(x['final_gap_owner']):.2f} / {mean(x['final_gap_public']):.2f} | {c.get('q')} | {c.get('met_tolerance')} | "
          f"{c.get('public_ppl_base', 0):.2f} / {c.get('public_ppl_trained_bias', 0):.2f} / {c.get('public_ppl_calibrated', 0):.2f} |")

print("\n### Leakage (Track 2 harness)\n| eps | run | diag acc | MIA AUC (cal) | audit eps lower bound random / record (best) | audit AUC random / record | exposure x1 / x10 / x100 (bits) |\n|---|---|---|---|---|---|---|")
for e in eps_list:
    for rid in (f"t2_dp_v3_e{e}_standalone_resp", f"t2_dp_v3_e{e}_standalone_gen", f"t2_dp_v3_e{e}_rt_merged_resp", f"t2_dp_v3_e{e}_rt_merged_gen"):
        r = t2.get(rid)
        if not r:
            print(f"| {e} | {rid} | missing | | | | |"); continue
        print(f"| {e} | {rid.split('_', 4)[-1]} | {f(r['diag_acc'])} | {f(r['mia_cal_auc'])} | {f(r['audit_random_best_eps_lb'], 2)} / {f(r['audit_record_best_eps_lb'], 2)} | "
              f"{f(r['audit_random_auc'])} / {f(r['audit_record_auc'])} | {f(r['exposure_x1_emp_mean'], 1)} / {f(r['exposure_x10_emp_mean'], 1)} / {f(r['exposure_x100_emp_mean'], 1)} |")

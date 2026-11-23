# Track 2 eval harness

One command evaluates a trained model for one owner and appends a row to `results/results.csv`:

```bash
.venv/bin/python -m flexdp_eval.run_eval \
  --model runs/<run> --ref <public model> --data data/v3 --owner resp \
  --run-id <run> --eps <theoretical eps or inf> [--expert-map public=0,resp=1,cardio=2,gen=3]
```

Per-run artifacts go to `results/<run-id>/`: `score_*.parquet` (raw score tables),
`exposure.csv`, and `summary.json`. Reference-model scores are cached under `results/cache/`.

## What Track 1 needs to provide (the `score()` contract)

- **Model call:** a causal LM callable as `model(input_ids, attention_mask)` that returns `.logits` [B, T, V].
- **MoE routing:** after each forward pass, set `model.last_routing_probs` to a list with one
  `[B, T, n_experts]` softmax tensor per MoE layer. Plain models leave it unset, and the
  routing metrics are skipped.
- **Loading:** an HF directory, or a `module:function` loader that returns `(model, tokenizer)`
  (pass the spec to `--model`).
- **Expert map:** `--expert-map` names which expert index belongs to which owner.

## Metrics (all keys in `summary.json`)

| key prefix | what | notes |
|---|---|---|
| `ppl_in_domain`, `ppl_c4` (+`_ref`) | perplexity on the owner's diag-eval docs / C4 | utility, and forgetting on public text |
| `diag_acc` | top-1 diagnosis by likelihood ranking over all 49 names | utility; chance = 1/49 |
| `mia_cal_*` | members vs held-out, score = nll_public − nll_model | main MIA. AUC, TPR@1%/0.1% FPR, bootstrap CIs |
| `mia_cal_unseen_*`, `mia_cal_seen_*` | same, non-members split by whether their profile appears among members | see data README: templated records cap the MIA |
| `mia_raw_*` | uncalibrated loss attack | baseline, shows why calibration matters |
| `mia_routing_*` | score = mean router prob to owner's expert | MoE only |
| `routing_acc_by_layer`, `routing_acc_mean` | fraction of owner tokens with top-1 = owner's expert | MoE only; Gate 1 |
| `audit_{random,record}_split_eps_lb` | one-run ε lower bound, 95% conf., δ = `--delta` | honest: (k+, k−) chosen on one half, audited on the other |
| `audit_*_best_eps_lb` | same, best (k+, k−) on all canaries | the paper's reporting, optimistic (multiple testing) |
| `audit_*_auc` | AUC of included vs excluded canaries | |
| `exposure_x{1,10,100}_*` | exposure of secrets inserted k times | `emp` capped at log2(N+1) ≈ 10 bits; `sn` = skew-normal extrapolation |
| `exposure_ref{1,10,100}_*` | never-inserted secrets | null, ≈ 1 bit |

`attacks.router_vector_score(doc_embeddings, router_vector)` is the attack on the released
router vector. It isn't wired into `run_eval` yet because it needs the embedder Track 1 uses
for router init.

## Tests

```bash
.venv/bin/python -m pytest -q tests
```

The tests cover score() against a hand-computed NLL and batch-size invariance; the
routing-column contract; MIA metrics on separable and random scores; the audit's
monotonicity, null behavior and closed-form limit; and recovery of a known ε from a
randomized-response mechanism.

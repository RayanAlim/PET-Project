# 06 — Task List

## Track 1 checklist (this agent)
**Setup**
- [ ] Confirm base models (dev + main) — see 07; verify HF ids, MLP layout, license
- [ ] Repo skeleton, experiment tracking, config-driven launcher, results.csv + meta.json writer
- [ ] Stand-in data loader against the dataset-shard interface (one doc/sequence, doc_id)

**Model**
- [ ] `LoRALinear` (B=0 init, plain nn.Linear submodules)
- [ ] `FlexMoEFFN` (frozen public FFN, LoRA experts, separate router modules, configurable top-k / softmax mode / bias mode, router-logit capture)
- [ ] `upcycle()`; non-private `compute_router_vectors()`; router-init scale check
- [ ] Exactness tests 1–4 (identity, merge consistency, multi-merge slotting, freezing)

**Non-private**
- [ ] Coordinated two-expert training with per-sequence-mean loss
- [ ] `release()`, `merge()`, `load_merged()`, `load_standalone()`, public-router artifact
- [ ] `quick_eval.py` (ppl, per-layer routing accuracy/distribution)
- [ ] **Gate 1** on dev, then on 1B — report numbers to the user
- [ ] LoRA vs full-FFN parity (should)

**DP**
- [ ] Opacus wiring (Poisson, BatchMemoryManager, DPDDP), interim accountant
- [ ] Assert every trainable param gets grad_sample
- [ ] **Per-sample gradient verification test** (fp32), then bf16 sanity
- [ ] R1 two-optimizer setup (DP LoRA + non-private router), verified
- [ ] Throughput benchmark (dev + 1B) → NOTES.md
- [ ] Switch to Track 3 `budget.py` / `dp_router_vectors` when available

**Grid (after Gate 2 with Track 2)**
- [ ] R0 at ε=∞ (both owners) + merged
- [ ] R1–R3 × ε∈{8,4,1} × 2 owners (+R4 if RT kept) + merged models
- [ ] Seeds for key configs (should); mixed private/non-private merges (should)
- [ ] RQ1 analysis: utility vs ε, merge gap, routing acc, router-row geometry, bias/init ablations under DP
- [ ] Dense-LoRA + doc-subset training modes delivered to Tracks 2/3
- [ ] 7B confirmation (stretch, needs the user's OK)

## Team task pool (summary)
- **Shared:** models/domains, contracts, repo/infra, results table.
- **Track 1:** above.
- **Track 2:** data prep + dedup + splits; secret & audit canaries; harness (ppl, routing acc, exposure, calibrated loss MIA, routing MIA, one-run audit); dense stand-in validation; Gate 2; LiRA, extraction, dilution (should).
- **Track 3:** threat model writeup; `budget.py`; DP router init + noise sweep; RT decision (+DP proxy classifier, stretch); hyperparameter policy; PATE feasibility + agreement diagnostic (core); teachers, GNMax, data-dependent accounting, student, merge (should); global PATE (stretch).
- **Writing:** utility-vs-ε, leakage-vs-ε by component, audited vs theoretical ε, minimal-recipe recommendation, final report (RQ1–3), presentation.

**Critical path:** contracts → Gate 1 → validated harness → Gate 2 → DP-SGD + accounting → grid. PATE feasibility in parallel.

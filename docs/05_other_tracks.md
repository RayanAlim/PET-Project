# 05 — Other Tracks (context + dependencies)

## Track 2 — Data & attacks (Rayan or Sheza) — owns RQ2
- **Data:** public slice (FineWeb-Edu or DCLM sample), math (FineMath/OpenWebMath), code (Python subset of The Stack); cross-set dedup (exact + MinHash) so owner docs aren't in public data (otherwise "leakage" is confounded — see paper's 0.1% public-model extraction floor); one doc per sequence; fixed splits (train / heldout / MIA in-out pool).
- **Canaries:** Secret-Sharer-style secrets at repetitions {1,4,16}; ~1,000 audit canaries each included w.p. ½ (one-run audit, Steinke–Nasr–Jagielski NeurIPS 2023); manifest is ground truth.
- **Harness on `score()`:** perplexity, per-layer routing accuracy, canary exposure, reference-calibrated loss MIA (target loss − public-model loss), routing-score MIA, one-run ε audit; later LiRA (16–32 shadow experts), paper's prefix extraction, MoE-dilution measurement (standalone vs merged leakage). Reports TPR@0.1%/1% FPR.
- **Gate 2 (joint with Track 1):** leakage measurable on the non-private merged model at ε=∞. If not, raise canary repetitions/epochs before any DP run matters.

**Track 1 → Track 2:** releases, `load_merged`/`load_standalone`, router-logit capture, doc-subset training for shadow experts.
**Track 2 → Track 1:** dataset shards + canary manifests (until then, Track 1 uses stand-in data).

## Track 3 — Privacy mechanisms & accounting (Rayan or Sheza) — owns RQ3
- Threat model + privacy section of the report.
- `budget.py`: calibrate noise, compose per-owner ε, split budget across mechanisms.
- DP router init (Gaussian mean, joint clipping across layers) + noise sweep.
- Decision on optional router tuning: DP proxy classifier or drop RT.
- Hyperparameter policy (tune on surrogate/public).
- **Per-owner PATE:** feasibility analysis first (naive noisy-averaged distributions are almost certainly too noisy; Confident-GNMax with data-dependent accounting is the workable path), teacher-agreement diagnostic (within-domain shard teachers vs cross-domain experts), sharded LoRA teachers, GNMax aggregation over a public-chosen candidate set, distill a FlexOlmo-shaped student expert, merge, compare to DP-SGD at matched ε. Global PATE is stretch.

**Track 1 → Track 3:** dense-LoRA training mode on doc subsets (teachers), the expert trainer for student distillation, releases for merging the student.
**Track 3 → Track 1:** `budget.py`, `dp_router_vectors`, RT decision.

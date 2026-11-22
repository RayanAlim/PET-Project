# 03: Track 1 Spec (Training Pipeline)

Track 1 owns RQ1: does per-owner DP degrade the merge itself? It also builds everything the other tracks train or evaluate with. Defaults below are starting points. Record any change in `NOTES.md`.

---

## Phase A: Base setup

**Models (default; see `07_open_decisions.md`):**

- A small dev model (~135–360M) for iteration, and a ~1B main model.
- Prefer a family where both sizes share the same MLP layout (SwiGLU `gate_proj` / `up_proj` / `down_proj`). This keeps the wrapper generic.
- Candidates:
  - SmolLM2 135M/360M/1.7B (one family).
  - OLMo-2 1B for the main model, which shares lineage with FlexOlmo.
- Verify the HF ids and licenses before committing.

**Stand-in data until Track 2 delivers:**

- A pluggable loader that returns one-document-per-sequence samples with `doc_id`.
- Use small public slices: a general web slice for "public", and math and Python code for the two owners. 5–20M tokens per owner is enough for dev.
- The final format is defined in `04_interfaces.md`. Write the loader against that interface.

**Infra:**

- Experiment tracking (W&B or equivalent).
- Config-driven runs (one yaml per run).
- A job launcher that writes `results/runs/<run_id>/meta.json` and appends a row to `results/results.csv`.

---

## Phase B: MoE layer and exactness tests

### `LoRALinear` (write it yourself)

- Wraps a frozen `nn.Linear`: `y = W x + (α/r) · B(A x)`. A uses Kaiming init, and **B is initialized to zeros**.
- A and B must be plain `nn.Linear` submodules so Opacus's grad samplers apply.
- Avoid PEFT here. Its wrappers add dropout and config indirection that make Opacus integration and debugging harder.

### `FlexMoEFFN`

Replaces `layer.mlp` in each decoder layer.

**Experts:**

- `experts[0]`: the original MLP, frozen.
- `experts[1..n]`: deep copies of the original MLP. Base weights are frozen, and `LoRALinear` wraps `gate_proj`, `up_proj` and `down_proj`. Make the target modules configurable.

**Router (separate modules, not one matrix):**

- `router_pub = nn.Linear(h, 1, bias=False)`, frozen.
- `router_i = nn.Linear(h, 1, bias=True)` per expert. Its bias is b_i.
- Logits are the concatenation `[router_pub(x), router_1(x), …]`.
- Reason: a single `nn.Linear(h, n+1)` would force the frozen and trainable rows into one parameter. Opacus would then clip and noise the frozen `r_pub` row too.

**Gating:**

- Configurable `top_k` and `softmax_mode ∈ {all_then_topk, topk_then_softmax}`, pending verification against the official code.
- For training with two experts, `top_k = 2` (both experts, softmax-weighted) is a reasonable default. **(verify)**
- Bias mode is configurable: `fixed` (a negative constant) or `learned` (initialized negative). **(verify)**

**Hooks:**

- Optionally store the router logits of the last forward pass. Track 2's `score()` needs per-layer router logits; see `04_interfaces.md`.
- Make this zero-cost when disabled.

### Router init (`router_init.py`)

- `compute_router_vectors(base_model, docs) -> Tensor[L, h]`: for each MoE layer ℓ, average the MLP-input hidden states (post-norm, i.e. exactly what the router sees) over tokens, then over documents.
- `r_pub` is computed from public docs. `r_i` comes from owner docs S_i.
- **Non-private version:** for dev and for recipes R0–R2.
- **DP version:** provided by Track 3 through the interface in `04_interfaces.md`. Until it arrives, implement a clearly labeled reference version: clip the stacked [L·h] vector per document to norm C, sum, add N(0, σ²C²), and divide by a public constant m. Track 3 owns calibrating σ.
- **Scale check:** log the initial router logit gaps on held-out data. If they are huge or tiny, add a configurable `router_init_scale` so the initial gaps are O(1). Note this in `NOTES.md`.

### Upcycling

`upcycle(base_model, n_experts, lora_cfg, layers="all")` swaps MLPs in place. Support MoE on a subset of layers as an option, but default to all layers like the paper.

### Exactness tests (pytest; must pass before any experiment)

1. **Identity:**
   - Setup: an upcycled model with B=0 LoRA (expert equals public FFN) and any router values.
   - Requirement: logits match the base model (fp32, atol ~1e-5). Test with `top_k = n_experts`, or with renormalized top-k weights, so the gate weights sum to 1.
   - If you use `all_then_topk` without renormalization and k < n, weights don't sum to 1 and this test doesn't apply. Document it.
2. **Merge consistency:**
   - Setup: train a few steps on random data, release, then merge with only that expert.
   - Requirement: logits identical to the training model.
3. **Multi-expert merge sanity:**
   - Setup: merge two releases.
   - Requirement: each owner's row and LoRA weights land in the right slot (check by loading and diffing tensors).
4. **Freezing:** after one optimizer step, all frozen parameters (including `router_pub`) are bit-identical.

---

## Phase C: Non-private training, merge, and Gate 1

**Coordinated two-expert training:**

- Trainable parameters: LoRA A/B on expert i, `router_i` weight, and bias if learned. Everything else is frozen.
- Loss: per-sequence mean token loss, then mean over the batch. Use this same loss code in DP mode later, so the two modes differ only in the optimizer and sampler.
- bf16 autocast. Gradient checkpointing is allowed in non-DP mode; see the DP pitfalls before using it with Opacus.
- Starting hyperparameters (tune on dev): LoRA rank 32, α = 2r, AdamW lr ~2e-4 for LoRA, possibly a higher router lr, `seq_len` 1024 (512 on dev), 1–3 epochs.

**Release and merge:** follow the format in `04_interfaces.md`. Provide `load_merged(base_model_id, public_router_path, release_dirs, top_k, ...)`.

**Dev-level evaluation (`quick_eval.py`, for your own gating; Track 2's harness is authoritative):**

- Held-out perplexity on public, owner-1 and owner-2 data.
- Per-layer routing accuracy: the fraction of domain-i tokens whose top-1 expert is i. Also the full routing distribution per domain per layer, mirroring paper Fig. 2.

**Gate 1 (non-private merge works). Pass criteria; tighten after seeing dev numbers:**

- On each owner's domain, merged in-domain perplexity is clearly better than the public model's and reasonably close to the standalone two-expert model's. Report the merge gap = merged ppl − standalone ppl.
- Public-domain perplexity of the merged model is not meaningfully worse than the base model's (within a few percent).
- Routing accuracy is well above uniform at most layers.
- Run on dev first, then on the 1B model.
- **If Gate 1 fails:** check top-k semantics, the bias, router init scale, and LoRA rank before changing the design. Report to the user with numbers.

**LoRA vs. full-FFN parity (should-do):** on the dev model, train one owner with a full trainable FFN copy and one with LoRA, both at ε=∞. Compare standalone and merged perplexity and routing. If LoRA is much worse, raise the rank or report it.

---

## Phase D: DP-SGD

**Opacus wiring (`dp.py`):**

- Use `PrivacyEngine.make_private(...)` with `poisson_sampling=True`.
- `max_grad_norm` C is a single per-sample clip over all trainable parameters.
- `BatchMemoryManager` handles large logical batches (target logical batch ~1k–4k sequences; Li et al. 2022 show large batches help).
- Use DPDDP for multi-GPU.
- Set `noise_multiplier` from the accountant. Use Opacus `get_noise_multiplier` until Track 3's `budget.py` lands, then switch. Record ε from the accountant in `meta.json`.
- δ default: ≤ 1/(10·N_docs), and at most 1e-6. **(open decision)**

**Verify Opacus coverage:** every trainable parameter must have a `grad_sample` after backward. Assert this in a test. Frozen modules should be ignored, but confirm no unsupported trainable module exists.

**Per-sample gradient verification (pytest; must pass before DP experiments):**

1. Use the dev model in fp32 with a batch of 4–8 sequences of varying length.
2. Reference: for each sample j, zero grads, backward on that sample's loss alone, and record the gradient of every trainable parameter.
3. Compare against Opacus's `p.grad_sample[j]` (before clipping) with rtol ~1e-3.
4. Also check that the clipped and noised aggregate behaves as expected with noise set to 0.
5. A mismatch here silently invalidates the privacy guarantee.

**DP pitfalls to check:**

- **HF default loss:** normalizes over all tokens in the batch, which couples samples. Use the custom per-sequence loss. The Opacus `loss_reduction` setting must match ("mean" over samples).
- **Gradient checkpointing + Opacus hooks:** activation recomputation can interfere with grad-sample hooks. Start without checkpointing in DP mode. If memory demands it, verify per-sample gradients *with* checkpointing enabled before using it.
- **Mixed precision:** run the per-sample gradient test in fp32, then run a bf16 sanity comparison. If bf16 grad samples drift badly, keep LoRA and router parameters in fp32.
- **Poisson sampling:** produces variable and occasionally empty batches. Handle both.
- **Ghost clipping:** recent Opacus versions offer it to save memory. It is optional, and if used it needs re-verification.
- **R1 recipe (DP LoRA, non-private router):**
  - Put only the LoRA parameters in the private optimizer, and give `router_i` a separate standard optimizer that uses the ordinary summed `p.grad`.
  - Verify that Opacus still populates `p.grad` for the router as expected, and that router gradients are not clipped or noised.
  - Label the run as an *incomplete-by-design* recipe.
- **Throughput:** benchmark GPU-hours per run at dev and 1B scale, and put the numbers in `NOTES.md`. Rough expectation: a 1B DP LoRA expert on ~100M tokens × a few epochs takes a few GPU-hours.

---

## Phase E: Experiment grid (with Tracks 2 and 3)

Training data comes from Track 2, with audit canaries already embedded per its manifest. Every run produces a release and `meta.json`, and Track 2's harness evaluates releases and merged models.

**Recipes (RQ2 ladder):**

| Id | Router init | Expert LoRA | Router training | Proxy/RT | Complete? |
|---|---|---|---|---|---|
| R0 | non-private | non-private | non-private | none | n/a (ε=∞ baseline) |
| R1 | non-private | DP-SGD | non-private | none | No (isolates router leakage) |
| R2 | non-private | DP-SGD | DP-SGD (jointly with LoRA) | none | No (init unprotected) |
| R3 | DP (Track 3) | DP-SGD | DP-SGD | none | **Yes** (no router tuning) |
| R4 | DP | DP-SGD | DP-SGD | DP proxy + RT | Yes (only if Track 3 keeps RT) |
| R5 | per-owner PATE student | — | — | — | Track 3 runs it with your trainer |

**Grid:**

- ε ∈ {∞, 8, 4, 1} × R1–R3 (+R4 if applicable) × 2 owners, all at 1B. The ε=∞ runs are shared.
- Fix N (tokens per owner) across ε.
- For R3, the budget split between init and DP-SGD comes from Track 3's `budget.py`.
- **Merged models:** for each recipe × ε, merge both owners' experts at the same ε. Track 2 evaluates them.
- **Should-do:** mixed merges (one private and one non-private expert) to measure cross-expert routing interference. Also repeat key configurations with additional seeds for error bars.
- **RQ1 analysis (yours):**
  - Utility vs. ε, standalone vs. merged.
  - Merge gap vs. ε.
  - Per-layer routing accuracy vs. ε.
  - Router-row geometry vs. ε: cosine similarity between the r_i of different owners and to r_pub. The hypothesis is that DP noise pulls rows together, mirroring the paper's random-init ablation.
  - Bias and init ablations under DP.
- **Stretch:** one 7B LoRA expert at ε ∈ {∞, 8}, only if budget remains and the user approves.

---

## Deliverables Track 1 owes other tracks

1. **Releases** in the shared format, plus a `public_router` artifact for each base model.
2. `load_merged(...)` and `load_standalone(release)` returning HF-compatible models with router-logit capture available.
3. **Dense-LoRA training mode:** the same trainer with no MoE, LoRA on the base MLP, and training on a given `doc_id` subset. Track 3 uses it for PATE teachers and Track 2 for LiRA shadow models. Shadows also need "train expert on this doc_id subset" for MoE experts.
4. **Throughput numbers and a config template** so the other tracks can launch runs without editing training code.

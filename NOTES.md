# NOTES — Track 1 running log (implementation agent maintains)

Conventions: all times are UTC. "Stand-in" = Track-1 stand-in data (no MinHash dedup, no canaries).

## Decisions
- 2026-11-08: **dev = `HuggingFaceTB/SmolLM2-135M`** (rev 93efa2f097), **main = `allenai/OLMo-2-0425-1B`** (rev a1847dff35). Both are Apache-2.0 and ungated.
  - **Rationale.** OLMo-2 1B is FlexOlmo's own lineage. It has the same block type (post-norm / "reordered norm", so the MLP and router see the *raw residual stream*), the same tokenizer (dolma2, 100k vocab) and the same SwiGLU `gate/up/down_proj` MLP. With only 16 layers it is cheap per token for an MoE plus per-sample DP. SmolLM2-135M is the cheapest SwiGLU model, and its pre-norm block exercises the other norm placement. The wrapper is generic: the router sees whatever `layer.mlp` receives. Tests run on SmolLM2-135M **and** a tiny random-init OLMo-2 config, so both block types are covered on CPU.
  - Other candidates checked:
    - SmolLM2-360M: h=960, 32 layers.
    - SmolLM2-1.7B: h=2048, 24 layers. Same family as dev, but 24 layers and a 49k vocab (cheaper logits).
    - Qwen3-0.6B: h=1024, 28 layers.
    - OLMo-2-1124-7B: h=4096, 32 layers. The stretch 7B, and FlexOlmo's actual public-model architecture.
  - Throughput numbers will be added under "Throughput" once a GPU is available.
- 2026-11-08: **Gating default = all experts active, softmax over all experts, no renormalisation.** This applies in training (2 experts) and at merge (N+1). It matches the released `allenai/FlexOlmo-7x7B-1T` HF config (`num_experts_per_tok = num_experts = 7`, `norm_topk_prob = false`) and gives an exact identity at B=0. Top-k is configurable (`all_then_topk` ± renorm, `topk_then_softmax`).
- 2026-11-08: **No load-balancing loss** (the official code uses 0.01). It is computed over the batch, so it couples samples, which is incompatible with per-sample DP. It is also not meaningful with a frozen public expert. z-loss is off.
- 2026-11-08: **Bias b_i = learned, projected to ≤ `bias_max` (default 0) after every optimizer step.**
  - Why not `min(b,0)` in the forward like the official code: Opacus computes the bias per-sample grad *inside* `nn.Linear`. Any re-parametrisation outside the module would make `grad_sample` differ from the true gradient. A projection is post-processing, so it is DP-safe and keeps `router_i` a plain `nn.Linear(h,1,bias=True)` that maps 1:1 to the docs/04 release keys.
  - Init modes: a constant, or `midpoint` (see below).
- 2026-11-08: **LoRA experts share the public FFN's frozen base `nn.Linear` objects.** There is no deep copy. The math is identical and it saves one FFN copy of memory per expert. Frozen sharing is DP-safe: no shared *trainable* params.
- 2026-11-08: **Expert compute is dense** (all n+1 ≤ 3 experts evaluated, gate weights applied). It is simple, exact and Opacus-friendly. Sparse dispatch is unnecessary at n ≤ 3.
- 2026-11-08: Router logits are computed in **fp32** (autocast disabled inside the router). Router and LoRA params stay fp32; the base model is bf16 on GPU.
- 2026-11-08: **Router-init scaling.** Softmax is invariant to adding a common vector to every row, so only (r_i − r_pub)·x matters. Rows are therefore *not* individually normalised. Every row in layer ℓ is multiplied by a **public** constant `s_ℓ = router_init_scale / E_public‖x_ℓ‖²`, stored in the public-router artifact (`layers.{l}.input_sqnorm`). Each owner applies it without seeing anyone else's data.
- 2026-11-08: **`bias_init: midpoint`** (new option): `b_ℓ = (‖r_pub‖² − ‖r_i‖²)/(2 s_ℓ)` places the binary boundary r_i·x + b = r_pub·x halfway between the two domain means (identity-covariance LDA). It is pure post-processing of the released r_i and the public r_pub, so it adds **no extra privacy cost**. Motivation: at scale c=1 the init gap was positive on *both* owner (+0.15) and public (+0.12) data, an offset that a bias should absorb.

## Verifications against official code/paper
Source: github.com/allenai/FlexOlmo @ main (pushed 2026-04-20). The HF model is `allenai/FlexOlmo-7x7B-1T`.
- **Top-k / softmax semantics:**
  - The router is softmax over **all** experts, then top-k; renormalisation is optional (`normalize_expert_weights`, default None). See `src/flexolmo/nn/moe/router.py:189-201` and OLMo-core `MoERouter` (`gating_function=softmax` default).
  - **2-expert training uses `top_k=1`**, the default of `olmoe_nx7b` (`src/flexolmo/internal/model_utils.py:35`), with `lb_loss_weight=0.01` and `z_loss_weight=0.001` (`model_utils.py:40-41`, `src/scripts/train/OLMoE-2x7B-mid-train.py:53`).
  - **Released merged model:** `num_experts_per_tok=7` of 7 experts, `norm_topk_prob=false` (HF `config.json`).
  - **The paper says top-4 of 8.** → The paper, the training script and the release disagree. **Discrepancy with docs/01** (which only flagged the question). We default to all-experts softmax and keep top-1 training as an ablation.
- **Bias b_i fixed vs learned, value:**
  - It is a **learned** `nn.Parameter` (`expert_bias`, shape [n−1,1]), applied as `logits[:,1:] += min(b, 0)` (`router.py:150, 180-183`).
  - It is initialised with `torch.empty`, so its **init is undefined** in the code.
  - It only exists in `MoELinearRouterWithExpertBias` (router type `with_expert_bias`). **The released 2x7B train and merge scripts have that router commented out**: `OLMoE-2x7B-mid-train.py:50` and `src/scripts/upcycle/merge_experts_to_flexolmo.py:24` use plain `olmoe_nx7b`. The HF FlexOlmo config/model has no bias term.
  - → **Discrepancy:** the paper (§3.3.2, Table 1: 46.7 vs 45.8 without bias) uses a bias, but the released pipeline appears not to. The bias stays configurable and we ablate it.
- **Router embeddings: per-layer or shared:**
  - **One vector per domain, shared across ALL layers.** `dense_to_expert_moe.py:196-206, 294-297` concatenates the per-domain GRIT embeddings and copies the same `[n·4096]` tensor into every layer's `router.weight`.
  - Embeddings are the mean GritLM-7B embedding over ≤1,000 random docs (`src/scripts/utils/get_domain_embeddings.py:63-68`).
  - → **Discrepancy with docs/01's guess** ("per-layer is natural"). We default to **per-layer** mean MLP-input hidden states (GRIT is 4096-d and our h differs; this is the paper's "Public" init, Table 3) and keep a shared mode as an option.
  - **Implication for Track 3:** a shared vector has an L× smaller DP-init footprint (one h-vector, no stacking across layers).
- **How r_pub is initialised and frozen:**
  - Init: the mean GRIT embedding of public docs (`src/data/domain_embeddings/grit/public.npy`, passed as `embeddings[0]`).
  - Frozen by **zeroing the gradient of the first half of a single flattened router parameter** after backward (`src/flexolmo/train/train_module/transformer.py:161-191`; experts are masked the same way, "first_half").
  - Under DP-SGD that trick would clip and noise r_pub together with r_i inside one parameter, which is exactly what our separate-module design avoids.
  - Unseeded router weights use `trunc_normal(std=0.002, a=-0.006, b=0)` (`router.py:240`). We use the same for `router_i` before init.
- **Freezing in the official 2-expert run:** embeddings, attention, `feed_forward_norm` and `lm_head` are frozen (`OLMoE-2x7B-mid-train.py:55-59`). That matches our setup (everything except expert-1 FFN and router row 1).

## Deviations from spec
- **docs/03, identity test tolerance:** we compare end logits at atol 1e-4 / rtol 1e-4 in fp32 (30 layers of fp32 rounding). The observed max error is far below that.
- **docs/03, gating default:** the spec suggested top_k=2 with 2 experts. We use the same thing (all experts) but also apply it at merge (3 experts), not top-k<n. The paper's top-k is an ablation.
- **docs/03, "post-norm hidden states":** for OLMo-2 the MLP input is the *un-normalised* residual stream, so "post-norm" is not universally right. We hook the actual MLP input instead.
- **Load-balancing loss dropped** (see Decisions).
- **docs/04 interface addition (proposal below):** `public_routers/<slug>.safetensors` additionally carries `layers.{l}.input_sqnorm` (public constant).

## Throughput
- **dev (SmolLM2-135M), 2-expert MoE, LoRA r32, seq 512, bf16:**
  - L40S (ml.g6e.2xlarge): ~30k tok/s non-DP at batch 32. One expert = 9.6M tokens (20k docs, 1 epoch) = 5.3 min = **0.09 GPU-h**. A full Gate 1 (2 experts + public router + eval) ≈ 15 min.
  - L4: 12.3k tok/s non-DP and 11.0k tok/s DP (Opacus hooks + clip + noise) at batch 16. **DP overhead is only ~11%**, because per-sample grads exist only for the LoRA and router (tiny).
  - Peak memory is high: 16 GB at batch 16 × 512 on dev. Dense 2-expert FFN activations plus fp32 CE over the 49k vocab dominate.
- **1B (OLMo-2-0425-1B), seq 1024:** **OOM on a 24GB L4 even at batch 4** (non-DP and DP). Activation memory: 2 dense experts × 16 layers × 8192-wide FFN, plus 100k-vocab logits.
  - Non-DP uses gradient checkpointing.
  - **DP cannot use checkpointing:** HF gradient checkpointing + Opacus hooks yields `grad_sample=None` (verified, `tests/test_per_sample_grads.py::test_per_sample_grads_with_grad_checkpointing` is a strict xfail), and DP mode now refuses it.
  - The 1B DP physical batch is therefore small; it is measured on the L40S (gpu_checks2).

## Gate results
- **Gate 1 (dev, SmolLM2-135M, stand-in data, R0, c=10, learned bias init 0), 2026-11-08 23:50 UTC. PASS on perplexity; routing caveat.**
  Held-out ppl (500 docs/domain, seq 512):

  | model | public | math | code | top-1 routing acc |
  |---|---|---|---|---|
  | base | 15.425 | 6.975 | 4.928 | – |
  | standalone math | 15.507 | **6.451** | 5.026 | pub 0.14, math 0.99 |
  | standalone code | 15.502 | 7.120 | **4.408** | pub 0.15, code 1.00 |
  | merged (pub+math+code) | 15.468 (+0.28%) | **6.511** (−6.7% vs base) | **4.452** (−9.7%) | pub **0.06**, math 0.72, code 0.97 |

  - The merge gap is small: math +0.060 (0.9%), code +0.044 (1.0%). Public ppl is within 0.3% of base.
  - Merged routing on math tokens is 72% math / 27% code (min layer acc 0.35). On code tokens it is 97% code.
  - **Expert creep:** public tokens go to the experts (public 6%, math 34%, code 60%). Training only on owner data rewards using the expert everywhere, and nothing ever pushes the gate back toward public. The learned bias (projected ≤0) **pins at 0**, because its gradient always points up. The official `min(b,0)` parametrisation has the same failure. Router gaps on *public* held-out data went from −0.16 at init to +0.47 after training.
  - Ppl barely suffers because the LoRA experts are small deltas on the public FFN. But this matters for routing accuracy, for opt-out semantics, for the routing-score MIA, and likely under DP. → Testing **fixed** negative bias variants (−2, midpoint) in dev_suite2.
- **Dev scale/bias ablations (R0, learned bias):**

  | variant | merged ppl pub / math / code | merge gap math / code | public ppl Δ vs base | merged routing acc pub / math / code |
  |---|---|---|---|---|
  | c=1, b=0 | 15.473 / 6.513 / 4.461 | 0.063 / 0.053 | +0.31% | 0.01 / 0.66 / 0.97 |
  | c=10, b=0 | 15.468 / 6.511 / 4.452 | 0.060 / 0.044 | +0.28% | 0.06 / 0.72 / 0.97 |
  | c=10, midpoint (learned) | 15.465 / 6.506 / 4.454 | 0.056 / 0.045 | +0.26% | 0.09 / 0.76 / 0.97 |
  | **c=100**, b=0 | 15.478 / 6.537 / 4.429 | 0.087 / 0.023 | +0.34% | **0.64** / 0.78 / 0.95 |

  | c=10, **fixed b=−2** (bias not trained) | 15.469 / 6.506 / 4.475 | **0.032** / 0.047 | +0.28% | **0.96** / 0.27 / 0.76 |

  | c=10, router_lr **1e-4** (vs 1e-3) | 15.468 / 6.554 / 4.511 | 0.082 / 0.081 | +0.27% | 0.60 / 0.78 / 0.96 (gate mass 0.37 / 0.43 / 0.57) |
  | **c=100, router_lr 1e-4** | 15.468 / 6.593 / 4.424 | 0.133 / **0.016** | +0.27% | 0.72 / 0.74 / 0.94 (gate mass **0.65 / 0.66 / 0.91**) |
  | c=10, **fixed midpoint** bias | 15.468 / 6.505 / 4.459 | 0.055 / 0.050 | +0.28% | 0.15 / 0.81 / 0.96 |
  | c=10, **top-1 training** (official script's top_k=1, no renorm, no LB loss; merge = all experts) | 15.887 / 6.868 / 4.760 | 0.219 / 0.266 | **+3.0%** | 0.01 / 0.94 / 0.91 |
  | c=10, **LoRA rank 8** (vs 32) | 15.439 / 6.570 / 4.573 | 0.045 / 0.038 | +0.09% | 0.07 / 0.72 / 0.97 |
  | c=10, **full-FFN expert** (parity check; lr 5e-5) | 15.452 / 6.437 / 4.318 | 0.068 / 0.050 | +0.17% | 0.01 / 0.63 / 0.98 (gate mass 0.18 / 0.53 / 0.84) |
  | c=10, **frozen router** (init only, never trained) | 15.468 / 6.567 / 4.530 | 0.088 / 0.092 | +0.28% | 0.73 / 0.73 / 0.94 |

  **Router lr 1e-4 at c=10 ≈ c=100 at 1e-3**, which confirms the lr/scale explanation of creep. **Gate mass reveals soft routing:** in the merged 3-expert model, public tokens put only 0.37 of their weight on the public expert (uniform = 0.33), and math tokens put 0.43 on the math expert. Top-1 accuracy overstates how decisive routing is. For RQ1 under DP, report both top-1 acc and gate mass.

  **Decisive vs soft routing trade-off.** c=100 with lr 1e-4 gives the most decisive routing (mass 0.65 / 0.66 / 0.91) and the best code merge gap (0.016), but the worst math gap (0.133): a third of math-token mass falls back to public, since math overlaps more with web text than code does. Soft routing (c=10, lr 1e-3) spreads mass and does better on math. **This is the RQ1 tension:** decisive routing isolates experts (good for opt-out and for limiting where a private expert acts) but costs utility on domains that overlap public data.

  **Rank 8 keeps most of the gain** (5.8% / 7.2% vs 6.7% / 9.7% at r32) with 4× fewer LoRA params. That is attractive for DP, where the noise norm grows with √(#params). The full-FFN parity run failed on a dtype bug (fp32 FFN copy fed bf16 activations during router init; fixed plus regression test) and was requeued.

  **LoRA vs full-FFN parity:** LoRA r32 captures ~85% (math) / ~78% (code) of the full-FFN in-domain gain (6.7 / 9.7% vs 7.8 / 12.4%) with a similar merge gap, so the LoRA deviation from the paper is acceptable. Creep is stronger with full FFNs (public gate mass 0.18).

  **Top-1 training is clearly worse:** standalone public ppl is 17.1 / 19.5. Without renormalisation, top-1 scales the FFN output by p<1, which breaks the identity at init, and training then distorts the public path. This supports our all-experts-softmax default (= the released HF config).

  **The init alone yields a working merge** (frozen router): the gap is larger than with a trained router, but in-domain gains are still 5.9% / 8.1%. For DP this means router *training* can be dropped (no privacy cost beyond the init) at a modest utility loss. That is a candidate "minimal recipe" component.

  **A fixed negative bias fixes creep**: public tokens stay public at 0.90–1.00 in every layer, and cross-expert confusion is small (math→code 0.07, code→math 0.005). In-domain ppl is unchanged even though top-1 owner routing drops to 0.27 (math): the soft all-expert gate still gives the expert substantial weight. → **Top-1 accuracy is a harsh metric for soft gating. Report gate-weight mass as well** (TODO in quick_eval). Perplexity is quite insensitive to routing in this LoRA regime.

  **Expert creep is governed by router lr relative to the router-init scale.** Adam moves each weight by about lr per step regardless of its magnitude, so a 10× larger init norm means 10× less relative drift. A learned midpoint bias barely helps because it pins at 0 again. → follow-up job: router_lr 1e-4. **Implication for DP:** DP noise adds router drift, so the router lr and init scale must be fixed a priori (on public/surrogate data).
- **Init-only routing diagnostic** (`scripts/init_sweep.py`, held-out tokens, no training):
  - Balanced top-1 acc at init is **0.84 (math), 0.93 (code)** from the per-layer hidden-mean init alone.
  - Argmax acc is invariant to the scale c (as it must be); c only sets gate sharpness. Mean p(expert) owner/public: c=10 → 0.61/0.46 (math), 0.72/0.41 (code); c=100 → 0.86/0.26, 0.96/0.15.
  - The midpoint bias trades owner recall for public precision (math: 0.89/0.80 → 0.77/0.92) with the same balanced acc.
  - cos(μ_math, μ_pub) per layer is 0.74–0.98; cos(μ_code, μ_pub) is 0.54–0.93.
- **Gate 1 (1B, OLMo-2-0425-1B, stand-in, R0, c=10, learned b=0, seq 1024, 10k docs/owner ≈ 7.9M tokens), 2026-11-09 01:14 UTC. PASS on perplexity; routing caveat (stronger than on dev).**

  | model | public | math | code | top-1 routing acc |
  |---|---|---|---|---|
  | base | 11.219 | 5.971 | 4.523 | – |
  | standalone math / code | 11.278 / 11.251 | **5.565** / 6.044 | 4.597 / **4.185** | math 0.73, code 0.99 |
  | merged | 11.226 (+0.07%) | **5.608** (−6.1%) | **4.206** (−7.0%) | pub 0.09, math 0.31, code 0.98 |

  - Merge gap: math 0.043 (0.8%), code 0.021 (0.5%).
  - **Cross-expert creep:** the code expert takes over. Merged routing on public is pub/math/code = 0.09/0.24/0.67, and on math it is 0.08/0.31/0.61. The code expert's router gap on public data went from −0.31 at init to +0.83.
  - Despite that, merged math ppl is within 0.8% of standalone: the code-LoRA barely hurts math text.
  - Cost: 0.45 GPU-h per 1B expert (L40S, grad checkpointing, ~4.9k tok/s).
  - **1B learned midpoint bias:** merged ppl 11.231 / 5.597 / 4.213 (gain 6.3% / 6.9%), merge gap 0.033 / 0.027, public +0.11%, routing pub 0.11 / math 0.41 / code 0.97. A slight improvement in math routing, but creep is essentially unchanged (as on dev: the learned bias pins at 0).
  - **1B fixed b=−2** (rerun 2026-11-10 after the suspension): merged ppl 11.233 / 5.625 / 4.203, gain 5.8% / 7.1%, merge gap 0.046 / 0.014, public +0.13%. Routing pub **0.81** / math 0.21 / code 0.92 (gate mass 0.54 / 0.29 / 0.76).
    **The creep fix replicates at 1B with no utility cost** (public routing 0.09 → 0.81). As on dev, math's top-1 share drops while its ppl gain holds.
  - DP R2 ε=8 at 1B: see the DP section.

## DP results (dev, stand-in data, a-priori hyperparameters: logical batch 256, 2 epochs, Adam lr 1e-3, C=1, c=10, learned b=0)
- **R2, ε=8** (DP LoRA + DP router, non-private init). Accountant: ε=7.953 at δ=1e-6, σ=0.576, q=0.0128, 157 steps. 0.45 GPU-h per expert on A10G.

  | | merged ppl pub / math / code | in-domain gain vs base | merge gap math / code | merged routing acc pub / math / code |
  |---|---|---|---|---|
  | R0 (non-DP, same c/bias) | 15.468 / 6.511 / 4.452 | 6.7% / 9.7% | 0.060 / 0.044 | 0.06 / 0.72 / 0.97 |
  | **R2 ε=8** | 15.469 / 6.878 / 4.890 | **1.4% / 0.8%** | 0.038 / 0.036 | **0.73 / 0.75 / 0.93** |

  | R1 ε=8 (DP LoRA, **non-private router**), math only | standalone math 6.808 (R2: 6.840) | 2.4% | – | standalone pub 0.53 / math 0.88 (R2 standalone: 0.75 / 0.90) |

  R1: the non-private router moves ~9× more than the DP router (update L2 norm 9.8 vs 1.1) and starts to creep (public routing 0.53). **In R1 the unprotected router is the component that adapts most to owner data**, i.e. exactly the channel R1 isolates for Track 2's routing-score MIA.

  | **R3-ref ε=8 total** (DP init + DP LoRA + DP router; complete, no router tuning), math only | standalone math **6.842** (R2: 6.840) | 1.9% | – | standalone pub 0.73 / math 0.90 (R2: 0.75 / 0.90) |

  **The complete recipe costs ≈ nothing over R2 at ε=8.**
  - DP init (reference mechanism): centred on public μ_pub, jointly clipped across layers at C = 7.17 (the 90th percentile of *public* docs' centred norms; 77% of owner docs got clipped), Poisson q=0.05 (1,002 docs sampled), σ_init = 2.10 (ε_init alone = 0.4 at δ=1e-6).
  - It keeps about 80% of the non-private init separation: router gap owner/public +0.417 / −0.132 vs +0.505 / −0.162.
  - Under RDP composition the init costs effectively zero at the DP-SGD level: σ_SGD = 0.5759 with or without the init.
  - For Track 3: centring on the public mean plus joint clipping make a cheap, effective DP router init. The 5% budget share can probably go lower.
- **1B R2 ε=8** (accountant 7.88, σ=0.631, q=0.0256, **79 steps**, N=10k docs, 2 epochs, physical batch 4 × 1024, 0.69 GPU-h per expert on L40S):
  - Merged ppl 11.227 / 5.963 / 4.495: **gain vs base only 0.1% (math) / 0.6% (code)** (non-DP 1B: 6.1% / 7.0%).
  - Merge gap 0.014 / 0.011, public +0.07%. Routing pub 0.53 / math 0.41 / code 0.97 (gate mass 0.39 / 0.37 / 0.51).
  - **The merge doesn't break, but at these a-priori settings the DP expert learns ~nothing at 1B.** Likely cause: too few DP steps / too little data per step (79 steps over 10k docs). DP-SGD is data- and step-hungry.
  - Next: decide the knob from the dev sensitivity runs (more epochs vs larger batch) and use the full 20k docs.
- **R2 ε=1** (rerun after the suspension: math expert from the original job, code expert retrained 2026-11-10 against the *same* public router, sha256 1fb8531d02be; accountant ε=0.991, σ=1.291, 157 steps): merged ppl 15.467 / 6.932 / 4.895, **gain 0.7% / 0.7%**, merge gap 0.031 / 0.020, public +0.27%, routing pub 0.75 / math 0.73 / code 0.94 (gate mass 0.39 / 0.40 / 0.52).
  **Across ε ∈ {∞, 8, 1} on dev, the merge gap and routing never degrade. DP's cost is entirely in the experts' gain (6.7 → 1.4 → 0.7% for math).**
  - DP sensitivity: **4 epochs** (313 steps vs 157, ε=8): standalone math 6.793 vs 6.840, so more DP steps help modestly.
  - DP sensitivity: **logical batch 1024, 4 epochs** (79 steps, σ=0.765, ε=7.86, 0.85 GPU-h on A10G): standalone math 6.821. **At fixed data, more steps (batch 256 × 4 epochs, 6.793) beat a larger batch (6.821).** More epochs is the cheapest DP utility lever found so far. All sensitivity runs are exploratory on stand-in data; final-grid hyperparameters still need a public/surrogate domain.
  - DP sensitivity (exploratory, stand-in data, R2 ε=8, math only). **LoRA rank 8:** standalone math 6.882 vs rank 32 at 6.840. Fewer params (smaller noise norm) does **not** help here.

  **First RQ1 data point: DP at ε=8 removes most of the expert's utility gain, but does NOT break the merge.** The merge gap stays small, public ppl is unchanged, and routing is *healthier* than non-DP: the noisy router barely moves from its (non-private) init, which matches the frozen-router ablation (0.73 / 0.73 / 0.94), so there is no creep. The loss is expert-level, not merge-level.
  Caveat: the hyperparameters are untuned a-priori defaults. Utility at ε=8 is likely improvable (more epochs / larger batch, lower LoRA rank, a different lr) by tuning on a public/surrogate domain.

## bf16 vs fp32 per-sample gradients (DP), 2026-11-09, SmolLM2-135M, L40S
- Per sample, the joint gradient over all private params under bf16 autocast vs fp32 has **cosine ≥ 0.993** (6 samples) and norm ratio 0.95–1.06, so clip factors change by ≤6%. Joint relative L2 drift is 0.02–0.12.
- LoRA params: median relative drift 3%.
- **Router params: median relative drift 25%, max 70% (weight) / 130% (bias).** The router gradient depends on M_i(x) − M_pub(x), a small difference of two bf16 outputs (cancellation).
- **The privacy guarantee is unaffected.** Clipping bounds each sample's contribution regardless of numerical error, and no op mixes samples. That is the property verified exactly in fp32 on the same code path (`test_opacus_per_sample_grads_match`). This is a utility issue only, and it is small next to the DP noise: at ε=8 the noise norm is about 5× the clipped-signal norm.
- **Decision:** keep bf16 autocast for DP runs. Fallback if router utility matters: compute the MoE combination as y = M_pub(x) + Σ_i w_i·(M_i(x) − M_pub(x)) with the LoRA delta path in fp32, or run DP in fp32 (≈2× cost).
- The test criterion is now joint cosine > 0.99 and norm ratio within ±10% (`test_bf16_grad_sample_drift`). **It passes on an L40S** (2026-11-10, job flexdp-rerun-1b-fixed-1110-2x).

## Interface change proposals
0. **The public router must be built ONCE and distributed as a fixed artifact, never rebuilt per job.** Rebuilding it from the same docs and seed on different GPUs (A10G vs L4, bf16) gave relative differences of ~1e-4. That is harmless for utility, but it breaks bit-exact merge consistency, and owners must train against the identical r_pub. So far every merge paired releases with the router from their own job; the post-suspension reruns ship the original file explicitly. Proposal: add `public_router_sha256` to `meta.json`, and have `load_merged` assert that it matches.
1. `public_routers/<slug>.safetensors`: add `layers.{l}.input_sqnorm` [1] (E_public‖x_ℓ‖², the public router-scale constant) and safetensors metadata `router_init_scale`. This is additive, and readers that ignore it are unaffected.
2. `meta.json`: add `gating.renorm`, `gating.bias_max`, `lora.full_ffn`, `mode` (moe|dense) and `data.standin`. All additive.
3. **Track 2 release format (2026-11-22).** Accept Track 2's JSONL release as the dataset contract in place of §2/§3 (Parquet, `canary_` prefix, JSON manifest). Sequence format `[BOS] + ids + [EOS]`, 256 tokens.
4. **`score()` contract (2026-11-22).** Accept Track 2's version in place of §4: `model.last_routing_probs` (list of `[B,T,E]`), loader `module:function(device)`. We provide `flexdp.eval.track2_adapter`.
5. **Results table (2026-11-22).** Owner-specific columns appended for resp/gen/pubmed; Track 2 keeps its own table, joined on `run_id`.

## AWS / infra log
- 2026-11-08 22:20 UTC: requested EC2 quota "Running On-Demand G and VT instances" 0 → 8 vCPU in us-east-1 (request id 7fe09b6b20fc4d868f20f587c0137ef8plVoP06r). The status went PENDING → CASE_OPENED (manual review). It is free.
- 2026-11-08 23:00 UTC: **switched to SageMaker Training Jobs** (Kai approved). Default quota is 1 instance per ml.g* type, with an account cap of 4 concurrent training instances.
  - Created S3 bucket `flexdp-track1-182102543876` (public access blocked, tagged) and IAM role `flexdp-track1-sagemaker` (inline policy: that bucket + DLC ECR pull + SageMaker log groups only).
  - Image: `pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker-v2.5`. In-container: torch 2.10.0+cu130, transformers 5.22.2, opacus 1.6.0.
  - Tooling: `scripts/sm/submit.py` (preflight import check, hard MaxRuntime), `status.py`, `fetch.py`, `race.py`.
- 2026-11-08 23:15–23:40 UTC: every ml.g6e size in us-east-1 sat in "waiting for capacity" for 20+ minutes. Workaround: queue the same job on several GPU types and stop the losers (`race.py`). Pending jobs are not billed.
- 2026-11-08 23:45 UTC: requested SageMaker quota "Number of instances across all training jobs" (L-00C91CB5) 4 → 8 (request id 0ec738d167f74f5abdb9faa4d82de2d8X7icZelK). It is free.

## Incident: AWS account suspended (2026-11-09 ~03:38 UTC), restored 2026-11-10 ~18:50 UTC
- **Timeline:** AWS suspended the account for "identity/payment verification". Kai believes our activity tripped fraud detection. Over ~5h as root on a 3-month-old credits account we created an IAM role and an S3 bucket, filed 2 quota increases, and launched ~20 SageMaker GPU jobs across 6 instance types, including racing duplicates for scarce g6e capacity. AWS auto-snapshotted all volumes at 03:38 and terminated the EC2 instances. Kai re-verified, and restored this box from its snapshot (new instance i-0a23967cbc89cb26e).
- **Audit after restore (2026-11-10 19:00 UTC):**
  - Account ACTIVE.
  - CloudTrail shows only Kai's console/support/restore actions after 03:22. No IAM users, root has 0 access keys and MFA on, no resources in unexpected regions.
  - Our S3 bucket (350 objects, 2.2 GB) and IAM role are intact. Local repo, venv, data, caches and secrets are intact at the last commit (03:22 UTC). Tests pass.
- **Spend (Cost Explorer, before credits):** SageMaker **$25.67** total (all Nov 8–9). Nothing billed for our work since. November usage across the account is $65.98, all covered by credits.
- **Lost or incomplete:**
  - R2 ε=1 dev: math expert done (ε=0.991, σ=1.291); **code expert lost mid-training; no eval**.
  - DP sensitivity ep4: expert done; **eval lost**.
  - DP sensitivity b1024: never started.
  - 1B fixed-bias: never started (both copies were still waiting for capacity).
  - Everything else completed and is local.
- New rules in CLAUDE.md (≤2 concurrent GPU jobs, no racing, no new quotas/IAM without asking).

## Compute log
- Cumulative Track 1 GPU-hours: ≈13.2 (SageMaker billable time, all instance types). SageMaker spend ≈ $32.53 ($25.67 Nov 8–9 + ≈$5.03 reruns Nov 10 + ≈$1.83 on Nov 22).
- 2026-11-22: `flexdp-t2-gate1-dev-1122`, 1× ml.g5.2xlarge, 72.6 billable min (1.21 GPU-h, ≈$1.83 at $1.515/h; estimate from billable seconds, Cost Explorer not queried). Approved by Kai that evening ("approved dev model gpu run gate 1"). One job, no retries, hard cap 1.5 h. No jobs in progress afterwards (`list-training-jobs --status-equals InProgress` is empty). The only new stored object is the 629 MB data tar in the existing bucket.
- 2026-11-22: AWS profile `10k` uses a login session that expires; the first call failed with "refresh token has expired" and Kai had to run `aws login`. Check `aws sts get-caller-identity --profile 10k` before planning unattended GPU work.

## Track 2 integration review (2026-11-22)
Source: https://github.com/RayanAlim/PET-Project @ ade7b57, cloned read-only to `external/PET-Project` (gitignored, push URL disabled). **Rule from Kai: no `git push` or any remote modification.** The review below was written from reading the code; the "Integration done" part that follows it is what was then built and run (with Kai's go-ahead).

What the repo has: Track 2 only (all 11 commits by Rayan, 2026-11-09). `flexdp_data/` builds two owners from DDXPlus (`resp` 23,838 train docs, `gen` 27,339; all ≤254 OLMo-2 tokens), C4 + PubMed public docs, and canaries. `flexdp_eval/` has `score()`, MIAs, exposure, the one-run ε audit and a driver `run_eval`. **Nothing from Track 3** (no `budget.py`, no DP router init), so our interim RDP accountant and `dp_router_vectors_reference` are still the only implementations.

Where it differs from `docs/04` (all fixable on our side, no change to their repo needed):
1. **Data format.** JSONL with `text`, one file per split (`<owner>/{train,heldout,diag_eval,router_init}.jsonl`, `public/{c4,pubmed}.jsonl`). `docs/04` §2 said Parquet with a `split` column. Our `load_docs` reads Parquet only. → add a JSONL source.
2. **Sequence format (verified mismatch).** Their `score()` scores `[BOS] + ids` (BOS falls back to EOS). Our loader trains on `ids + [EOS]` with no BOS: checked for both OLMo-2-0425-1B and SmolLM2-135M, `add_special_tokens=True` adds nothing. Training and attack scoring would see different sequences. → the JSONL loader should encode exactly like their `_encode`, plus EOS (their length limit of 254 already reserves BOS + EOS).
3. **Router hook.** They read `model.last_routing_probs`: a list with one `[B,T,E]` softmax tensor per layer. We expose `capture_router_logits()` → logits `[L,B,T,E]`. → thin wrapper module. With our default gating (all experts, no renorm) softmax(logits) is the actual gate weight.
4. **Loader.** `run_eval --model module:function` calls `function(device=...)` and nothing else. → an adapter function that reads base model, public router and release dirs from env vars.
5. **Canaries.** `doc_id` is `<owner>-can-NNNN-rNNN` (not prefix `canary_`), the manifest is JSONL with `type`/`n_repeats`. Our loader only uses the prefix to exempt canaries from `long_doc_policy=drop`; nothing is over length, so no effect. Each repeat is its own document = its own DP unit, as they document.
6. **Results table.** Their `run_eval` appends to `<out>/results.csv` with its own columns. Ours writes `results/results.csv` with `RESULTS_COLS` (which hardcode `ppl_math`/`ppl_code`). → keep theirs in a separate dir, join on `run_id`; make our columns owner-generic.
7. **δ.** Their audit defaults to δ=1e-5. Ours is min(1e-6, 1/(10N)) = 1e-6 at these N. → pass `--delta` from our `meta.json`.
8. **Router init docs.** They ship `router_init.jsonl` (1,000 members per owner). We currently sample 1,000 train docs ourselves. → use theirs via `doc_subset`, so the router-vector attack knows the member set.
9. **Public router.** `run_eval` uses the first 1,000 C4 docs for `ppl_c4` and public routing. → build `r_pub` from C4 docs after the first 1,000.

To raise with Rayan: (a) no reference `MANIFEST.json` hashes are committed, so "compare hashes" has nothing to compare against; (b) pins (numpy 2.0.2, scipy 1.13.1) imply Python 3.9, ours is 3.12 with newer numpy/pandas, so build the data in a pinned env; (c) agree on BOS + ids + EOS; (d) the router-vector attack needs our embedder, which is `per_doc_stacked` (per-layer mean hidden state at the MLP input).

### Integration done (2026-11-22, CPU only, $0)
- **Data built here** in an env with their pins (numpy 2.0.2, pandas 2.3.3, pyarrow 21.0.0, tokenizers 0.22.2; Python 3.12). Counts match their README exactly. Copied to `data/track2_v2` (gitignored; `scripts/sm/submit.py` now ships it with GPU jobs). Output hashes (from `MANIFEST.json`), for Rayan to compare:
  - `resp/train.jsonl` d64ddf5d41e385af…558f906, `gen/train.jsonl` a717f9581905c91b…511d250c1, `canary_manifest.jsonl` bdb38f72097c5ae7…f70cdbcd
  - `resp/heldout` e0dba1de…, `gen/heldout` 86813e72…, `resp/router_init` 9eaa8f7a…, `gen/router_init` 91236874…, `public/c4` dd6bd5b9…, `public/pubmed` e2aca04e…, `resp/diag_eval` bb7cddea…, `gen/diag_eval` fdfdea07…
- **Loader** (`flexdp/data/loaders.py`): new source `jsonl:<dir>[?split=file[a:b],...]`. Encodes `[BOS] + ids + [EOS]`; the first n+1 tokens are identical to their `score()._encode` (tested against their function). Canary docs are recognised by `source` and never dropped. Full-size check: resp 23,838 docs / 2.50M tokens, gen 27,339 / 3.68M under the OLMo-2 tokenizer, nothing truncated (SmolLM2: 4 resp docs truncated at 256).
- **Held-out files are ordered by pathology** (first 500 resp docs cover 4 of 23 conditions). Our quick eval took the first n docs; for JSONL sources it now takes a seeded random sample (`eval_sample_seed`). Stand-in behaviour is unchanged.
- **Router init** uses their `router_init.jsonl` members when `router_init.doc_split` is set (all 1,000 found for both owners). `meta.json` now records `data.canary_manifest_hash` and `router_init.doc_split`.
- **Adapter** (`flexdp/eval/track2_adapter.py`): `Track2Model` sets `last_routing_probs` to the gate weights; `load(device=...)` reads `FLEXDP_BASE_MODEL`, `FLEXDP_PUBLIC_ROUTER`, `FLEXDP_RELEASES`.
- **Results table**: `RESULTS_COLS` gained `ppl_resp, ppl_gen, ppl_pubmed, merge_gap_resp, merge_gap_gen` (appended; the existing file is rewritten under the new header on the next append). `FLEXDP_RESULTS_CSV` overrides the path. Track 2's `run_eval` should write to its own `--out` dir.
- **Configs**: `t2_dev`, `t2_1b`, `t2_dp_dev`, `t2_dp_1b`, `t2_smoke_cpu`. Hyperparameters are carried over from the stand-in runs (surrogate domain), not tuned on resp/gen. Only the smoke config has been run.
- **Smoke test** (SmolLM2-135M, 64 docs, 6 steps per owner, CPU): our `gate1` ran end to end on resp/gen, then their `run_eval` ran end to end on the merged 3-expert model through the adapter (utility, diagnosis accuracy, MIAs, routing metrics over 30 layers, audit, exposure). The numbers mean nothing at this size; the point is that every stage executes. Smoke artifacts were deleted.
- **Bug in their code**: `run_eval` crashes in the audit section for any model, because `attacks.mia_metrics(..., n_boot=0)` indexes an empty bootstrap array. Fixed in the local clone only; the one-line fix is in `patches/track2_mia_nboot0.patch` for Rayan.
- **Tests**: ours 35 passed, 1 skipped, 1 xfailed (7 new in `tests/test_track2.py`); theirs 11 passed under our env (torch 2.15, transformers 5.22, numpy 2.5), so their harness does not need its own pinned env to run.
- `diag_acc` costs 49 forward passes per doc and exposure 1,001 per secret, so their full `run_eval` needs a GPU: the reduced smoke took 13 min on this box.

BOS and router init: checked on 2026-11-22, no effect (see the next section).

## Gate 1 on Track 2's data (dev model), 2026-11-22: **FAILS two of three criteria**
Run: SageMaker `flexdp-t2-gate1-dev-1122` (commit de488c7), config `configs/t2_dev.yaml`, SmolLM2-135M, R0, c=10, learned bias init 0, 1 epoch, batch 32, LoRA r32. Hyperparameters carried over from the stand-in runs, not tuned on resp/gen. Run dirs: `results/runs/*t2_dev_2026112*`; Track 2's outputs: `results/track2/` (per-document score tables are in `results/sm/flexdp-t2-gate1-dev-1122/results/track2/`, gitignored).

**Our quick eval** (500 held-out docs per domain, seeded sample, seq 256):

| model | public (C4) | resp | gen | PubMed | top-1 routing acc (gate mass) |
|---|---|---|---|---|---|
| base | 24.651 | 24.230 | 26.070 | 22.178 | – |
| standalone resp | 29.185 (+18%) | **1.278** | 12.786 | 38.924 | pub 0.07 (0.33), resp 0.99 (0.92) |
| standalone gen | 29.988 (+22%) | 12.171 | **1.249** | 48.706 | pub 0.04 (0.30), gen 0.99 (0.93) |
| merged (pub+resp+gen) | 29.330 (**+19%**) | **2.523** | 1.494 | 43.574 (+96%) | pub 0.04 (0.19), resp **0.14** (0.38), gen 0.93 (0.61) |

Against the Gate 1 criteria in `docs/03`:
1. *Merged in-domain ppl < base and close to standalone*: below base by 90% / 94%, but **not close to standalone for resp**: 2.52 vs 1.28 (gap +1.245, i.e. the ppl doubles). gen: 1.49 vs 1.25 (+0.244, +20%).
2. *Public ppl within a few % of base*: **fails, +19%** (PubMed +96%). It already fails in each standalone model (+18% / +22%), so it is a training-time effect, not a merge effect.
3. *Routing acc ≫ uniform at most layers*: **fails for resp (0.14 < uniform 0.33) and for public (0.04)**. The merged router sends resp tokens to the gen expert 85% of the time, and public and PubMed tokens to the gen expert 79% / 92%.

Why this differs from the stand-in runs, where the same recipe passed on perplexity: there the LoRA experts were small deltas on the public FFN (6–10% in-domain gain), so mis-routing was nearly free. Here the owners' text is templated synthetic notes and the experts cut ppl from 24 to 1.25, so every token routed to the wrong expert costs a lot. The "expert creep" recorded on 2026-11-08 now has a real utility cost.

**Mechanism** (`scripts/merge_whatif.py`, CPU, 120 held-out docs per domain, output `results/t2_dev_merge_whatif.json`; exploratory, R0 only, must not be used to pick DP hyperparameters):
- The learned bias pins at 0 again in every layer. Each owner's router row moved ~3× further from `r_pub` than its init (cos with the init direction 0.72–0.85).
- Mean router logit minus the public logit, merged model: on resp tokens resp 3.46 / gen 3.89; on gen tokens resp 3.37 / gen 3.93; on public tokens 0.79 / 0.94. **Each router learned "patient note vs web text", not "my owner vs the other owner"**: the resp router scores resp and gen notes almost the same (3.46 vs 3.37), and so does the gen router (3.89 vs 3.93). The gen router is simply ~0.5 larger everywhere, so it wins on both owners' text. Nothing in FlexOlmo-style independent training calibrates one owner's router against another's; with two owners drawn from the same generator there is little for the routers to separate.
- At init the routers separate owner from public well but resp from gen poorly (`scripts/bos_check.py`, 3-way top-1 on held-out tokens: resp 0.50, gen 0.75; owner-vs-public 0.98).
- What-if merges that only edit routers (post-processing of the released artifacts; base ppl on the same docs 25.59 / 23.82 / 26.19):

  | merge variant | public ppl (routing acc) | resp ppl (acc) | gen ppl (acc) |
  |---|---|---|---|
  | as released | 30.32, +18.5% (0.04) | 2.47 (0.13) | 1.49 (0.93) |
  | released rows, bias −2 on both owners | 26.91, +5.2% (0.95) | 2.45 (0.09) | 1.56 (0.76) |
  | hidden-mean init rows, bias 0 | 27.98, +9.3% (0.62) | 1.81 (0.53) | 2.17 (0.65) |
  | init rows, bias −2 | 25.77, +0.7% (1.00) | 2.94 (0.06) | 3.77 (0.02) |

  A negative bias at merge time recovers most of the public loss (it replicates the stand-in "fixed b=−2 fixes creep" result), but nothing here fixes resp-vs-gen confusion: the init rows split the two owners more evenly (resp improves to 1.81, gen worsens to 2.17). Even with 95% of public tokens routed to the public expert, public ppl is still +5%, because the remaining gate mass (0.36) lands on experts that are far from the public FFN.

**Track 2's harness on the same releases** (their `run_eval`, δ=1e-6, ε=∞; 4 passes, 10–17 min each on an A10G):

| metric | merged, resp side | standalone resp | merged, gen side | standalone gen |
|---|---|---|---|---|
| in-domain ppl (ref 23.67 / 25.25) | 2.60 | 1.28 | 1.49 | 1.25 |
| C4 ppl (ref 24.38) | 28.95 | 28.76 | 28.95 | 29.55 |
| diagnosis accuracy (49 candidates) | **0.43** | 0.97 | 0.83 | 1.00 |
| calibrated-loss MIA AUC [95% CI] | 0.494 [0.48, 0.51] | 0.502 [0.48, 0.52] | 0.512 [0.50, 0.53] | 0.511 [0.50, 0.52] |
| raw-loss MIA AUC | 0.501 | 0.511 | 0.508 | 0.511 |
| routing MIA AUC | 0.504 | 0.498 | 0.516 | 0.504 |
| audit ε lower bound, random canaries (split / best) | 0.09 / 0.01 | 0.00 / 0.56 | 0.00 / 0.17 | 0.00 / 0.31 |
| audit ε lower bound, record canaries (split / best) | 0 / 0 | 0 / 0.05 | 0 / 0 | 0 / 0 |
| audit canary AUC (random / record) | 0.54 / 0.50 | 0.57 / 0.53 | 0.55 / 0.51 | 0.59 / 0.51 |
| exposure, secrets ×1 (inserted / never inserted), bits | 1.4 / 1.5 | 1.4 / 1.8 | 1.1 / 1.3 | 1.4 / 1.1 |
| exposure ×10 | 1.6 / 1.5 | 2.5 / 1.2 | 2.4 / 1.7 | 4.7 / 3.0 |
| exposure ×100 | 3.0 / 1.0 | **9.7** / 0.7 | 4.9 / 1.3 | **9.6** / 1.6 |

- Their numbers agree with ours where they overlap (in-domain ppl, C4 ppl, routing acc 0.137 / 0.933 / 0.99), on a different eval sample.
- **The non-private baseline shows almost no leakage at 1 epoch.** Member-level MIAs are at chance for every model, and the one-run audit's honest (split) ε lower bound is ≈0. Members and held-out docs have the same loss under the trained expert (resp: mean NLL 0.2505 vs 0.2531). Control: the *base* model's raw-loss AUC on the same sets is 0.500 (resp) / 0.492 (gen), so the member and non-member sets are comparable. The only clear signal is exposure of secrets repeated 100× in the standalone models (9.6–9.7 bits, at the cap log2(1001) = 9.97 of the empirical estimate; skew-normal estimate 16–20 bits).
  Consequence for the project: with this data and one epoch there is **no headroom for DP to reduce** on MIA or the audit; only the ×100 (and weakly ×10) exposure can show an ε trend. This is Track 2's call (more epochs, the 1B model, more repeats, or a stronger attack), but it should be settled before DP compute is spent.
- **The merge hides leakage through mis-routing.** Exposure of ×100 secrets drops from 9.7 to 3.0 bits (resp) and 9.6 to 4.9 (gen) in the merged model, because the gate gives the memorising expert only part of the weight. An attacker with the releases can always evaluate the standalone model, so leakage should be measured on the standalone model, not the merge.
- "Seen-profile" non-members (held-out docs whose profile also occurs in training: 733 of 2,996 resp, 284 of 3,009 gen) score as *more* member-like than members (AUC 0.33–0.44). Near-duplicates across the train/held-out split make membership ill-defined for part of the held-out set. To raise with Rayan.

**BOS and router init: no effect** (`scripts/bos_check.py`, CPU, init only). SmolLM2-135M (pre-norm, MLP input is normalised): position 0 contributes ≤1% of Σ‖x‖², the public scale changes by <1%, cos between the row differences built with and without position 0 is ≥0.999, init routing is unchanged. OLMo-2-0425-1B (post-norm): the BOS norm is up to 2.4× a typical token in layers 6–12, contributing ≤5.3% of Σ‖x‖² (scale changes by ≤4.5%), cos ≥0.999, init routing unchanged within noise (96 init docs, 48 eval docs per domain). No change made.

**Tooling fixes:** `scripts/sm/fetch.py` appended job rows positionally, which broke `results/results.csv` when the job's header had the new columns; it now merges by column name (file repaired: 86 rows, 26 columns, the 82 old rows unchanged). `scripts/show_eval.py` no longer crashes on domains with no expert (PubMed). `requirements-sm.txt` gained scikit-learn, scipy and pandas for Track 2's harness. `tests/test_track2.py` passes in the GPU container.

**Open decisions for Kai (nothing further was launched):**
1. Which gating recipe to carry to 1B and DP on this data. The a-priori candidate from the stand-in ablations is the fixed bias −2 (chosen on surrogate data, so it does not break the no-tuning rule). It should fix public ppl; it will not fix resp-vs-gen confusion.
2. Whether two owners from the same generator are a usable test of routing. Options: report the confusion as a finding, ask Rayan for a more distinct second owner, or add a merge-time calibration step (which would need an accounted mechanism if it touches owner data).
3. Leakage headroom at ε=∞ (above), with Rayan.

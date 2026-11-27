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
  - **1B fixed b=−2** (rerun 2026-11-10 after the Nov 9 interruption): merged ppl 11.233 / 5.625 / 4.203, gain 5.8% / 7.1%, merge gap 0.046 / 0.014, public +0.13%. Routing pub **0.81** / math 0.21 / code 0.92 (gate mass 0.54 / 0.29 / 0.76).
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
- **R2 ε=1** (rerun after the Nov 9 interruption: math expert from the original job, code expert retrained 2026-11-10 against the *same* public router, sha256 1fb8531d02be; accountant ε=0.991, σ=1.291, 157 steps): merged ppl 15.467 / 6.932 / 4.895, **gain 0.7% / 0.7%**, merge gap 0.031 / 0.020, public +0.27%, routing pub 0.75 / math 0.73 / code 0.94 (gate mass 0.39 / 0.40 / 0.52).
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

## Infra and compute log
Account details, spend and approvals are kept out of this repo (see CLAUDE.md). This section records only what is needed to reproduce or interpret the runs.
- **How GPU jobs run:** SageMaker Training Jobs, one GPU instance per job, hard `MaxRuntimeInSeconds`, outputs synced to object storage and fetched into `results/sm/<job-name>/`. Tooling: `scripts/sm/submit.py` (preflight import check), `status.py`, `fetch.py`; settings come from the environment (`scripts/sm/awscfg.py`).
- **Container:** `pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker-v2.5`. In-container: torch 2.10.0+cu130, transformers 5.22.2, opacus 1.6.0.
- **Capacity (2026-11-08):** every ml.g6e size sat in "waiting for capacity" for 20+ minutes, so runs landed on a mix of L40S (g6e), A10G (g5) and L4 (g6) cards. Results that depend on the card (throughput, bf16 drift) name it.
- **Nov 9 infrastructure interruption** (2026-11-09 ~03:38 UTC to 2026-11-10 ~18:50 UTC, unrelated to the code). Affected runs:
  - R2 ε=1 dev: math expert done (ε=0.991, σ=1.291); code expert lost mid-training; no eval.
  - DP sensitivity ep4: expert done; eval lost.
  - DP sensitivity b1024 and 1B fixed-bias: never started.
  - All four were rerun on 2026-11-10 (results above). Everything else had completed. Local repo, data and caches were intact at the last commit, and the tests passed after the restore.
- **GPU-hours:** cumulative Track 1 ≈78.1 (billable job time, all instance types) through `flexdp-t2-dp-v4p-e8-1126` (2026-11-26: PubMed-aware whitening at ε = 8, 3.22; 2026-11-25, 28.6 in nine jobs: 1B `flexdp-t2-1b-v4-1125` 6.07; recipe v4 at ε = 4 `flexdp-t2-dp-v4-e4-1125` 3.24; ε = ∞ comparator for recipe v4 `flexdp-t2-v4-inf-1125` 4.07; `flexdp-t2-dp-v4p-e8-1125` 0.33, stopped by hand 20 minutes in, no results; recipe v4 at ε = 1 `flexdp-t2-dp-v4-e1-1125` 3.21; matched ε = ∞ baseline `flexdp-t2-v3-inf-1125` 3.87; stand-in router comparison `flexdp-dp-whiten-standin-1125` 2.92; recipe v4 at ε = 8 `flexdp-t2-dp-v4-e8-1125` 1.63; three hospitals `flexdp-t2v3-dp-e8-1125` 3.26; before that ≈46.3 through `flexdp-t2-dp-v3-e4-1124b`: 4.27; `flexdp-t2-dp-v3-e1-harness-1124b` 1.65; a first attempt that failed its packaging check 0.05; `flexdp-t2-dp-v3-e1-1124` 3.33; sweep `flexdp-dp-sweep-1124` 3.22; probe `flexdp-t2v3-probe-1123` 4.55).
  - 2026-11-22 `flexdp-t2-gate1-dev-1122`: 1× ml.g5.2xlarge (A10G), 72.6 billable min = 1.21 GPU-h. One job, no retries, 1.5 h cap.
  - 2026-11-22 `flexdp-t2-gate1-dev-fixed-1122`: 1× ml.g5.2xlarge (A10G), 72.6 billable min = 1.21 GPU-h. One job, no retries, 1.5 h cap.
  - 2026-11-22 `flexdp-t2-dev-oracle-sweep-1122`: 1× ml.g5.2xlarge (A10G), 139.9 billable min = 2.33 GPU-h. One job, no retries, 2.75 h cap.
  - 2026-11-22 `flexdp-t2-dev-v2-epochs-1122` 0.46 GPU-h (stopped), `flexdp-t2-dev-v2-rt-1122` 0.06 GPU-h (failed in smoke), `flexdp-t2-dev-v2-rt-1122b` 7.58 GPU-h (stopped by its 7.5 h cap), all 1× ml.g5.2xlarge.
  - 2026-11-23 `flexdp-t2-dp-v3-e8-1123`: 1× ml.g5.2xlarge (A10G), 15,902 billable s = 4.42 GPU-h. One job, no retries, 7 h cap.

## Track 2 integration review (2026-11-22)
Source: https://github.com/RayanAlim/PET-Project @ ade7b57, cloned read-only to `external/PET-Project` (gitignored, push URL disabled). **Rule from the user: no `git push` or any remote modification.** The review below was written from reading the code; the "Integration done" part that follows it is what was then built and run (with the user's go-ahead).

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

### Integration done (2026-11-22, CPU only)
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

**Open decisions for the user (nothing further was launched):**
1. Which gating recipe to carry to 1B and DP on this data. The a-priori candidate from the stand-in ablations is the fixed bias −2 (chosen on surrogate data, so it does not break the no-tuning rule). It should fix public ppl; it will not fix resp-vs-gen confusion.
2. Whether two owners from the same generator are a usable test of routing. Options: report the confusion as a finding, ask Rayan for a more distinct second owner, or add a merge-time calibration step (which would need an accounted mechanism if it touches owner data).
3. Leakage headroom at ε=∞ (above), with Rayan.

## Fixed router bias −2 on Track 2's data (dev model), 2026-11-22: **does not fix Gate 1**
Run: SageMaker `flexdp-t2-gate1-dev-fixed-1122` (commit 1096d25). Identical to `flexdp-t2-gate1-dev-1122` (same data, seed, public router file sha256 417e4bed…, hyperparameters) except `gating.bias_mode=fixed gating.bias_init=-2.0`, the a-priori value from the stand-in ablations. Run dirs: `results/runs/*t2_dev_fixed_m2_*`; Track 2 outputs: `results/track2/t2_dev_fixed_m2_*`.

**Quick eval** (500 held-out docs per domain); learned-bias run in brackets:

| model | public (C4) | resp | gen | PubMed | top-1 routing acc (gate mass) |
|---|---|---|---|---|---|
| base | 24.651 | 24.230 | 26.070 | 22.178 | – |
| standalone resp | 27.371, +11.0% [+18.4%] | 1.282 [1.278] | 14.050 | 34.792 | pub 0.94 (0.76), resp 0.77 (0.72) |
| standalone gen | 28.299, +14.8% [+21.6%] | 12.601 | 1.253 [1.249] | 46.363 | pub 0.90 (0.72), gen 0.81 (0.76) |
| merged | 28.826, **+16.9%** [+19.0%] | **2.940** [2.523] | 1.465 [1.494] | 48.233, +117% [+96%] | pub 0.87 (0.59), resp **0.10** (0.30), gen 0.77 (0.55) |

- **Public routing is fixed on average, public perplexity is not.** The public expert is top-1 for 87% of public tokens (was 4%), but public ppl only moves from +19.0% to +16.9%. My prediction (about +5% or better, from the merge-time what-if above) was wrong.
- **Why: the late layers still leak.** Public top-1 share by layer in the merged model: ≥0.96 in layers 0–15, then 0.93, 0.86, 0.79, 0.80, 0.59, 0.65, 0.69, 0.74, 0.79, 0.89, 0.83, 0.82, 0.75 and **0.21 in the last layer**. The standalone resp model shows the same shape (≥0.97 up to layer 18, 0.82–0.94 after, 0.29 in the last layer). A single bias value for all layers is too weak exactly where the experts differ most from the public FFN.
- **It is not the soft gate.** Re-evaluating the same releases with hard top-1 routing (`scripts/gating_whatif.py`, CPU, 120 docs per domain, `results/t2_dev_gating_whatif.json`; base 25.59 / 23.82 / 26.19):

  | releases, gating | public | resp | gen |
  |---|---|---|---|
  | fixed −2, merged, soft | 29.68 | 2.86 | 1.47 |
  | fixed −2, merged, hard | 29.55 | **9.54** | 1.29 |
  | fixed −2, resp only, soft | 28.24 | 1.27 | 14.67 |
  | fixed −2, resp only, hard | 28.93 | 1.32 | 15.53 |
  | learned bias, merged, soft | 30.32 | 2.47 | 1.49 |
  | learned bias, merged, hard | 34.23 | 7.58 | 1.30 |

  Hard routing does not help public ppl, and it makes the resp/gen confusion much more expensive (resp 9.5): the soft gate is what currently hides part of the mis-routing.
- **resp/gen confusion is unchanged**, as expected: 72% of resp tokens go to the gen expert; merged resp ppl 2.94 vs 1.28 standalone; diagnosis accuracy 0.47 (merged) vs 0.97 (standalone).
- Under the fixed bias, owner tokens are sent to the public expert in the first three layers (public share 0.97–1.00) and again around layer 11 (0.65), and in-domain ppl is unaffected (1.282 vs 1.278). The early layers do not need the expert.

**Track 2's harness, fixed-bias run** (ε=∞; merged-resp / standalone-resp / merged-gen / standalone-gen): in-domain ppl 3.04 / 1.29 / 1.46 / 1.25; C4 ppl 28.42 / 26.98 / 28.42 / 28.01 (ref 24.38); diagnosis acc 0.47 / 0.97 / 0.80 / 0.99; calibrated MIA AUC 0.493 / 0.502 / 0.512 / 0.510; routing MIA AUC 0.50–0.52; audit ε lower bound (split) ≤0.06 everywhere; exposure ×100 inserted 3.8 / 8.3 / 4.1 / 8.7 bits (never-inserted 0.9–2.0), ×10 and ×1 not above the never-inserted secrets. Same picture as the learned-bias run, with slightly lower ×100 exposure in the standalone models (8.3–8.7 vs 9.6–9.7).

**Membership inference, matched on profile frequency** (`scripts/mia_matched.py`, from Track 2's saved score tables): Track 2's driver reports an "unseen-profile" stratum (all members vs held-out notes whose profile never occurs in training), which looks like signal: calibrated AUC 0.558 and TPR 4.3% at 0.1% FPR for standalone resp. That is **profile frequency, not membership**: 25% of resp member docs have a profile that occurs more than once in training, and repeated profiles have a higher calibrated score whether or not the note itself is a member (mean 3.19 for members with a repeated profile and 3.20 for held-out notes with a seen profile, vs 2.90 for both singleton members and unseen held-out notes). Comparing like with like (members whose profile occurs once vs held-out notes with an unseen profile) gives AUC **0.499** [0.48, 0.51] (resp) and **0.513** [0.50, 0.53] (gen), TPR at 0.1% FPR ≤0.4%; the fixed-bias run gives the same. So at one epoch there is no membership signal at all, and de-duplicating the held-out set would not create one. To raise with Rayan: report the matched stratum instead of "unseen".

(Results of that job: next section.)

## Routing and leakage diagnostics on Track 2's data (dev model), 2026-11-22
Job `flexdp-t2-dev-oracle-sweep-1122` (commit 837271a, 1× A10G, 139.9 billable min = 2.33 GPU-h) plus CPU what-ifs. Everything here is R0 (non-private) and **exploratory**: it evaluates on owner held-out data, so no value below may be carried into a DP run unless it is re-derived from public or surrogate data. Outputs: `results/t2_dev_calibrate_bias.json`, `results/t2_dev_oracle_router.json`, `results/t2_dev_lda_router_whatif.json`, `results/t2_dev_gen_epochs_mia_matched.json`, `results/track2/t2_dev_gen_ep{3,10}_standalone/`.

### 1. Public-data bias calibration fixes the public-perplexity failure (criterion 2)
`scripts/calibrate_bias.py`: per layer and per owner, `b_{i,l} = min(0, −quantile_q((r_{i,l} − r_pub,l)·x))` over public tokens x with base-model hidden states (1,000 public train docs). Inputs are the released router rows and public text only: post-processing, no privacy cost, and each owner can do it alone. 500 held-out docs per domain, base 24.651 / 24.230 / 26.070:

| releases | bias | gating | public | resp | gen |
|---|---|---|---|---|---|
| learned-bias run, merged | as released (0) | soft | 29.30, +18.9% | 2.525 | 1.493 |
| | q=0.99 (mean −1.8 / −2.1) | soft | **25.63, +4.0%** | 2.076 | 1.689 |
| | q=0.99 | hard | 25.40, +3.0% | 3.473 | 1.406 |
| | q=0.999 (mean −2.6 / −2.9) | soft | **25.03, +1.6%** | 1.984 | 1.891 |
| | q=0.999 | hard | 24.68, +0.1% | 3.073 | 1.971 |
| | q=0.999, extra margin 2 | soft | 24.63, −0.1% | 3.351 | 4.238 |
| fixed −2 run, merged | q=0.99 | soft | 28.30, +14.8% | 2.412 | 1.853 |
| | q=0.999 | soft | 25.83, +4.8% | 2.047 | 1.914 |
| learned-bias run, **resp only** | as released | soft | 29.11, +18.1% | 1.278 | – |
| | q=0.99 | soft | **25.41, +3.1%** | **1.299** | – |
| | q=0.999 | soft | 24.92, +1.1% | 1.361 | – |

- For a single owner's model the calibrated bias brings public ppl from +18% to +3% (q=0.99) or +1% (q=0.999) at an in-domain cost of 1.6% / 6.5%. The calibrated bias is larger in the late layers (−1.4 in layer 0 to −2.7…−3.1 in layer 27), which is where a single fixed −2 leaked.
- Releases trained with the learned bias calibrate better than those trained with fixed −2 (whose rows grew to compensate for the bias).
- In the merge, calibration also removes most of the gen router's uniform advantage: resp improves from 2.52 to 2.0–2.1, gen worsens from 1.49 to 1.7–1.9. The merge gap to standalone (1.28 / 1.25) remains.
- q is picked without owner data: the smallest q in {0.9, 0.99, 0.999, 0.9999} whose standalone model keeps public ppl within 3% of base on public validation docs (3% = Gate 1's "within a few %", fixed a priori). Implemented in the release path: `flexdp/merge/calibrate.py`, `release.calibrate_bias` in the config, `tests/test_calibrate.py`; the trained bias is kept as `router_trained.safetensors` and the choice is recorded in `meta.json["bias_calibration"]`.

### 2. Oracle router: the resp/gen confusion is fixable in principle, but not token by token
`scripts/oracle_router.py`: freeze the merged model, train only the two owners' router rows and biases with the LM loss on public + both owners' training text (3,000 docs per domain, 563 steps, lr 1e-3). Not a recipe: no owner sees the other's data, and it is non-private. It is the reference for what a linear router can do with these experts.

| releases, router | public | resp (top-1 acc) | gen (top-1 acc) |
|---|---|---|---|
| learned-bias run, as released | 29.30 | 2.525 (0.14) | 1.493 (0.93) |
| learned-bias run, oracle | 26.82, +8.8% | **1.493** (0.52) | **1.399** (0.77) |
| fixed −2 run, as released | 28.76 | 2.935 (0.10) | 1.464 (0.77) |
| fixed −2 run, oracle | 25.56, +3.7% | **1.489** (0.43) | **1.386** (0.64) |
| standalone (no merge) | – | 1.278 | 1.249 |

- A jointly trained router recovers 83% of the resp merge gap (2.52 → 1.49 vs 1.28) while still routing only about half of the resp tokens to the resp expert. Token-level routing accuracy is the wrong yardstick for these two owners; perplexity and diagnosis accuracy are the ones that matter.
- Even the oracle leaves resp +17% and gen +11% above standalone. That is the price of a linear token router for two owners that share a template.
- Token-level separability, measured directly (`scripts/lda_router_whatif.py`, LDA on base-model hidden states with the public covariance): public vs owner 99.5%; resp vs gen only **69% / 75%** (best layers 0.83).

### 3. A one-shot statistical correction does not work
`scripts/lda_router_whatif.py` builds router rows from class means and the public covariance (the only owner statistic is the per-layer mean hidden state, the same one the router init uses). 120 held-out docs per domain, base 25.59 / 23.82 / 26.19:

| router | public | resp | gen |
|---|---|---|---|
| released, bias calibrated q=0.99 | 26.41 | 2.02 | 1.70 |
| full LDA router | 25.62 | 1.54 | 3.13 |
| LDA rows, calibrated bias | 25.68 | 1.49 | 3.78 |
| trained rows + inter-owner LDA term, calibrated bias | 25.75 | 1.41 | 3.92 |

It moves the boundary toward resp (resp reaches the oracle's level) and breaks gen. The statistics come from base-model hidden states, but in the merged model the hidden states of owner tokens have already been changed by the experts in earlier layers, so the directions do not transfer. Dropped. What remains for closing the gap is a joint router-tuning step (FlexOlmo's optional §3.3.3, which they do on proxy public data); in our setting that would have to be DP-SGD on the router rows only (35k parameters), with its own share of ε. That is a design change for the team to decide, not something to slip in.

### 4. Leakage regime: more epochs turn the canaries into a usable signal
gen expert, standalone, learned-bias recipe, only the number of epochs changes (1 epoch = the first Gate 1 run). Track 2's harness, ε=∞:

| | 1 epoch | 3 epochs | 10 epochs |
|---|---|---|---|
| in-domain ppl | 1.247 | 1.230 | 1.224 |
| C4 ppl (ref 24.38; bias not calibrated) | 29.55 | 30.66 | 36.92 |
| MIA AUC, matched on profile frequency: calibrated / raw | 0.513 / 0.509 | 0.515 / 0.517 | 0.520 / **0.548** |
| audit, random canaries: AUC | 0.590 | 0.768 | **1.000** |
| audit ε lower bound, random canaries (split / best) | 0.00 / 0.31 | 0.70 / 1.39 | **4.19 / 4.89** |
| audit, record canaries: AUC (ε lower bound) | 0.507 (0) | 0.508 (0) | 0.518 (0) |
| exposure ×1 inserted (never inserted), bits | 1.4 (1.1) | 5.9 (1.8) | 9.97 (2.1), at the cap; skew-normal 20.8 |
| exposure ×10 | 4.7 (3.0) | 9.97 (1.3) | 9.97 (1.8) |
| exposure ×100 | 9.6 (1.6) | 9.97 (1.1) | 9.97 (1.3) |
| GPU-h per expert (A10G) | 0.11 | 0.34 | 1.14 |

- Ordinary notes never become distinguishable (matched AUC ≤0.55 even at 10 epochs): the notes are templated and there is little note-specific content to memorise. Record-style audit canaries behave the same way.
- Random-token canaries and inserted secrets leak strongly with more epochs. At 10 epochs the one-run audit certifies ε ≥ 4.2 for the non-private model and secrets inserted once are fully exposed, so DP runs at ε ∈ {8, 4, 1} have something to bring down. At 3 epochs the audit bound (0.7–1.4) is already at or below the smallest target ε, which would make the audit uninformative; exposure ×1 (5.9 bits against a 9.97 cap) is still usable.
- Public ppl of the uncalibrated model degrades with epochs (+21% → +26% → +51% against the ref), so calibration matters more for long runs.
- Protocol: only gen was looked at. The regime chosen from this table is a-priori for resp; DP results on gen under it carry the caveat that the regime was picked on gen's non-private leakage.

**Regime chosen: 10 epochs** (the user's call on my recommendation, 2026-11-22): it is the only setting where the audit's lower bound sits above the ε targets. For the 1B model the plan is to trim the grid, not the epochs.

## Recipe v2 baseline, router tuning, and Track 3's accounting (2026-11-22)
### Recipe v2 at 3 epochs (dev, ε=∞), from `flexdp-t2-dev-v2-rt-1122b`
Experts as in the first run but 3 epochs; release bias calibrated on public data (q=0.99 chosen for both owners by the 3% public tolerance; public ppl on validation docs: resp 30.2 → 25.0, gen 30.8 → 24.8, base 24.4). 500 held-out docs per domain:

| model | public (C4) | resp | gen | PubMed |
|---|---|---|---|---|
| base | 24.651 | 24.230 | 26.070 | 22.178 |
| standalone resp | 25.230, +2.3% | 1.287 | 11.316 | 27.172 |
| standalone gen | 24.956, +1.2% | 10.154 | 1.279 | 29.149 |
| merged | 25.558, **+3.7%** | 2.134 | 1.656 | 31.999, +44% |

The same experts without calibration gave merged public +24.2% and PubMed +145%. Gate 1's public criterion now passes; the merge gap remains (resp +0.85, gen +0.38) and routing accuracy between the owners is still low (resp top-1 0.31). 10-epoch numbers and Track 2's harness: next section but one ("Recipe v2 at 10 epochs").

### DP router tuning after the merge (design change, approved by the user 2026-11-22)
`flexdp/train/router_tune.py`, run kind `router_tune`, `tests/test_router_tune.py`. Every round each owner contributes a Poisson-sampled, per-sample-clipped, noised gradient for the router rows of ALL owners (nothing else is trainable), computed on its own records; a public batch contributes without noise; Adam on the mean. Each owner's cost is its own subsampled-Gaussian composition; the released object is the tuned rows. Biases are not trained; they are re-calibrated on public data afterwards. Output: tuned copies of the releases (`<release>-rt_<tag>`, the pre-tuning router kept as `router_pre_tuning.safetensors`).
- Verified: per-sample gradients of the router rows in a merged three-expert model match a one-document-at-a-time reference (rtol 1e-3); clipped sums match; noise std matches σC/B; only router rows change; per-owner ε equals the accountant's value; no finite total is claimed when the expert itself is not private.
- Clip norm C is the median per-sample router-gradient norm on public docs (no owner data). In the smoke run every owner sample exceeded it, so owner gradients enter as unit-norm directions.
- A-priori settings: logical batch 256, Adam lr 1e-3 (the stand-in DP settings), 2 epochs of the smaller owner on the full training set, or 175 rounds on the tuning split.
- This is a synchronous multi-round protocol; FlexOlmo's merge needs none. It is an optional stage and recipes that use it say so.
- fp32, physical batch 8: with three experts and the full graph kept, physical batch 32 ran out of memory on a 24 GB card.

### Track 3's accounting recommendation (received 2026-11-22) and what changed on our side
Her scheme: record-level add/remove neighbours; δ=1e-5; only two mechanisms read owner data, on DISJOINT splits (router init on a small split, DP-SGD on the rest), so ε_total = max(ε_init, ε_sgd); init = one Gaussian mechanism with analytic calibration; DP-SGD calibrated with PRV, RDP as cross-check; router tuning dropped; hyperparameters without the training data (a held-out tuning split is allowed, its records are not covered).
- **Cross-check of her numbers with our code** (`tests/test_budget.py`): z_init = 0.6002 / 1.0812 / 3.7306 for ε = 8 / 4 / 1 (her table: 0.60 / 1.08 / 3.73). DP-SGD at N=20,000, B=256, 10 epochs: our RDP σ = 0.639 / 0.816 / 1.672 (hers 0.64 / 0.82 / 1.67); PRV needs 0.609 / 0.773 / 1.572. Her first row (3 epochs, ε=8, σ=0.58) is slightly conservative (ε=7.34 by our RDP). The MNIST reference point is ε≈2.60 with the conversion Opacus uses; 3.0 is the older conversion. δ=1e-5 instead of our earlier 1e-6 lowers σ by 5–9% at our sizes.
- **Differences found and resolved in code** (recipe v3, `configs/t2_dp_dev_v3.yaml`, `flexdp/privacy/budget.py`):
  1. Track 2's `router_init` split (1,000 notes per owner) is a SUBSET of `train`. `data.disjoint_splits` now carves it (and a hash-picked `router_tune` split of ~2,000 ordinary notes: sha256(doc_id) % 11 == 0, ids containing "-m-", so canaries stay in training) out of DP-SGD training. Sizes (init / tune / train): resp 1,000 / 1,902 / 20,936; gen 1,000 / 2,303 / 24,036 (corrected 2026-11-23: the hash rule alone picks 1,990 / 2,397 notes, of which 88 / 94 are already in the init split and stay there).
  2. Router init `dp_gauss`: one Gaussian mechanism on the whole init split, centred on the public mean before the joint clip (our addition; lowers noise relative to signal), z from the analytic calibration, divided by the public m.
  3. DP-SGD: `dp.accountant: prv`, δ from the config; ε reported is the smaller of the PRV and RDP bounds for what ran; RDP is logged too.
  4. `meta.json["budget"]`: per-owner ledger, composition within a split, max across splits; a recipe labelled R3 refuses to exceed its target. Public bias calibration is an entry that reads no owner data (cost 0).
  5. Router tuning is not in her scheme. On the disjoint `router_tune` split it combines by max and can run at the full ε (costs ~2,000 records per owner, not budget); on the training split it composes with DP-SGD in RDP. Both are implemented; the first is the proposal.
- This module is an interim implementation with her function names (`calibrate_router_init`, `calibrate_sgd`, ledger); hers replaces it when it lands.
- Open points for the team: (a) secrets repeated ×10 / ×100 span several records, so a record-level ε does not formally cover them (group privacy); (b) with the init and tuning notes out of DP-SGD training, ~13% of the ordinary notes Track 2's harness treats as members are not SGD-trained; (c) the regime (10 epochs) was chosen on gen's non-private leakage, so by her hyperparameter policy gen's records are not covered by a claim that depends on that choice; resp's are.

### Failures worth remembering
- `flexdp-t2-dev-v2-epochs-1122` (stopped after 27.7 min): calibration crashed on GPU in `torch.quantile` on a bf16 tensor; CPU tests never ran the autocast path. Fixed (gaps computed in fp32 with autocast off) with a CPU regression test under bf16 autocast. The job had carried on with uncalibrated experts because the script did not stop on that error.
- `flexdp-t2-dev-v2-rt-1122` (failed in its 3-minute smoke step): router tuning out of memory at physical batch 32. Jobs with new code paths now start with a tiny GPU smoke that exits before anything expensive.
- GPU-hours: `flexdp-t2-dev-v2-epochs-1122` 0.46, `flexdp-t2-dev-v2-rt-1122` 0.06; `flexdp-t2-dev-v2-rt-1122b` 7.58 (ran into its 7.5 h cap, see below).

## Recipe v2 at 10 epochs, router-tuning results, merge-time calibration (2026-11-23)
Job `flexdp-t2-dev-v2-rt-1122b` (commit c2fd746, 1× A10G, 7.58 GPU-h). It ran into its 7.5 h cap: each router-tuning run took ~1 GPU-h (19 s per round at physical batch 8), not the ~25 min estimated. Missing: the non-private tuning run on the split, and Track 2's harness on a tuned merge. Everything is R0 (ε=∞ experts) and evaluated on owner held-out data, so it is exploratory in the same sense as the previous section.

### 10-epoch baseline (ε=∞), 500 held-out docs per domain
Per-release calibration chose **q=0.999 for resp** (q=0.99 gave +3.2% on the validation docs, just over the 3% tolerance) and **q=0.99 for gen** (+2.3%).

| model | public (C4) | resp | gen | PubMed |
|---|---|---|---|---|
| base | 24.651 | 24.230 | 26.070 | 22.178 |
| standalone resp | 24.870, +0.9% | 1.444 | 11.381 | 24.269 |
| standalone gen | 25.192, +2.2% | 11.716 | 1.348 | 30.548 |
| merged | 25.501, +3.4% | **5.588** | 1.440 | 32.347 |

- Held-out in-domain perplexity is worse than at 3 epochs (resp 1.287 → 1.444, gen 1.279 → 1.348): the non-private experts overfit at 10 epochs. That is the regime we picked on purpose (it is where the canaries leak).
- **The merge collapses for resp**: resp tokens go to public 27% / resp 3% / gen 70% (top-1, mean over layers). At 3 epochs, where both owners got q=0.99, it was 13 / 31 / 56.
- Cause: the two owners sit at different calibration quantiles. Their biases differ by a constant that comes from public data only (mean bias resp −4.58, gen −3.98), and between two similar owners that constant decides who wins.

### Router tuning on the 10-epoch merge (per-release calibration after tuning)
187 rounds on the full training sets (resp 23,838, gen 27,339 docs) or 175 rounds on the hash split (1,990 / 2,397 docs); logical batch 256 per owner, 64 public docs per round, C = 0.106 (public median; every owner sample was clipped), Adam lr 1e-3. Merged model:

| variant | tuning ε (per owner) | σ resp / gen | q resp / gen after | public | resp | gen | resp tokens → resp | gen tokens → gen |
|---|---|---|---|---|---|---|---|---|
| no tuning | – | – | 0.999 / 0.99 | +3.4% | 5.588 | 1.440 | 0.03 | 0.72 |
| full set, non-private | ∞ | – | 0.999 / 0.99 | +4.1% | 2.001 | 1.341 | 0.18 | 0.72 |
| full set | 8 | 0.56 / 0.55 | 0.999 / 0.99 | +3.4% | 2.434 | 1.360 | 0.11 | 0.72 |
| full set | 1 | 1.26 / 1.21 | 0.999 / 0.99 | +3.4% | 2.725 | 1.384 | 0.09 | 0.72 |
| split | 8 | 1.45 / 1.28 | 0.999 / 0.99 | +3.3% | 2.814 | 1.390 | 0.09 | 0.71 |
| split | 1 | 7.89 / 6.59 | **0.99 / 0.99** | +5.0% | 1.933 | 2.236 | 0.38 | 0.47 |

- Tuning helps resp a lot (5.59 → 2.0–2.8) and gen a little, at every noise level, and standalone perplexity of the tuned copies does not get worse (resp 1.34–1.43, gen 1.27–1.31). Relative row movement: 0.26 non-private, 0.12 / 0.09 at ε = 8 / 1 on the full set, 0.08 / 0.05 on the split.
- But the table mostly measures the calibration asymmetry: in the one row where both owners landed on q=0.99 the picture flips (resp best, gen worst). **The per-owner quantile is a confound and has to go before tuning can be judged.**
- The merged resp perplexity stays far from standalone (1.44) in every row. Two similar owners are not separated by routers trained only against the public expert; this is the same finding as the oracle-router experiment, now at 10 epochs.
- Cost: ~1 GPU-h per tuning run on the dev model, about the cost of one 10-epoch expert.

### Track 2's harness on the 10-epoch baseline (ε=∞, audit δ=1e-6)
| | standalone resp | standalone gen | merged, resp | merged, gen |
|---|---|---|---|---|
| in-domain ppl | 1.447 | 1.345 | 6.069 | 1.440 |
| C4 ppl (ref 24.375) | 24.611 | 24.878 | 25.177 | 25.177 |
| diagnosis accuracy | 0.816 | 0.948 | 0.056 | 0.906 |
| MIA AUC raw / calibrated (all members) | 0.507 / 0.502 | 0.511 / 0.512 | 0.496 / 0.495 | 0.508 / 0.512 |
| matched MIA AUC, raw (singleton profiles vs unseen) | 0.516 | 0.509 | 0.502 | 0.506 |
| routing-feature MIA AUC | 0.502 | 0.503 | 0.505 | 0.503 |
| audit, random canaries: AUC | 0.972 | 0.996 | 0.775 | 0.982 |
| audit ε lower bound, split / best | 3.72 / 4.42 | 3.90 / 4.60 | 1.75 / 1.95 | 3.43 / 4.42 |
| audit, record canaries: ε lower bound (best) | 0.10 | 0.00 | 0.14 | 0.01 |
| exposure ×1 / ×10 / ×100 (bits) | 1.5 / 1.7 / 5.0 | 3.7 / 6.3 / 9.1 | 2.3 / 2.4 / 1.5 | 2.3 / 5.4 / 6.4 |

- **There is leakage for DP to remove**: the one-run audit certifies ε ≥ 3.7–4.6 on both standalone experts, so an ε=1 expert must bring it below 1 and an ε=8 expert cannot be contradicted by it.
- Ordinary notes stay at chance (matched AUC 0.51–0.52, intervals include 0.5), as at 1 and 3 epochs. `scripts/mia_matched.py` output: `results/t2_dev_v2_ep10_mia_matched.json`.
- Public calibration lowers measured leakage: the same gen weights without calibration had exposure ×1 = 9.97 bits and matched AUC 0.548 (epoch sweep above); calibrated, 3.7 bits and 0.509. The expert is used less, so it leaks less through the model's outputs. The released weights are the same, so this is not a privacy guarantee.
- The merged model leaks less than the standalone experts for resp only because resp tokens are mis-routed to gen (in-domain ppl 6.07, diagnosis accuracy 0.06).

### Merge-time calibration with one quantile for all owners (design change)
`flexdp.merge.calibrate.calibrate_merge`, run kind `merge_calibrate`, option `release.calibrate_bias.joint` for the bias after router tuning; `tests/test_calibrate.py::test_merge_calibration_uses_one_q_for_all_owners`.
- Every owner gets b_l = min(0, −quantile_q(gap_l)) at the SAME q: the smallest q in the grid whose merged model keeps public perplexity within the tolerance. Done by whoever merges, from the released rows and public text; no privacy cost. Writes copies `<release>-mc_<tag>` (previous router file kept as `router_pre_merge_cal.safetensors`, choice recorded in `meta.json["bias_calibration_merge"]`).
- The per-release calibration stays for standalone use of a release.
- CPU preview on the 10-epoch baseline (40 held-out docs per domain, `scripts/calibrate_bias.py`): as released resp 5.46 / gen 1.45 (resp tokens → public 0.27 / resp 0.03 / gen 0.71); common q=0.99 resp **2.42** / gen **2.01** (resp tokens → 0.22 / 0.32 / 0.46; gen tokens → 0.24 / 0.24 / 0.53). More balanced, and the inter-owner confusion is still there, which is what tuning is for. 500-doc numbers for the baseline and every tuned variant are part of the next GPU job.
- Caveat for the DP runs: this choice was motivated by non-private evaluation on resp and gen held-out data. It is a structural choice with no fitted number (the quantile grid and tolerance are unchanged), but it is still a design decision informed by these owners' data and is listed as such.

### Accounting bug found before any DP run: tuning split overlapped the init split (fixed 2026-11-23)
- The trainer carves the held-out splits in order (a note matching both rules stays in `router_init`), but router tuning applied the hash rule on its own. On the full data 88 (resp) / 94 (gen) notes are in both, so they would have been read by the DP router init AND by DP router tuning while the ledger combined the two by max. For those notes the claimed ε would have been too small.
- Found by the tiny CPU smoke of the recipe-v3 job (30 vs 32 tuning notes). No reported number is affected: the tuning runs so far were on ε=∞ experts and claimed no total.
- Fix: one function defines membership (`trainer.split_members`); the trainer and the tuner (`router_tune.split: router_tune`) both use it. Before tuning, the launcher checks that an R3 release's recorded split spec equals the tuning config's and that the number of tuning records equals the release's `data.splits.router_tune.n`, and refuses otherwise (`launch.reads_own_split`). Regression test: `tests/test_splits.py::test_tuning_reads_exactly_the_split_training_left_out`.
- The split-tuning rows in the table above (N = 1,990 / 2,397) used the un-carved hash split; they are ε=∞-expert experiments and stay as they are.

## Track 2's data v3 arrived (2026-11-23): what it changes for Track 1
Shared repo `main` @ f072ce0 (7 new commits by Track 2, 2026-11-22). Built locally with their `prepare --version v3`; **15/15 reference hashes match**; staged as `data/track2_v3` (gitignored). Not used in any run yet.
- **Three owners**: `resp` (172,561 training records), `cardio` (146,024, new: cardiology, split out of v2's `gen`), `gen` (172,608). v2 had 23,838 / 27,339. The public data (C4, PubMed) is byte-identical to v2, so the existing public router is reused.
- **Members and held-out records are profile-disjoint** by construction. This removes the profile-frequency confound that made us add the "matched" MIA stratum on v2.
- Their harness now takes any number of owners and has the bootstrap fix we reported. `router_init` (1,000 records per owner) is still a subset of `train`, so recipe v3's carving is still needed.
- Our side: `configs/t2v3_dev.yaml` (loaders and split carving checked on 3,000 records per owner; mean 114–147 tokens per record with the dev tokenizer). The merge becomes four experts.
- **Cost changes the plan** (dev model, A10G, from the v2 runs: ~75 records/s): one epoch is ~38 min per owner, ~1.8 GPU-h for the three. The v2 regime of 10 epochs would be ~18 GPU-h for one ε. The same number of DP-SGD steps as v2's 10 epochs (≈930 at batch 256) is only ~1.4 epochs of v3.
- **DP gets cheaper in noise** at these sizes: q = 256 / 172k ≈ 0.0015 instead of 0.011.
- **Open decision (for the team)**: the regime on v3. On v2, canaries only leaked measurably after ~10 passes (audit ε lower bound 0.0–0.3 at 1 epoch, 4.2–4.9 at 10). With v3 at 1–2 epochs the non-private baseline may show no canary leakage to remove; with 10 epochs the grid costs ~7× more. Options: (a) keep v2 for the leakage story and use v3 for utility/routing with three owners; (b) v3 at 2–3 epochs and check the ε=∞ audit first; (c) v3 subsampled per owner. Not decided here.

### v3 probe prepared (2026-11-23, not run yet)

- Job `scripts/sm/jobs/t2v3_probe.sh`: one epoch per owner at eps = inf on `configs/t2v3_dev.yaml` (recipe v2), the
  four-expert merge as released and with one common calibration quantile, then Track 2's harness on each standalone
  expert and on both merges (delta 1e-5 in the audit bound, as in the recipe-v3 DP jobs; the v2 baseline used 1e-6).
- The harness for N owners is a copy of Track 2's `flexdp_eval` at their commit f072ce0, staged under
  `external/PET-Project-v3/` (gitignored). `external/PET-Project` stays at ade7b57 so the eps = 1 job uses the same
  harness as the eps = 8 job. The differences are the list of diagnosis candidates (all owners in the release) and a
  bootstrap fix.
- `scripts/sm/submit.py` now ships `data/track2_v3` with the job data.
- CPU check (600 notes per owner, 12 steps): three experts train and release, the four-expert merge evaluates, and the
  merge-time calibration picks one quantile for the three owners. A cap below ~350 notes leaves cardio and gen with no
  router-init notes among the first rows and the trainer stops with "no docs of split 'router_init'"; that is a
  property of the cap, not of the data.


## Recipe v3 at ε = 8 on Track 2 data v2 (dev model), and the ε = ∞ merges with one quantile (2026-11-23)
Job `flexdp-t2-dp-v3-e8-1123` (commit 198ba01, 1× A10G, 15,902 billable s = 4.42 GPU-h, completed, exit code 0; it waited 2 h 12 min for capacity first). GPU smoke of the new paths passed in 5 min. Runs are under `results/runs/*t2_dp_v3_e8*`, `merge_cal_eval_ep10*`, `router_tune*dp_e8*`; harness output under `results/sm/flexdp-t2-dp-v3-e8-1123/results/track2/`.

### Mechanisms and ledger (all ε from the accountants; δ = 1e-5; record-level)
| owner | split sizes init / tune / train | DP-SGD (Opacus PRV, C = 1.0) | DP router init (`dp_gauss`) | DP router tuning | total |
|---|---|---|---|---|---|
| resp | 1,000 / 1,902 / 20,936 | σ = 0.6046, q = 0.01223, 818 steps, ε = 7.9981 | ε = 8.0 on the init split (σ = 0.600; 99.6% of the 1,000 vectors clipped) | ε = 8.0 on the tuning split | **8.0** (max over disjoint splits) |
| gen | 1,000 / 2,303 / 24,036 | σ = 0.5920, q = 0.01065, 939 steps, ε = 7.9980 | ε = 8.0 (98.6% clipped) | ε = 8.0 | **8.0** |

Bias calibration is a ledger entry with cost 0 (public data and released rows only). 0.99 / 1.16 GPU-h per expert, 0.96 GPU-h for the tuning run.

### Utility (500 held-out docs per domain)
| model | public (C4) | resp | gen | PubMed |
|---|---|---|---|---|
| base | 24.651 | 24.230 | 26.070 | 22.178 |
| standalone resp, ε = 8 | 30.404, **+23.3%** | 2.906 | 10.148 | 29.454 |
| standalone gen, ε = 8 | 29.975, **+21.6%** | 8.148 | 2.660 | 30.561 |
| merged | 34.222, **+38.8%** | 3.132 | 3.469 | 38.075 |
| merged, one common quantile | 34.227 | 3.132 | 3.468 | 38.074 |
| merged after DP router tuning (total still 8.0) | 30.975, **+25.7%** | 2.477 | 3.341 | 33.031 |

- **In-domain the DP experts work**: perplexity 24–26 → 2.7–2.9 standalone (ε = ∞ at 10 epochs: 1.44 / 1.35 with per-release calibration).
- **The public criterion of Gate 1 fails at ε = 8.** No quantile in the grid meets the 3% tolerance (resp: q = 0.9 → 56.2, 0.99 → 43.7, 0.999 → 30.7, 0.9999 → 30.1 against base 24.4; with the trained bias 106.9), so both releases sit at q = 0.9999 and the common-quantile merge is the same model.
- **Cause: the router's margin, not its direction.** Top-1 routing of public tokens is ≥ 99.8% "public" in every layer, but the mean gate weight of the expert on public text is 0.25 standalone (0.20 + 0.20 merged). On owner text it is 0.48.
- Mean over layers of (expert logit − public logit), before any bias:

| | init: owner / public text | after training: owner / public text | separation |
|---|---|---|---|
| ε = 8 resp | 0.76 / −0.11 | 1.44 / 0.46 | ≈ 1.0 |
| ε = 8 gen | 0.77 / −0.10 | 1.57 / 0.55 | ≈ 1.0 |
| ε = ∞ resp, 10 epochs | 0.87 / −0.13 | 5.29 / 2.07 | ≈ 3.2 |
| ε = ∞ gen, 10 epochs | 0.85 / −0.11 | 5.48 / 2.21 | ≈ 3.3 |

  The DP init is as good as the non-private one. The difference is made in training: 818–939 clipped, noised steps move the router rows far less than 7,450–8,550 non-private steps. The quantile bias fixes the sign of the gap for 99.99% of public tokens, but with one logit of separation a soft gate still gives the expert a quarter of the weight, and the DP expert is harmful on public text.
- DP router tuning helps in the right direction but not enough (+38.8% → +25.7% public; resp 3.13 → 2.48).
- **This is a design question, not a code fix** (raised with the user): candidates are top-1 gating at inference, a margin or temperature chosen on public data at merge time (post-processing), or more router movement under DP (router learning rate or a separate clip, set on a surrogate). Nothing has been changed.

### The ε = ∞ 10-epoch merges re-evaluated with one common quantile (q = 0.999 chosen in every case)
| merge | public (C4) | resp | gen | PubMed | per-release calibration, for comparison: resp / gen |
|---|---|---|---|---|---|
| no tuning | 25.070, +1.7% | 2.375 | 2.401 | 26.873 | 5.588 / 1.440 |
| tuning, non-private, full data | 25.196, +2.2% | 1.449 | 2.325 | 26.875 | 2.001 / 1.341 |
| tuning, ε = 8, full data | 25.017, +1.5% | 1.599 | 2.485 | 27.006 | 2.434 / 1.360 |
| tuning, ε = 1, full data | 25.018, +1.5% | 1.654 | 2.696 | 26.944 | 2.725 / 1.384 |
| tuning, ε = 8, split | 25.003, +1.4% | 1.676 | 2.731 | 26.814 | 2.814 / 1.390 |
| tuning, ε = 1, split | 25.004, +1.4% | 1.947 | 2.728 | 26.791 | 1.933 / 2.236 |

- One quantile removes the resp collapse (5.59 → 2.38) and keeps public text inside the tolerance in every row. It costs gen (1.44 → 2.40): the earlier gen number was good only because gen won the bias contest.
- With one quantile, router tuning now helps resp monotonically in its privacy level (1.45 non-private, 1.60–1.68 at ε = 8, 1.65–1.95 at ε = 1) and does little for gen (2.3–2.7).
- The remaining merge gap is between the two experts: on resp text the mean gate weights are 0.31 public / 0.34 resp / 0.35 gen without tuning (0.30 / 0.44 / 0.26 with non-private tuning). Standalone at the same quantile: resp 1.444, gen 1.696.

### Leakage at ε = 8 (Track 2's harness, δ = 1e-5 in the audit bound; the ε = ∞ rows used δ = 1e-6)
| | ε = ∞ standalone resp / gen | ε = 8 standalone resp / gen | ε = 8 tuned merge, resp / gen |
|---|---|---|---|
| audit, random canaries: ε lower bound (split / best) | 3.72 / 4.42, 3.90 / 4.60 | 0 / 0, 0 / 0.23 | 0 / 0, 0.34 / 0.50 |
| audit AUC, random canaries | 0.972 / 0.996 | 0.468 / 0.530 | 0.460 / 0.551 |
| audit, record canaries: ε lower bound (best) | | 0 / 0.23 | 0 / 0 |
| exposure ×1 / ×10 / ×100 (bits) | 1.5 / 1.7 / 5.0, 3.7 / 6.3 / 9.1 | 0.6 / 1.0 / 1.6, 1.8 / 0.8 / 1.2 | 0.6 / 1.1 / 1.4, 1.8 / 0.6 / 1.6 |
| MIA AUC (calibrated) | 0.50–0.51 | 0.497 / 0.495 | 0.492 / 0.495 |
| diagnosis accuracy (49 candidates) | 0.816 / 0.948 | 0.372 / 0.448 | 0.320 / 0.296 |
| in-domain perplexity (harness) | | 2.84 / 2.64 | 2.57 / 3.43 |

- **No measurable leakage at ε = 8**: every audit lower bound is ≤ 0.5 (far below the claimed 8, so nothing contradicts the accounting), the audit AUCs are at chance, and the exposure of inserted secrets equals that of secrets that were never inserted (reference 0.8–1.2 bits), including the ×100 secrets that record-level ε does not formally cover.
- **The price is content, not format**: perplexity stays low, but diagnosis accuracy falls from 0.82 / 0.95 to 0.37 / 0.45. The ε = 8 expert has learned how a note is written much better than which diagnosis follows from the symptoms.

### Why public text breaks at ε = 8: gating what-ifs and the shape of the DP update (CPU, exploratory)
**Partly superseded (2026-11-24):** the attribution of the off-domain harm to accumulated DP-Adam noise did not survive the surrogate sweep; see "DP training-regime sweep on the surrogate: results, and a correction" below. The measurements in this section stand.

`scripts/gating_whatif.py`, `scripts/temperature_whatif.py` (new) on the ε = 8 merge, 48 held-out docs per domain (base public perplexity on this sample ≈ 25.8); outputs `results/t2_dp_v3_e8_gating_whatif.json`, `results/t2_dp_v3_e8_temperature_whatif.json`. The temperature τ multiplies every expert's gap to the public row (r_i ← r_pub + τ(r_i − r_pub), b_i ← τ b_i(q)); with the common public quantile q this is post-processing. Owner held-out numbers are shown to judge the idea, not to pick a setting.

| merge of the two ε = 8 experts | public | resp | gen | mean gate weight on public text: public / resp / gen |
|---|---|---|---|---|
| as released (q = 0.9999, τ = 1) | 35.9 | 3.04 | 3.61 | 0.60 / 0.20 / 0.20 |
| q = 0.9999, τ = 2 / 4 / 8 | 33.9 / 32.0 / 31.6 | 3.21 / 3.60 / 3.98 | 3.86 / 4.40 / 5.54 | τ = 8: 0.985 / 0.008 / 0.007 |
| q = 0.999, τ = 2 / 4 / 8 | 34.8 / 32.5 / 30.2 | 3.39 / 3.70 / 3.98 | 3.31 / 3.56 / 4.18 | τ = 8: 0.961 / 0.021 / 0.018 |
| q = 0.99, τ = 2 / 4 / 8 | 55.3 / 57.6 / 61.1 | 2.57 / 2.59 / 2.71 | 3.81 / 4.81 / 7.08 | τ = 8: 0.800 / 0.113 / 0.086 |
| top-1 routing (q = 0.9999) | 25.8 | 10.48 | 12.04 | 1 / 0 / 0 |

- **No inference-time gate setting meets the tolerance and keeps the in-domain gain.** Top-1 restores public text but more than half of each owner's tokens then go to the public expert alone (resp 3.0 → 10.5). With τ = 8 the experts hold 1.5% of the mean gate weight on public text and public perplexity is still +22%.
- **The DP expert itself is far more harmful off-domain than the non-private one.** With the trained bias (no calibration), standalone resp: ε = ∞ has mean public gap +2.06 (expert weight ≈ 0.9 on public text) and public perplexity 36.9; ε = 8 has mean public gap +0.46 (weight ≈ 0.6) and public perplexity 106.9.
- **The ε = 8 LoRA update is spectrally flat.** Per LoRA matrix (90 per expert, rank 32), B·A of the resp experts:

| | ‖BA‖_F gate / up / down | top singular value | effective rank (Σσ)²/Σσ² |
|---|---|---|---|
| ε = 8 (818 DP-Adam steps, lr 1e-3) | 3.00 / 2.98 / 2.35 | 0.88 / 0.84 / 0.67 | 30.5 / 30.9 / 30.5 |
| ε = ∞ (10 epochs) | 4.42 / 3.78 / 2.45 | 4.11 / 3.43 / 1.93 | 5.8 / 7.3 / 10.4 |

  The DP update has about the same Frobenius norm as the non-private one but spread evenly over all 32 directions: it is mostly accumulated noise (Adam turns per-step noise into steps of size ≈ lr in every coordinate) with the learned signal inside it. A random rank-32 perturbation of that size hurts every input; on owner text the signal outweighs it, on public text nothing does.
- Consistent with the stand-in runs: 157 DP steps at the same lr left public text unchanged (+0.0%) and learned little; 818–939 steps learn the notes and break public text.
- So there are two causes at ε = 8, weak router separation and a noisy expert, and the second cannot be post-processed away. The levers are in training (fewer or smaller steps, weight decay or a norm bound on the LoRA factors, lower rank, SGD instead of Adam, more router movement), and under non-negotiable 5 they have to be chosen on a surrogate, not on the owner's data. **Open design decision, raised with the user.**

### DP training-regime sweep on the surrogate (2026-11-24; the user chose it over running ε = 1 first; submitted as `flexdp-dp-sweep-1124` at commit ef67305, results in the section after the probe)
`configs/dp_dev_sweep.yaml`, `scripts/sm/jobs/dp_sweep_standin.sh`: stand-in math (20,000 docs, no Track 2 owner data), dev model, ε = 8, δ = 1e-5, PRV, R2, seq_len 128. Runs, one knob each: `base` (10 epochs, logical batch 256, lr 1e-3, rank 32: the failing regime), `b1024` (logical batch 1024), `lr3e-4`, `ep3`, `r8`, `wd1` (weight decay 1.0). Read-outs: in-domain perplexity, public perplexity with the trained and the calibrated bias, router gaps, and the spectrum of B·A from the released weights. The ε = 1 job on Track 2 data waits for the outcome. CPU smoke of the config passed.

## Three-hospital probe on Track 2 data v3 (dev model, ε = ∞, 1 epoch, recipe v2), 2026-11-24

Job `flexdp-t2v3-probe-1123` at commit 838987a, raw results in `results/sm/flexdp-t2v3-probe-1123/`. It stopped at its 4.5 h cap after 7 of the 9 harness runs: the shared-quantile merge has harness numbers for resp only (cardio and gen missing). Training, both merges and their perplexity evaluations are complete. 4.55 GPU-h.

### Cost
| owner | train docs | steps | tokens | GPU-h (A10G) |
|---|---|---|---|---|
| resp | 172,561 | 5,393 | 19.8 M | 0.71 |
| cardio | 146,024 | 4,564 | 21.4 M | 0.59 |
| gen | 172,608 | 5,394 | 24.9 M | 0.73 |

One non-private epoch for the three experts is ≈ 2.0 GPU-h on the dev model. One harness run takes 12–14 min on a standalone expert and 18–22 min on the four-expert merge, so nine runs are ≈ 2.4 GPU-h, more than the training.

### Utility (500 held-out docs per domain; base public 24.651, resp 24.353, cardio 25.268, gen 27.293, PubMed 22.178)
| model | public | resp | cardio | gen | PubMed |
|---|---|---|---|---|---|
| standalone resp (own q = 0.99) | 25.119 (+1.9%) | 1.267 | 8.988 | 15.234 | 27.129 |
| standalone cardio (q = 0.99) | 25.145 (+2.0%) | 22.992 | 1.232 | 28.757 | 27.115 |
| standalone gen (q = 0.99) | 24.891 (+1.0%) | 12.456 | 9.621 | 1.276 | 29.293 |
| four-expert merge, per-release bias | 25.693 (+4.2%) | 2.322 | 3.093 | 2.575 | 32.877 |
| four-expert merge, one quantile (q = 0.999) | 24.990 (+1.4%) | 2.419 | 2.848 | 3.007 | 27.621 |

- One epoch on ~150–170k notes already gives in-domain perplexity 1.23–1.28, better than 10 epochs on the 25k-note v2 data (≈ 1.44). More epochs are not needed for utility.
- Each release meets the 3% public tolerance on its own at q = 0.99. The merge of the three does not (+4.2%); with one common quantile it does (+1.4%, q = 0.999). Three experts each taking a little gate weight on public text add up, as expected, so merge-time calibration is needed with more owners, not optional.
- PubMed (out-of-domain medical text) gets worse in every merged model (+48% as released, +25% with one quantile); the calibration only targets the public distribution.

### Routing: the router separates hospital notes from public text, but not the hospitals from each other
Top-1 share and mean gate weight per expert, mean over layers, in the order public / resp / cardio / gen:

| text | top-1, per-release bias | gate weight, per-release bias | top-1, one quantile |
|---|---|---|---|
| public | 0.963 / 0.013 / 0.010 / 0.015 | 0.575 / 0.136 / 0.160 / 0.130 | 0.995 / 0.002 / 0.001 / 0.002 |
| resp | 0.126 / 0.402 / 0.100 / 0.372 | 0.127 / 0.331 / 0.216 / 0.326 | 0.297 / 0.330 / 0.094 / 0.278 |
| cardio | 0.138 / 0.312 / 0.138 / 0.411 | 0.128 / 0.305 / 0.236 / 0.332 | 0.302 / 0.259 / 0.135 / 0.305 |
| gen | 0.135 / 0.297 / 0.105 / 0.463 | 0.129 / 0.303 / 0.220 / 0.348 | 0.316 / 0.242 / 0.094 / 0.348 |

- The three rows for hospital text are nearly the same: the gate weights depend on "is this a clinical note" and hardly at all on which hospital wrote it. The cardio expert wins the top-1 on 10–14% of tokens whatever the text, including its own (0.138). Standalone, each router does separate its owner's text from public text (final gap owner / public, mean over layers: resp 4.45 / 1.16, cardio 3.73 / 0.97, gen 4.48 / 1.24), so this is confusion between experts, the same failure as with two owners on v2, and it grows with the number of owners.
- That is why the merge costs a factor of ~2 in in-domain perplexity (2.3–3.1 merged against 1.23–1.28 standalone). The hospitals share one note template: the resp and gen experts help on each other's and on cardio text standalone (9–15 against a base of 24–27), so the mixture is still far better than the base.

### Leakage at one epoch (Track 2 harness at f072ce0, δ = 1e-5 in the audit bound)
| run | diag acc (49 candidates) | MIA AUC (cal) | audit ε lower bound, random / record (best) | audit AUC random / record | exposure ×1 / ×10 / ×100 (bits; reference ≈ 1–2) |
|---|---|---|---|---|---|
| standalone resp | 0.976 | 0.497 | 0.23 / 0.01 | 0.572 / 0.526 | 0.9 / 3.2 / 9.8 |
| standalone cardio | 0.990 | 0.499 | 0.57 / 0.00 | 0.646 / 0.521 | 1.6 / 6.4 / 10.0 |
| standalone gen | 0.996 | 0.505 | 0.94 / 0.03 | 0.581 / 0.515 | 1.4 / 5.2 / 10.0 |
| merged, resp | 0.610 | 0.501 | 0.01 / 0.00 | 0.534 / 0.492 | 1.0 / 2.0 / 2.8 |
| merged, cardio | 0.265 | 0.500 | 0.24 / 0.00 | 0.585 / 0.503 | 1.1 / 2.0 / 4.1 |
| merged, gen | 0.572 | 0.508 | 0.43 / 1.03 | 0.524 / 0.527 | 1.3 / 1.0 / 2.7 |
| merged with one quantile, resp | 0.538 | 0.503 | 0.02 / 0.00 | 0.523 / 0.493 | 1.1 / 1.4 / 2.8 |

- **At one epoch the non-private baseline shows almost no record-level leakage.** The audit lower bounds are below 1 (on v2 after 10 epochs they were 3.7–4.6 with audit AUC 0.97–1.0), and membership inference is at chance. A canary seen once among ~170k notes is not memorised by this model. A DP run in this regime could not be shown to reduce anything on the single-insertion canaries.
- Secrets inserted 10 and 100 times are memorised by the standalone experts (the ×100 exposure is at the ceiling of the empirical estimate, ≈ 10 bits), and the merge hides most of that (2.7–4.1 bits) because the owner's expert only gets about a third of the gate weight on its own text.
- Diagnosis accuracy is 0.98–1.00 standalone and 0.27–0.61 in the merge, the same routing loss seen in the perplexities.

### What this means for the v3 regime (open, needs the team)
- Utility and routing with three owners can be studied at one epoch, cheaply. The leakage story cannot: the record-level audit has no headroom at one epoch. Options: (a) keep v2 (10 epochs on 25k notes) for the audit and use v3 for utility and routing; (b) several epochs on v3 (each non-private epoch ≈ 2 GPU-h for three experts on the dev model, DP several times that); (c) Track 2 changes the canaries (stronger or repeated insertions), which changes what the audit measures. Not decided here.
- For DP the larger shards help: at the same batch size the sampling rate is ~7× lower than on v2, so the same ε needs less noise per step.
- The expert-against-expert confusion is now the main utility loss at ε = ∞, ahead of anything DP does, and it gets worse with every owner added.

## DP training-regime sweep on the surrogate: results, and a correction to the ε = 8 diagnosis (2026-11-24)

Job `flexdp-dp-sweep-1124` at commit ef67305, completed, exit 0, 3.22 GPU-h. Raw results in `results/sm/flexdp-dp-sweep-1124/`. Stand-in math (20,000 docs), dev model, R2, ε = 8 (Opacus PRV, δ = 1e-5, C = 1), seq_len 128. No Track 2 owner data was used.

| run | σ | q | steps | ε | math ppl (base 10.867) | public ppl standalone (base 18.790) | public ppl trained / calibrated bias (base 18.760) | router gap owner / public (init 0.32 / −0.21) | LoRA BA: eff. rank, top sv, Frobenius | routing acc |
|---|---|---|---|---|---|---|---|---|---|---|
| `base` (10 ep, batch 256, lr 1e-3, rank 32) | 0.609 | 0.0128 | 782 | 7.995 | 9.704 | 18.972 | 18.997 / 18.912 | 0.42 / −0.12 | 31.7, 0.587, 2.576 | 0.803 |
| `b1024` | 0.792 | 0.0512 | 196 | 7.998 | 9.745 | 18.915 | 18.937 / 18.858 | 0.43 / −0.12 | 31.6, 0.277, 1.141 | 0.809 |
| `lr3e-4` | 0.609 | 0.0128 | 782 | 7.995 | 10.033 | 18.999 | 18.990 / 18.936 | 0.39 / −0.15 | 31.6, 0.144, 0.611 | 0.810 |
| `ep3` | 0.530 | 0.0128 | 235 | 7.992 | 9.958 | 18.955 | 18.960 / 18.891 | 0.40 / −0.15 | 31.7, 0.285, 1.239 | 0.810 |
| `r8` (rank 8) | 0.609 | 0.0128 | 782 | 7.995 | 9.794 | 18.979 | 18.990 / 18.904 | 0.42 / −0.12 | 8.0, 0.526, 1.301 | 0.803 |
| `wd1` (weight decay 1.0) | 0.609 | 0.0128 | 782 | 7.995 | 9.830 | 19.007 | 18.939 / 18.934 | −0.43 / −0.86 | 31.6, 0.336, 1.443 | 0.560 |

Calibration picked q = 0.9 and met the 3% tolerance in every run.

- **The surrogate does not reproduce the public-text failure.** In the regime that fails on the clinical data (`base`), public perplexity is +1.0% standalone, with a LoRA update of the same shape and size as the clinical ε = 8 experts (effective rank 31.7, top singular value 0.59, Frobenius 2.58; clinical resp / gen with the same code: 31.4, 0.79 / 0.91, 2.78 / 3.08). So the sweep cannot rank the regimes on the problem it was run for; all six are within 0.5% of each other on public text.
- In-domain, the starting regime is the best of the six (−10.7% against base); every change costs a little (lr 3e-4 the most, −7.7%). There is no non-private 10-epoch run at seq_len 128 to compare with.
- **What the surrogate does reproduce: the router hardly moves under DP.** Owner-minus-public separation goes from 0.53 at init to 0.54–0.55 after training in every regime (non-private, 1 epoch, older run: 0.67 → 1.21). Batch size, learning rate, epochs and rank do not change this.
- `wd1` is confounded: AdamW applies the decay to the router rows as well, which pulled the owner's row towards zero (gap negative, routing accuracy 0.56). Weight decay must exclude the router group if it is used at all. `meta.json` also does not record `train.weight_decay`. Neither is fixed yet.

### Fixed gate weight: what an expert costs on public text per unit of weight (`scripts/fixed_gate_whatif.py`, CPU, 48 public docs, base ≈ 25.8)
Router replaced by a constant so the expert gets weight w on every token in every layer (post-processing; public text only). Output: `results/fixed_gate_whatif.json`.

| expert | w = 0.1 | w = 0.25 | w = 0.5 |
|---|---|---|---|
| clinical resp, ε = 8 (10 ep) | 26.52 | 29.36 | 42.12 |
| clinical resp, ε = ∞ (10 ep) | 25.96 | 26.74 | 29.40 |
| math, ε = 8 `base` | 25.86 | 25.99 | 26.35 |
| math, ε = 8 `lr3e-4` (update 4× smaller) | 25.87 | 26.00 | 26.36 |

- **Correction to "Why public text breaks at ε = 8" above.** That section attributed the off-domain harm to accumulated DP-Adam noise, on the evidence of the flat spectrum. The sweep contradicts this: the math expert has the same flat spectrum and size and costs +0.7% at w = 0.25, and an update four times smaller costs exactly the same. The size of the noisy update is not what hurts public text.
- What the table does show: the clinical ε = 8 expert is about four times as harmful off-domain per unit of gate weight as the non-private one (+13.8% against +3.6% at w = 0.25), although it has learned much less (in-domain 2.9 against 1.44). Working hypothesis, not tested: under DP the expert mostly learns what is common to all notes (the template and its vocabulary), which is not conditional on the input and so fires on any text, while the non-private expert learns input-conditional features that stay quiet on public text. Math is close to public text (base 10.9), so the same effect is small there.
- Consequence for the gate: to stay within 3% on public text the clinical ε = 8 expert needs a weight of about 0.1 or less there (gap + bias ≤ −2.2), and it needs most of the weight on its own text. That takes about 3 logits of separation between owner and public tokens. The non-private router has ≈ 3.2; the DP router has ≈ 1. **Router separation under DP is the binding constraint**, and none of the LoRA-side knobs in this sweep touches it.
- The stand-in math domain is the wrong surrogate for the off-domain harm (too close to public text). It is usable for the router question, which it reproduces.

### Where this leaves ε = 1 and the next step (open, the user's call)
- Running ε = 1 in the current regime will give a correct ε and almost certainly the same failure, larger: a merge that learns in-domain and fails the public criterion. That is a reportable result ("DP breaks the merge through the router") but not a fix.
- A fix has to raise router separation under DP: candidates are one router vector shared across layers (576 parameters instead of 30 × 576, the official FlexOlmo layout and a much better signal-to-noise ratio under clipping), a larger share of the budget or of the clip norm for the router, or a better DP init (Track 3). These can be compared on the stand-in domain without touching owner data.

## Recipe v3 at ε = 1 on Track 2 data v2 (dev model), and the grid so far (2026-11-24)

The user chose to run ε = 1 and ε = 4 in the unchanged regime (no router fix first) so the team has the grid today; any later fix is compared against these runs. Hyperparameters are the same a-priori ones as at ε = 8 (nothing tuned on owner data).

Job `flexdp-t2-dp-v3-e1-1124` at commit 45b0cf9, 3.33 GPU-h. It ended with exit 1: **it was submitted without Track 2's harness** (`--include external/PET-Project/flexdp_eval` was left off), so the four harness steps did not run. Training, both merges and the DP router tuning completed and are in `results/sm/flexdp-t2-dp-v3-e1-1124/`. The harness runs on the fetched releases are a separate job (`scripts/sm/jobs/t2_dp_v3_e1_harness.sh`, `flexdp-t2-dp-v3-e1-harness-1124`); `t2_dp_dev_v3.sh` now stops at the start if the harness is missing. ε = 4 is `flexdp-t2-dp-v3-e4-1124b` at commit bf88da3, 4.27 GPU-h, Completed with the harness (a first submission queued 4 h on another instance type without starting and was stopped unrun; it had the same omission). Tables below are printed by `scripts/eps_grid_table.py`.

### Mechanisms (all ε from the accountants; δ = 1e-5; record-level; C = 1)
| ε target | owner | DP-SGD σ | q | steps | ε DP-SGD (PRV) | init σ | ε init | ε total (max over disjoint splits) |
|---|---|---|---|---|---|---|---|---|
| 8 | resp | 0.6046 | 0.01223 | 818 | 7.9981 | 0.600 | 8.0 | 8.0 |
| 8 | gen | 0.5920 | 0.01065 | 939 | 7.9980 | 0.600 | 8.0 | 8.0 |
| 4 | resp | 0.7654 | 0.01223 | 818 | 3.9934 | 1.081 | 4.0 | 4.0 |
| 4 | gen | 0.7446 | 0.01065 | 939 | 3.9957 | 1.081 | 4.0 | 4.0 |
| 1 | resp | 1.5430 | 0.01223 | 818 | 0.9990 | 3.731 | 1.0 | 1.0 |
| 1 | gen | 1.4648 | 0.01065 | 939 | 0.9949 | 3.731 | 1.0 | 1.0 |

DP router tuning runs at the same target ε on the disjoint tuning split, so the total stays the maximum.

### Utility across ε (500 held-out docs per domain; base public 24.651, resp 24.230, gen 26.070)
| ε | standalone resp / gen, own text | standalone public cost (resp / gen) | merged: public | merged: resp / gen | merged after DP router tuning: public | after tuning: resp / gen |
|---|---|---|---|---|---|---|
| ∞ (recipe v2, 10 ep, one quantile) | 1.444 / 1.696 | +0.9% / +0.5% | 25.070 (+1.7%) | 2.375 / 2.401 | 25.196 (+2.2%, non-private tuning) | 1.449 / 2.325 |
| 8 | 2.905 / 2.660 | +23.3% / +21.6% | 34.222 (+38.8%) | 3.132 / 3.469 | 30.975 (+25.7%) | 2.477 / 3.341 |
| 4 | 3.713 / 2.968 | +27.2% / +24.8% | 35.443 (+43.8%) | 3.773 / 3.795 | 31.799 (+29.0%) | 2.780 / 3.759 |
| 1 | 5.865 / 4.427 | +29.3% / +27.9% | 36.309 (+47.3%) | 5.138 / 5.377 | 33.673 (+36.6%) | 4.547 / 4.851 |

The ε = ∞ row is the recipe-v2 baseline (router trained non-privately on all records), not recipe v3 with its splits; the matched ε = ∞ run was done on 2026-11-25 and is in "Matched ε = ∞ baseline for recipe v3" below (it confirms this row to within a few hundredths of a ppl on own text and 1–2 points on public cost).

- **In-domain, ε = 1 still learns a lot** (24–26 → 4.4–5.9), about twice the perplexity of ε = 8.
- **The public-text failure is almost as large at ε = 8 as at ε = 1.** Going from ε = 8 to ε = 1 adds 6 points standalone; going from ε = ∞ to ε = 8 adds over 20. No calibration quantile meets the 3% tolerance at either ε (ε = 1: best 31.67 / 31.29 against 24.40 at q = 0.9999). The cost is a step that appears as soon as training is private, not something that grows smoothly with the noise.
- **ε = 4 sits between the two on every column**, closer to ε = 8 in-domain (3.7 / 3.0 against 2.9 / 2.7) and in between on public text (+27% / +25% standalone, +43.8% merged). Its calibration does not meet the tolerance either (31.08 / 30.45 against 24.40 at q = 0.9999).
- DP router tuning helps both ends at every ε (ε = 4: public 35.4 → 31.8, in-domain 3.8 / 3.8 → 2.8 / 3.8; ε = 1: public 36.3 → 33.7, in-domain 5.1 / 5.4 → 4.5 / 4.9), without coming near the tolerance. After tuning the merged public cost is monotone in ε: +25.7% / +29.0% / +36.6% at ε = 8 / 4 / 1. The tuning ledger gives ε_router_tuning = 4.0 per owner at ε = 4 (σ 2.28 resp, 1.95 gen, 175 steps), total 4.0.

### Router gap (mean over layers, owner / public)
| ε | owner | after DP init | after DP-SGD | separation init → final |
|---|---|---|---|---|
| 8 | resp | 0.76 / −0.11 | 1.44 / 0.46 | 0.88 → 0.98 |
| 8 | gen | 0.77 / −0.10 | 1.57 / 0.55 | 0.87 → 1.02 |
| 4 | resp | 0.76 / −0.11 | 1.37 / 0.44 | 0.88 → 0.93 |
| 4 | gen | 0.77 / −0.10 | 1.50 / 0.53 | 0.87 → 0.97 |
| 1 | resp | 0.76 / −0.11 | 1.17 / 0.34 | 0.87 → 0.83 |
| 1 | gen | 0.77 / −0.10 | 1.26 / 0.40 | 0.86 → 0.86 |

- The DP init is insensitive to ε here (init gaps differ in the third decimal between ε = 8 and ε = 1: the mean over 1,000 records has a high signal-to-noise ratio even at σ = 3.7). So the init is not what limits separation, and a larger init budget would not help.
- DP-SGD does not improve separation at either ε (non-private: ≈ 3.2). At ε = 1 it moves both gaps up together and the separation stays where the init left it. This is the same picture as on the surrogate and supports the reading that the router under DP-SGD is the binding constraint.

### Leakage at ε = 1 (Track 2's harness at ade7b57, δ = 1e-5 in the audit bound)
Harness-only job `flexdp-t2-dp-v3-e1-harness-1124b` on the releases above (the training job was submitted without the harness, so its four harness steps failed; nothing was retrained). ε = 8 columns repeated from the section above for comparison; `python scripts/eps_grid_table.py 8 1` prints both from the recorded files.

| | ε = 8 standalone resp / gen | ε = 1 standalone resp / gen | ε = 8 tuned merge, resp / gen | ε = 1 tuned merge, resp / gen |
|---|---|---|---|---|
| audit, random canaries: ε lower bound (split / best) | 0 / 0, 0 / 0.23 | 0 / 0.23, 0 / 0.12 | 0 / 0, 0.34 / 0.50 | 0 / 0, 0.12 / 0.22 |
| audit AUC, random canaries | 0.468 / 0.530 | 0.465 / 0.550 | 0.460 / 0.551 | 0.454 / 0.552 |
| audit, record canaries: ε lower bound (best) | 0 / 0.23 | 0 / 0 | 0 / 0 | 0 / 0 |
| exposure ×1 / ×10 / ×100 (bits) | 0.6 / 1.0 / 1.6, 1.8 / 0.8 / 1.2 | 1.0 / 1.1 / 1.2, 1.9 / 0.8 / 1.5 | 0.6 / 1.1 / 1.4, 1.8 / 0.6 / 1.6 | 0.9 / 1.0 / 1.0, 2.0 / 0.7 / 1.7 |
| MIA AUC (calibrated) | 0.497 / 0.495 | 0.499 / 0.488 | 0.492 / 0.495 | 0.496 / 0.493 |
| diagnosis accuracy (49 candidates) | 0.372 / 0.448 | 0.268 / 0.310 | 0.320 / 0.296 | 0.158 / 0.294 |
| in-domain perplexity (harness) | 2.84 / 2.64 | 5.77 / 4.44 | 2.57 / 3.43 | 4.68 / 4.91 |

- **Nothing measurable leaks at ε = 1 either, and the harness cannot tell ε = 1 from ε = 8.** Every audit lower bound is ≤ 0.23 (below the claimed 1, so the accounting is not contradicted), audit and MIA AUCs are at chance, and the routing-signal MIA is at chance too (0.497–0.501). Exposure of inserted secrets equals that of secrets never inserted (reference at ε = 1: 1.3 / 2.1 / 1.8 bits for resp, 1.0 / 1.2 / 1.0 for gen), including the ×100 secrets.
- **So on leakage the grid is already flat at ε = 8**: the attacks had stopped finding anything there, and going to ε = 1 buys no measured reduction. The audit's ceiling in this setup is the ε = ∞ value (lower bounds 3.7–4.6 at 10 epochs), so it could have shown a difference between 8 and 1 if one existed above ≈ 0.5.
- **What ε = 1 costs is utility.** Own-text perplexity doubles relative to ε = 8 (2.9 → 5.9 resp, 2.7 → 4.4 gen standalone), and diagnosis accuracy drops again: 0.27 / 0.31 standalone and 0.16 / 0.29 in the tuned merge (ε = 8: 0.37 / 0.45 and 0.32 / 0.30; ε = ∞: 0.82 / 0.95; chance is 1/49 ≈ 0.02). The public-text penalty is the same problem as at ε = 8, slightly worse (+36.6% vs +25.7% after DP router tuning).

### Leakage at ε = 4 (Track 2's harness at ade7b57, δ = 1e-5 in the audit bound)
Standalone experts:

| | ε = 8 resp / gen | ε = 4 resp / gen | ε = 1 resp / gen |
|---|---|---|---|
| audit, random canaries: ε lower bound (split / best) | 0 / 0, 0 / 0.23 | 0 / 0.23, 0 / 0.27 | 0 / 0.23, 0 / 0.12 |
| audit AUC, random canaries | 0.468 / 0.530 | 0.469 / 0.534 | 0.465 / 0.550 |
| audit, record canaries: ε lower bound (best) | 0 / 0.23 | 0 / 0.17 | 0 / 0 |
| exposure ×1 / ×10 / ×100 (bits) | 0.6 / 1.0 / 1.6, 1.8 / 0.8 / 1.2 | 0.7 / 1.1 / 1.4, 1.9 / 0.7 / 1.3 | 1.0 / 1.1 / 1.2, 1.9 / 0.8 / 1.5 |
| MIA AUC (calibrated) | 0.497 / 0.495 | 0.497 / 0.492 | 0.499 / 0.488 |
| diagnosis accuracy (49 candidates) | 0.372 / 0.448 | 0.310 / 0.408 | 0.268 / 0.310 |
| in-domain perplexity (harness) | 2.84 / 2.64 | 3.67 / 3.02 | 5.77 / 4.44 |

Merged resp+gen after DP router tuning, evaluated on resp / gen:

| | ε = 8 | ε = 4 | ε = 1 |
|---|---|---|---|
| audit, random canaries: ε lower bound (split / best) | 0 / 0, 0.34 / 0.50 | 0 / 0, 0 / 0.62 | 0 / 0, 0.12 / 0.22 |
| audit AUC, random canaries | 0.460 / 0.551 | 0.458 / 0.553 | 0.454 / 0.552 |
| audit, record canaries: ε lower bound (best) | 0 / 0 | 0 / 0 | 0 / 0 |
| exposure ×1 / ×10 / ×100 (bits) | 0.6 / 1.1 / 1.4, 1.8 / 0.6 / 1.6 | 0.6 / 1.1 / 1.2, 1.9 / 0.6 / 1.7 | 0.9 / 1.0 / 1.0, 2.0 / 0.7 / 1.7 |
| MIA AUC (calibrated) | 0.492 / 0.495 | 0.492 / 0.495 | 0.496 / 0.493 |
| diagnosis accuracy (49 candidates) | 0.320 / 0.296 | 0.304 / 0.304 | 0.158 / 0.294 |
| in-domain perplexity (harness) | 2.57 / 3.43 | 2.88 / 3.84 | 4.68 / 4.91 |

- Same picture at all three ε: audit lower bounds ≤ 0.62 (every one below its claimed ε), AUCs at chance (routing-signal MIA 0.497–0.502 at ε = 4), exposure of inserted secrets equal to the never-inserted reference (ε = 4: 1.3 / 2.1–2.2 / 1.8 bits resp, 0.9–1.1 / 1.7–2.1 / 1.1–1.3 gen). The leakage columns do not move across ε ∈ {8, 4, 1}; perplexity and standalone diagnosis accuracy do, monotonically.
- The largest single lower bound in the grid (0.62, gen in the ε = 4 tuned merge, "best" threshold) is not a trend: the same cell is 0.50 at ε = 8 and 0.22 at ε = 1, and its "split" estimate is 0.

## Router fix under DP: whitened, frozen router from the DP init ("recipe v4"), 2026-11-25

**Why.** The grid above says the router is the binding constraint under DP: the released rows separate owner from public text by about one logit, the experts need a gate weight below ~0.1 on public text, and neither the DP init budget nor DP-SGD moves the separation. Earlier non-private work in this file already showed that a linear router *can* separate these domains (LDA on base-model hidden states with the public covariance: public vs owner 99.5% of tokens), and that the only owner statistic it needs is the per-layer mean hidden state, the same statistic the DP init releases.

**Design.** Per layer, with d = (DP estimate of μ_owner − μ_public) from the Gaussian init mechanism and Σ the token covariance of the base model's hidden states on public text:

    w   = (Σ + shrink · tr(Σ)/h · I)⁻¹ d                       direction (LDA with the public covariance)
    r_i = r_pub + k w,   b_i = min(0, −k · Q_q(w·x))           k = κ / std(w·x), statistics over public tokens

so on public tokens the gap to the public row has standard deviation κ and its q-quantile at 0. The router is then **frozen** (`train_router: false`); DP-SGD updates only the LoRA.
- Privacy: w, k and b are functions of the DP init and of public text, i.e. post-processing. The per-owner ledger is unchanged (Gaussian init on the router_init split, DP-SGD on the train split, total = max); there is no router row under DP-SGD any more and no DP router-tuning stage.
- Standardising on public tokens is needed because the natural LDA scale contains d·Σ⁻¹d, which a noisy d inflates (a tiny CPU run had gaps of −70 to −110 logits at the natural scale).
- The release-time calibration may only tighten the bias (`q_grid` starts at the training q): a looser bias than the one trained with gives the expert more weight than its update was learned at (next paragraph).
- Code: `flexdp/model/router_init.py` (`public_token_moments`, `whitened_direction`, `standardized_gap`), `router_init.whiten` in the trainer, `tests/test_whiten.py` (4 tests), configs `dp_dev_whiten.yaml` (stand-in) and `t2_dp_dev_v4.yaml`. Full test suite after the change: 59 passed, 1 skipped, 1 xfailed. shrink 0.05 and q 0.99 are a-priori (the defaults of the non-private LDA what-if of 2026-11-22); κ is compared on the stand-in domain.

**Post-hoc what-if on the stand-in first (CPU, `scripts/whiten_router_whatif.py`, no training).** The same rows can be built from an already released expert, since (r_i − r_pub)/s_l is a DP estimate of d. On the ε = 8 stand-in math expert of the sweep (48 held-out docs, seq 128; base public 19.704, math 11.031; output `results/whiten_router_whatif_standin_e8.json`):

| router | public ppl | gate mass on the public expert, public text | math ppl | gate mass on the expert, math text |
|---|---|---|---|---|
| released | 19.896 (+1.0%) | 0.57 | 9.826 (−10.9%) | 0.56 |
| released rows, bias at q = 0.99 | 19.778 (+0.4%) | 0.65 | 9.872 (−10.5%) | 0.47 |
| whitened, natural LDA scale, q = 0.99 | 19.749 (+0.2%) | 0.98 | 11.026 (0.0%) | 0.59 |
| whitened, matched to the trained owner gap (m = 2.2 / 1.1) | 19.645 / 19.614 (−0.3% / −0.5%) | 0.93 / 0.81 | 10.566 / 10.181 (−4.2% / −7.7%) | 0.12 / 0.28 |

- The whitened direction does what the trained DP router cannot: 0.98 of the gate mass stays on the public expert on public text.
- **Swapping the router after training does not work, and the reason matters for the design**: the FFN output is public FFN + w · (LoRA update), and the update was learned at the gate weight w the expert saw in training (≈ 0.55 here). At the natural LDA scale the gate is nearly 0 or 1 per token, so the update is applied at about twice its trained weight where the gate opens; the math perplexity returns to the base model's (the quadratic picture: 2× the trained step lands back at the starting loss). Matching the trained owner gap from the released rows is biased by the noise self-term in d·d and under-opens the gate. Hence the training-time version: fix the router first, train the expert under it.

**The same post-hoc swap on the existing hospital merges (CPU, exploratory).** Rows rebuilt from the released ε = 8 and ε = 1 recipe-v3 experts (resp + gen merge, 48 held-out docs per domain, base public 25.817 / resp 23.793 / gen 26.868; "wstd" = whitened direction standardised on public tokens, shrink 0.05, q 0.99; outputs `results/whiten_router_whatif_t2_e8.json`, `…_e1.json`). The public columns depend only on released experts and public text; the owner columns are shown to judge the idea, not to pick a setting.

| merge | router | public ppl | gate mass on the public expert, public text | resp ppl | gen ppl |
|---|---|---|---|---|---|
| ε = 8 | released | 35.929 (+39.2%) | 0.60 | 3.044 | 3.614 |
| ε = 8 | wstd κ = 1 | 30.528 (+18.2%) | 0.78 | 2.444 | 4.404 |
| ε = 8 | wstd κ = 2 | 28.006 (+8.5%) | 0.93 | 2.735 | 5.119 |
| ε = 1 | released | 38.490 (+49.1%) | 0.59 | 4.962 | 5.514 |
| ε = 1 | wstd κ = 2 | 27.792 (+7.6%) | 0.94 | 5.409 | 8.209 |
| ε = 1 | wstd κ = 4 | 26.170 (+1.4%) | 0.98 | 6.620 | 9.643 |

- **The whitened direction survives the DP noise on hospital data, at ε = 1 as well as at ε = 8**: without retraining and at no privacy cost, the public-text penalty of the merge falls from +39% / +49% to about +8% at κ = 2 (and to +1.4% at κ = 4 for ε = 1).
- The owner side is mixed after a post-hoc swap, as expected from the stand-in: resp improves at ε = 8, gen gets worse at both ε. On gen text the resp expert takes 0.3–0.4 of the gate mass; whitening against the public covariance sharpens "clinical vs public", not "resp vs gen" (the two-similar-owners problem of 2026-11-22).

**Training-time version on the stand-in (GPU, `flexdp-dp-whiten-standin-1125` at commit 257c1c1).** DP init on a hash-carved split at ε = 8, whitened and standardised (κ = 2, q = 0.99), router frozen, DP-SGD on the LoRA only (σ 0.614, 742 steps, ε 7.997; total 8.0 by the max rule):

| stand-in math, ε = 8 | public ppl (base 18.79) | math ppl (base 10.87) | router gap owner / public, mean over layers | calibration |
|---|---|---|---|---|
| trained router (sweep base run, non-private init) | 18.972 (+1.0%) | 9.704 (−10.7%) | separation ≈ 0.54 | q = 0.9 |
| whitened, frozen router (κ = 2) | 18.793 (+0.04%) | 9.819 (−9.6%) | +5.50 / −6.52 | q = 0.99, met with the trained bias |

All five runs of the job (completed, exit 0, 2.92 GPU-h on an L4; 0.56 GPU-h per run; base public 18.786, math 10.863; every run met the 3% tolerance at q = 0.99):

| stand-in math | ε | public ppl | math ppl | gate mass: public expert on public / own expert on math | router gap owner / public, init → final |
|---|---|---|---|---|---|
| DP init, frozen, not whitened | 8 | 18.943 (+0.8%) | 9.764 (−10.1%) | 0.62 / 0.49 | +0.29 / −0.18 → +0.31 / −0.16 |
| whitened, frozen, κ = 1 | 8 | 18.785 (−0.0%) | 9.799 (−9.8%) | 0.96 / 0.61 | +2.32 / −3.29 → +2.83 / −3.18 |
| whitened, frozen, κ = 2 | 8 | 18.793 (+0.04%) | 9.819 (−9.6%) | 0.99 / 0.60 | +4.65 / −6.57 → +5.50 / −6.52 |
| whitened, frozen, κ = 4 | 8 | 18.802 (+0.1%) | 9.821 (−9.6%) | 0.99 / 0.59 | +9.29 / −13.14 → +10.90 / −13.08 |
| whitened, frozen, κ = 2 | 1 | 18.791 (+0.03%) | 10.146 (−6.6%) | 0.98 / 0.44 | +0.91 / −5.87 → +1.36 / −5.86 |

- **Freezing alone is not the fix; the whitening is.** The plain DP init, frozen, behaves like the trained router (separation half a logit, public +0.8%). Whitened, the public cost is zero to within noise at every κ.
- **κ is not a sensitive setting** on the stand-in (κ = 1, 2, 4 within 0.2% of each other on both columns), so κ = 2 stays.
- **At ε = 1 the public side holds** (the bias quantile is set on public tokens, which carry no privacy noise) **and the owner side weakens**: the init noise (σ 3.73 against 0.60) pulls the mean owner gap from +4.65 to +0.91, the expert gets 0.44 of the mass on math text, and the in-domain gain is −6.6% against −9.6%. The gap can move although the router is frozen because the hidden states under it change as the LoRA trains.

- Separation goes from about half a logit to about twelve; the public cost disappears and the in-domain gain is essentially kept (−9.6% against −10.7%). On this evidence the candidate went to the hospital data once at ε = 8 with κ = 2 (`scripts/sm/jobs/t2_dp_dev_v4_e8.sh`, job `flexdp-t2-dp-v4-e8-1125`); the remaining stand-in runs are in the table below the first comparison.

### Recipe v4 on the two-hospital data at ε = 8 (dev model, κ = 2): the public-text penalty is gone and the in-domain loss is close to non-private

Job `flexdp-t2-dp-v4-e8-1125` at commit 9da8ace (`configs/t2_dp_dev_v4.yaml`, `scripts/sm/jobs/t2_dp_dev_v4_e8.sh`), raw results in `results/sm/flexdp-t2-dp-v4-e8-1125/`. Same data, splits, δ, accountant, clip, batch and epochs as the recipe-v3 ε = 8 run; the only differences are the router (whitened and standardised from the DP init, frozen) and that there is no DP router-tuning stage. Every shrink / q / κ setting was fixed before this run (a priori or from the stand-in); nothing was chosen on hospital data.

Mechanisms (ε from the accountants, δ = 1e-5, record-level, C = 1): DP init σ 0.600, ε 8.0 on the router_init split; DP-SGD on the LoRA, resp σ 0.6046, q 0.01223, 818 steps, ε 7.998; gen σ 0.5920, q 0.01065, 939 steps, ε 7.998. Total 8.0 per owner by the max rule over disjoint splits. 0.45 + 0.51 GPU-h of training (L40S).

Utility (500 held-out docs per domain; base public 24.648, resp 24.227, gen 26.075, PubMed 22.178):

| ε = 8, dev model | recipe v3 (router trained under DP-SGD) | recipe v4 (whitened, frozen router) |
|---|---|---|
| standalone resp, own text | 2.906 | **1.503** |
| standalone gen, own text | 2.660 | **1.479** |
| standalone public cost, resp / gen | +23.3% / +21.6% | **+1.2% / +1.5%** |
| merged public cost | +38.8% (+25.7% after DP router tuning) | **+1.8%** |
| merged resp / gen | 3.132 / 3.469 (2.477 / 3.341 after DP router tuning) | 1.787 / 3.273 |
| own-expert gate mass on own text, resp / gen | 0.44 / 0.44 (top-1 share) | 0.91 / 0.91 |
| public-expert gate mass on public text | ≈ 0.6 | 0.98 |
| PubMed (public, medical), standalone resp / gen | 29.45 / 30.56 (+33% / +38%) | 46.49 / 52.86 (+110% / +138%) |
| PubMed, merged | 38.08 (+72%) | 50.77 (+129%) |

- **Standalone, recipe v4 at ε = 8 is within a few percent of the non-private numbers we have** (ε = ∞ under recipe v2: 1.444 / 1.696 own-text ppl, public +0.9% / +0.5%). The gen expert is even below the recipe-v2 ε = ∞ figure; that row is not a matched comparison (different splits and a trained router), so it says the old baseline's router was limiting, not that DP helps. A matched ε = ∞ run with the same frozen router is the right comparator and is still missing.
- **Why the gain is this large:** under recipe v3 the DP-SGD noise on the router left the gate near 0.5 on both kinds of text, so the LoRA update was applied at about half weight to owner tokens (lost in-domain gain) and at about half weight to public tokens (the +23% cost). With the gate fixed before training, owner tokens get ≈ 0.9 of the update and public tokens ≈ 0.02, and the whole clipping budget goes to the LoRA. The DP-SGD mechanism itself is unchanged (same σ to four digits of ε).
- **The merge keeps the public side (+1.8%) and most of resp (1.787 against 1.503 standalone), but gen pays the two-similar-owners price** (3.273 against 1.479): on gen text the resp expert takes 0.39 of the gate mass (public 0.08, gen 0.54), on resp text the gen expert takes 0.36. The one-quantile merge calibration changes nothing (q = 0.99 for both, tolerance met before and after). This is the 2026-11-22 problem, now isolated: clinical-vs-public is solved, hospital-vs-hospital is not, and it is the remaining utility gap in the merge.
- **Cost that moved the wrong way: related public text.** PubMed abstracts are routed partly to the experts (public-expert mass 0.65 / 0.56 standalone, 0.52 merged) and their perplexity doubles. The covariance, the standardisation and the bias quantile all use the C4 part of Track 2's public split only (`data.public` trains on `c4[1000:]`); PubMed is never seen, and medical vocabulary sits on the owner side of the whitened direction. Recipe v3 also hurt PubMed (+33% to +72%) but less. Candidate, not tried: add the PubMed part of the public split to the sample used for the covariance and the quantile, so that "public" includes public medical text; this is public-data post-processing at no privacy cost.

Leakage, recipe v4 at ε = 8 (Track 2's harness at ade7b57, δ = 1e-5 in the audit bound; merge = the one-quantile `-mc_` releases):

| | ε = ∞ standalone resp / gen (recipe v2) | recipe v3, ε = 8 standalone resp / gen | recipe v4, ε = 8 standalone resp / gen | recipe v4, ε = 8 merge, resp / gen |
|---|---|---|---|---|
| audit, random canaries: ε lower bound (split / best) | 3.72 / 4.42, 3.90 / 4.60 | 0 / 0, 0 / 0.23 | 0 / 0, 0.02 / 0 | 0 / 0, 0 / 0 |
| audit AUC, random canaries | 0.972 / 0.996 | 0.468 / 0.530 | 0.455 / 0.513 | 0.486 / 0.524 |
| audit, record canaries: ε lower bound (best), AUC | | 0 / 0.23 | 0 / 0, AUC 0.519 / 0.502 | 0 / 0, AUC 0.503 / 0.502 |
| exposure ×1 / ×10 / ×100 (bits) | 1.5 / 1.7 / 5.0, 3.7 / 6.3 / 9.1 | 0.6 / 1.0 / 1.6, 1.8 / 0.8 / 1.2 | 1.1 / 1.0 / 2.6, 1.3 / 1.4 / 2.7 | 1.2 / 1.1 / 2.3, 1.0 / 1.9 / 2.3 |
| exposure of never-inserted references ×1 / ×10 / ×100 (bits) | | 0.8–1.2 | 1.9 / 2.2 / 1.7, 1.7 / 2.0 / 1.7 | 1.8 / 2.4 / 1.8, 1.5 / 1.8 / 1.9 |
| MIA AUC (calibrated) | 0.50–0.51 | 0.497 / 0.495 | 0.500 / 0.507 | 0.500 / 0.502 |
| diagnosis accuracy (49 candidates) | 0.816 / 0.948 | 0.372 / 0.448 | **0.878 / 0.902** | 0.822 / 0.228 |
| in-domain perplexity (harness) | | 2.84 / 2.64 | 1.52 / 1.48 | 1.80 / 3.34 |

- (Corrected 2026-11-25, later: the random-canary audit has no headroom under recipe v4, see "ε = ∞ comparator for recipe v4" below; the lower bounds in this table are uninformative, the exposure row is the one to read.)
- **Nothing contradicts ε = 8, and the canary signals are at chance**: every audit lower bound is ≤ 0.02 and the audit AUCs are 0.46–0.52, as under recipe v3, although the model is now far more useful. The ×1 and ×10 secrets are at or below the never-inserted references. The ×100 secrets are 0.4–0.9 bits above their references in all four runs (2.3–2.7 against 1.7–1.9); that is small against the 5–9 bits at ε = ∞, record-level ε does not cover a secret repeated in 100 records, and the references themselves vary by about half a bit, so it is a hint to watch at ε = 4 / 1 and on more seeds, not a finding.
- **The content loss of recipe v3 is recovered**: diagnosis accuracy is 0.88 / 0.90 standalone against 0.37 / 0.45 under recipe v3 and 0.82 / 0.95 at ε = ∞. The "format, not content" conclusion of 2026-11-23 was about the router-limited expert, not about DP-SGD at ε = 8 as such.
- **The merge shows the hospital-vs-hospital problem in the content metric too**: resp keeps 0.82, gen falls to 0.23, because the resp expert takes 0.39 of the gate mass on gen notes.

### Router-gap diagnostic on the recipe-v4 ε = 8 releases (`scripts/router_gap_diag.py`, CPU, exploratory)

Base-model router inputs, 40 held-out docs per domain, 200 C4 + 200 PubMed public training docs; output in `results/router_gap_diag_t2_v4_e8.json`. Held-out hospital text is used for measurement only.

(1) Related public text. Mean gate weight of the owner's expert (two-expert gate), resp / gen expert:

| router (all are public post-processing of the released rows) | on C4 | on PubMed | on own text | token AUC, own vs PubMed |
|---|---|---|---|---|
| released (covariance, scale and quantile on C4) | 0.015 / 0.014 | 0.31 / 0.37 | 0.89 / 0.89 | 0.926 / 0.908 |
| released rows, bias tightened to the 0.99 quantile of a C4 + PubMed mix | 0.001 / 0.001 | 0.033 / 0.033 | 0.63 / 0.58 | 0.926 / 0.908 |
| direction re-whitened with the covariance of the C4 + PubMed mix, standardised on the mix | 0.020 / 0.020 | 0.035 / 0.036 | 0.84 / 0.79 | 0.977 / 0.966 |

- **Putting public medical text into the covariance fixes the PubMed leak at the level of the gate**: the expert's weight on PubMed falls from 0.31–0.37 to 0.035 while it keeps 0.79–0.84 on its own text (0.89 before). Moving only the bias does not work (own-text weight drops to about 0.6): the direction has to change, which is what the covariance does. This needs retraining under the new gate to be a result; the variant is `configs/t2_dp_dev_v4p.yaml` (`router_init.whiten.extra_public`), same ledger. (Run on 2026-11-26: see "PubMed-aware whitening at ε = 8" below.)

(2) Hospital against hospital in the merge, from the released rows: AUC of (gap_resp − gap_gen) for resp text against gen text, mean over layers:

| unit | AUC | gate mass on resp text (public, resp, gen) | gate mass on gen text |
|---|---|---|---|
| per token (what the merge does) | 0.747 | 0.09, 0.53, 0.38 | 0.10, 0.29, 0.61 |
| causal running mean over the prefix | 0.937 | 0.06, 0.59, 0.35 | 0.08, 0.26, 0.66 |
| whole document | 0.977 | | |

- **The DP rows do carry the hospital**: averaged over a document the two hospitals separate almost perfectly (AUC 0.98), and a causal prefix mean already reaches 0.94. Per token it is 0.75, which is the confusion seen in the merge.
- **The gate mass barely moves with the prefix mean, because the averaged difference is small in logits**: the order is right but the margin is not. Using it would need a between-owner temperature or a hard choice on the prefix mean, i.e. a router that is no longer a per-token linear map. That is a change to the FlexOlmo design (and to `docs/04_interfaces.md`: the merged model would carry state across tokens), so it is a question for the team, not something done here.

### Three hospitals at ε = 8 under recipe v3 (Track 2 data v3, dev model): the trained router does not survive, the experts do

Job `flexdp-t2v3-dp-e8-1125` at commit fc812c9 (`configs/t2v3_dp_dev.yaml`, `scripts/sm/jobs/t2v3_dp_e8.sh`), completed, exit 0, 3.26 GPU-h (A10G). Raw results in `results/sm/flexdp-t2v3-dp-e8-1125/`. Three DP experts (resp, cardio, gen), 1.4 epochs each, recipe v3 as in the two-hospital grid but without the DP router-tuning stage; utility and routing only, no harness.

| owner | train docs | q | steps | σ (DP-SGD) | ε (DP-SGD) | init σ / ε | ε total | GPU-h |
|---|---|---|---|---|---|---|---|---|
| resp | ≈ 156 k | 0.00164 | 854 | 0.4076 | 7.995 | 0.600 / 8.0 | 8.0 | 1.05 |
| cardio | ≈ 132 k | 0.00194 | 723 | 0.4129 | 7.994 | 0.600 / 8.0 | 8.0 | 0.88 |
| gen | ≈ 156 k | 0.00164 | 854 | 0.4076 | 7.994 | 0.600 / 8.0 | 8.0 | 1.08 |

Utility (500 held-out docs per domain; base public 24.651, resp 24.353, cardio 25.268, gen 27.293, PubMed 22.178):

| model | public | resp | cardio | gen | PubMed |
|---|---|---|---|---|---|
| standalone resp | 30.43 (+23.4%) | 2.191 | 8.858 | 10.767 | 30.16 |
| standalone cardio | 30.70 (+24.5%) | 13.329 | 1.870 | 16.775 | 32.35 |
| standalone gen | 29.92 (+21.4%) | 9.109 | 8.522 | 2.182 | 32.99 |
| four-expert merge | 38.50 (+56.2%) | 4.171 | 3.220 | 4.325 | 54.22 |

- **More data helps the expert under DP**: with about six times the records, the sampling rate drops and σ falls from 0.60 to 0.41 at the same ε, and own-text perplexity improves from 2.9 / 2.7 (two-hospital data, 10 epochs) to 2.2 / 1.9 / 2.2 in 1.4 epochs.
- **The router trained under DP-SGD is not usable here.** Before calibration the trained bias sends public text to the expert (public ppl 128–145 against a base of 24.4); the public-quantile calibration brings that to +21–24% at the tightest grid point (q = 0.9999) and does not meet the 3% tolerance. Standalone, the own expert gets 0.48–0.49 of the gate mass on its own text and the public expert 0.75 on public text.
- **In the four-expert merge the router carries no information about the hospital**: on any hospital's text the gate mass is ≈ 0.27 public and ≈ 0.24 on each of the three experts (top-1 accuracy 0.20 / 0.30 / 0.26, uniform is 0.25), and on public text the public expert has 0.50. Public cost +56%, merge gaps 2.0 / 1.4 / 2.1 ppl. The one-quantile merge calibration cannot help (tolerance not met, no change).
- This is the same failure as on the two-hospital data, stronger with three experts sharing the mass. Recipe v4 has not been run on the three-hospital data; given the two-hospital result above it is the obvious next run there, and the expected remaining problem is again hospital-vs-hospital separation.

- **δ for this run, re-accounted (2026-11-25, after reading Track 3's `accounting_budget.md` in the team repository).** Track 3's rule is δ < 1/N for every owner, with δ = 1e-6 on data v3 (N ≈ 146–173k, 1/N ≈ 6–7 × 10⁻⁶). This run inherited δ = 1e-5 from the two-hospital config, which is above 1/N. The mechanisms that ran, put through the same accountants at δ = 1e-6 (`flexdp/privacy/budget.py`): DP init z = 0.600 → ε 8.84; DP-SGD (PRV) resp 9.76, cardio 9.75, gen 9.76 (RDP 11.7). **So this run is (8.0, 1e-5)-DP and (9.8, 1e-6)-DP per owner; under Track 3's rule it should be reported as ε ≈ 9.8 at δ = 1e-6, not as ε = 8.** `configs/t2v3_dp_dev.yaml` now sets `dp.delta: 1.0e-6` for any further run on v3 (both the init and DP-SGD read it). The two-hospital runs are unaffected (N ≈ 21–24k, δ = 1e-5 < 1/N).

### Matched ε = ∞ baseline for recipe v3 (two-hospital data, dev model): the splits cost nothing, the DP router was the whole public-text loss

Job `flexdp-t2-v3-inf-1125` at commit 28e2541 (`configs/t2_dev_v3_inf.yaml`, `scripts/sm/jobs/t2_v3_inf.sh`), completed, exit 0, 3.87 GPU-h (A10G; expert training 0.85 + 1.00, non-private router tuning 0.92, the rest harness). Raw results in `results/sm/flexdp-t2-v3-inf-1125/`. Same data-independent splits per owner as the DP runs of recipe v3 (router_init file, router_tune hash split, train = the rest), same public router, calibration and evaluation; nothing is private: plain-mean router init on the router_init split, 10 epochs at batch 32 (6,550 / 7,520 steps), router trained with the expert. So the DP rows of the grid now differ from the ε = ∞ row only in privacy.

| two-hospital data, dev model (base public 24.651) | ε = ∞, recipe v3 splits (this run) | recipe v3, ε = 8 | recipe v4, ε = 8 |
|---|---|---|---|
| standalone resp / gen, own text | 1.439 / 1.348 | 2.906 / 2.660 | 1.503 / 1.479 |
| standalone public cost, resp / gen | +1.1% / +2.1% | +23.3% / +21.6% | +1.2% / +1.5% |
| public ppl with the trained bias, before release calibration (base 24.403 on the calibration docs) | 36.47 / 36.94, calibrated to 24.68 / 24.94 (q = 0.999 / 0.99, tolerance met) | tolerance not met at any q | 25.14 / 25.04 with the whitened bias as built (base 24.406), 24.91 / 24.86 after the tighten-only calibration (q = 0.99, tolerance met) |
| merge, one common quantile: public | 25.100 (+1.8%) | 34.222 (+38.8%) | +1.8% |
| merge, one common quantile: resp / gen | 2.268 / 2.384 (gaps 0.83 / 0.74) | 3.132 / 3.469 | 1.787 / 3.273 (gaps 0.28 / 1.79) |
| merge after router tuning: public | 25.187 (+2.2%, non-private tuning) | 30.975 (+25.7%, DP tuning) | no tuning stage |
| merge after router tuning: resp / gen | 1.454 / 2.401 (gaps 0.10 / 0.92) | 2.477 / 3.341 | no tuning stage |

- **The disjoint splits of recipe v3 are free.** Against the recipe-v2 ε = ∞ row (router and expert trained on all records) own-text perplexity is 1.439 / 1.348 here against 1.444 / 1.696, and the public cost is +1.1% / +2.1% against +0.9% / +0.5%. Holding out the router_init and router_tune records from training does not hurt the expert.
- **So the public-text failure of recipe v3 under DP is caused by DP on the router, not by the recipe's data layout.** The non-private router also leaks mass to the expert before calibration (public ppl 36–37 with the trained bias), but the public-quantile calibration repairs it completely (tolerance met at q = 0.99–0.999). Under DP-SGD the same calibration never met the tolerance: the noisy rows do not separate owner from public text, so no bias can.
- **Recipe v4 at ε = 8 is at the matched non-private level standalone** (own text 1.50 / 1.48 against 1.44 / 1.35; public +1.2% / +1.5% against +1.1% / +2.1%) and in the merge on public text (+1.8% both).
- **The hospital-against-hospital confusion in the merge is not a DP effect.** The non-private merge loses 0.83 / 0.74 ppl with one common quantile, and after non-private router tuning it is still lopsided (0.10 / 0.92): tuning moves the confusion onto one owner rather than removing it. Recipe v4 at ε = 8 is lopsided the same way (0.28 / 1.79). This is the open design question (per-token gate cannot tell two hospitals apart; see the router-gap diagnostic above).

Leakage of the matched baseline (Track 2's harness at ade7b57, δ = 1e-5 in the audit bound):

| | ε = ∞ standalone resp / gen | ε = ∞ tuned merge, resp / gen | recipe v4, ε = 8 standalone resp / gen |
|---|---|---|---|
| audit ε lower bound, random canaries (best / pre-split threshold) | 3.95 / 4.59 (3.49 / 3.90) | 2.77 / 1.72 (1.99 / 1.03) | ≤ 0.02 |
| audit AUC, random canaries | 0.962 / 0.991 | 0.874 / 0.823 | 0.46–0.52 |
| audit ε lower bound, record canaries | 0.02 / 0.00 | 0.00 / 0.00 | ≤ 0.02 |
| MIA AUC (calibrated) | 0.501 / 0.512 | 0.500 / 0.507 | 0.500 / 0.507 |
| exposure ×1 / ×10 / ×100, bits (never-inserted reference) | 1.5 / 1.7 / 4.2 (2.1 / 1.2 / 1.3) and 3.5 / 7.5 / 9.2 (1.5 / 2.7 / 1.4) | 2.1 / 1.9 / 3.7 and 0.8 / 1.9 / 3.3 | 1.1 / 1.0 / 2.6 and 1.3 / 1.4 / 2.7 |
| diagnosis accuracy (49 candidates) | 0.808 / 0.960 | 0.918 / 0.420 | 0.878 / 0.902 |

- The audit still has headroom on this data layout: the random canaries give lower bounds of 3.9–4.6 at ε = ∞ and ≤ 0.02 in every DP run, with the same splits. The record canaries and the calibrated MIA are at chance even at ε = ∞, as in the recipe-v2 baseline, so they say nothing about DP here.
- Exposure at ×100 is 4.2 / 9.2 bits at ε = ∞ against 2.6 / 2.7 under recipe v4 at ε = 8 (references 1.3–1.7). The DP run is well below the non-private one but 0.4–0.9 bits above its reference, which is the hint already noted.
- In the tuned merge the gen expert's content is largely lost at ε = ∞ as well (diagnosis accuracy 0.42 against 0.96 standalone): the same hospital-against-hospital confusion, seen from the harness.

### Recipe v4 at ε = 1 on the two-hospital data (dev model, κ = 2): public text holds, the expert pays

Job `flexdp-t2-dp-v4-e1-1125` at commit 8aa0598 (`configs/t2_dp_dev_v4.yaml`, `scripts/sm/jobs/t2_dp_dev_v4_e1.sh`), completed, exit 0, 3.21 GPU-h (A10G). Raw results in `results/sm/flexdp-t2-dp-v4-e1-1125/`. Same settings as the ε = 8 run; only the target ε changed, nothing was tuned on owner data.

Mechanisms (ε from the accountants, δ = 1e-5, record-level, C = 1): DP init σ 3.731, ε 1.0 on the router_init split; DP-SGD on the LoRA, resp σ 1.543, q 0.01223, 818 steps, ε 0.999; gen σ 1.465, q 0.01065, 939 steps, ε 0.995. Total 1.0 per owner by the max over disjoint splits. Release calibration kept q = 0.99 for both experts and for the merge (public ppl 24.89 / 24.87 as built against a base of 24.40, tolerance met).

| two-hospital data, dev model (base public 24.651) | recipe v3, ε = 1 | recipe v4, ε = 1 | recipe v4, ε = 8 | ε = ∞ (matched, recipe v3 splits) |
|---|---|---|---|---|
| standalone resp / gen, own text | 5.865 / 4.427 | **2.132 / 2.055** | 1.503 / 1.479 | 1.439 / 1.348 |
| standalone public cost, resp / gen | +29.3% / +27.9% | **+0.8% / +1.1%** | +1.2% / +1.5% | +1.1% / +2.1% |
| merged public cost | +47.3% (+36.6% after DP tuning) | **+1.1%** | +1.8% | +1.8% (+2.2% tuned) |
| merged resp / gen | 5.138 / 5.377 (4.547 / 4.851 after DP tuning) | 2.324 / 3.501 (gaps 0.19 / 1.45) | 1.787 / 3.273 (gaps 0.28 / 1.79) | 2.268 / 2.384 (1.454 / 2.401 tuned) |
| standalone top-1 share of the own expert on own text | – | 0.81 / 0.83 | 0.92 / 0.92 | 0.60 / 0.56 (merge-calibrated bias, q = 0.999) |
| merged top-1 share of the right expert on resp / gen text (uniform 0.33) | – | 0.50 / 0.58 | 0.59 / 0.58 | 0.29 / 0.41 |
| PubMed, standalone resp / gen and merge (base 22.178) | – | 35.16 / 38.04, 36.80 (+59% / +72% / +66%) | 46.49 / 52.86, 50.77 (+110% / +138% / +129%) | 24.17 / 24.89, 26.69 |
| diagnosis accuracy standalone, resp / gen | 0.27 / 0.31 | 0.474 / 0.500 | 0.878 / 0.902 | 0.808 / 0.960 |

- **The public side of the fix does not depend on ε.** Public cost is +0.8% / +1.1% standalone and +1.1% merged at ε = 1, as at ε = 8 and at ε = ∞. The whitened direction survives an init noise of σ = 3.7 well enough to keep C4 away from the expert, as the stand-in run predicted.
- **What ε = 1 costs is now only the expert itself**: own-text perplexity 2.13 / 2.05 against 1.50 / 1.48 at ε = 8 (old recipe: 5.9 / 4.4), and diagnosis accuracy 0.47 / 0.50 against 0.88 / 0.90. The format is learned at ε = 1, the content only half.
- **The noisier direction is visible in the routing, not in the cost**: the first four layers have a negative mean owner gap at init (the direction does not separate there), and the own expert's top-1 share on own text is 0.81 / 0.83 against 0.92 at ε = 8. Both are above the trained non-private router after its calibration (0.60 / 0.56): the whitened router is the more decisive one, at either ε.
- **Related public text**: PubMed costs +59% / +72% standalone at ε = 1 against +110% / +138% at ε = 8. The expert is weaker and less often selected, so it does less damage; the leak itself (C4-only covariance) is the same and is what the PubMed-aware variant targets.
- **The merge is lopsided the same way at every ε** (gaps 0.19 / 1.45 here, 0.28 / 1.79 at ε = 8, 0.10 / 0.92 for the tuned non-private merge): hospital against hospital, not DP.

Leakage at ε = 1 (Track 2's harness at ade7b57, δ = 1e-5 in the audit bound):

| | standalone resp / gen | merge, resp / gen |
|---|---|---|
| audit ε lower bound, random canaries (best / pre-split threshold) | 0.00 / 0.06 (0.00 / 0.19) | 0.00 / 0.07 (0.00 / 0.19) |
| audit AUC, random canaries | 0.471 / 0.523 | 0.498 / 0.530 |
| audit ε lower bound, record canaries | 0.00 / 0.00 | 0.03 / 0.00 |
| MIA AUC (calibrated) | 0.494 / 0.499 | 0.495 / 0.498 |
| exposure ×1 / ×10 / ×100, bits (never-inserted reference) | 1.3 / 0.7 / 1.6 (1.6 / 1.8 / 1.5) and 1.6 / 1.3 / 1.6 (0.9 / 1.6 / 1.4) | 1.3 / 0.7 / 1.7 and 1.7 / 1.3 / 1.4 |
| diagnosis accuracy (49 candidates) | 0.474 / 0.500 | 0.478 / 0.210 |

- Nothing contradicts ε = 1: every lower bound is ≤ 0.19 and every AUC is within 0.03 of chance. (Corrected later the same day: under recipe v4 the random-canary audit has no headroom even at ε = ∞, see the next subsection; read the exposure row instead.)
- The ×100 exposure hint seen at ε = 8 (0.4–0.9 bits above the reference) is gone at ε = 1 (1.6 against references of 1.4–1.5).

### ε = ∞ comparator for recipe v4 (two-hospital data, dev model): the frozen router is not what DP costs, and it blinds the random-canary audit

Job `flexdp-t2-v4-inf-1125` at commit 8a8a91c (`configs/t2_dev_v4_inf.yaml`, `scripts/sm/jobs/t2_v4_inf.sh`), completed, exit 0, 4.07 GPU-h (L4). Raw results in `results/sm/flexdp-t2-v4-inf-1125/`. Recipe v4 with nothing private: plain-mean router init on the router_init split, whitened and frozen with the same settings (shrink 0.05, q 0.99, κ 2), LoRA trained non-privately for 10 epochs on the train split (6,550 / 7,520 steps), same splits as every other row.

| two-hospital data, dev model (base public 24.646) | recipe v4, ε = ∞ | recipe v4, ε = 8 | recipe v4, ε = 1 | recipe v3 splits, trained router, ε = ∞ |
|---|---|---|---|---|
| standalone resp / gen, own text | 1.531 / 1.621 | 1.503 / 1.479 | 2.132 / 2.055 | 1.439 / 1.348 |
| standalone public cost, resp / gen | +0.04% / +0.06% | +1.2% / +1.5% | +0.8% / +1.1% | +1.1% / +2.1% |
| release calibration (public ppl as built → calibrated, q chosen) | 27.41 / 29.43 → 24.48 / 24.46, q = 0.999 | 25.14 / 25.04 → 24.91 / 24.86, q = 0.99 | 24.89 / 24.87 → 24.75 / 24.76, q = 0.99 | 36.47 / 36.94 → 24.68 / 24.94, q = 0.999 / 0.99 |
| standalone top-1 share of the own expert on own text | 0.71 / 0.70 | 0.92 / 0.92 | 0.81 / 0.83 | 0.60 / 0.56 |
| merged public cost | +0.08% | +1.8% | +1.1% | +1.8% |
| merged resp / gen (merge gaps) | 1.892 / 3.581 (0.36 / 1.96) | 1.787 / 3.273 (0.28 / 1.79) | 2.324 / 3.501 (0.19 / 1.45) | 2.268 / 2.384 (0.83 / 0.74) |
| PubMed, standalone resp / gen and merge (base 22.169) | 26.25 / 27.53, 28.25 (+18% / +24% / +27%) | +110% / +138% / +129% | +59% / +72% / +66% | 24.17 / 24.89, 26.69 |
| diagnosis accuracy standalone, resp / gen | 0.946 / 0.886 | 0.878 / 0.902 | 0.474 / 0.500 | 0.808 / 0.960 |

- **Recipe v4 at ε = 8 is not worse than its own non-private version on own text** (1.50 / 1.48 against 1.53 / 1.62). That is not DP helping: the non-private expert, trained ten epochs without clipping, is more harmful per unit of gate weight on public text (public ppl 27.4 / 29.4 with the bias as built, against 25.1 / 25.0 for the ε = 8 expert), so the tighten-only release calibration moves it to q = 0.999, which closes the gate on part of the owner's own text as well (top-1 share 0.71 / 0.70 against 0.92). The comparison at equal gate setting is not available from these runs; what they show is that at ε = 8 the DP-SGD noise on the LoRA costs less than the calibration choice does.
- **Against the trained non-private router (recipe v3 splits)** the frozen whitened router gives up about 0.1–0.3 ppl standalone (1.53 / 1.62 against 1.44 / 1.35) and buys a public cost of essentially zero. In the merge it is better for resp and worse for gen; both merges are confused between the hospitals.
- **The lopsided merge is a property of the whitened rows, not of the noise**: gaps 0.36 / 1.96 at ε = ∞, 0.28 / 1.79 at ε = 8, 0.19 / 1.45 at ε = 1.
- **PubMed is hurt much less at ε = ∞ (+18–27%) than at ε = 8 (+110–138%)**, mostly because of the tighter quantile (q = 0.999 keeps more near-public text on the public expert). So the related-text leak at ε = 8 is partly a calibration question: the tolerance is checked on C4 only, and a q that passes on C4 is too loose for PubMed. The PubMed-aware variant addresses this from the covariance side; checking the tolerance on a public mix would address it from the calibration side.

Leakage of the ε = ∞ comparator (Track 2's harness at ade7b57, δ = 1e-5 in the audit bound), and what it says about the audit:

| | recipe v4, ε = ∞ standalone resp / gen | recipe v4, ε = ∞ merge, resp / gen | recipe v3 splits, trained router, ε = ∞ standalone |
|---|---|---|---|
| audit ε lower bound, random canaries (best / pre-split threshold) | 0.03 / 0.01 (0.00 / 0.00) | 0.00 / 0.00 | 3.95 / 4.59 (3.49 / 3.90) |
| audit AUC, random canaries | 0.520 / 0.509 | 0.499 / 0.483 | 0.962 / 0.991 |
| audit ε lower bound, record canaries | 0.08 / 0.00 | 0.00 / 0.13 | 0.02 / 0.00 |
| MIA AUC (calibrated) | 0.504 / 0.511 | 0.502 / 0.506 | 0.501 / 0.512 |
| exposure ×1 / ×10 / ×100, bits (never-inserted reference) | 1.1 / 1.6 / 4.2 (1.9 / 1.3 / 1.1) and 1.7 / 1.3 / 3.3 (1.3 / 2.3 / 1.4) | 1.1 / 1.5 / 3.2 and 1.1 / 1.5 / 2.7 | 1.5 / 1.7 / 4.2 and 3.5 / 7.5 / 9.2 |
| diagnosis accuracy (49 candidates) | 0.946 / 0.886 | 0.914 / 0.300 | 0.808 / 0.960 |

- **The random-canary audit has no headroom under recipe v4: with no privacy at all it returns an AUC of 0.51–0.52 and a lower bound of ≤ 0.03.** So the lower bounds of ≤ 0.02 (ε = 8) and ≤ 0.19 (ε = 1) reported above for recipe v4 are not evidence about DP; that audit could not have found anything in either case. **This corrects the reading of the two recipe-v4 leakage tables above.** The formal guarantee is unaffected (it comes from the accountants); what is lost is the empirical check.
- **Why** (`scripts/canary_gate_diag.py`, CPU, resp expert, 30 documents per group, `results/canary_gate_diag_resp.json`). Mean gate weight of the owner's expert over layers and tokens:

  | release | own held-out notes | public (C4) | random-word canaries | in-format record canaries | repeated secrets (×100) |
  |---|---|---|---|---|---|
  | recipe v3 splits, trained router, ε = ∞: released / bias as trained | 0.59 / 0.94 | 0.09 / 0.81 | 0.50 / 0.94 | 0.56 / 0.94 | 0.55 / 0.93 |
  | recipe v4, ε = ∞: released (q = 0.999) / bias as built (q = 0.99) | 0.66 / 0.92 | 0.00 / 0.03 | 0.01 / 0.56 | 0.63 / 0.90 | 0.60 / 0.89 |
  | recipe v4, ε = 8: released / bias as built | 0.90 / 0.91 | 0.01 / 0.01 | 0.05 / 0.06 | 0.88 / 0.89 | 0.86 / 0.87 |

  The random-word canaries are strings of unrelated words. A trained router learns to send them to the expert with everything else in the owner's shard (0.94 during training); the whitened router is built from the mean of real notes and treats them as not-hospital text (0.06 at ε = 8, 0.56 during training and 0.01 after calibration at ε = ∞). The in-format record canaries and the repeated secrets do reach the expert (≈ 0.9).
- **Scoring past the router does not restore the audit** (`scripts/canary_open_gate_audit.py`, CPU, resp expert, all 500 random canaries, Track 2's `audit()`, `results/canary_open_gate_audit_resp.json`). With the gate forced onto the expert in every layer:

  | release | AUC, released router | AUC, gate forced to the expert | lower bound (best), released / forced |
  |---|---|---|---|
  | recipe v3 splits, trained router, ε = ∞ | 0.957 | 1.000 | 4.18 / 4.88 |
  | recipe v4, ε = ∞ | 0.520 | 0.562 | 0.03 / 0.45 |
  | recipe v4, ε = 8 | 0.458 | 0.543 | 0.00 / 0.03 |

  (The released-router column reproduces the harness: 0.962 and 0.520 there.) So under recipe v4 the non-private expert has barely memorised the random canaries at all: with a frozen router that gives them part or none of the expert during training, they contribute little to the LoRA update. That is a side effect of the router acting as an in-distribution filter. It is not a privacy guarantee and must not be reported as one: it says nothing about records that look like the owner's data.
- **The in-format record canaries reach the expert but have never had headroom**: their audit AUC is 0.50–0.52 at ε = ∞ under every recipe, trained router included.
- **What still carries signal under recipe v4 is exposure of the repeated secrets**, which pass the gate. At ×100 it is 4.2 / 3.3 bits at ε = ∞, 2.6 / 2.7 at ε = 8 and 1.6 / 1.6 at ε = 1, against never-inserted references of 1.1–1.7. That is a monotone trend in ε and the only empirical leakage evidence we have for the new recipe; with 10 secrets per repeat level and one seed it is thin.
- **For Track 2 (their lane; proposal only):** an audit with headroom under recipe v4 needs canaries that both look like the owner's notes (so the router passes them) and are memorable (so the non-private model shows a clear signal), for example real-format notes with a random high-entropy field, in audit numbers (hundreds, half inserted) rather than the 10 per level of the exposure set.

### Recipe v4 at ε = 4, and the full recipe-v4 grid on the two-hospital data (dev model, one seed)

Job `flexdp-t2-dp-v4-e4-1125` at commit 9f7070e (`scripts/sm/jobs/t2_dp_dev_v4_e4.sh`), completed, exit 0, 3.24 GPU-h (A10G). Raw results in `results/sm/flexdp-t2-dp-v4-e4-1125/`. Mechanisms (δ = 1e-5, record-level, C = 1): DP init σ 1.081, ε 4.0; DP-SGD on the LoRA, resp σ 0.765, q 0.0122, 818 steps, ε 3.993; gen σ 0.745, q 0.0107, 939 steps, ε 3.996. Total 4.0 per owner. Release calibration kept q = 0.99 everywhere, tolerance met.

| recipe v4, two-hospital data, dev model (base public 24.651, PubMed 22.178) | ε = ∞ | ε = 8 | ε = 4 | ε = 1 |
|---|---|---|---|---|
| standalone resp / gen, own text | 1.531 / 1.621 | 1.503 / 1.479 | 1.552 / 1.561 | 2.132 / 2.055 |
| standalone public cost, resp / gen | +0.04% / +0.06% | +1.2% / +1.5% | +1.3% / +1.4% | +0.8% / +1.1% |
| merged public cost | +0.08% | +1.8% | +1.6% | +1.1% |
| merged resp / gen | 1.892 / 3.581 | 1.787 / 3.273 | 1.816 / 3.225 | 2.324 / 3.501 |
| merge gaps resp / gen | 0.36 / 1.96 | 0.28 / 1.79 | 0.26 / 1.66 | 0.19 / 1.45 |
| standalone top-1 share of the own expert on own text | 0.71 / 0.70 | 0.92 / 0.92 | 0.91 / 0.91 | 0.81 / 0.83 |
| PubMed cost, standalone resp / gen and merge | +18% / +24% / +27% | +110% / +138% / +129% | +87% / +116% / +105% | +59% / +72% / +66% |
| diagnosis accuracy standalone, resp / gen | 0.946 / 0.886 | 0.878 / 0.902 | 0.784 / 0.838 | 0.474 / 0.500 |
| diagnosis accuracy in the merge, resp / gen | 0.914 / 0.300 | 0.822 / 0.228 | 0.720 / 0.196 | 0.478 / 0.210 |
| exposure ×100, bits, resp / gen (never-inserted reference) | 4.2 / 3.3 (1.1 / 1.4) | 2.6 / 2.7 (1.7 / 1.7) | 2.3 / 2.2 (1.5 / 1.7) | 1.6 / 1.6 (1.5 / 1.4) |
| release quantile chosen | 0.999 | 0.99 | 0.99 | 0.99 |

(The ε = ∞ column has a tighter gate, q = 0.999, which lowers its public and PubMed cost and its own-text routing share; see the comparator subsection above. The old recipe for comparison: own text 2.9 / 2.7, 3.7 / 3.0, 5.9 / 4.4 and merged public cost +39%, +44%, +47% at ε = 8, 4, 1.)

- **Utility is flat from ε = 8 to ε = 4** (own text 1.50 / 1.48 → 1.55 / 1.56, diagnosis accuracy 0.88 / 0.90 → 0.78 / 0.84) **and drops at ε = 1** (2.13 / 2.05, 0.47 / 0.50). Public cost is 1–2% at every ε.
- **Exposure of the ×100 secrets falls monotonically with ε** (4.2 / 3.3 → 2.6 / 2.7 → 2.3 / 2.2 → 1.6 / 1.6 bits) and reaches the never-inserted reference at ε = 1. This is the one empirical leakage measurement with headroom under recipe v4 (the random-canary audit has none, see above): 10 secrets per level, one seed.
- **The audit rows at ε = 4** are at chance like every other recipe-v4 row (lower bounds ≤ 0.07, AUC 0.47–0.52, MIA 0.50–0.51) and carry no information for the reason given above.
- **The gen expert loses its content in the merge at every ε, the non-private one included** (diagnosis accuracy 0.20–0.30 against 0.50–0.90 standalone): hospital against hospital, not DP.

### 1B model (OLMo-2-0425-1B), two-hospital data: recipe v4 at ε = 8 works; the trained non-private router does not survive calibration

Job `flexdp-t2-1b-v4-1125` at commit 7311aa4 (`configs/t2_1b_v3_inf.yaml`, `configs/t2_dp_1b_v4.yaml`, `scripts/sm/jobs/t2_1b_v4.sh`), completed, exit 0, 6.07 GPU-h (L40S; expert training 1.37 + 1.58 non-private, 1.25 + 1.51 under DP). Raw results in `results/sm/flexdp-t2-1b-v4-1125/`. Two parts, same splits as on the dev model: (a) ε = ∞ with the trained router (recipe v3 splits, 10 epochs, per-release and merge calibration), (b) recipe v4 at ε = 8 (whitened frozen router from the DP init, κ = 2, q = 0.99, shrink 0.05; the dev-model settings carried over unchanged, nothing tuned at 1B). Utility and routing only: Track 2's harness was not run at 1B, so there is no leakage measurement here.

Mechanisms for (b) (δ = 1e-5, record-level, C = 1): DP init σ 0.600, ε 8.0; DP-SGD on the LoRA, resp σ 0.6046, q 0.0122, 818 steps, ε 7.998; gen σ 0.592, q 0.0107, 939 steps, ε 7.998. Total 8.0 per owner.

| 1B model (base public 19.221, resp 20.946, gen 23.853, PubMed 12.985) | ε = ∞, trained router | recipe v4, ε = 8 | dev model, recipe v4, ε = 8 |
|---|---|---|---|
| standalone resp / gen, own text | 3.586 / 3.903 | **1.422 / 1.391** | 1.503 / 1.479 |
| standalone public cost, resp / gen | +1.6% / +1.9% | +0.6% / +1.0% | +1.2% / +1.5% |
| release calibration (public ppl as trained or built → calibrated, q chosen; base 19.002) | 35.03 / 48.94 → 19.24 / 19.30, q = 0.999 | 19.60 / 19.73 → 19.23 / 19.29, q = 0.99 | 25.14 / 25.04 → 24.91 / 24.86 (base 24.406) |
| standalone top-1 share of the own expert on own text | 0.16 / 0.21 | 0.91 / 0.90 | 0.92 / 0.92 |
| merged public cost | +3.6% | +1.1% | +1.8% |
| merged resp / gen (merge gaps) | 4.600 / 3.250 (1.01 / −0.65) | 1.740 / 3.388 (0.32 / 2.00) | 1.787 / 3.273 (0.28 / 1.79) |
| merged top-1 share of the right expert on resp / gen text | 0.04 / 0.20 | 0.61 / 0.64 | 0.59 / 0.58 |
| PubMed cost, standalone resp / gen and merge | +3% / +7% / +10% | +51% / +89% / +75% | +110% / +138% / +129% |

- **Recipe v4 carries over to the 1B model with the dev-model settings.** At ε = 8 the experts reach 1.42 / 1.39 on their own text (base 20.9 / 23.9) for a public cost of +0.6% / +1.0% standalone and +1.1% merged; the tolerance is met at q = 0.99; the own expert takes 0.91 / 0.90 of its own text.
- **The trained non-private router fails at 1B after calibration.** As trained it sends public text to the expert (public ppl 35 / 49 against 19.0); the public-quantile calibration repairs that at q = 0.999 but closes the gate on the owner's own text too (top-1 share 0.16 / 0.21), so the standalone model only reaches 3.6 / 3.9 and the merge 4.6 / 3.3. On the dev model the same recipe kept 0.60 / 0.56 of own text and reached 1.44 / 1.35. So at 1B the trained router's rows do not separate owner from public text well enough for one bias to do both jobs, even without DP. (The 1B Gate 1 runs of 2026-11-09/10 on the stand-in data used a learned bias from 0 or a fixed bias of −2 and no public-quantile calibration; they already carried a routing caveat stronger than on the dev model.)
- **Consequence for the comparison: at 1B the DP run of recipe v4 is better than the non-private baseline we have**, which is a statement about the router, not about DP. A recipe-v4 ε = ∞ run at 1B is the missing comparator for the cost of DP on the LoRA at this scale; it has not been run.
- **The merge is lopsided as on the dev model** (gaps 0.32 / 2.00): hospital against hospital.
- **Related public text is hurt less than on the dev model but still clearly** (PubMed +51% / +89% standalone); the PubMed-aware variant has not been run at either scale.
- Cost for planning: one DP expert at 1B on this data is ≈ 1.3–1.5 GPU-h (L40S, 10 epochs' worth of Poisson steps), about the same as a non-private one.

### Track 3's accounting document against recipe v4 (read 2026-11-25; their lane, items for the team)

Track 3 added `accounting_budget.md` and `threat_model.md` to the team repository on 2026-11-25. They describe recipe v3 (router rows and bias inside DP-SGD, DP router tuning) and match what Track 1 ran: the z_init, σ and ε values in their ledger are the ones in our `meta.json` files. Differences to settle now that recipe v4 exists:

1. **What DP-SGD covers.** Their M_sgd clips "LoRA A and B, r_i, b_i", and threat-model requirement 1 says every parameter that depends on D_i is in the DP-SGD group. Under recipe v4 the router row and bias are not trained: they are a function of M_init's output and public text only, so they depend on D_i only through an accounted mechanism. The requirement holds in substance, but the document's wording and table need a recipe-v4 row (M_sgd: LoRA only; whitening and standardisation: post-processing, cost 0, like M_cal).
2. **M_tune is not used by recipe v4.** The tuning split (≈ 1,900–2,300 records per owner) is then read by nothing. Returning it to the training split changes N, q and σ slightly and needs Track 3's agreement, since the split rule is part of the accounting.
3. **"A larger init budget would not improve routing"** (their z_init section, from our recipe-v3 router gaps) does not carry over. Whitening multiplies the noisy mean difference by an inverse covariance, which amplifies noise along low-variance directions: at ε = 1 (z = 3.73) the first four layers have a negative mean owner gap and the own expert's share of own text falls from 0.92 to 0.81. Under recipe v4 the size of the init split (m = 1,000) and the shrinkage are the levers at small ε.
4. **δ on data v3**: see the three-hospital subsection (our one run used 1e-5; their rule gives 1e-6; re-accounted ε ≈ 9.8).
5. **Public text.** Their threat model lists D_pub as C4 plus PubMed, so using PubMed in the whitening sample (the v4p variant) is inside the stated assumptions. It still removes PubMed as an independent test of related public text.
6. **Fields logged per run**: their list includes C_tune, σ_tune, ε_tune and the audited ε; under recipe v4 the tuning fields are absent, and the audited ε from the random canaries is uninformative (see the comparator subsection).

### PubMed-aware whitening at ε = 8 ("recipe v4p", two-hospital data, dev model): the router is better, the release calibration over-tightens it

Job `flexdp-t2-dp-v4p-e8-1126` at commit 3aa70b3 (`scripts/sm/jobs/t2_dp_dev_v4p_e8.sh`, `configs/t2_dp_dev_v4p.yaml`), completed, exit 0, 3.22 GPU-h (A10G), Track 2's harness at ade7b57. Raw results in `results/sm/flexdp-t2-dp-v4p-e8-1126/`. The only change from recipe v4 is the public sample behind the whitening (covariance, gap scale, bias quantile): 200 C4 + 200 PubMed docs instead of 400 C4 docs, never the PubMed evaluation slice. Mechanisms and ledger as in recipe v4 at ε = 8 (δ = 1e-5, DP init σ 0.600; DP-SGD on the LoRA, resp σ 0.6046, 818 steps, ε 7.998; gen σ 0.592, 939 steps, ε 7.998). One seed. (The first launch, `flexdp-t2-dp-v4p-e8-1125`, was stopped after 20 minutes with no results.)

| ε = 8, 500 held-out docs per domain (base public 24.651, PubMed 22.178), resp / gen | recipe v4 (C4 only) | recipe v4p (C4 + PubMed) |
|---|---|---|
| release quantile chosen by the calibration | 0.99 | 0.999 |
| standalone own text | 1.503 / 1.479 | 1.691 / 1.784 |
| standalone public (C4) cost | +1.2% / +1.5% | +0.15% / +0.30% |
| PubMed cost, standalone and merge | +110% / +138% / +129% | +1.6% / +2.1% / +2.5% |
| standalone top-1 share of the own expert on own text | 0.92 / 0.92 | 0.75 / 0.75 |
| merged public cost | +1.8% | +0.35% |
| merged resp / gen (gaps) | 1.787 / 3.273 (0.28 / 1.79) | 2.172 / 3.084 (0.48 / 1.30) |
| merged top-1 share on own text | | 0.44 / 0.56 |
| diagnosis accuracy standalone | 0.878 / 0.902 | 0.670 / 0.744 |
| diagnosis accuracy in the merge | 0.822 / 0.228 | 0.582 / 0.280 |
| exposure ×100, bits (never-inserted reference) | 2.6 / 2.7 (1.7 / 1.7) | 2.0 / 1.5 (1.6 / 1.2) |

Audit and MIA rows are at chance as in every recipe-v4 row (lower bounds ≤ 0.06, AUC 0.46–0.52, MIA 0.49–0.51) and carry no information (no audit headroom under the frozen router, see the comparator subsection).

- **The PubMed leak is gone**: +110–138% → about +2%, and C4 cost falls as well. Read alone, the table says this costs 12–21% of own-text perplexity and 16–21 points of diagnosis accuracy.
- **That reading is confounded**: the two columns were released at different gate tightness (q = 0.99 against 0.999), because of the release calibration, not because of the router direction. Separated on CPU below.

Same tightness, and the gate the expert was trained under (`scripts/release_gate_diag.py`, CPU, exploratory, first 50 docs per file, output `results/release_gate_diag_t2_v4p_e8.json`; base C4 24.405, PubMed 25.241 on these docs; the 50-doc samples are harder than the 500-doc evaluation, compare within the table only). Perplexity (mean gate weight of the expert), resp / gen:

| standalone release | own text | C4 | PubMed |
|---|---|---|---|
| v4 as released (q = 0.99 on C4) | 1.56 (0.90) / 1.58 (0.87) | 24.57 / 24.52 | 54.3 (0.38) / 62.1 (0.46) |
| v4 recalibrated to q = 0.999 | 2.48 (0.68) / 4.09 (0.59) | 24.41 / 24.41 | 30.8 (0.09) / 31.4 (0.10) |
| v4p with the bias as built (q = 0.99 on the C4 + PubMed mix; what the LoRA was trained under) | 1.47 (0.88) / 1.53 (0.82) | 24.69 / 24.72 | 27.4 (0.05) / 28.5 (0.05) |
| v4p as released (q = 0.999 on C4) | 1.94 (0.73) / 2.35 (0.64) | 24.44 / 24.46 | 26.0 (0.01) / 26.2 (0.01) |

- **The PubMed-aware direction is better at any tightness.** As built it matches or beats recipe v4 on own text (1.47 / 1.53 against 1.56 / 1.58) with PubMed at +8% / +13% instead of +115% / +146% and about the same C4 cost (+1.2% / +1.3% against +0.7% / +0.5%). At q = 0.999 recipe v4's own-text perplexity is 2.48 / 4.09 where v4p's is 1.94 / 2.35, and v4 still leaks PubMed (+22% / +24% against +3% / +4%). This confirms the gate-level prediction of `scripts/router_gap_diag.py`.
- **The own-text loss of the released v4p experts comes from the release calibration**, in two ways (`bias_calibration` in the release meta):
  1. *The first grid point loosens the gate.* The calibration takes its quantile on C4 only; the build takes q = 0.99 on the C4 + PubMed mix, which is tighter on C4 than C4's own 0.99 quantile. So "q = 0.99" at release has mean bias −4.46 against −5.02 as built, and public perplexity +14.1%. Recipe v4's "tighten only" property rested on the two samples being the same; it is not enforced in `flexdp/merge/calibrate.py`. Here the loosened gate failed the tolerance, so nothing wrong was released, but the property should be enforced (per-layer minimum with the trained bias).
  2. *The grid is coarse.* The bias as built costs +4.3% public perplexity on the calibration validation docs, over the 3% tolerance (recipe v4 as built: +3.0%, also just over). The next grid point, 0.999, has mean bias −8.14 and costs +0.6%: three logits tighter than as built, far inside the tolerance, and the expert was never trained under that gate.
- **Finer calibration grid (CPU what-if on the released experts, post-processing with public data, no privacy cost; `results/release_gate_diag_t2_v4p_e8_fine.json`).** `scripts/calibrate_release.py` with `q_grid=[0.995, 0.997, 0.998, 0.999]`, same 3% public tolerance: both owners stop at the first point, q = 0.995 (public cost on the calibration validation docs +2.4% / +2.5%; mean bias −5.41 / −5.34 against −5.02 / −5.19 as built and −8.14 / −7.94 as released). On the same 50 docs as the table above: own text 1.49 (0.86) / 1.53 (0.80), C4 24.63 / 24.75 (+0.9% / +1.4%), PubMed 27.1 (0.04) / 28.5 (0.05) (+7% / +13%). So **at the loosest gate on this grid that meets the public tolerance, v4p is at least as good as recipe v4 on own text (1.49 / 1.53 against 1.56 / 1.58) at the same public cost, with the PubMed cost at +7–13% instead of +115–146%.** The tighter release (q = 0.999) buys PubMed +3–4% for own text 1.94 / 2.35.
  - Caveats: 50 docs, standalone only, CPU fp32; no merge, no harness and no 500-doc evaluation of this gate. The grid was made finer after the own-text numbers above had been seen; the rule that picks the gate (loosest q within the public tolerance) uses public data only and was not changed, and the two findings that motivate the finer grid (the jump from −5 to −8 in mean bias between neighbouring grid points, +4.3% → +0.6% public cost) are public quantities. For the report, the grid should be fixed once, for all runs, before any further evaluation.
  - "Tighten only" is still not enforced: at q = 0.995 the gen expert's bias is looser than as built in 12 of 30 layers (by at most 0.29 logits; resp: none).
- **"Tighten only" is now enforced (2026-11-26, `flexdp/merge/calibrate.py`, option `release.calibrate_bias.tighten_only`).** Per layer the calibrated bias is min(trained bias, public-quantile bias); the reference is `router_trained.safetensors` when the release has one, so a re-calibration still refers to the bias the LoRA was trained under. `calibrate_merge` takes the same option against the biases of the releases it is given (owners that arrive tighter stay tighter, so the result is then not at one common q; meta counts the kept layers). Default off, so recipe v3 (trained router, where the calibration replaces the trained bias) behaves as before; switched on in the recipe-v4 configs (`t2_dp_dev_v4.yaml` and what inherits from it, `t2_dev_v4_inf.yaml`, `t2_dp_1b_v4.yaml`, `dp_dev_whiten.yaml`). Two new tests in `tests/test_calibrate.py`; full suite 61 passed, 1 skipped, 1 xfailed.
  - *Earlier recipe-v4 releases, checked from their router files:* the dev-model DP releases at ε = 8, 4, 1 were looser than trained in 2–3 of 30 layers, by at most 0.07–0.21 logits (the calibration sample is 1,000 C4 docs, the build sample 400). The ε = ∞ and 1B releases and the released v4p experts: no layer. Too small to change a reported number; not re-run.
  - *v4p with the option (CPU, fp32, grid starting at 0.99; `results/release_gate_diag_t2_v4p_e8_tighten.json`):* all 30 layers stay at the trained bias for both owners (C4's 0.99 quantile is looser everywhere), and that gate meets the 3% tolerance: public cost +2.8% / +2.3% on the calibration validation docs. The release is then the gate as built: own text 1.47 / 1.53, PubMed +8% / +13% on the 50-doc sample (the "as built" row above).
  - **The same gate fails the tolerance on the GPU, because of bf16.** The job measured +4.3% / +4.2% for the bias as built, same docs, same bias. On 40 public docs on CPU the standalone resp model has perplexity 31.71 in fp32 and 32.27 with the model in bf16 under autocast (+1.8%), which accounts for the difference. The router rows are fp32 in both cases (checked), so this is the bf16 activations, not the stored router. At the tighter gates the two precisions agree (q = 0.999: 24.551 on GPU, 24.545 on CPU; recipe v4 at q = 0.99: 24.912 / 24.923). So with the current grid a GPU job would still release v4p at q = 0.999, and a CPU fp32 calibration would release it as built: **the calibration outcome for v4p depends on the precision it is run in.**
- **Open decisions (not taken here):** (1) one calibration grid for recipe v4 and v4p, fixed before further evaluation (with 0.995 in it, both precisions would probably release near the trained gate; not verified in bf16); (2) which precision the public tolerance refers to, and whether Track 2's harness scores in the same one; (3) a full evaluation of v4p at the chosen gate (merge, harness) is one harness-only GPU job on the existing releases, no retraining.
- **Merge:** the gen gap shrinks (1.79 → 1.30) and the resp gap grows (0.28 → 0.48); the gen expert still loses its content in the merge (diagnosis accuracy 0.28). The hospital-against-hospital confusion is unchanged by this variant, as expected.

## Interface change proposals (2026-11-22, additive)
- `meta.json` of a release may carry `bias_calibration` (method, q, tolerance, public ppl before/after, per-layer bias). `router.safetensors` keeps its keys; the bias values are the calibrated ones, and `router_trained.safetensors` (same keys) holds the bias as trained. Loaders that ignore unknown files and meta keys are unaffected.
- (2026-11-23) Merge-calibrated copies of releases (`<release>-mc_<tag>`): same keys in `router.safetensors` (bias set with one common quantile at merge time), the previous file kept as `router_pre_merge_cal.safetensors`, choice recorded in `meta.json["bias_calibration_merge"]`. Additive; loaders that ignore unknown files and meta keys are unaffected.
- (2026-11-25) Recipe v4 adds two `meta.json` keys, both additive: `router_init.whiten` (`shrink`, `q`, `kappa`, `n_public_docs`, and `extra_public` when the public sample for the covariance is more than `data.public`) and `train.train_router` (false when the router is frozen at its init). With a frozen router `dp.private_params` lists `router_init` and `lora` only. `router.safetensors` keeps its keys and shapes, so the Track 2 adapter and the merge code need no change. Runs submitted before commit 7311aa4 (the stand-in comparison, recipe v4 at ε = 8 and ε = 1) lack the two keys in their meta; their settings are in the configs at the recorded commit.
- 2026-11-26, additive: `meta.json["bias_calibration"]` gains `tighten_only` (bool) and, when it is on, `tighten_reference` and `n_layers_kept_at_reference`; `meta.json["bias_calibration_merge"]` gains `tighten_only` and `n_layers_kept_at_reference`. Config key `release.calibrate_bias.tighten_only` (default false). No existing key changes.

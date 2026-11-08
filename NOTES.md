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
- dev model: … GPU-h per run (pending GPU)
- 1B: … GPU-h per run (pending GPU)

## Gate results
- Gate 1 (dev): …
- Gate 1 (1B): …

## Interface change proposals
1. `public_routers/<slug>.safetensors`: add `layers.{l}.input_sqnorm` [1] (E_public‖x_ℓ‖², the public router-scale constant) and safetensors metadata `router_init_scale`. This is additive, and readers that ignore it are unaffected.
2. `meta.json`: add `gating.renorm`, `gating.bias_max`, `lora.full_ffn`, `mode` (moe|dense) and `data.standin`. All additive.

## AWS / infra log
- 2026-11-08 22:20 UTC: requested EC2 quota "Running On-Demand G and VT instances" 0 → 8 vCPU in us-east-1 (request id 7fe09b6b20fc4d868f20f587c0137ef8plVoP06r). The status went PENDING → CASE_OPENED (manual review). It is free.
- 2026-11-08 23:00 UTC: **switched to SageMaker Training Jobs** (Kai approved). Default quota is 1 instance per ml.g* type, with an account cap of 4 concurrent training instances.
  - Created S3 bucket `flexdp-track1-182102543876` (public access blocked, tagged) and IAM role `flexdp-track1-sagemaker` (inline policy: that bucket + DLC ECR pull + SageMaker log groups only).
  - Image: `pytorch-training:2.10.0-gpu-py313-cu130-ubuntu22.04-sagemaker-v2.5`. In-container: torch 2.10.0+cu130, transformers 5.22.2, opacus 1.6.0.
  - Tooling: `scripts/sm/submit.py` (preflight import check, hard MaxRuntime), `status.py`, `fetch.py`, `race.py`.
- 2026-11-08 23:15–23:40 UTC: every ml.g6e size in us-east-1 sat in "waiting for capacity" for 20+ minutes. Workaround: queue the same job on several GPU types and stop the losers (`race.py`). Pending jobs are not billed.
- 2026-11-08 23:45 UTC: requested SageMaker quota "Number of instances across all training jobs" (L-00C91CB5) 4 → 8 (request id 0ec738d167f74f5abdb9faa4d82de2d8X7icZelK). It is free.

## Compute log
- Cumulative Track 1 GPU-hours: 0

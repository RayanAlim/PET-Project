# 01: FlexOlmo Summary (Implementation-Relevant)

Source: Shi et al., *FlexOlmo: Open Language Models for Flexible Data Use*, arXiv:2507.07024v4 (`reference/flexolmo.pdf`).
Code: github.com/allenai/FlexOlmo. Model: hf.co/allenai/FlexOlmo-7x7B-1T.
Items marked **(verify)** should be checked against the official code before you rely on them.

## Architecture (§3.2)

- Standard MoE: each transformer block's FFN is replaced by a router plus n+1 FFN experts {M_pub, M_1, …, M_n}. Attention is shared.
- The MoE output is `y = Σ_{i ∈ TopK(r(x))} softmax(r(x))_i · M_i(x)`, where `r(x) = W_r x` and `W_r ∈ R^{(n+1)×h}`.
  - **(verify)** whether the softmax is taken over all experts before top-k (OLMoE-style, no renormalization) or over the selected top-k only. Make this configurable.
- Paper scale:
  - Public model: 7B dense, OLMo-2 architecture, 32 layers, h=4096.
  - Final merged model: 37B total parameters, 20B active, top-4 of 8 experts.

## Training experts to coordinate (§3.3.1)

- For owner i, build a **two-expert MoE**, with both experts initialized from M_pub's FFN.
- **Freeze** the M_pub expert and all shared, non-FFN parameters (attention, embeddings, norms).
- Train **only** M_i's FFN and the router row r_i on D_i.
- Rationale: the frozen anchor keeps independently trained experts compatible. The ablation without coordination drops the average from 46.7 to 38.8 (Table 1).
- In the paper, experts are full FFN copies. **We use LoRA deltas on the FFN instead** (professor's compute suggestion). This deviation is tested by a LoRA vs. full-FFN parity check.

## Domain-informed router (§3.3.2, App. A.2)

- W_r is decomposed into rows: `[r_pub; r_1; …; r_n]`, where `r_i` is learned only from D_i.
- **Init:** `r_i = mean_{d ∈ S_i} E(d)`, with S_i ⊂ D_i and E an off-the-shelf embedder. The paper uses GritLM-7B (4096-d, matching OLMo-7B's hidden size) on **1,000 sampled docs** per source.
  - **(verify)** whether one vector is reused across all layers or each layer has its own. Per-layer vectors are the natural choice for a per-layer router; check the code.
- During coordinated training, the pair `[r_pub, r_i]` is used. **`r_pub` is frozen** for all experts (a shared coordinate system; App. D.2), and `r_i` is fine-tuned with M_i.
- Merge: stack the rows. Adding or removing an expert means adding or removing its row.
- Init ablation (Table 3): GRIT init averages 46.7 vs. 43.5 for public-model hidden-state init. Random init plus no bias gives 44.4, because learned embeddings end up too similar to each other.
- **At our scale:** GRIT is 4096-d and our hidden size will differ. The default is mean-pooled public-model hidden states at each MoE layer (the paper's "Public" init), or a dimension-matched embedder.

## Negative bias (§3.3.2, App. D.2)

- A negative bias b_i is added to each non-public expert's logit: choose M_i when `r_i·x + b_i > r_pub·x`, otherwise default to M_pub.
- This tightens each binary decision boundary around D_i, which helps when experts later compete with each other (not just with the public expert).
- Removing the bias drops the average from 46.7 to 45.8 (Table 1).
- **(verify)** whether b_i is a fixed hyperparameter or a learned parameter initialized negative, and its value. Make it configurable.

## Optional router tuning on proxy data (§3.3.3, App. A.2)

- Each owner selects a proxy set D̂_i ⊆ D_pub with |D̂_i| ≪ 0.01·|D_i|, using a binary classifier (Snowflake arctic-embed-xs, 22M parameters, lr 3e-6, 250k + 250k balanced samples, >95% accuracy). The classifier distinguishes D_i from D_pub, and the top-scoring public docs are selected.
- After merging, all router rows are tuned on ∪ D̂_i ∪ D_pub (5B tokens in the paper).
- Gain: 46.7 → 47.8 (Table 1) and 51.3 → 52.4 (Table 2).
- **Privacy note:** the classifier reads D_i, so D̂_i is a data-dependent release. Track 3 decides whether we privatize it or drop router tuning.

## Training setup (§4.4)

- Public model: 1T tokens. Each expert: 50B tokens of continued pretraining on owner data. Router tuning: 5B tokens.
- Pretraining optimizer: AdamW (β 0.9/0.95), lr 9e-4, cosine schedule. These are pretraining settings, not prescriptions for our LoRA experts.

## Data: FlexMix (§4.1)

- Public Mix: DCLM-Baseline minus news and creative writing.
- Closed sets: News, Creative Writing, Code (StarCoder), Academic (peS2o via olmOCR), Educational Text, Math (Dolmino Math + FineMath4+), and Reddit.
- Small-scale ablations used Public + Math + Educational + Code.

## Data extraction analysis (§5.3), useful for our baseline

- Protocol:
  - Sample 10,000 math docs and take a 32-token prefix from each.
  - Generate 256 tokens with top-k=50, top-p=0.95, T=1.0, 10 samples per prefix.
  - Count a doc as extracted if any sample reaches normalized Levenshtein similarity ≥ 0.9.
  - Sanity check: an overfit model (100 epochs) gives a 60% extraction rate.
- Results:
  - Public model with no math: 0.1%. This is the false-positive floor from deterministic continuations.
  - Dense math expert: 1.6%. The math expert was trained 3 epochs, so this is an upper bound.
  - FlexOlmo with the math expert: 0.7%. Routing dilutes leakage, empirically but not formally.
- The authors recommend DP training for sensitive data, and note that DP is "orthogonal" to the architecture. Our project tests whether that claim holds.

## Other useful results

- Routing patterns (Fig. 2): domain inputs activate their domain expert. The public expert is activated frequently. Expert combinations differ across layers.
- Active experts (Fig. 3): MMLU improves up to 4 active experts, then plateaus.
- Opt-out (Fig. 4): removing the news expert hurts NewsG and barely affects other tasks.

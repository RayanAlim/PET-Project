# 07 — Open Decisions

Defaults are what to use if not yet decided; log the decision in NOTES.md once made.

| # | Decision | Default | Who decides | Blocks |
|---|---|---|---|---|
| 1 | Base models (dev / main) | Same-family pair with SwiGLU MLP (e.g., SmolLM2 135M → 1.7B), or dev small + OLMo-2 1B main | User (agent proposes after checking availability/throughput) | Phase A |
| 2 | Owner domains | Math + Python code (paper comparability); optional 3rd domain later. Caveat: off-the-shelf bases saw math/code in pretraining → smaller utility gains; canary-based leakage unaffected | Team | Data |
| 3 | Top-k / softmax semantics | Configurable; match official FlexOlmo code once verified | Agent verifies | Gate 1 |
| 4 | Bias b_i fixed vs learned, value | Configurable; match official code | Agent verifies | Gate 1 |
| 5 | Router init method at our scale | Mean-pooled public-model MLP-input hidden states per layer | Agent (report) | Phase B |
| 6 | LoRA rank / targets | r=32, α=64, gate/up/down | Agent (tune on dev, non-private) | Phase C |
| 7 | seq_len | 1024 (512 dev) | Team with Track 2 | Data |
| 8 | Tokens per owner | 50–200M (fixed across ε) | Team | Grid |
| 9 | δ | ≤ 1/(10·N_docs), ≤ 1e-6 | Track 3 | DP |
| 10 | Keep optional router tuning (R4)? | Drop unless Track 3 builds DP proxy classifier | Track 3 | R4 |
| 11 | Budget split for R3 (init vs DP-SGD) | ~5% init / 95% DP-SGD | Track 3 | R3 |
| 12 | Compute approval thresholds | Ask before >20 GPU-h single job or crossing 125 GPU-h cumulative | User | — |
| 13 | Dataset shard tokenization (pre-tokenized vs text) | Per-base-model pre-tokenized shards | Track 2 | Data |

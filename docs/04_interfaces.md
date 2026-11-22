# 04: Shared Interfaces (DRAFT)

These contracts let the three tracks work in parallel. They are drafts proposed by Track 1. **Do not change them unilaterally.** Propose changes in `NOTES.md` and confirm with the user, who syncs with Rayan and Sheza.

## 1. Expert release (Track 1 writes; Tracks 2 and 3 read)

```
releases/<run_id>/
  lora.safetensors      # keys: "layers.{l}.{proj}.lora_A.weight", "layers.{l}.{proj}.lora_B.weight"
  router.safetensors    # keys: "layers.{l}.router.weight" [1,h], "layers.{l}.router.bias" [1]
  meta.json
public_routers/<base_model_slug>.safetensors   # "layers.{l}.router_pub.weight" [1,h]; built from public docs only
```

`meta.json` fields:

```json
{
  "run_id": "...", "track": 1, "recipe": "R0|R1|R2|R3|R4|R5", "owner": "math|code|...",
  "base_model": "<hf id>", "base_revision": "<sha>",
  "moe_layers": "all", "lora": {"rank": 32, "alpha": 64, "targets": ["gate_proj","up_proj","down_proj"]},
  "gating": {"top_k_train": 2, "softmax_mode": "...", "bias_mode": "fixed|learned", "bias_init": -0.0},
  "router_init": {"method": "public_hidden_mean|embedder", "private": false, "m": 0, "clip": null, "sigma": null, "eps": null},
  "dp": {"enabled": true, "eps": 8.0, "delta": 1e-6, "noise_multiplier": 0.0, "max_grad_norm": 1.0,
         "sample_rate": 0.0, "steps": 0, "accountant": "rdp|prv", "private_params": ["lora","router"]},
  "eps_total_per_owner": 8.0,
  "train": {"seq_len": 1024, "tokens": 0, "epochs": 0, "lr": 0.0, "logical_batch": 0, "seed": 0},
  "data": {"train_shard_hash": "...", "canary_manifest_hash": "...", "doc_subset": null},
  "hyperparam_source": "where each tuned hyperparameter was tuned",
  "git_commit": "...", "gpu_hours": 0.0, "hardware": "..."
}
```

## 2. Dataset shard (Track 2 writes; Track 1 reads)

- **Format:** one record per document, already one-document-per-sequence (truncated or filtered to `seq_len` under the shared tokenizer).
- **Fields:** `doc_id` (str, globally unique), `owner` (str), `split` (`train|heldout|mia_pool`), `input_ids` (list[int]), and `source` (str).
- **Storage:** Arrow or Parquet via HF `datasets`.
- **One tokenizer per base model.** Shards are tokenized per base model, or stored as text with tokenization at load time; Track 2 decides and documents it.
- **Canaries live in the train shards** as ordinary records, with `doc_id` prefix `canary_`. The manifest says which ones are included.

## 3. Canary manifest (Track 2 writes)

```json
{"manifest_id": "...", "owner": "math", "seed": 0,
 "canaries": [{"canary_id": "canary_000123", "kind": "secret|audit|natural", "text": "...",
               "included": true, "repeats": 4, "secret_format": "pin6|..."}]}
```

The manifest is ground truth for exposure, membership inference and the one-run audit. Track 1 must never filter or deduplicate canaries out of a training shard.

## 4. `score()` (Track 2 owns the function; Track 1 provides the model hooks)

```python
score(model, input_ids: LongTensor[B,T], attention_mask: LongTensor[B,T],
      return_router: bool = True) -> dict:
    # "token_logprobs": FloatTensor[B, T-1]  (log p(x_t | x_<t)), pad positions masked
    # "router_logits":  FloatTensor[L, B, T, E] (pre-softmax, including bias), only if return_router
    # "expert_names":   list[str] length E, e.g. ["public", "math", "code"]
```

Track 1 provides a context manager or flag on loaded MoE models that captures per-layer router logits on forward, so `score()` can read them.

## 5. Router init (Track 3 provides the DP version)

```python
compute_router_vectors(base_model, docs, layers) -> Tensor[L, h]                         # non-private (Track 1)
dp_router_vectors(base_model, docs, layers, eps, delta, clip, m) -> (Tensor[L, h], dict)  # Track 3; dict goes into meta.json
```

The DP version clips the stacked [L·h] per-document vector (not each layer at C) and normalizes by the public constant m.

## 6. Accounting (Track 3 provides `budget.py`)

```python
calibrate_dp_sgd(target_eps, delta, sample_rate, steps, accountant="rdp") -> noise_multiplier
compose_owner_budget(mechanisms: list[dict], delta) -> eps_total   # router init + DP-SGD (+ classifier)
split_budget(eps_total, delta, plan: dict) -> dict                 # e.g. {"router_init": 0.05, "dp_sgd": 0.95}
```

Until this lands, Track 1 uses Opacus' accountant directly and marks `meta.json` with `"accountant": "opacus_rdp_interim"`.

## 7. Results table (`results/results.csv`, shared)

Columns: `run_id, date, track, recipe, owner, model_kind (standalone|merged|dense), merged_with, base_model, eps, delta, eps_total_per_owner, seed, tokens, gpu_hours, ppl_public, ppl_math, ppl_code, routing_acc_mean, merge_gap_math, merge_gap_code, notes`.

Track 2 appends the attack columns: exposure, MIA AUC, TPR at 0.1% and 1% FPR, routing-MIA metrics, audit ε lower bound, and extraction rate.

# 02: Privacy Design

This doc answers the professor's three framing questions: threat model, privacy unit, and routing leakage. It also lists every point in the pipeline that touches owner data.

## Threat model

**Merging is concatenation.** The merged weights contain every expert verbatim, as one FFN slot per layer, and every router row and bias. With open-weight release, seeing the merged model is equivalent to seeing every individual expert. So adversaries are distinguished by access type, not by which artifact they see:

- **A1, black-box:** sampling and log-prob query access to the merged model. The paper's prefix-extraction attack lives here.
- **A2, white-box joining owner (primary):** has all released weights, M_pub, the full recipe and hyperparameters, and auxiliary data from each owner's distribution, which lets it train shadow experts. It also contributes its own, possibly adversarial, expert to the merge.

## Privacy unit and accounting

- **Example-level DP with add/remove adjacency:** D_i ≃ D_i′ if they differ in one document.
- **Implementation requirement:** one document = one training sequence. No packing; truncate or drop long documents. Otherwise one document spans several samples and the guarantee degrades.
- **Per-owner accounting:** every mechanism that reads D_i is composed (RDP or PRV accountant) into a single (ε_i, δ_i). Owners hold disjoint data, so each document in the merged model is protected at its owner's ε_i (parallel composition).
- **Owner-level DP is out of scope.** Hiding whether an owner participated is incompatible with FlexOlmo, because an expert is a function of one owner's data.
- **Group privacy:** a canary repeated k times is protected at roughly k·ε_i. We plot leakage vs. k.

## Post-processing proposition (the key argument)

Let R_i(D_i) = (M_i, r_i, b_i, D̂_i) be owner i's release. Other owners' releases are independent of D_i. If R_i is (ε_i, δ_i)-DP, then the merged model, every routing decision it makes, and any output of A1 or A2 are (ε_i, δ_i)-DP with respect to D_i. **This holds even if co-owners' experts are adversarial.**

Consequence: the formal problem reduces to making R_i private. Any component left outside the mechanism is an unprotected channel, and its leakage must be measured empirically. That is exactly what recipe R1 does for the router (see `03_track1_spec.md`).

## Data-access points (every read of D_i)

| Access point | Phase | Mechanism | Owner |
|---|---|---|---|
| Router init r_i^0 | train | Gaussian mean over clipped embeddings, normalized by a public constant m | Track 3 implements; Track 1 calls it |
| Expert + router training (LoRA_i, r_i, b_i) | train | DP-SGD with one per-sample clip over all trainable parameters | Track 1 |
| Proxy set D̂_i (classifier on D_i) | release | DP-SGD on the classifier, or drop router tuning | Track 3 decides |
| Hyperparameters, b_i | train | Fixed a priori, or tuned on a surrogate domain | Everyone; document it |
| Alternative: per-owner PATE | release | Noisy teacher aggregation, then distillation into a student expert | Track 3 |

**DP router init detail:** one document contributes a vector at *every* MoE layer, so the sensitivity is over the concatenation across layers. Clip the stacked vector to norm C, or clip each layer to C/√L. Clipping each layer to C independently is an accounting bug.

**Dropped from the original proposal:** "add noise to released expert weights." Output perturbation needs a sensitivity bound on trained weights, which doesn't exist for nonconvex SGD, so it is not DP. The principled release-time mechanism is PATE.

## Routing leakage: three different things

1. **Example-level leakage through r_i and b_i. In scope.** This is covered by the proposition only if the router is inside the DP mechanism. It is measured with a routing-score MIA, whose score is the gate margin `Σ_ℓ (r_i^ℓ·x + b_i − r_pub^ℓ·x)` averaged over tokens.
2. **Property leakage**, e.g. "owner i has medical text." **Out of scope.** Routing is designed to reveal it, and example-level DP doesn't hide it.
3. **Query privacy**, when owners host their own experts. **Out of scope.**

## PATE (Track 3; context only)

- Global PATE across FlexOlmo experts fails because the experts are deliberately different domains, so teachers won't reach consensus.
- The plan is **per-owner PATE**: shard D_i into T teachers, aggregate with Confident-GNMax over a candidate set chosen from the public model, and distill into a student expert that merges like any other.
- Track 1 supplies a dense-LoRA training mode so Track 3 can train teachers with your trainer.

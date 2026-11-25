## Summary

We protect **individual records** (one clinical note) in each owner's dataset D_i. Each owner i publishes a release R_i (LoRA expert, router embedding, bias). Every component of R_i that depends on D_i is produced by an (ε_i, δ)-DP mechanism, and ε_i is the **total** budget across all of those mechanisms.

Merging is concatenation, so anyone holding the merged model also holds every expert verbatim. We therefore assume a **white-box attacker** who has every released weight, can query the model without limit, can force any routing, knows the training algorithm and its hyperparameters, and may control **all other owners**. Other owners' releases are independent of D_i, and merging, routing and generation are post-processing. So the whole system is (ε_i, δ)-DP with respect to D_i for every owner at once.

Routing is covered as well, because once the router embedding is privatized the routing decisions are post-processing. We do **not** hide that an owner took part, what domain its data covers, or what end users ask at inference time.

## Setting and parties

- **Data owners** O_1 … O_n. In our experiments the owners are hospitals whose clinical notes are built from DDXPlus (Track 2). Owner i holds a private dataset D_i, and each note is one record and one training sequence (no packing).
- **Public artifacts:** the base model M_pub, its router r_pub, the frozen embedder used for router init, and public text D_pub (C4/Wikipedia plus PubMed). We assume these are independent of every D_i, so owner data must be deduplicated against D_pub.
- **Training is local.** Owner i trains against the frozen public anchor and sees only D_i and public artifacts. No gradients or intermediate checkpoints leave the owner.
- **Merging is public.** Anyone can concatenate the releases into the MoE, so we need no trusted aggregator.

### What owner i releases, and how each part depends on D_i

| Component of R_i | Dependence on D_i | Mechanism that must cover it |
|---|---|---|
| LoRA expert (A_i, B_i) | trained on D_i | DP-SGD |
| Router embedding r_i | initialized as the mean embedding of an owner sample, then trained | DP router init and DP-SGD (r_i must be in the DP param group) |
| Expert/router bias b_i (if trainable) | trained on D_i | DP-SGD |
| Proxy set P_i for FlexOlmo's optional router tuning | chosen by a classifier trained on D_i | dropped (no router tuning) |
| Hyperparameters, checkpoint or early-stopping choice | leaks if tuned on D_i | non-private tuning on public or held-out data, fixed across ε |

## Privacy unit

**Neighbouring datasets:** D_i and D_i′ differ by adding or removing **one record** (one patient note).

- DDXPlus has one note per patient, so record-level and patient-level are the same in our data. In a real hospital a patient has many notes, and protecting the patient would need user-level DP (clip per patient, not per sequence). We flag this as a limitation.
- **"One budget per owner" is how we account, not owner-level DP.** ε_i is the total that record-level privacy costs across every mechanism that touches D_i: router init, DP-SGD and tuning. It does not hide whether hospital i took part or what its whole dataset looks like. Owner-level DP doesn't fit FlexOlmo, because the expert exists to reflect D_i and the router exists to point at its domain. FlexOlmo's opt-out (deleting expert i) removes an owner's influence exactly, and that, not DP, is its owner-level mechanism.
- Owners can choose different ε_i, and their guarantees are independent.
- **Canary repetitions:** a canary inserted k times counts as k records, so group privacy only protects it at roughly kε. Heavily repeated canaries can still be extracted at moderate ε without breaking the guarantee. The guarantee applies to the single-insertion audit canaries, and the one-run audit uses those.

## Adversary

### Who

The **joining attacker** is anyone who holds the merged model. That could be a new member, an existing honest-but-curious or malicious member, or the public if the model is released openly. Our guarantee also holds against **any coalition of the other n − 1 owners**.

### What they can access

Merging is concatenation, so the merged model contains every M_i, r_i and b_i verbatim, in slots anyone can identify. **"Sees only the merged model" is therefore the same as "sees every individual expert and router."** We assume a white-box attacker who has:

- every released weight (all experts, router embeddings and biases), plus M_pub and r_pub
- unlimited queries with full logits, per-layer router scores, and the ability to **force routing** (for example, send every token through expert i to isolate it)
- full knowledge of the training algorithm and hyperparameters: clip norm C, noise multiplier σ, sampling rate q, step count T, ε and δ
- samples from the same distribution (non-member DDXPlus patients), enough to train shadow experts for LiRA
- partial knowledge of a target record: demographics and symptoms, a known prefix, or the canary format (e.g. MRN pattern)
- if they are a member: their own D_j, and the option to train their own expert after seeing R_i

The attacker **does not** have D_i, owner i's training randomness, intermediate checkpoints or gradients, or access to owner i's infrastructure.

### Attacker tiers we evaluate empirically

The guarantee is stated against the strongest tier. The weaker tiers show how much each kind of access helps an attack in practice.

| Tier | Access | Attacks (Track 2 harness) |
|---|---|---|
| Black-box | tokens and logprobs from the merged model | canary exposure, loss MIA calibrated against M_pub, prefix extraction |
| Gray-box | + per-layer router scores | routing-score MIA |
| White-box | + expert isolation by forced routing, shadow experts | per-expert loss MIA, LiRA with shadow experts, one-run ε audit |

### Goals

- **G1 Membership inference:** was record x in D_i?
- **G2 Extraction:** recover verbatim notes or planted secrets (canaries, or the FlexOlmo paper's prefix-extraction attack).
- **G3 Attribute inference on a specific patient:** given part of a note, infer the diagnosis better than the population-level model would. DP bounds the part that is specific to that patient. Inference at the population level ("these symptoms usually mean X") is the model doing its job, not a privacy violation.
- **G4 Routing inference:** use router behaviour to achieve G1 or G3.

## Guarantee

**Claim.** Suppose the mechanism that produces R_i is (ε_i, δ)-DP with respect to D_i. Then for any adversary described above, everything they can observe is (ε_i, δ)-DP with respect to D_i: the merged model, all routing decisions, all outputs, and anything fine-tuned on top. This holds for every owner i at once.

**Why.**

1. For j ≠ i, R_j depends only on D_j and public artifacts, because owners train independently against the frozen anchor. A malicious owner who trains after seeing R_i produces R_j = g(R_i, D_j, randomness), which is post-processing of R_i.
2. Merging, routing and generation are post-processing.
3. So the attacker's joint view is post-processing of R_i together with data independent of D_i. No owner needs to trust a coordinator or any other owner.

### Conditions the guarantee depends on

Each of these should become a test or checklist item.

1. **Every parameter that depends on D_i is in the DP-SGD param group:** LoRA A and B, r_i, and b_i. Frozen parameters must be bit-identical before and after training (unit test).
2. **Router init uses a DP mechanism,** and the embedder is public and frozen.
3. **No step reads D_i without DP.** This covers early stopping on D_i's validation split, hyperparameter search on D_i, and any normalization that depends on the data. Each must be privatized, moved to public data, or counted in ε_i.
4. **Sampling matches the accountant.** Use Poisson sampling (Opacus DPDataLoader). Training on shuffled fixed-size batches while accounting as if Poisson overstates privacy.
5. **One record per sequence** (no packing), so per-sequence clipping is per-record clipping.
6. **Public data is independent of D_i** (deduplicated).
7. **Any joint step after merging** may only take DP outputs from each owner as input.

## Routing leakage

Routing can leak in three different ways, and only the first is covered by record-level DP.

**Record-level routing leakage (in scope, covered by the guarantee).** Routing is a function of r_i, b_i and public weights. Once r_i is DP at both init and training, routing decisions are post-processing and bounded by ε_i. Without a DP init, r_i is essentially the mean embedding of m owner records, each record shifts it by about 1/m, and that shift is measurable. The routing-score MIA is the test: it should show signal at ε = ∞ and fall to chance under the full recipe. It also catches mistakes, such as a data path we left out (for example, r_i missing from the DP param group).

**Distribution-level routing leakage (out of scope, disclosed).** Routing reveals what kind of data owner i has: its domain, disease mix and note style. For example, an observer can learn that one hospital's notes are mostly respiratory cases. Record-level DP doesn't hide this, and FlexOlmo needs it in order to work. If an owner's domain is itself sensitive (say, an HIV clinic), record-level DP does not help. That owner would need owner-level protection or would have to stay out.

**Query-side leakage (out of scope).** At inference, sending a user's query to expert i tells anyone who can see routing that the query looks like D_i. That concerns the privacy of end users' queries, which we leave out.

## Where privacy is enforced: training time vs release time

| Candidate | When | Formal guarantee? | Keeps modularity and opt-out? |
|---|---|---|---|
| DP-SGD on LoRA expert + router + bias | training | yes (RDP/PRV accountant) | yes |
| DP router init (noisy clipped sum) | training (init) | yes (Gaussian mechanism) | yes |
| DP proxy classifier for router tuning (dropped) | training | yes | yes |
| Noise added to released weights (dropped) | release | no: a non-convex network trained normally has no bounded sensitivity, so this is a heuristic | yes |

**Decision:** we drop "noise on released weights" because it gives no ε guarantee.

## Budget accounting

ε_i (total, at fixed δ) is composed from:

- **M_init:** a Gaussian mechanism on the clipped sum of the router-init sample's embeddings, divided by a public constant m (not the true count, which is data-dependent). If the init uses one vector per layer, clip the concatenation across layers so the L2 sensitivity is C rather than C·√L.
- **M_sgd:** DP-SGD (subsampled Gaussian) with sampling rate q, T steps and noise multiplier σ.
- **M_proxy:** none, since router tuning is dropped.
- **M_hp:** none under our hyperparameter policy. Records in a held-out tuning split are not covered by the guarantee, so public data is preferred.

Compose these in RDP (or PRV) and convert to (ε, δ) once. Set δ = 1e-5, which must stay below 1/|D_i| for every owner. ε grid: {∞, 8, 4, 1}.

**The router-init sample is disjoint from the training set.** We split it off with a rule that doesn't depend on the data (a hash of the patient ID). Parallel composition then makes the total ε_i = max(ε_init, ε_sgd), so router init costs no extra budget, and DP-SGD gives up only the m records set aside. Noise levels are in accounting_budget.md.

## Out of scope

- Hiding that an owner took part, or what domain its data covers (owner-level privacy).
- Privacy of end users' queries at inference time.
- Integrity attacks: experts that degrade quality, backdoors, poisoning. Poisoning to amplify membership leakage (as in "Truth Serum", Tramèr et al. 2022) can make empirical attacks stronger but cannot exceed the DP bound, because DP is worst-case over all datasets.
- A compromised owner, or side channels in training: owner i is trusted with D_i.
- Floating-point and implementation side channels in noise sampling.
- Patient-level (user-level) DP when a patient has several notes.

## Decisions

1. **Attacker:** the guarantee targets the white-box attacker described above.
2. **Router-init sample:** disjoint from the DP-SGD training data, split off by a hash of the patient ID.
3. **Router tuning:** FlexOlmo's optional router tuning is dropped for the main grid, so no DP proxy classifier is needed.
4. **Noise on released weights:** dropped as a candidate.
5. **Hyperparameters:** tuned once on non-private runs over public or held-out data, then kept fixed across ε.
6. **Privacy parameters:** δ = 1e-5 and ε grid {∞, 8, 4, 1}.

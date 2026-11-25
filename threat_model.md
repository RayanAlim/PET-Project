# Threat model and privacy guarantee

## Summary

We protect **individual records** (one clinical note) in each owner's dataset D_i. Each owner i publishes a release R_i: a LoRA expert, a router row and a bias. In recipe v3 the owners then also take part in DP router tuning. Every step that reads D_i is an (ε_i, δ)-DP mechanism, and ε_i is the **total** budget across all of them.

Each owner's data is split three ways by a rule that doesn't depend on the data: one part for router init, one for router tuning and one for DP-SGD. Because the parts are disjoint, ε_i is the **maximum** of the three mechanisms' costs, not their sum.

Merging is concatenation, so anyone holding the merged model also holds every expert verbatim. We therefore assume a **white-box attacker**. They have every released weight, can query the model without limit, can force any routing, and know the training algorithm and its hyperparameters. They may also control **all other owners**, including their side of router tuning.

Everything that reaches the attacker is either an output of owner i's DP mechanisms, data independent of D_i, or post-processing of the two. That covers the merged model, the tuned router, bias calibration, routing and generation. So the whole system is (ε_i, δ)-DP with respect to D_i for every owner at once.

We do **not** hide that an owner took part, what domain its data covers, or what end users ask at inference time.

## Setting and parties

- **Data owners** O_1 … O_n are hospitals whose clinical notes are built from DDXPlus (Track 2). Data release v2 has two owners (resp, gen) and v3 has three (resp, cardio, gen). Owner i holds a private dataset D_i. Each note is one record and one training sequence (no packing).
- **Public artifacts:** the base model M_pub, its router r_pub, the frozen embedder used for router init, and public text D_pub (C4 plus PubMed). We assume these are independent of every D_i, so owner data must be deduplicated against D_pub.
- **Expert training is local.** Owner i trains against the frozen public anchor and sees only D_i and public artifacts. No gradients or intermediate checkpoints leave the owner during this stage.
- **Router tuning is a joint protocol (optional stage, used in recipe v3).** After the merge, the owners take part in synchronous rounds. In each round every owner sends one clipped, noised router gradient computed on its own tuning split, and **each owner adds its own noise before sending**. A public batch adds a non-private gradient. All router rows take one Adam step on the mean. Whoever aggregates only ever sees noised contributions, so it doesn't need to be trusted. FlexOlmo's merge needs no such protocol; recipes that use it say so.
- **Merging and bias calibration are public.** Anyone can concatenate the releases into the MoE. The released biases are then set from public text and the released router rows alone, so neither step reads owner data.

### What each owner contributes, and how each part depends on D_i

| Component | Dependence on D_i | Mechanism that covers it |
|---|---|---|
| LoRA expert (A_i, B_i) | trained on D_i's training split | DP-SGD |
| Router row r_i, before tuning | initialized as a noisy mean embedding of the router-init split, then trained with the expert | DP router init and DP-SGD (r_i is in the DP param group) |
| All router rows, after tuning | each owner's noised gradients on its tuning split | DP router tuning (each owner's own noise and accounting) |
| Bias b_i as released | set from public text and the released rows | post-processing, cost 0 (the trained bias is replaced) |
| FlexOlmo's proxy set for router tuning | would be chosen by a classifier trained on D_i | not used: replaced by DP router tuning on the owner's own split |
| Hyperparameters, checkpoint or early-stopping choice | leaks if tuned on D_i | chosen without D_i and fixed across ε (see open caveats) |

## Privacy unit

**Neighbouring datasets:** D_i and D_i′ differ by adding or removing **one record** (one patient note).

- DDXPlus has one note per patient, so record-level and patient-level are the same in our data. In a real hospital a patient has many notes, and protecting the patient would need user-level DP (clip per patient, not per sequence). We flag this as a limitation.
- **"One budget per owner" is how we account, not owner-level DP.** ε_i is the total that record-level privacy costs across every mechanism that touches D_i: router init, DP-SGD and router tuning. It does not hide whether hospital i took part or what its whole dataset looks like. Owner-level DP doesn't fit FlexOlmo, because the expert exists to reflect D_i and the router exists to point at its domain.
- **Opt-out.** Without router tuning, deleting expert i removes owner i's influence exactly, and that, not DP, is FlexOlmo's owner-level mechanism. With router tuning, the other owners' tuned rows were shaped partly by owner i's gradients. Deleting expert i then leaves a residual influence. It is bounded by owner i's DP guarantee but no longer zero.
- Owners can choose different ε_i, and their guarantees are independent.
- **Repeated secrets:** a canary inserted k times counts as k records, so group privacy only protects it at roughly kε. The guarantee formally covers the single-insertion audit canaries, and the one-run audit uses those. The ×10 and ×100 canaries measure leakage beyond what the guarantee promises.

## Adversary

### Who

The **joining attacker** is anyone who holds the merged model. That could be a new member, an existing honest-but-curious or malicious member, or the public if the model is released openly. Our guarantee also holds against **any coalition of the other n − 1 owners**, including coalitions that deviate from the router-tuning protocol.

### What they can access

Merging is concatenation, so the merged model contains every expert, router row and bias verbatim, in slots anyone can identify. **"Sees only the merged model" is therefore the same as "sees every individual expert and router."** We assume a white-box attacker who has:

- every released weight (all experts, router rows before and after tuning, and biases), plus M_pub and r_pub
- every message of the router-tuning protocol: each owner's noised gradient in each round
- unlimited queries with full logits, per-layer router scores, and the ability to **force routing** (for example, send every token through expert i to isolate it)
- full knowledge of the training algorithm and hyperparameters: clip norms, noise multipliers, sampling rates, step counts, ε and δ
- samples from the same distribution (non-member DDXPlus patients), enough to train shadow experts for LiRA
- partial knowledge of a target record: demographics and symptoms, a known prefix, or the canary format (e.g. MRN pattern)
- if they are a member: their own D_j, the option to train their own expert after seeing R_i, and the option to choose their tuning gradients adaptively

The attacker **does not** have D_i, owner i's randomness (data sampling and noise), intermediate checkpoints, un-noised gradients, or access to owner i's infrastructure.

### Attacker tiers we evaluate empirically

The guarantee is stated against the strongest tier. The weaker tiers show how much each kind of access helps an attack in practice.

| Tier | Access | Attacks (Track 2 harness) |
|---|---|---|
| Black-box | tokens and logprobs from the merged model | canary exposure, loss MIA calibrated against M_pub, prefix extraction |
| Gray-box | + per-layer router scores | routing-score MIA |
| White-box | + expert isolation by forced routing, shadow experts | per-expert (standalone) loss MIA, LiRA with shadow experts, one-run ε audit |

Merging dilutes black-box leakage, because each expert gets only part of the gate weight on its own text. That dilution is not a defence: forced routing gives the white-box attacker the standalone expert back.

### Goals

- **G1 Membership inference:** was record x in D_i?
- **G2 Extraction:** recover verbatim notes or planted secrets (canaries, or the FlexOlmo paper's prefix-extraction attack).
- **G3 Attribute inference on a specific patient:** given part of a note, infer the diagnosis better than the population-level model would. DP bounds the part that is specific to that patient. Inference at the population level ("these symptoms usually mean X") is the model doing its job, not a privacy violation.
- **G4 Routing inference:** use router behaviour to achieve G1 or G3.

## Guarantee

**Claim.** Suppose each of owner i's mechanisms is DP with respect to the split of D_i it reads, and the costs combine to (ε_i, δ) under the composition rules in [accounting_budget.md](accounting_budget.md). Then for any adversary described above, everything they can observe is (ε_i, δ)-DP with respect to D_i. That includes the merged model, the tuning transcript, all routing decisions, all outputs, and anything fine-tuned on top. This holds for every owner i at once.

**Why.**

1. **Before tuning.** For j ≠ i, R_j depends only on D_j and public artifacts, because owners train independently against the frozen anchor. A malicious owner who trains after seeing R_i produces R_j = g(R_i, D_j, randomness), which is post-processing of R_i.
2. **During tuning.** In round t, owner i's message is a subsampled Gaussian mechanism on its tuning split. Its input is the current router state, which is public or the output of earlier DP steps. The other owners' messages depend on their own data and on the transcript so far, never on D_i directly, including when they deviate. This is adaptive composition: the transcript's cost to owner i is the composition of its own per-round mechanisms. The accountant handles that, because RDP and PRV composition both hold for adaptively chosen mechanisms. The tuned rows of every owner are post-processing of this transcript.
3. **After tuning.** Bias calibration, merging, routing and generation are post-processing of released rows, released experts and public text.
4. So the attacker's whole view is post-processing of owner i's DP outputs together with data independent of D_i. No owner needs to trust a coordinator or any other owner.

### Conditions the guarantee depends on

Each of these should be a test or checklist item.

1. **Every parameter that depends on D_i is in the DP-SGD param group:** LoRA A and B, r_i, and b_i. Frozen parameters must be bit-identical before and after training (unit test).
2. **Router init uses a DP mechanism.** The embedder is public and frozen, and the centring vector and clip norm come from public data.
3. **The three splits are disjoint, and one function defines them.** The trainer and the tuner must use the same membership rule. If they don't, a note can be read by two mechanisms while the ledger takes the max. Track 1 found and fixed exactly this bug before any DP run.
4. **No step reads D_i without DP.** This covers early stopping on a validation split, hyperparameter search, and any normalization that depends on the data. Each must be privatized, moved to public data, or counted in ε_i.
5. **Sampling matches the accountant.** Use Poisson sampling, in DP-SGD (Opacus DPDataLoader) and in every tuning round. Training on shuffled fixed-size batches while accounting as if Poisson overstates privacy.
6. **One record per sequence** (no packing), so per-sequence clipping is per-record clipping.
7. **Public data is independent of D_i** (deduplicated).
8. **Every joint step takes only DP outputs or public data from each owner.** Router tuning takes noised gradients; bias calibration takes released rows and public text.
9. **Each owner adds its own tuning noise** before its gradient leaves its infrastructure.

## Routing leakage

Routing can leak in three different ways, and only the first is covered by record-level DP.

**Record-level routing leakage (in scope, covered by the guarantee).** Routing is a function of the router rows, the biases and public weights. Once the rows are DP at init, training and tuning, routing decisions are post-processing and bounded by ε_i.

Without a DP init, r_i is essentially the mean embedding of m owner records. Each record shifts it by about 1/m, and that shift is measurable. The routing-score MIA is the test: it should show signal at ε = ∞ and fall to chance under the full recipe. It also catches mistakes, such as a data path we left out (for example, r_i missing from the DP param group).

**Distribution-level routing leakage (out of scope, disclosed).** Routing reveals what kind of data owner i has: its domain, disease mix and note style. For example, an observer can learn that one hospital's notes are mostly respiratory cases. Record-level DP doesn't hide this, and FlexOlmo needs it in order to work. If an owner's domain is itself sensitive (say, an HIV clinic), record-level DP does not help. That owner would need owner-level protection or would have to stay out.

**Query-side leakage (out of scope).** At inference, sending a user's query to expert i tells anyone who can see routing that the query looks like D_i. That concerns the privacy of end users' queries, which we leave out.

## Where privacy is enforced: training time vs release time

| Candidate | When | Formal guarantee? | Keeps modularity and opt-out? |
|---|---|---|---|
| DP-SGD on LoRA expert + router + bias | training | yes (PRV accountant, RDP cross-check) | yes |
| DP router init (noisy clipped sum) | training (init) | yes (Gaussian mechanism) | yes |
| DP router tuning on a held-out split | after merging, before release | yes (subsampled Gaussian per owner) | modularity yes; opt-out leaves a DP-bounded residual |
| Bias calibration on public text | release | nothing to protect: reads no owner data | yes |
| Noise added to released weights (dropped) | release | no: a non-convex network trained normally has no bounded sensitivity, so this is a heuristic | yes |

**Decision:** we drop "noise on released weights" because it gives no ε guarantee.

## Budget accounting

ε_i (total, at fixed δ) is assembled from:

- **M_init:** a Gaussian mechanism on the clipped sum of the router-init split's embeddings, divided by a public constant m. If the init uses one vector per layer, clip the concatenation across layers so the L2 sensitivity is C rather than C·√L.
- **M_sgd:** DP-SGD (subsampled Gaussian) on the training split, with sampling rate q, T steps and noise multiplier σ.
- **M_tune:** DP router tuning (subsampled Gaussian) on the tuning split, over its own rounds.
- **M_cal and M_hp:** cost 0. Bias calibration reads only public text and released rows, and hyperparameters are chosen without D_i.

The three splits are disjoint, so ε_i = max(ε_init, ε_sgd, ε_tune) and each mechanism can run at the full target. If two mechanisms ever read the same split, their costs compose in RDP or PRV first. The ε grid is {∞, 8, 4, 1}.

**δ must stay below 1/N for every owner.** δ = 1e-5 meets that on data v2 (about 21–24k training notes per owner). **It does not on data v3**, where owners have about 146–173k notes and 1/N is about 6–7 × 10⁻⁶. Any DP run on v3 should use δ = 1e-6.

Split sizes, noise levels and the ledger are in [accounting_budget.md](accounting_budget.md).

## Open caveats (must be stated in the report)

1. **Repeated secrets.** The ×10 and ×100 canaries span several records, so record-level ε covers them only through group privacy (about kε). Any result about them is empirical, not guaranteed.
2. **Members that DP-SGD never trained on.** The router-init and tuning splits are taken out of DP-SGD training, so about 13% of the ordinary notes Track 2's harness counts as members were read only by router init or tuning. They are still covered by the guarantee. But the record-level MIA on ordinary notes mixes "trained on" and "used for routing" members, which dilutes its signal. The harness should label members by the split that read them, or report MIA on the training split alone. The canary audit is unaffected, because canaries always stay in the training split.
3. **Hyperparameters chosen with owner data.** The 10-epoch regime was chosen on gen's non-private leakage, and merge-time calibration with one shared quantile was motivated by non-private evaluation on resp and gen. Under our policy, a claim that depends on those choices doesn't formally cover gen's records (or resp's, for the calibration design). The choice was among a handful of options, so the leak is tiny, but it isn't zero. Options are:
   - state the claim as conditional on these choices;
   - make such choices on a surrogate or on a different data release (for example, choose on v2 and run on v3);
   - pay a small extra ε for private selection.
4. **δ on data v3**, as above.

## Out of scope

- Hiding that an owner took part, or what domain its data covers (owner-level privacy).
- Privacy of end users' queries at inference time.
- Integrity attacks: experts that degrade quality, backdoors, poisoning. Poisoning to amplify membership leakage (as in "Truth Serum", Tramèr et al. 2022) can make empirical attacks stronger but cannot exceed the DP bound, because DP is worst-case over all datasets. A malicious owner can also degrade router tuning for everyone; that is an integrity problem, not a privacy one.
- A compromised owner, or side channels in training: owner i is trusted with D_i.
- Floating-point and implementation side channels in noise sampling.
- Patient-level (user-level) DP when a patient has several notes.

## Decisions

1. **Attacker:** the guarantee targets the white-box attacker described above, including other owners in the tuning protocol.
2. **Splits:** each owner's data is split by data-independent rules into router init (Track 2's file), router tuning (a hash of the record ID, ordinary notes only) and DP-SGD training (everything else, canaries included). One function defines all three.
3. **Router tuning:** FlexOlmo's proxy-set router tuning is replaced by DP router tuning on each owner's tuning split, run at the full target ε. It is optional; recipes that use it say so. *(Changed from the earlier decision to drop router tuning.)*
4. **Bias:** the released bias is set from public text after training or tuning (post-processing, cost 0).
5. **Noise on released weights:** dropped as a candidate.
6. **Hyperparameters:** chosen without the owners' training data and kept fixed across ε. Exceptions so far are listed in open caveat 3.
7. **Privacy parameters:** ε grid {∞, 8, 4, 1}. δ = 1e-5 on data v2 and δ = 1e-6 on data v3, so that δ < 1/N for every owner.

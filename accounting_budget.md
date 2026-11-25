# Privacy budget accounting

## Summary

Each owner gets one record-level privacy budget (ε_i, δ), with ε_i in {∞, 8, 4, 1}. Three mechanisms read an owner's data, and each reads its own disjoint split:

- DP router init reads the router-init split.
- DP router tuning reads the tuning split.
- DP-SGD reads the rest.

Because the splits are disjoint, ε_i = max(ε_init, ε_tune, ε_sgd), so **each mechanism runs at the full target ε**. Bias calibration reads only public text and released rows, and hyperparameters are chosen without the training data, so nothing else draws on the budget.

The accounting turns a target ε into three noise levels. z_init (router init) depends only on ε and δ, so it is tabled below. σ for DP-SGD and σ_tune for router tuning also depend on the batch size and step count, so they are calibrated for each run.

**δ must stay below 1/N for every owner.** We use δ = 1e-5 on data v2 (N about 21–24k) and δ = 1e-6 on data v3 (N about 146–173k, where 1/N is about 6–7 × 10⁻⁶).

## What draws on each owner's budget

| Mechanism | Data it reads | What is clipped | Noise | Accounting |
|---|---|---|---|---|
| M_init: router init | router-init split, m records (Track 2's `router_init` file, 1,000 per owner) | each record's per-layer embedding, centred on the public mean and concatenated across layers, to L2 norm C_init (C_init = a quantile of public embeddings' norms) | Gaussian N(0, z_init²·C_init²) on the sum, then divide by the public m | single Gaussian mechanism, analytic calibration |
| M_tune: DP router tuning | tuning split (records whose ID hashes to 0 mod 11, ordinary notes only, about 2,000 per owner on v2) | each record's gradient over all owners' router rows, to L2 norm C_tune (median per-record gradient norm on public text) | Gaussian with noise multiplier σ_tune on each round's summed gradient, **added by the owner** before sending | subsampled Gaussian over the tuning rounds, PRV accountant (adaptive composition) |
| M_sgd: DP-SGD | training split, N records (everything else, canaries included) | each record's gradient over all trainable parameters (LoRA A and B, r_i, b_i) to L2 norm C | Gaussian with noise multiplier σ on each summed batch gradient | subsampled Gaussian, PRV accountant, RDP as a cross-check |
| M_cal: bias calibration | public text and the released rows | none | none | 0 (post-processing) |
| M_hp: hyperparameters | public data, a surrogate domain, or another data release | none | none | 0 (see threat model, open caveat 3) |
| Noise on released weights | none | none | none | dropped |

A record that matches both the init and the tuning rule stays in the init split.

## Composition

Under add/remove-one-record neighbours, a record lands in exactly one split. Adding it to the router-init split changes only M_init's output. For fixed tuning and training splits, everything after it (DP-SGD, then tuning) is post-processing of that output, so it doesn't matter that DP-SGD starts from the noisy router row. The same argument holds for each of the other two splits. So **ε_i = max(ε_init, ε_tune, ε_sgd)** at the same δ.

Router tuning is interactive: in each round, the router state the owner computes its gradient on depends on the other owners' earlier messages. RDP and PRV composition both hold for adaptively chosen mechanisms, so ε_tune is the composition of the owner's own per-round subsampled Gaussians, whatever the others send.

Two conditions make the max rule valid:

- **The split rule must not depend on the data.** Use a shipped file or a hash of the record ID.
- **One function must define the splits** for the trainer and the tuner. If they apply the rules separately, a record matching both rules can be read twice while the ledger takes the max. Track 1 found this bug before any DP run: 88 resp and 94 gen notes were in both splits. They fixed it, with a regression test and a launcher check that refuses mismatched split specs.

If two mechanisms do read the same split, their costs compose in RDP or PRV, and each must run at a smaller ε.

## Router init noise (z_init)

For one Gaussian mechanism with L2 sensitivity C_init, the noise standard deviation on the sum is z_init · C_init. Values from the analytic Gaussian mechanism (Balle and Wang, 2018):

| Target ε | z_init at δ = 1e-5 (data v2) | z_init at δ = 1e-6 (data v3) |
|---|---|---|
| ∞ | 0 (no noise) | 0 (no noise) |
| 8 | 0.600 | 0.653 |
| 4 | 1.081 | 1.194 |
| 1 | 3.731 | 4.225 |

After dividing by m, each coordinate of the router vector carries noise with standard deviation z_init · C_init / m. A token's routing score is the dot product r_i · x, so the noise it sees has standard deviation z_init · C_init · ‖x‖ / m, against a signal of at most C_init · ‖x‖. The total noise norm, about z_init · C_init · √d / m with d the embedding dimension summed over layers, grows with the number of per-layer vectors, but only its component along each token affects routing.

With m = 1,000 this noise is small even at ε = 1. Track 1 measured router gaps after the DP init that differ only in the third decimal between ε = 8 and ε = 1. So a larger init budget would not improve routing.

## DP-SGD and tuning noise (σ, σ_tune)

Opacus calibrates σ from the target ε, δ, the sampling rate q = B/N and the number of steps T = epochs · N / B. Here B is the expected batch size under Poisson sampling. B and epochs are chosen under the hyperparameter policy, and σ is recalibrated for each run. σ_tune is calibrated the same way from the tuning split's size, its batch size and the number of tuning rounds.

## Ledger for the data-v2 grid (recipe v3, δ = 1e-5)

These are from Track 1's runs on the dev model. All ε values come from the accountants. C = 1; logical batch 256 for DP-SGD and for tuning; 10 epochs of DP-SGD; 175 tuning rounds.

| Owner | Split sizes: init / tune / train | q (SGD) | Steps (SGD) | q (tune) |
|---|---|---|---|---|
| resp | 1,000 / 1,902 / 20,936 | 0.01223 | 818 | 0.135 |
| gen | 1,000 / 2,303 / 24,036 | 0.01065 | 939 | 0.111 |

| Target ε | Owner | z_init | σ (DP-SGD) | ε_sgd (PRV) | σ_tune | ε_i (max) |
|---|---|---|---|---|---|---|
| 8 | resp | 0.600 | 0.6046 | 7.998 | 1.40 | 8.0 |
| 8 | gen | 0.600 | 0.5920 | 7.998 | 1.23 | 8.0 |
| 4 | resp | 1.081 | 0.7654 | 3.993 | 2.28 | 4.0 |
| 4 | gen | 1.081 | 0.7446 | 3.996 | 1.95 | 4.0 |
| 1 | resp | 3.731 | 1.5430 | 0.999 | 7.37 | 1.0 |
| 1 | gen | 3.731 | 1.4648 | 0.995 | 6.12 | 1.0 |

The tuning split is small, so its sampling rate is about ten times DP-SGD's, and tuning needs much more noise per round for the same ε. Nearly every per-record gradient exceeds the clip norm in both mechanisms: 99% for router init at ε = 8, and 93–100% for tuning. Owner gradients therefore enter mostly as unit-norm directions.

## Implementation

Track 1 implemented this interface as an interim module (`track1/flexdp/privacy/budget.py`), using the function names below so that Track 3's module can replace it with a change of import. Their tests (`track1/tests/test_budget.py`) reproduce our z_init and σ values.

- **calibrate_router_init(ε, δ) → z_init:** analytic Gaussian calibration.
- **calibrate_sgd(ε, δ, q, T) → σ:** Opacus's get_noise_multiplier with the PRV accountant. It is used for DP-SGD and for router tuning.
- **Budget ledger per owner:** records each mechanism with the split it reads and its ε. Mechanisms on the same split compose; disjoint splits combine by max. Entries that read no owner data (bias calibration) are recorded with cost 0. The ledger refuses a run whose total exceeds the target. The reported ε is the tighter of the PRV and RDP bounds for what actually ran.
- **Split check:** before tuning, the launcher checks that the release's recorded split spec matches the tuning config and that the number of tuning records matches.

### Fields logged per run

owner, target ε, δ, split sizes (m, n_tune, N), C_init, z_init, ε_init, B, q, T, epochs, C, σ, ε_sgd, C_tune, q_tune, rounds, σ_tune, ε_tune, accountant, ε_total, and audited ε (from Track 2's one-run audit).

### Tests

- The calibrated σ, σ_tune and z_init give an ε at or just below the target.
- The accountant reproduces a published reference value. For the standard MNIST setting it gives ε ≈ 2.6 with the conversion Opacus uses.
- The ledger takes the max for disjoint splits and composes for shared ones.
- The trainer and the tuner read exactly the splits the ledger records (`track1/tests/test_splits.py`).

## Assumptions

- Dataset and split sizes (N, m, n_tune) are treated as public, as is standard. The router-init average should divide by a fixed public constant (m = 1,000, the size of Track 2's file), not by a count computed at run time.
- Training and tuning use Poisson sampling, so the accountant matches what actually runs.
- Clip norms and centring vectors come from public data or are fixed a priori, never from the training data.
- Floating-point effects in noise sampling are ignored.

## Summary

Each owner gets one record-level privacy budget (ε_i, δ), with δ = 1e-5 and ε_i in {∞, 8, 4, 1}. Only two mechanisms read an owner's data: the DP router init, which runs on a small disjoint split, and DP-SGD, which runs on the rest. Because the splits are disjoint, ε_i = max(ε_init, ε_sgd), so **each mechanism can run at the full target ε**. Router tuning and noise on released weights are dropped, and hyperparameters are tuned without the training data, so nothing else draws on the budget.

The accounting module turns a target ε into two noise levels: z_init for the router init and σ for DP-SGD. z_init depends only on ε and δ, so it is tabled below. σ also depends on the batch size and number of epochs, so it is calibrated for each run.

## What draws on each owner's budget

| Mechanism | Data it reads | What is clipped | Noise | Accounting |
|---|---|---|---|---|
| M_init: router init | router-init split, m records (disjoint, chosen by patient-ID hash) | each record's embedding, concatenated across layers, to L2 norm C_init | Gaussian N(0, z_init²·C_init²) on the sum, then divide by the public m | single Gaussian mechanism, analytic calibration |
| M_sgd: DP-SGD | training split, N records | each record's gradient over all trainable parameters (LoRA A and B, r_i, b_i) to L2 norm C | Gaussian with noise multiplier σ on each summed batch gradient | subsampled Gaussian, PRV or RDP accountant (Opacus) |
| M_hp: hyperparameters | public data or a held-out tuning split | none | none | 0 (records in a tuning split are not covered) |
| M_proxy: router tuning | none | none | none | dropped |
| Noise on released weights | none | none | none | dropped |

## Composition

Under add/remove-one-record neighbours, a record lands in exactly one split. Adding it to the router-init split changes only M_init, and for a fixed training split DP-SGD is post-processing of M_init's output. Adding it to the training split changes only M_sgd. So **ε_i = max(ε_init, ε_sgd)** at the same δ, even though DP-SGD starts from the noisy router vector.

The split must use a rule that doesn't depend on the data, such as a hash of the patient ID. If the splits overlapped, the costs would add instead: we would compose M_init and M_sgd in RDP and convert once, and each would have to run at a smaller ε.

## Router init noise (z_init)

For one Gaussian mechanism with L2 sensitivity C_init, the noise standard deviation on the sum is z_init · C_init. Values from the analytic Gaussian mechanism (Balle and Wang, 2018) at δ = 1e-5:

| Target ε | z_init | Noise std on the sum |
|---|---|---|
| ∞ | 0 (no noise) | 0 |
| 8 | 0.60 | 0.60 · C_init |
| 4 | 1.08 | 1.08 · C_init |
| 1 | 3.73 | 3.73 · C_init |

After dividing by m, each coordinate of the router vector carries noise with standard deviation z_init · C_init / m. A token's routing score is the dot product r_i · x, so the noise it sees has standard deviation z_init · C_init · ‖x‖ / m, against a signal of at most C_init · ‖x‖. The total noise norm, about z_init · C_init · √d / m with d the embedding dimension summed over layers, grows with the number of per-layer vectors, but only its component along each token affects routing.

## DP-SGD noise (σ)

Opacus calibrates σ from the target ε, δ, the sampling rate q = B/N and the number of steps T = epochs · N / B, where B is the expected batch size under Poisson sampling. B and epochs are chosen on public data under the hyperparameter policy, and σ is recalibrated for each run. δ = 1e-5 must stay below 1/N for every owner's training set.

## What the accounting module does

- **calibrate_router_init(ε, δ) → z_init:** analytic Gaussian calibration.
- **calibrate_sgd(ε, δ, q, T) → σ:** wraps Opacus's get_noise_multiplier with the PRV accountant, with RDP as a cross-check.
- **Budget ledger per owner:** records each mechanism with the split it reads and its ε. Mechanisms on disjoint splits combine by max; mechanisms on the same split compose in RDP. The ledger refuses a run whose total exceeds the target.
- **Results row:** writes the logged fields to the shared results table, so each run's ε can be compared with the audited ε from Track 2.

### Fields logged per run

owner, target ε, δ, m, C_init, z_init, ε_init, N, B, q, T, epochs, C, σ, accountant, ε_sgd, ε_total, and audited ε (filled in by Track 2's one-run audit).

### Tests

- The calibrated σ and z_init give an ε at or just below the target.
- The accountant reproduces a published reference value for a standard DP-SGD setting.
- The ledger takes the max for disjoint splits and composes for overlapping ones.

## Assumptions

- Dataset sizes N and m are treated as public, as is standard. The router-init average divides by the public m, not the true count.
- Training uses Poisson sampling (Opacus DPDataLoader), so the accountant matches what actually runs.
- Clip norms C and C_init are chosen under the hyperparameter policy, without looking at the training data.
- Floating-point effects in noise sampling are ignored.

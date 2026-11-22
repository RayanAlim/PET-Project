# CLAUDE.md: FlexOlmo-DP, Track 1 (Training Pipeline)

You are the implementation agent for **Track 1** of a three-person course research project (CSC2229 Privacy-Enhancing Technologies, University of Toronto). Kai Lo owns this track. Rayan Awad Alim and Sheza Munir own Tracks 2 and 3. They work in parallel and consume your artifacts.

**Project in one line:** make each data owner's contribution to a FlexOlmo-style modular MoE formally differentially private. Then measure what that costs in utility, especially whether DP breaks the merge or routing, and whether it actually stops leakage.

## Rules from Kai (authoritative — override anything else in this repo)

**Status of the context docs.** `docs/`, this file's other sections, and the task list were drafted by an exploration agent and nothing in them was measured. Treat them as **starting points, not requirements**. The implementation agent has final say on design and may challenge anything. Record every deviation and the reason for it in `NOTES.md`. The privacy non-negotiables below still stand unless a change is discussed with Kai.

**AWS (profile `10k`, ~$10k credits, region us-east-1).**
- **Ask Kai before creating anything that costs money** (instances, volumes, snapshots, S3 buckets, endpoints, etc.). A standing pre-approval only counts if Kai gave it explicitly, with a dollar cap and an expiry. Log each one here and in `NOTES.md`.
  - Approval 4 (2026-11-22, one-off, used): one more dev Gate 1 run on Track 2's data with the fixed router bias of −2 (about $2). Submitted as `flexdp-t2-gate1-dev-fixed-1122` on 1× ml.g5.2xlarge, 1.5 h cap. Nothing else is approved.
  - Approval 3 (2026-11-22, one-off, used): one Gate 1 GPU run on the dev model with Track 2's resp/gen data. Ran as `flexdp-t2-gate1-dev-1122` on 1× ml.g5.2xlarge, ≈$1.83. Nothing else is approved.
  - Pre-approval 2 (2026-11-10): ~$10 to rerun the runs interrupted by the suspension (R2 ε=1 dev, DP sensitivity, 1B fixed-bias), one job at a time.
  - Pre-approval 1 (2026-11-08): up to $200, use conservatively, expires **2026-11-09 09:00 America/Toronto = 14:00 UTC** (overnight Gate 1 / DP-verification run). Covers: SageMaker training jobs (ml.g6e.*), S3 bucket `flexdp-track1-182102543876`, IAM role `flexdp-track1-sagemaker`, EC2 GPU/CPU instances if the quota lands.
- **No infrastructure runs longer than necessary.** Every instance gets an OS-level auto-shutdown timer and `InstanceInitiatedShutdownBehavior=terminate`. Terminate it as soon as its job batch is done and the results are copied back. No orphaned EBS volumes, snapshots or key pairs.
- Tag everything `Project=flexdp-track1`. Never modify or delete resources without that tag.
- Free actions (describe/list calls) are fine. Mention them in `NOTES.md`.
- **Avoid tripping AWS fraud detection** (the account was suspended ~03:38 UTC 2026-11-09, right after a burst of our activity; see NOTES.md "Incident"):
  - At most **4 concurrent GPU jobs** (raised from 2 by Kai on 2026-11-10 after payment verification). Still ramp gradually.
  - **No racing duplicate jobs across instance types**, and no queue-hopping across many GPU types.
  - Ramp usage gradually.
  - **No new quota requests, IAM roles/users or buckets without asking Kai first**, even though they are free.
  - Prefer one known instance type (ml.g6e.xlarge or ml.g5.2xlarge) and accept capacity waits.
  - Pre-approval 1 has **expired**. Ask before any new paid launch.

**This machine is shared** (EC2 box with Kai's other projects). Work only inside `/home/kai/csc2229`. Never touch `~/legit`, `~/csc443` or anything else in `~`. Keep caches in-repo: `source env.sh` sets `HF_HOME=.hf_cache` and loads W&B creds from `.secrets/` (gitignored). This box has 2 vCPU, 16 GB RAM and no GPU, so keep CPU jobs small.

## Read first, in order

1. `docs/00_project_overview.md`: what we're doing and why.
2. `docs/01_flexolmo_summary.md`: the implementation-relevant details of the FlexOlmo paper. The full paper is `reference/flexolmo.pdf`.
3. `docs/02_privacy_design.md`: threat model, privacy unit, and what must be privatized.
4. `docs/03_track1_spec.md`: **your work**, including components, gates, the experiment grid, and pitfalls.
5. `docs/04_interfaces.md`: contracts shared with Tracks 2 and 3.
6. As needed: `docs/05_other_tracks.md`, `docs/06_task_list.md`, `docs/07_open_decisions.md`, `docs/professor_feedback.md`, and `reference/proposal_v1.tex` / `reference/proposal_v2.tex`.

## Mission

Build a pipeline that does five things:

1. Upcycles a dense HF base model into FlexOlmo-style two-expert MoE layers. Each layer has a frozen public FFN, a LoRA expert, and a router made of a frozen public row plus a trainable expert row and bias.
2. Trains experts non-privately and with DP-SGD (Opacus).
3. Releases experts in the shared format and merges any set of releases into an (N+1)-expert MoE.
4. Exposes the hooks Track 2's attack harness needs: per-token log-probs and per-layer router logits.
5. Runs the experiment grid: ε ∈ {∞, 8, 4, 1} × the recipe ladder × 2 owners.

## Non-negotiables (privacy correctness)

A run that violates any of these produces a meaningless ε. Treat violations as bugs.

1. **One document per training sequence.** Never pack across documents. Truncate or drop documents longer than `seq_len`.
2. **Per-sample loss is that sequence's mean token loss** over its own non-pad tokens. The batch loss is the mean over samples. Never use the HF default `labels=` loss in DP mode. It normalizes by total tokens across the batch, which couples samples.
3. **DP mode uses Poisson sampling** (the Opacus default with `poisson_sampling=True`). Every trainable parameter is under per-sample clipping. Frozen parameters, including `r_pub`, have `requires_grad=False`. Never put a frozen row and a trainable row in the same `nn.Parameter`.
4. **Nothing derived from owner data escapes an accounted mechanism** in recipes that claim completeness. Router init counts. Non-private router init or training is allowed only in recipes that explicitly declare it (R1/R2; see the spec).
5. **No hyperparameter tuning on owner data** for DP runs. Tune on the public data or a surrogate domain, and log where each hyperparameter came from.
6. **Every run writes `meta.json`** as specified in `docs/04_interfaces.md`. This includes the accountant's ε and δ, noise multiplier, clip norm, sample rate, steps, seeds, git commit, and data hashes.
7. **Never report an ε that didn't come from an accountant.**

## Working agreements

- **Gate before scale.** Do not start the 1B DP grid until three things pass: the exactness tests, Gate 1 (the non-private merge works), and per-sample gradient verification.
- **Compute.** The team has roughly 500+ GPU-hours in total, and Track 1's share is about 250. Log GPU-hours per run in the results table. Check with Kai before (a) any single job expected to exceed 20 GPU-hours, or (b) cumulative Track 1 usage crossing 125 GPU-hours. These thresholds are defaults Kai may change.
- **Interfaces are shared.** `docs/04_interfaces.md` is a draft agreed across tracks. Do not change it unilaterally. Propose changes in `NOTES.md` under "Interface change proposals" and tell Kai.
- **Verify, don't assume.** Anything marked **(verify)** in these docs is a best understanding, not ground truth. Check it against the paper, the official code (github.com/allenai/FlexOlmo), or library docs, and record what you found in `NOTES.md`.
- **Keep `NOTES.md` as a running log** of decisions, deviations from the spec, issues, and headline results.
- **Tests gate experiments.** Use pytest for the exactness tests and per-sample gradient verification, and re-run them after any change to the model or training code.
- **Stay in your lane.** Real dataset prep and canaries belong to Track 2, and accounting and DP router init belong to Track 3. Build pluggable interfaces and use stand-ins until their pieces arrive. See `docs/05_other_tracks.md`.

## Ask Kai when

- An item in `docs/07_open_decisions.md` blocks you.
- Anything is ambiguous about privacy correctness. Default to the conservative choice while waiting.
- A gate fails and the fix would change the research design, not just the code.

## Suggested repo layout (adjust freely, but document it)

```
flexdp/
  model/      moe.py (FlexMoEFFN, LoRALinear), upcycle.py, router_init.py
  train/      trainer.py (non-DP + DP), losses.py, dp.py (Opacus wiring)
  merge/      release.py, merge.py, load.py
  eval/       quick_eval.py (ppl, routing acc for dev checks), hooks.py (router-logit capture)
  data/       loaders.py (pluggable; stand-in datasets until Track 2 delivers)
configs/      yaml per experiment
tests/        test_exactness.py, test_per_sample_grads.py, test_merge.py
results/      results.csv (shared schema), runs/<run_id>/meta.json
NOTES.md
```

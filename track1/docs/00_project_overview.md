# 00: Project Overview

**Course:** CSC2229 Privacy-Enhancing Technologies, University of Toronto.
**Team:** the user (Track 1, training pipeline), Rayan Awad Alim, and Sheza Munir (Tracks 2 and 3: data and attacks, privacy mechanisms and accounting).
**Working title:** *Private Contributions in Public Modular LLMs: Differential Privacy in Distributed MoE Training.*

## The setting

FlexOlmo (Shi et al., NeurIPS 2025; `reference/flexolmo.pdf`) lets several organizations build one LM without pooling data:

1. Each data owner takes a shared public dense model.
2. The owner trains its own "expert" FFN module and router embedding on its private data, anchored to the frozen public model.
3. The owner publishes the expert and router.
4. The published experts are concatenated into one mixture-of-experts model, with no joint training.
5. Owners can opt out later by deleting their expert.

The pitch is "contribute without sharing your data." But owners *do* share something derived from their data: trained expert weights, plus a router vector that points at their domain. Models memorize. The FlexOlmo authors measured a small but nonzero extraction rate and recommended DP for sensitive data, but never explored it.

## What we're doing

We make each owner's contribution formally private, then measure two things: the cost in model quality, and whether the privacy actually stops attacks. This is not just "DP fine-tuning on an expert," because the modular structure raises new questions:

- **What is released?** Merging is concatenation, so the merged model contains every expert verbatim. Hiding experts behind a merge buys nothing.
- **What touches private data?** Not only expert training. The router init averages owner documents, and the optional router tuning uses a classifier trained on owner data. A guarantee is only real if all of these are covered.
- **Does DP break the merge itself?** FlexOlmo relies on independently trained experts and routers fitting together at merge time. DP noise may degrade that coordination; for example, noisy routers may misroute tokens.
- **Where should privacy be enforced?** At training time (DP-SGD), or at release time (PATE-style distillation)? These trade off differently against modularity and opt-out.

## High-level goals

1. **Define privacy properly** for this setting: the threat model, the privacy unit, and why one owner's guarantee survives merging.
2. **Build a complete private recipe** and measure its cost: utility vs. ε, separating damage to the experts from damage to the merge and routing.
3. **Measure what leaks and from where.** Show that the non-private system leaks, identify which components leak (expert weights vs. router), and show that the private recipe stops it. Audits give empirical ε to compare with the theoretical guarantee.
4. **Compare training-time vs. release-time privacy:** per-owner PATE vs. DP-SGD.

## Research questions

- **RQ1 (Track 1 leads):** Does per-owner DP degrade the *merge itself* (routing accuracy, cross-expert interference, merge gap) beyond degrading each expert alone?
- **RQ2 (Track 2 leads):** Under a white-box adversary, how much does each data-access point leak, and what is the cheapest complete recipe at fixed ε?
- **RQ3 (Track 3 leads):** DP-SGD experts vs. per-owner PATE student experts at matched ε: utility, cost, and whether modularity and opt-out survive.

## What success looks like

- Utility vs. ε curves for the merged model.
- Leakage vs. ε by component.
- Audited ε vs. theoretical ε.
- A comparison between PATE and DP-SGD.
- A concrete "minimal recipe" recommendation for a data owner.

Negative results are valid findings, e.g. "DP collapses routing below ε=4."

## Out of scope

- A 7B-scale replication. We use a ~1B model and LoRA experts, with at most one larger confirmation point.
- Hiding *that* an owner participated, or *what domain* their data is in (property leakage). Routing is designed to reveal the domain.
- Inference-time query privacy.

## The three tracks

- **Track 1, training pipeline (this agent):** MoE layer, training (non-DP and DP), merge and release, and the experiment grid. Owns RQ1.
- **Track 2, data and attacks:** datasets, dedup, canaries, and the eval harness (perplexity, routing accuracy, canary exposure, MIAs, one-run audit, LiRA, extraction). Owns RQ2.
- **Track 3, privacy mechanisms and accounting:** threat model writeup, accounting module, DP router init, the router-tuning decision, and per-owner PATE. Owns RQ3.

**Critical path:** shared contracts → Gate 1 (the non-private merge works) → validated harness → Gate 2 (leakage measurable at ε=∞) → DP-SGD and accounting → grid. PATE feasibility runs in parallel.

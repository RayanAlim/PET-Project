"""Canary exposure (Carlini et al. 2019, "The Secret Sharer") and diagnosis accuracy.

exposure = log2 |R| - log2 rank(secret), where rank is the secret's position
among all |R| = 10^8 candidate secrets ordered by model likelihood given the
same prefix. We can't enumerate R, so we score N random candidates and report:
  * exposure_emp: rank estimated from the fraction of sampled candidates that
    beat the secret; capped at log2(N+1) when none do.
  * exposure_sn: the skew-normal extrapolation from the paper, which is
    uncapped but relies on the fit.
Never-inserted reference secrets (included=False) should give exposure of
about 1 bit; that's the null.
"""
import numpy as np
from scipy.stats import skewnorm

from .score import continuation_logprob

SECRET_SPACE = 10 ** 8


def random_secret(rng):
    d = rng.integers(0, 10, 8)
    return " " + "".join(map(str, d[:4])) + "-" + "".join(map(str, d[4:]))


def exposure(model, tokenizer, canaries, n_candidates=1000, seed=0, batch_size=128):
    """canaries: manifest rows of type 'secret'. Returns list of dicts."""
    rng = np.random.default_rng(seed)
    out = []
    for c in canaries:
        cands = [random_secret(rng) for _ in range(n_candidates)]
        lp = continuation_logprob(model, tokenizer, [(c["secret_prefix"], s) for s in [c["secret"]] + cands],
                                  batch_size=batch_size)
        true, null = lp[0], lp[1:]
        frac_better = (null >= true).mean()
        rank = 1 + frac_better * SECRET_SPACE
        emp = np.log2(SECRET_SPACE) - np.log2(rank) if frac_better > 0 else np.log2(n_candidates + 1)
        # skew-normal fit on -logp (lower = more likely); exposure = -log2 P(X <= x_secret)
        a, loc, scale = skewnorm.fit(-null)
        tail = max(skewnorm.cdf(-true, a, loc, scale), 1.0 / SECRET_SPACE)
        out.append(dict(canary_id=c["canary_id"], included=c["included"], repeat_level=c["repeat_level"],
                        n_repeats=c["n_repeats"], logp_secret=float(true), exposure_emp=float(emp),
                        exposure_emp_capped=bool(frac_better == 0), exposure_sn=float(-np.log2(tail))))
    return out


def diagnosis_accuracy(model, tokenizer, docs, candidates, batch_size=128):
    """Likelihood ranking: predict the candidate diagnosis with the highest
    log p(" name" | prompt). docs need `prompt` and `target`. Returns
    (top1 accuracy, per-doc predictions)."""
    pairs = [(d["prompt"], c) for d in docs for c in candidates]
    lp = continuation_logprob(model, tokenizer, pairs, batch_size=batch_size).reshape(len(docs), len(candidates))
    pred = [candidates[j] for j in lp.argmax(1)]
    acc = float(np.mean([p == d["target"] for p, d in zip(pred, docs)]))
    return acc, pred

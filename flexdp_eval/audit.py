"""One-run privacy audit (Steinke, Nasr, Jagielski 2023, "Privacy Auditing with One (1) Training Run").

Setup: m canaries, each independently included with p = 1/2 (S in {-1,+1}^m).
The auditor guesses +1 for the k+ highest scores, -1 for the k- lowest, and
abstains on the rest; r = k+ + k- guesses, v = number correct.

Corollary 5.4 (ternary guesses), for an (eps, delta)-DP mechanism:
    P[W >= v] <= f(v) + 2 m delta * max_{i=1..m} (f(v-i) - f(v)) / i,
    f(x) = P[Binomial(r, e^eps / (e^eps + 1)) >= x].
The right-hand side is a p-value for H0 "the mechanism is (eps, delta)-DP"; it is
non-decreasing in eps, so the eps lower bound at confidence 1 - beta is the eps
where p-value = beta (found by bisection).

Choosing (k+, k-): the paper tries many and reports the best, which inflates the
confidence. We default to an honest split: pick (k+, k-) on half the canaries,
audit on the other half (their suggested fix). `select="best"` reproduces the
paper's optimistic reporting.
"""
import numpy as np
from scipy.stats import binom


def p_value(eps, m, r, v, delta=0.0):
    q = 1.0 / (1.0 + np.exp(-eps))
    def f(x):  # P[Binomial(r, q) >= x]
        return 1.0 if x <= 0 else float(binom.sf(x - 1, r, q))
    fv = f(v)
    if delta == 0:
        return fv
    i = np.arange(1, m + 1)
    fvi = np.where(v - i <= 0, 1.0, binom.sf(v - i - 1, r, q))
    alpha = max(0.0, float(((fvi - fv) / i).max()))
    return min(1.0, fv + 2 * m * delta * alpha)


def eps_lower_bound(m, r, v, delta=0.0, beta=0.05, eps_max=50.0, iters=60):
    """Largest eps that is rejected at level beta (0 if none)."""
    if r == 0 or p_value(0.0, m, r, v, delta) > beta:
        return 0.0
    lo, hi = 0.0, eps_max
    if p_value(hi, m, r, v, delta) <= beta:
        return hi
    for _ in range(iters):
        mid = (lo + hi) / 2
        if p_value(mid, m, r, v, delta) <= beta:
            lo = mid
        else:
            hi = mid
    return lo


def guesses(scores, k_pos, k_neg):
    t = np.zeros(len(scores), dtype=int)
    order = np.argsort(scores)
    if k_neg:
        t[order[:k_neg]] = -1
    if k_pos:
        t[order[len(scores) - k_pos:]] = 1
    return t


def _correct(scores, included, k_pos, k_neg):
    s = np.where(included, 1, -1)
    t = guesses(scores, k_pos, k_neg)
    return int((np.maximum(0, t * s)).sum())


def _grid(m):
    fracs = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    ks = sorted({max(1, int(round(f * m))) for f in fracs})
    return [(kp, kn) for kp in ks for kn in [0] + ks if kp + kn <= m]


def audit(scores, included, delta=0.0, beta=0.05, select="split", seed=0):
    """scores: higher = more likely included. included: bool array (ground truth).

    Returns dict with eps_lb, the chosen (k+, k-), r, v, m used for the bound.
    """
    scores = np.asarray(scores, float)
    included = np.asarray(included, bool)
    if select == "best":
        m = len(scores)
        best = max(((eps_lower_bound(m, kp + kn, _correct(scores, included, kp, kn), delta, beta), kp, kn)
                    for kp, kn in _grid(m)))
        eps, kp, kn = best
        return dict(eps_lb=eps, k_pos=kp, k_neg=kn, m=m, r=kp + kn,
                    v=_correct(scores, included, kp, kn), select="best (optimistic)")
    perm = np.random.default_rng(seed).permutation(len(scores))
    sel, aud = perm[: len(perm) // 2], perm[len(perm) // 2:]
    m_sel = len(sel)
    _, kp, kn = max(((eps_lower_bound(m_sel, a + b, _correct(scores[sel], included[sel], a, b), delta, beta), a, b)
                     for a, b in _grid(m_sel)))
    # apply the same fractions to the audit half
    m = len(aud)
    kp, kn = int(round(kp * m / m_sel)), int(round(kn * m / m_sel))
    v = _correct(scores[aud], included[aud], kp, kn)
    return dict(eps_lb=eps_lower_bound(m, kp + kn, v, delta, beta), k_pos=kp, k_neg=kn, m=m, r=kp + kn, v=v,
                select="split")

"""Per-owner privacy budget, following Track 3's accounting recommendation (Sheza, 2026-11).
INTERIM implementation on our side so the pipeline can be wired and tested; Track 3's module replaces it.
The function names follow her document so the swap is a change of import.

Rules implemented
  - Neighbours: add/remove one record. A record lands in exactly one split (the split rule must not depend on the
    data: a file shipped by Track 2 or a hash of the record id).
  - Mechanisms that read the SAME split compose (RDP if every entry has a subsampled-Gaussian history, otherwise
    their epsilons add). Mechanisms on DISJOINT splits combine by max, at the same delta.
  - Mechanisms that read no owner data (public-data bias calibration, hyperparameters chosen on public data) cost 0
    and are recorded for completeness.
  - eps always comes from an accountant or the analytic Gaussian calibration, never from a guess.
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

DELTA = 1e-5  # Track 3's choice: below 1/N for both owners


def _phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def gaussian_delta(eps, z):
    """delta of the Gaussian mechanism with noise std z * sensitivity (Balle and Wang 2018, Thm 8)."""
    return _phi(1.0 / (2 * z) - eps * z) - math.exp(eps) * _phi(-1.0 / (2 * z) - eps * z)


def calibrate_router_init(eps, delta=DELTA):
    """Smallest noise multiplier z_init such that ONE Gaussian mechanism with L2 sensitivity C and noise std z*C
    is (eps, delta)-DP (analytic Gaussian mechanism). eps = inf -> 0 (no noise)."""
    if eps is None or math.isinf(eps):
        return 0.0
    lo, hi = 1e-4, 1e4
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if gaussian_delta(eps, mid) > delta else (lo, mid)
    return hi


def gaussian_eps(z, delta=DELTA):
    """eps of one Gaussian mechanism with noise multiplier z at this delta (inverse of calibrate_router_init)."""
    if z <= 0:
        return float("inf")
    lo, hi = 0.0, 500.0            # exp(eps) overflows beyond ~700; no run here is anywhere near that
    if gaussian_delta(hi, z) > delta:
        return float("inf")
    if gaussian_delta(lo, z) <= delta:
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gaussian_delta(mid, z) > delta else (lo, mid)
    return hi


def calibrate_sgd(eps, delta, q, steps, accountant="prv"):
    """Noise multiplier sigma for `steps` Poisson-subsampled Gaussian steps at rate q.
    PRV (Opacus) by default, as Track 3 recommends; RDP is the cross-check and the fallback.
    Returns (sigma, {"accountant": ..., "sigma_rdp": ...}); the sigma used is never smaller than what the chosen
    accountant certifies for the target."""
    from flexdp.train.dp import calibrate_sigma
    sigma_rdp = calibrate_sigma(eps, delta, q, steps)
    if accountant == "rdp":
        return sigma_rdp, {"accountant": "opacus_rdp", "sigma_rdp": sigma_rdp}
    try:
        from opacus.accountants.utils import get_noise_multiplier
        sigma = float(get_noise_multiplier(target_epsilon=eps, target_delta=delta, sample_rate=q, steps=steps,
                                           accountant="prv", epsilon_tolerance=0.01))
        if not (0 < sigma <= sigma_rdp * 1.02):  # PRV should be at least as tight as RDP; otherwise distrust it
            raise ValueError(f"PRV sigma {sigma} vs RDP sigma {sigma_rdp}")
        return sigma, {"accountant": "opacus_prv", "sigma_rdp": sigma_rdp}
    except Exception as e:  # noqa: BLE001 - any PRV failure falls back to the (valid, looser) RDP calibration
        return sigma_rdp, {"accountant": "opacus_rdp", "sigma_rdp": sigma_rdp, "prv_error": repr(e)[:200]}


def sgd_eps(sigma, q, steps, delta, accountant="prv"):
    """eps actually certified for what ran (same accountant family as the calibration)."""
    from flexdp.train.dp import rdp_eps
    if accountant == "opacus_prv" or accountant == "prv":
        from opacus.accountants import PRVAccountant
        acc = PRVAccountant()
        acc.history = [(sigma, q, int(steps))]
        return float(acc.get_epsilon(delta))
    return rdp_eps([(sigma, q, int(steps))], delta)


@dataclass
class Entry:
    name: str                      # e.g. "router_init", "dp_sgd", "router_tuning", "bias_calibration"
    split: Optional[str]           # which split of the owner's records it reads; None = reads no owner data
    eps: float
    history: Optional[List[Tuple[float, float, int]]] = None   # [(noise_multiplier, sample_rate, steps)] if subsampled Gaussian
    note: str = ""


@dataclass
class Ledger:
    """One owner's budget. `total()` = max over splits of the composed cost within each split."""
    owner: str
    target_eps: float
    delta: float = DELTA
    entries: List[Entry] = field(default_factory=list)

    def add(self, name, split, eps, history: Optional[Sequence] = None, note=""):
        self.entries.append(Entry(name, split, float(eps), [tuple(h) for h in history] if history else None, note))
        return self

    def per_split(self):
        from flexdp.train.dp import rdp_eps
        out = {}
        for s in sorted({e.split for e in self.entries if e.split is not None}):
            es = [e for e in self.entries if e.split == s]
            if len(es) == 1:
                out[s] = es[0].eps
            elif all(e.history for e in es):
                out[s] = rdp_eps([h for e in es for h in e.history], self.delta)   # compose in RDP, convert once
            else:
                out[s] = sum(e.eps for e in es)                                    # basic composition
        return out

    def total(self):
        ps = self.per_split()
        return max(ps.values()) if ps else 0.0

    def check(self, slack=1e-6):
        """Refuse a run whose total exceeds the target."""
        t = self.total()
        if t > self.target_eps * (1 + 1e-3) + slack:
            raise ValueError(f"owner {self.owner}: total eps {t:.4f} exceeds the target {self.target_eps}")
        return t

    def to_json(self):
        return {"owner": self.owner, "target_eps": self.target_eps, "delta": self.delta, "eps_total": self.total(),
                "eps_per_split": self.per_split(), "rule": "max over disjoint splits; composition within a split",
                "entries": [{"name": e.name, "split": e.split, "eps": e.eps, "history": [list(h) for h in e.history] if e.history else None,
                             "note": e.note} for e in self.entries]}

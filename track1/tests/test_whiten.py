"""Whitened router rows (flexdp/model/router_init.py): post-processing of an owner-mean estimate with public statistics."""
import torch
from flexdp.model.router_init import public_quantile_bias, standardized_gap, whitened_direction


def _toy(seed=0, L=2, h=8, n=20000):
    g = torch.Generator().manual_seed(seed)
    # anisotropic public covariance: a few high-variance directions, the rest small
    scale = torch.tensor([5.0, 3.0, 1.0, 1.0, 0.3, 0.3, 0.1, 0.1])
    mu_pub = torch.randn(L, h, generator=g)
    pub = mu_pub[:, None] + torch.randn(L, n, h, generator=g) * scale
    d = torch.zeros(L, h); d[:, 0] = 1.0; d[:, 6] = 0.3      # mean shift: mostly along a noisy direction, a bit along a quiet one
    own = mu_pub[:, None] + d[:, None] + torch.randn(L, n, h, generator=g) * scale
    Sigma = torch.stack([torch.cov(pub[l].T.double()) for l in range(L)])
    return pub, own, d, Sigma


def _dprime(w, pub, own):
    gp, go = torch.einsum("lth,lh->lt", pub.double(), w.double()), torch.einsum("lth,lh->lt", own.double(), w.double())
    return (go.mean(1) - gp.mean(1)) / gp.std(1)


def test_whitened_direction_matches_solve_and_separates_better():
    pub, own, d, Sigma = _toy()
    w = whitened_direction(d, Sigma, shrink=0.0)
    assert torch.allclose(torch.einsum("lhk,lk->lh", Sigma, w), d.double(), atol=1e-8)
    # the mean-difference direction (what the plain init uses) separates far worse than the whitened one
    assert (_dprime(w, pub, own) > 2.0 * _dprime(d, pub, own)).all()
    assert (_dprime(w, pub, own) > 2.5).all()


def test_shrinkage_interpolates_towards_mean_difference_and_bounds_noise():
    pub, own, d, Sigma = _toy()
    big = whitened_direction(d, Sigma, shrink=1e6)
    cos = torch.nn.functional.cosine_similarity(big, d.double(), dim=1)
    assert (cos > 0.999).all()                               # huge shrinkage => direction of d
    noise = torch.randn(d.shape, generator=torch.Generator().manual_seed(1)) * 0.05   # what a DP mean adds
    amp0 = (whitened_direction(d + noise, Sigma, 0.0) - whitened_direction(d, Sigma, 0.0)).norm(dim=1)
    amp1 = (whitened_direction(d + noise, Sigma, 0.2) - whitened_direction(d, Sigma, 0.2)).norm(dim=1)
    assert (amp1 < amp0).all()                               # shrinkage reduces how much the noise is amplified


def test_public_quantile_bias_fraction_and_cap():
    pub, own, d, Sigma = _toy()
    w = whitened_direction(d, Sigma, 0.05)
    for q in (0.9, 0.99):
        b = public_quantile_bias(w, pub, q)
        assert (b <= 0).all()
        gap = torch.einsum("lth,lh->lt", pub.double(), w) + b[:, None].double()
        frac = (gap <= 1e-9).double().mean(1)
        assert (frac >= q - 1e-3).all()                      # at least a fraction q of public tokens at or below the public row
    # a direction whose public gaps are all negative would ask for a positive bias: it is capped at bias_max
    w2 = -w.abs() * 0 - 1.0 * torch.sign(pub.double().mean(1))
    b2 = public_quantile_bias(w2 * 100, pub * 0 + pub.mean(1, keepdim=True), 0.5)
    assert (b2 <= 0).all()


def test_standardized_gap_is_scale_free_and_hits_public_targets():
    pub, own, d, Sigma = _toy()
    w = whitened_direction(d, Sigma, 0.0)
    for kappa, q in ((1.0, 0.99), (2.0, 0.99), (2.0, 0.9)):
        rd, b = standardized_gap(w, pub, q, kappa)
        rd2, b2 = standardized_gap(w * 37.0, pub, q, kappa)          # the scale of the direction does not matter
        assert torch.allclose(rd, rd2, rtol=1e-9, atol=1e-12) and torch.allclose(b, b2, rtol=1e-6, atol=1e-8)
        gap = torch.einsum("lth,lh->lt", pub.double(), rd) + b[:, None].double()
        assert torch.allclose(gap.std(1), torch.full((gap.shape[0],), kappa, dtype=torch.float64), rtol=1e-6)
        if (b < 0).all():                                            # cap not binding: the q-quantile sits at 0
            assert torch.allclose(torch.quantile(gap, q, dim=1), torch.zeros(gap.shape[0], dtype=torch.float64), atol=1e-4)
        assert ((gap <= 1e-6).double().mean(1) >= q - 1e-3).all()
        go = torch.einsum("lth,lh->lt", own.double(), rd) + b[:, None].double()
        assert (go.mean(1) > gap.mean(1) + 2.0 * kappa).all()         # owner tokens sit well above public ones

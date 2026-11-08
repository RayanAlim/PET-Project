"""Interim accounting (until Track 3's budget.py): calibration hits target eps, incl. composition with DP init."""
import pytest
from opacus.accountants import RDPAccountant
from flexdp.train.dp import calibrate_sigma, init_sigma_for


@pytest.mark.parametrize("eps", [1.0, 4.0, 8.0])
def test_calibration_hits_target(eps):
    q, steps, delta = 512 / 20000, 120, 1e-6
    s = calibrate_sigma(eps, delta, q, steps)
    acc = RDPAccountant(); acc.history = [(s, q, steps)]
    assert abs(acc.get_epsilon(delta) - eps) / eps < 0.02


@pytest.mark.parametrize("eps", [1.0, 8.0])
def test_composed_with_router_init(eps):
    q, steps, delta = 512 / 20000, 120, 1e-6
    q0 = 1000 / 20000
    s0 = init_sigma_for(0.05 * eps, delta, q0)
    s = calibrate_sigma(eps, delta, q, steps, prior_history=[(s0, q0, 1)])
    acc = RDPAccountant(); acc.history = [(s0, q0, 1), (s, q, steps)]
    tot = acc.get_epsilon(delta)
    assert tot <= eps * 1.001 and tot > eps * 0.98
    acc0 = RDPAccountant(); acc0.history = [(s0, q0, 1)]
    assert abs(acc0.get_epsilon(delta) - 0.05 * eps) / (0.05 * eps) < 0.01  # init alone uses its share

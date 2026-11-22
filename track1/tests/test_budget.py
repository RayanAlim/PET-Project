"""Budget rules from Track 3's accounting recommendation (interim implementation in flexdp/privacy/budget.py)."""
import math
import pytest

from flexdp.privacy.budget import DELTA, Ledger, calibrate_router_init, calibrate_sgd, gaussian_delta, gaussian_eps, sgd_eps
from flexdp.train.dp import rdp_eps


@pytest.mark.parametrize("eps,z", [(8.0, 0.60), (4.0, 1.08), (1.0, 3.73)])
def test_router_init_noise_matches_track3_table(eps, z):
    got = calibrate_router_init(eps, 1e-5)
    assert got == pytest.approx(z, abs=0.006)                  # her table, 2 decimals
    assert gaussian_delta(eps, got) <= 1e-5 * (1 + 1e-6)       # at or just below the target
    assert gaussian_eps(got, 1e-5) == pytest.approx(eps, rel=1e-3)
    assert calibrate_router_init(float("inf")) == 0.0


def test_sgd_calibration_hits_target_and_prv_is_not_looser_than_rdp():
    q, steps = 256 / 20000, 234
    for eps in (8.0, 1.0):
        sigma, info = calibrate_sgd(eps, DELTA, q, steps)
        assert sigma <= info["sigma_rdp"] * 1.02
        got = sgd_eps(sigma, q, steps, DELTA, info["accountant"])
        assert got <= eps * 1.02 and got > eps * 0.9


def test_published_reference_point_mnist():
    # N=60000, B=256, sigma=1.1, 60 epochs, delta=1e-5. The classic RDP-to-DP conversion (TF Privacy tutorial) gives
    # eps about 3.0, which is the number Track 3 quotes; Opacus' improved conversion, which we use, gives about 2.6.
    # Both are valid upper bounds; ours must not exceed the classic one.
    eps = rdp_eps([(1.1, 256 / 60000, int(60 * 60000 / 256))], 1e-5)
    assert eps == pytest.approx(2.60, abs=0.05) and eps <= 3.01


def test_ledger_max_over_disjoint_splits_and_composition_within_a_split():
    led = Ledger("resp", target_eps=8.0)
    led.add("router_init", "router_init", 8.0).add("dp_sgd", "train", 7.9, history=[(0.64, 0.0128, 781)])
    led.add("bias_calibration", None, 0.0, note="public data only")
    assert led.total() == pytest.approx(8.0) and led.check() == pytest.approx(8.0)
    # a second mechanism on the SAME split composes: the total goes up and the ledger refuses the run
    led.add("router_tuning", "train", 4.0, history=[(0.9, 0.0128, 200)])
    composed = rdp_eps([(0.64, 0.0128, 781), (0.9, 0.0128, 200)], DELTA)
    assert led.per_split()["train"] == pytest.approx(composed) and composed > 7.9
    with pytest.raises(ValueError):
        led.check()
    # the same tuning on its own disjoint split costs nothing extra
    led2 = Ledger("resp", target_eps=8.0)
    led2.add("router_init", "router_init", 8.0).add("dp_sgd", "train", 7.9, history=[(0.64, 0.0128, 781)])
    led2.add("router_tuning", "router_tune", 8.0, history=[(1.0, 0.128, 16)])
    assert led2.check() == pytest.approx(8.0)
    # without histories, costs on one split add
    led3 = Ledger("gen", target_eps=8.0).add("a", "train", 3.0).add("b", "train", 4.0)
    assert led3.total() == pytest.approx(7.0)
    assert math.isinf(Ledger("x", float("inf")).add("sgd", "train", float("inf")).total())

"""Tests for the Metropolis acceptance criteria.

These lock in the single-β convention: energies passed to the criteria are
raw (eV), and β is applied exactly once, here.
"""

import numpy as np
import pytest

from mosaic_materials.monte_carlo.criteria import npt_accept, nvt_accept


class FixedRng:
    """Stand-in for np.random.Generator returning a fixed uniform value."""

    def __init__(self, value: float):
        self.value = value

    def random(self) -> float:
        return self.value


# --- NVT ---


def test_nvt_accepts_downhill_energy():
    assert nvt_accept(U_old=1.0, U_new=0.5, beta=1.0, rng=FixedRng(0.999999))


def test_nvt_accepts_downhill_chi2():
    assert nvt_accept(
        0.0, 0.0, beta=1.0, chi2_old=10.0, chi2_new=2.0, rng=FixedRng(0.999999)
    )


def test_nvt_rejects_large_uphill():
    # dcost = beta * dU = 1000; exp(-1000) is far below any float from rng
    assert not nvt_accept(0.0, 1000.0, beta=1.0, rng=FixedRng(1e-300))


def test_nvt_metropolis_threshold():
    # chi2: 0 -> 1 and beta * dU = 2 * 0.25 = 0.5, so dcost = 1.5.
    # Accept iff ln(u) < -1.5, i.e. u < exp(-1.5) = 0.22313...
    kwargs = dict(U_old=0.0, U_new=0.25, beta=2.0, chi2_old=0.0, chi2_new=1.0)
    assert nvt_accept(**kwargs, rng=FixedRng(0.22))
    assert not nvt_accept(**kwargs, rng=FixedRng(0.23))


def test_nvt_beta_applied_once():
    # If beta were applied twice (the historical bug), dcost would be
    # beta^2 * dU = 4 * 25 = 100 and u = 0.5 would reject.
    # Correct behaviour: dcost = beta * dU = 0.2 * 25... choose numbers so
    # the two conventions disagree: beta=0.01, dU=50 -> dcost=0.5 (accept
    # with u=0.55 since exp(-0.5)=0.6065) vs beta^2*dU=0.005 (also accept).
    # Use beta > 1 instead: beta=2, dU=0.3 -> dcost=0.6, exp(-0.6)=0.5488;
    # double-beta would give 1.2, exp(-1.2)=0.3012.
    kwargs = dict(U_old=0.0, U_new=0.3, beta=2.0)
    assert nvt_accept(**kwargs, rng=FixedRng(0.40))  # 0.40 < 0.5488
    # under the double-beta bug, u=0.40 > 0.3012 would have rejected


# --- NPT ---


def test_npt_rejects_nonpositive_volume():
    assert not npt_accept(0.0, 0.0, 1.0, 0.0, N=10, beta=1.0, pressure=0.0)
    assert not npt_accept(0.0, 0.0, -1.0, 1.0, N=10, beta=1.0, pressure=0.0)


def test_npt_reduces_to_nvt_when_volume_unchanged():
    # dV = 0 and lnVratio = 0: pressure and jacobian terms vanish.
    assert npt_accept(
        1.0, 0.5, 100.0, 100.0, N=10, beta=1.0, pressure=5.0,
        rng=FixedRng(0.999999),
    )
    assert not npt_accept(
        0.0, 1000.0, 100.0, 100.0, N=10, beta=1.0, pressure=5.0,
        rng=FixedRng(1e-300),
    )


def test_npt_pressure_term_penalises_expansion():
    # dU = 0, dchi2 = 0: dcost = beta * P * dV - jpow * ln(V_new/V_old).
    # With a huge pressure the P dV term dominates and expansion is rejected.
    assert not npt_accept(
        0.0, 0.0, 100.0, 200.0, N=1, beta=1.0, pressure=1e3,
        rng=FixedRng(1e-300),
    )


def test_npt_jacobian_power_log_volume_vs_linear():
    # V: 1 -> 2, N = 7, dU = 0, P = 0, dchi2 = 7.5 ln2.
    #   log-volume proposal:  dcost = 7.5 ln2 - 8 ln2 = -0.5 ln2 < 0 (accept)
    #   linear-in-V proposal: dcost = 7.5 ln2 - 7 ln2 = +0.5 ln2 > 0
    #     accept iff u < exp(-0.5 ln2) = 2^-0.5 = 0.7071
    dchi2 = 7.5 * np.log(2.0)
    common = dict(
        U_old=0.0, U_new=0.0, V_old=1.0, V_new=2.0, N=7, beta=1.0,
        pressure=0.0, chi2_old=0.0, chi2_new=dchi2,
    )
    assert npt_accept(
        **common, log_volume_proposal=True, rng=FixedRng(0.999999)
    )
    assert npt_accept(**common, log_volume_proposal=False, rng=FixedRng(0.70))
    assert not npt_accept(
        **common, log_volume_proposal=False, rng=FixedRng(0.71)
    )


def test_npt_jacobian_favours_expansion_at_zero_cost():
    # Pure entropy: expansion with no energy/chi2/pressure cost always accepts.
    assert npt_accept(
        0.0, 0.0, 1.0, 2.0, N=100, beta=1.0, pressure=0.0,
        rng=FixedRng(0.999999),
    )
    # and a large compression is (essentially) always rejected
    assert not npt_accept(
        0.0, 0.0, 2.0, 1.0, N=1000, beta=1.0, pressure=0.0,
        rng=FixedRng(1e-300),
    )


# --- unit conventions ---


def test_gpa_conversion_constant():
    # The driver converts pressure schedules from GPa to eV/Å³ via ase.units.
    from ase.units import GPa

    assert GPa * 160.2176634 == pytest.approx(1.0, rel=1e-6)


def test_kb_is_ev_per_kelvin():
    from ase.units import kB

    assert kB == pytest.approx(8.617333e-5, rel=1e-5)

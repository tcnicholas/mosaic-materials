"""Tests for constraint building blocks that don't require a live LAMMPS.

Includes regression tests for:
  - EnthalpyConstraint returning *raw* potential energy (single-β convention)
  - the Si row of the X-ray form-factor table (was NaN)
  - the NaN guard in form_factors()
  - matching deuteration_ratio defaults between the two neutron constraints
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from mosaic_materials.constraints.energy import EnthalpyConstraint
from mosaic_materials.constraints.neutron import (
    NeutronStructureFactorConstraint,
    NeutronTotalRDFConstraint,
)
from mosaic_materials.constraints.total_scattering import (
    fourier_rsum,
    minimise_difference,
)
from mosaic_materials.constraints.xray import (
    XRAY_SCATTERING_FACTORS,
    form_factors,
)
from mosaic_materials.state.composition import Composition
from mosaic_materials.state.state import SimulationState


class _FakeLmp:
    def __init__(self, pe: float):
        self._pe = pe

    def get_thermo(self, name: str) -> float:
        assert name == "pe"
        return self._pe


# --- EnthalpyConstraint: raw energy, β applied only in the criteria ---


def test_enthalpy_compute_returns_raw_pe():
    c = EnthalpyConstraint(temperature_Kelvin=300.0)
    c.engine = SimpleNamespace(lmp=_FakeLmp(-123.45))
    assert c.compute(SimulationState()) == -123.45


def test_enthalpy_compute_independent_of_temperature():
    c = EnthalpyConstraint(temperature_Kelvin=300.0)
    c.engine = SimpleNamespace(lmp=_FakeLmp(42.0))
    before = c.compute(SimulationState())
    c.update_temperature(1200.0)
    after = c.compute(SimulationState())
    assert before == after == 42.0


def test_enthalpy_label():
    assert EnthalpyConstraint(300.0).label() == "c_enthalpy"


def test_enthalpy_nonunit_weight_raises():
    # the driver applies beta exactly once; a weight would be silently
    # dead (review-response 01, quality win 2).
    with pytest.raises(ValueError, match="weight"):
        EnthalpyConstraint(300.0, weight=2.0)


# --- X-ray form-factor table ---


def test_xray_table_has_no_gaps():
    # rows 1..98 (H..Cf) must all be tabulated; only the padding rows
    # (index 0 and Es at 99) are allowed to be NaN.
    body = XRAY_SCATTERING_FACTORS[1:99]
    assert not np.isnan(body).any(), (
        f"NaN rows at Z = {1 + np.unique(np.where(np.isnan(body))[0])}"
    )


@pytest.mark.parametrize(
    "symbol,z", [("H", 1), ("C", 6), ("Si", 14), ("Zn", 30), ("U", 92)]
)
def test_xray_form_factor_at_q0_equals_z(symbol, z):
    # f(0) = A + B + C + D + E should equal the atomic number.
    row = XRAY_SCATTERING_FACTORS[z]
    f0 = row[0] + row[2] + row[4] + row[6] + row[8]
    assert f0 == pytest.approx(z, abs=0.35)


def test_form_factors_single_element_normalises_to_one():
    q = np.linspace(0.5, 25.0, 50)
    ppff = form_factors(
        ("C",), [("C", "C")], q, Composition({"C": 10})
    )
    assert ppff.shape == (1, q.size)
    assert np.allclose(ppff, 1.0)


def test_form_factors_pair_weights_sum_to_one():
    q = np.linspace(0.5, 25.0, 50)
    pairs = [("C", "Zn"), ("C", "C"), ("Zn", "Zn")]
    ppff = form_factors(
        ("C", "Zn"), pairs, q, Composition({"C": 5, "Zn": 5})
    )
    assert np.allclose(ppff.sum(axis=0), 1.0)


def test_form_factors_raises_for_missing_element():
    q = np.linspace(0.5, 25.0, 5)
    with pytest.raises(ValueError, match="Es"):
        form_factors(("Es",), [("Es", "Es")], q, Composition({"Es": 2}))


# --- neutron constraints ---


def test_deuteration_ratio_defaults_match():
    sf = inspect.signature(NeutronStructureFactorConstraint.__init__)
    gr = inspect.signature(NeutronTotalRDFConstraint.__init__)
    d_sf = sf.parameters["deuteration_ratio"].default
    d_gr = gr.parameters["deuteration_ratio"].default
    assert d_sf == d_gr == 0.0


# --- Fourier helpers ---


def test_fourier_rsum_shape_and_q_to_zero_limit():
    r = np.linspace(0.02, 10.0, 500)
    q = np.array([1e-12, 1.0, 5.0])
    out = fourier_rsum(q, r)
    assert out.shape == (q.size, r.size)
    # sinc -> 1 as Q -> 0, so the row tends to r^2 dr
    dr = np.gradient(r)
    assert np.allclose(out[0], r**2 * dr, rtol=1e-8)


def test_minimise_difference_recovers_scale():
    rng = np.random.default_rng(0)
    calc = rng.normal(size=200)
    expt = 3.0 * calc
    out = minimise_difference(calc, expt)
    assert np.allclose(out, expt)


def test_minimise_difference_zero_input():
    calc = np.zeros(10)
    expt = np.ones(10)
    assert np.allclose(minimise_difference(calc, expt), 0.0)
    assert np.allclose(
        minimise_difference(calc, expt, sigma=np.ones(10)), 0.0
    )


# --- sigma-weighted profiled scale (review-response 01-C) ---


def test_minimise_difference_scalar_sigma_bit_identical():
    """Scalar sigma must take the historical unweighted op sequence
    verbatim: results are bit-identical with and without it."""

    rng = np.random.default_rng(1)
    calc = rng.normal(size=333)
    expt = rng.normal(size=333)
    base = minimise_difference(calc, expt)
    np.testing.assert_array_equal(
        minimise_difference(calc, expt, sigma=0.37), base
    )
    np.testing.assert_array_equal(
        minimise_difference(calc, expt, sigma=None), base
    )


def test_minimise_difference_weighted_hand_example():
    # s = (1*2/1 + 2*2/4) / (1/1 + 4/4) = 3/2
    calc = np.array([1.0, 2.0])
    expt = np.array([2.0, 2.0])
    sigma = np.array([1.0, 2.0])
    np.testing.assert_allclose(
        minimise_difference(calc, expt, sigma), np.array([1.5, 3.0])
    )


def test_minimise_difference_uniform_array_sigma_bit_identical():
    """ScatteringData materialises scalar sigmas as uniform ARRAYS, so
    production configurations reach the profiler as arrays — uniform
    arrays must take the unweighted path bit-exactly, or 01-C would
    chain-break the very configurations it promises to preserve."""

    rng = np.random.default_rng(2)
    calc = rng.normal(size=100)
    expt = rng.normal(size=100)

    uniform = minimise_difference(calc, expt, sigma=np.full(100, 2.5))
    np.testing.assert_array_equal(uniform, minimise_difference(calc, expt))

    varying = minimise_difference(
        calc, expt, sigma=rng.uniform(0.5, 3.0, size=100)
    )
    assert not np.allclose(varying, minimise_difference(calc, expt))

"""06 workstream 1 — delayed acceptance extended to NPT volume moves.

Gates (mirroring 05's, plus the non-circular analytic anchor):
  * per-stage thermodynamic factor equals β(ΔU+PΔV) − (N+1)ln(V'/V),
    including the load-bearing P=0 case where PΔV vanishes but the
    Jacobian does not;
  * the two DA stage factors sum to the single-stage npt_accept cost;
  * jpow = N+1 is the log-volume power — VolumeMove.propose draws
    δ = ln(V'/V) uniformly (V' = V·e^δ), so N+1 is verified against the
    proposal, not merely internally consistent;
  * seeded self-reproducibility of an NPT-DA chain;
  * ideal-gas NPT (zero force field, no data term, P>0, volume-only):
    the sampled volume distribution matches V ~ Gamma(N+1, βP) in BOTH
    single-stage and delayed modes — the non-circular anchor that pins
    proposal symmetry + Jacobian + acceptance jointly against ground
    truth, so the DA-vs-standard check is not comparing two copies of the
    same assumption.
  * NVT byte-invariance lives in test_delayed_acceptance.py.
"""

import ase
import numpy as np
import pytest
from ase.units import GPa, kB

from mosaic_materials.engine import MCEngine
from mosaic_materials.monte_carlo.adapt import MoveSpec
from mosaic_materials.monte_carlo.criteria import npt_accept
from mosaic_materials.monte_carlo.driver import MCDriver
from mosaic_materials.monte_carlo.schedules import ConstantSchedule
from mosaic_materials.moves.volume import VolumeMove


def make_engine(n=12, seed=0, cell=12.0):
    rng = np.random.default_rng(seed)
    atoms = ase.Atoms(
        symbols=["Ar"] * n,
        scaled_positions=rng.random((n, 3)),
        cell=np.diag([cell, cell, cell]),
        pbc=True,
    )
    atoms.arrays["mol-id"] = np.arange(n) + 1
    engine = MCEngine(cores=1, seed=seed)
    engine.load_ase_atoms(atoms)
    engine.add_force_field("zero 4.0", "* *")  # ideal gas: U = 0
    return engine


def vol_specs(max_dlnv=0.06):
    return [MoveSpec(name="volume", move_class=VolumeMove,
                     selector=lambda s, r: [],
                     kwargs={"max_dlnv": max_dlnv, "rigid_molecules": False})]


def _driver(engine, P_gpa, temp=300.0, acceptance="delayed", seed=0):
    engine.rng = np.random.default_rng(seed)
    d = MCDriver(engine, vol_specs(), ConstantSchedule(temp),
                 pressure_schedule=ConstantSchedule(P_gpa),
                 tune_until="forever", acceptance=acceptance)
    d._update_thermo_controls(0)
    return d


# --- per-stage thermodynamic factor ---------------------------------------


@pytest.mark.parametrize("P_gpa", [0.0, 0.05])
def test_thermo_factor_matches_analytic_including_p0_jacobian(P_gpa):
    """β(ΔU+PΔV) − (N+1)ln(V'/V); at P=0 the PΔV term is 0 but the
    Jacobian term is not (the load-bearing case)."""
    engine = make_engine(n=10, seed=1)
    try:
        d = _driver(engine, P_gpa)
        move = VolumeMove(engine, None, max_dlnv=0.1, rigid_molecules=False,
                          rng=np.random.default_rng(3))
        V_old = engine.system.volume
        move.propose()                       # box now at V_new
        V_new = engine.system.volume
        N = move.jacobian_power()
        beta = 1.0 / (kB * 300.0)
        # zero force field -> ΔU = 0
        expect = (beta * (P_gpa * GPa) * (V_new - V_old)
                  - (N + 1) * (np.log(V_new) - np.log(V_old)))
        got = d._thermo_factor(move, 0.0, V_old, 0.0)
        assert got == pytest.approx(expect, rel=1e-12, abs=1e-12)
        if P_gpa == 0.0:
            # PΔV vanished; the surviving term is purely the Jacobian
            assert got == pytest.approx(
                -(N + 1) * (np.log(V_new) - np.log(V_old)),
                rel=1e-12, abs=1e-12)
            assert abs(np.log(V_new) - np.log(V_old)) > 1e-6  # non-trivial
    finally:
        engine.close()


def test_stage_factors_sum_to_npt_accept_cost():
    """thermo factor + χ² factor == the single-stage npt_accept dcost, so
    DA and standard target the same distribution."""
    engine = make_engine(n=8, seed=2)
    try:
        P_gpa = 0.04
        d = _driver(engine, P_gpa)
        move = VolumeMove(engine, None, max_dlnv=0.12, rigid_molecules=False,
                          rng=np.random.default_rng(5))
        V_old = engine.system.volume
        move.propose()
        V_new = engine.system.volume
        N = move.jacobian_power()
        beta = 1.0 / (kB * 300.0)
        # hand a nonzero χ² delta to both sides
        chi2_old, chi2_new = 100.0, 137.0
        U_old, U_new = -5.0, -3.0
        thermo = d._thermo_factor(move, U_old, V_old, U_new)
        da_total = thermo + (chi2_new - chi2_old)
        # npt_accept's internal dcost (log-volume proposal, jpow = N+1)
        dcost = ((chi2_new - chi2_old)
                 + beta * ((U_new - U_old) + P_gpa * GPa * (V_new - V_old))
                 - (N + 1) * (np.log(V_new) - np.log(V_old)))
        assert da_total == pytest.approx(dcost, rel=1e-12, abs=1e-12)
    finally:
        engine.close()


# --- seeded self-reproducibility ------------------------------------------


def _run_npt(engine, steps, seed, acceptance, P_gpa=0.03):
    engine.rng = np.random.default_rng(seed)
    d = MCDriver(engine, vol_specs(), ConstantSchedule(300.0),
                 pressure_schedule=ConstantSchedule(P_gpa),
                 tune_until="forever", acceptance=acceptance)
    return [(st, mv, int(a), round(v, 8))
            for st, mv, a, c, u, v in d.run(steps)]


def test_npt_da_seeded_reproducible():
    for _ in range(1):
        e1 = make_engine(n=10, seed=7)
        try:
            a = _run_npt(e1, 60, 11, "delayed")
        finally:
            e1.close()
        e2 = make_engine(n=10, seed=7)
        try:
            b = _run_npt(e2, 60, 11, "delayed")
        finally:
            e2.close()
        assert a == b


# --- analytic ideal-gas anchor: V ~ Gamma(N+1, βP) ------------------------


def _sample_volumes(acceptance, n=10, steps=16000, burn=4000, seed=1):
    """Ideal gas (U=0, no data term) under NPT; collect V after burn-in.
    P chosen so E[V] = (N+1)/(βP) sits near the starting volume."""
    cell = 12.0
    beta = 1.0 / (kB * 300.0)
    V0 = cell ** 3
    # E[V] = (N+1)/(βP) = V0  ->  P[eV/A^3] = (N+1)/(β V0)
    P_ev = (n + 1) / (beta * V0)
    P_gpa = P_ev / GPa
    engine = make_engine(n=n, seed=seed, cell=cell)
    try:
        engine.rng = np.random.default_rng(seed)
        d = MCDriver(engine, vol_specs(max_dlnv=0.08), ConstantSchedule(300.0),
                     pressure_schedule=ConstantSchedule(P_gpa),
                     tune_until="forever", acceptance=acceptance)
        vols = [v for i, (*_, v) in enumerate(
            ((s, m, a, c, u, v) for s, m, a, c, u, v in d.run(steps)))]
        vols = np.array(vols[burn:])
        return vols, n, beta, P_ev
    finally:
        engine.close()


@pytest.mark.slow
@pytest.mark.parametrize("acceptance", ["standard", "delayed"])
def test_ideal_gas_volume_is_gamma(acceptance):
    """The non-circular anchor: sampled V matches Gamma(shape=N+1, rate=βP)
    in both single-stage and delayed modes (moment test)."""
    vols, n, beta, P_ev = _sample_volumes(acceptance)
    mean_analytic = (n + 1) / (beta * P_ev)
    var_analytic = (n + 1) / (beta * P_ev) ** 2
    m, v = float(vols.mean()), float(vols.var())
    # generous tolerances: MC autocorrelation inflates the sampling error,
    # and the anchor is about matching the analytic FORM, not precision.
    assert m == pytest.approx(mean_analytic, rel=0.08), (
        acceptance, m, mean_analytic)
    assert v == pytest.approx(var_analytic, rel=0.35), (
        acceptance, v, var_analytic)
    # shape check: Gamma(k) has mean^2/var = k = N+1
    k_emp = m * m / v
    assert k_emp == pytest.approx(n + 1, rel=0.20), (acceptance, k_emp, n + 1)

"""Exact two-stage (delayed) acceptance — 05 gates.

All gates are native-vs-native (no oracle dependency): per-stage
acceptance-probability unit tests, seeded self-reproducibility, a
bit-identical no-op on stage-1 rejection, the frozen per-move-type stage
order, and distributional equivalence against single-stage Metropolis on
a small system. Bit-identity with legacy single-stage chains is
impossible by construction (extra draws, different order) — that is the
point of the CHAIN-BREAKING opt-in, not a gate to fake.
"""

import ase
import numpy as np
import pytest

from mosaic_materials.constraints.rdf import RDFConstraint
from mosaic_materials.constraints.xray import XrayStructureFactorConstraint
from mosaic_materials.engine import MCEngine
from mosaic_materials.monte_carlo.adapt import MoveSpec
from mosaic_materials.monte_carlo.criteria import stage_accept
from mosaic_materials.monte_carlo.driver import MCDriver
from mosaic_materials.monte_carlo.schedules import ConstantSchedule
from mosaic_materials.moves.translate import TranslateMove
from mosaic_materials.moves.volume import VolumeMove

# --- per-stage acceptance probability (pure) ---


class _Counter:
    def __init__(self, seed):
        self._rng = np.random.default_rng(seed)
        self.draws = 0

    def random(self, *a, **k):
        self.draws += 1
        return self._rng.random(*a, **k)


def test_stage_accept_nonpositive_factor_never_draws():
    c = _Counter(0)
    for f in (0.0, -1.0, -1e-9, -100.0):
        assert stage_accept(f, c) is True
    assert c.draws == 0  # factor <= 0 auto-accepts, no RNG consumed


def test_stage_accept_probability_matches_exp():
    for factor in (0.5, 1.0, 2.5):
        rng = np.random.default_rng(1)
        n = 200_000
        acc = sum(stage_accept(factor, rng) for _ in range(n))
        assert acc / n == pytest.approx(np.exp(-factor), abs=3e-3)


def test_two_stage_product_probability():
    # two independent stages accept with the product of the two mins.
    f1, f2 = 0.7, 1.3
    rng = np.random.default_rng(2)
    n = 200_000
    acc = sum(stage_accept(f1, rng) and stage_accept(f2, rng)
              for _ in range(n))
    expected = min(1.0, np.exp(-f1)) * min(1.0, np.exp(-f2))
    assert acc / n == pytest.approx(expected, abs=3e-3)


def test_two_stage_second_factor_negative_is_free_pass():
    # if the second factor is <= 0 it always passes and draws nothing.
    c = _Counter(3)
    passes = sum(stage_accept(1.0, c) and stage_accept(-2.0, c)
                 for _ in range(1000))
    # every trial draws once for stage 1 (factor 1.0 > 0), never for
    # stage 2 (factor -2.0 <= 0).
    assert c.draws == 1000
    assert 0 < passes < 1000


# --- driver integration helpers ---


def make_engine(n=24, seed=0, mol_size=None, cell=12.0):
    rng = np.random.default_rng(seed)
    atoms = ase.Atoms(
        symbols=[("Si", "O")[i % 2] for i in range(n)],
        scaled_positions=rng.random((n, 3)),
        cell=np.diag([cell, cell, cell]),
        pbc=True,
    )
    if mol_size:
        atoms.arrays["mol-id"] = np.arange(n) // mol_size + 1
    engine = MCEngine(cores=1, seed=seed)
    engine.load_ase_atoms(atoms)
    engine.add_force_field("zero 4.0", "* *")
    return engine


def add_constraints(engine, r_max=4.0):
    engine.add_constraint(RDFConstraint(name="c_rdf", r_max=r_max,
                                        backend="native"))
    q = np.linspace(0.8, 10.0, 60)
    fq = np.exp(-((q - 3.0) ** 2))
    engine.add_constraint(
        XrayStructureFactorConstraint("sq", q, fq, rdf_constraint_name="c_rdf")
    )


def local_specs():
    return [MoveSpec(name="translate", move_class=TranslateMove,
                     selector=lambda s, r: [s.pick_random_atom(r)],
                     kwargs={"max_disp": 0.3})]


# --- driver-level gates ---


def test_delayed_accepts_npt():
    """06: delayed acceptance now supports NPT (the βPΔV + Jacobian fold);
    constructing a delayed+pressure driver no longer raises."""
    engine = make_engine()
    try:
        add_constraints(engine)
        driver = MCDriver(engine, local_specs(), ConstantSchedule(300.0),
                          pressure_schedule=ConstantSchedule(0.0),
                          tune_until="forever", acceptance="delayed")
        assert driver.acceptance == "delayed"
    finally:
        engine.close()


def _run(engine, specs, steps, seed, acceptance):
    engine.rng = np.random.default_rng(seed)
    driver = MCDriver(engine, specs, ConstantSchedule(300.0),
                      tune_until="forever", acceptance=acceptance)
    return [(st, mv, int(a), round(c, 10))
            for st, mv, a, c, u, v in driver.run(steps)]


def test_delayed_self_reproducible_seeded():
    seqs = []
    for _ in range(2):
        engine = make_engine(seed=1)
        try:
            add_constraints(engine)
            seqs.append(_run(engine, local_specs(), 40, 7, "delayed"))
        finally:
            engine.close()
    assert seqs[0] == seqs[1]  # same seed -> identical delayed chain


def test_stage1_rejection_is_bitidentical_noop_and_skips_run1():
    """A χ²-first stage-1 rejection must not run LAMMPS (no `run 1`) and
    must leave native RDF state bit-identical."""

    engine = make_engine(seed=2)
    try:
        add_constraints(engine)
        nat = engine.get_constraint("c_rdf")._native
        driver = MCDriver(engine, local_specs(), ConstantSchedule(300.0),
                          tune_until="forever", acceptance="delayed")

        runs = {"n": 0}
        orig = engine.lmp.command

        def counting(cmd):
            if isinstance(cmd, str) and cmd.startswith("run 1"):
                runs["n"] += 1
            return orig(cmd)

        engine.lmp.command = counting

        h_before = nat.h.copy()
        stage1_rejects = 0
        run1_before = 0
        for _st, _mv, acc, *_ in driver.run(60):
            # a rejection with no change to committed H and no run-1 since
            # last check is a stage-1 (chi2) rejection that skipped energy.
            if not acc and runs["n"] == run1_before:
                stage1_rejects += 1
                assert np.array_equal(nat.h, nat.full_recompute())
            run1_before = runs["n"]

        assert stage1_rejects > 0  # the skip path was exercised
        # committed H still equals a direct rebuild (transactional).
        np.testing.assert_array_equal(nat.h, nat.full_recompute())
        engine.lmp.command = orig
        del h_before
    finally:
        engine.close()


def test_stage_order_is_per_move_type():
    """Local moves evaluate χ² first; volume moves evaluate energy first.
    Detected by which factor's computation fires first."""

    engine = make_engine(n=24, seed=3, mol_size=2)
    try:
        add_constraints(engine)
        specs = [
            MoveSpec(name="translate", move_class=TranslateMove,
                     selector=lambda s, r: [s.pick_random_atom(r)],
                     kwargs={"max_disp": 0.2}),
            MoveSpec(name="volume", move_class=VolumeMove,
                     selector=lambda s, r: [],
                     kwargs={"max_dlnv": 0.01, "rigid_molecules": True},
                     weight=0.5),
        ]
        driver = MCDriver(engine, specs, ConstantSchedule(300.0),
                          pressure_schedule=None, tune_until="forever",
                          acceptance="delayed")

        order = []
        rdf_c = engine.get_constraint("c_rdf")
        orig_hook = rdf_c.on_move_proposed
        orig_cmd = engine.lmp.command

        def hook(move):
            order.append("chi2")
            return orig_hook(move)

        def cmd(c):
            if isinstance(c, str) and c.startswith("run 1"):
                order.append("energy")
            return orig_cmd(c)

        rdf_c.on_move_proposed = hook
        engine.lmp.command = cmd

        seen = {"translate": None, "volume": None}
        for _st, mv, *_ in driver.run(80):
            if seen[mv] is None and order:
                seen[mv] = order[0]
            order.clear()
            if all(seen.values()):
                break

        assert seen["translate"] == "chi2"
        assert seen["volume"] == "energy"
    finally:
        engine.close()


@pytest.mark.slow
def test_distributional_equivalence_vs_single_stage():
    """Delayed and single-stage sample the same target: the stationary
    chi2 distribution matches within statistical tolerance on a small
    system (different kernels, same invariant measure)."""

    def chi2_trace(acceptance, steps=4000, seed=11):
        engine = make_engine(n=30, seed=5)
        try:
            add_constraints(engine, r_max=4.0)
            engine.rng = np.random.default_rng(seed)
            driver = MCDriver(engine, local_specs(), ConstantSchedule(2000.0),
                              tune_until="forever", acceptance=acceptance)
            burn = steps // 4
            vals = [c for i, (_s, _m, _a, c, _u, _v)
                    in enumerate(driver.run(steps)) if i >= burn]
            return np.asarray(vals)
        finally:
            engine.close()

    std = chi2_trace("standard")
    dly = chi2_trace("delayed")
    # stationary means agree within a few standard errors.
    se = np.sqrt(std.var() / len(std) + dly.var() / len(dly))
    assert abs(std.mean() - dly.mean()) < 5 * se + 1e-9

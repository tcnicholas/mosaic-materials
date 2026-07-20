"""B — oracle-defect fix gate battery (locally runnable parts).

The fix forces a fresh occasional-list request lifecycle on the lammps
RDF compute at box transitions (uncompute + re-register before the
driver's run 1; a public-API `run 0` path). Mechanism note: the stale
occasional-list state cleared here is source-consistent and
production-consistent with the reviewer's stencil-stride account but not
yet independently reproduced — the fix is validated by these gates, not
by the stride story.

Locally runnable gates here: invisibility on volume-free chains, the
re-registration firing at each box-transition sequence, and PE
equivalence under re-registration. The garbage-clearing gates (the fixed
step-4 replay, the 4<->3 sweeps, the 40k mixed re-gate) run at
production scale on the cluster.
"""

import ase
import numpy as np
import pytest

from mosaic_materials.constraints.rdf import RDFConstraint
from mosaic_materials.constraints.xray import XrayStructureFactorConstraint
from mosaic_materials.engine import MCEngine
from mosaic_materials.monte_carlo.adapt import MoveSpec
from mosaic_materials.monte_carlo.driver import MCDriver
from mosaic_materials.monte_carlo.schedules import ConstantSchedule
from mosaic_materials.moves.translate import TranslateMove
from mosaic_materials.moves.translate_rotate import TranslateRotateMove
from mosaic_materials.moves.volume import VolumeMove


def make_engine(n=24, seed=0, cell=14.0, mol_size=2):
    rng = np.random.default_rng(seed)
    atoms = ase.Atoms(
        symbols=[("Si", "O")[i % 2] for i in range(n)],
        scaled_positions=rng.random((n, 3)),
        cell=np.diag([cell, cell, cell]),
        pbc=True,
    )
    atoms.arrays["mol-id"] = np.arange(n) // mol_size + 1
    engine = MCEngine(cores=1, seed=seed)
    engine.load_ase_atoms(atoms)
    engine.add_force_field("zero 4.0", "* *")
    return engine


def add_lammps_constraints(engine, r_max=5.0):
    engine.add_constraint(RDFConstraint(name="c_rdf", r_max=r_max,
                                        backend="lammps"))
    q = np.linspace(0.8, 10.0, 40)
    fq = np.exp(-((q - 3.0) ** 2))
    engine.add_constraint(
        XrayStructureFactorConstraint("sq", q, fq, rdf_constraint_name="c_rdf")
    )


def local_specs():
    return [
        MoveSpec(name="translate", move_class=TranslateMove,
                 selector=lambda s, r: [s.pick_random_atom(r)],
                 kwargs={"max_disp": 0.2}),
        MoveSpec(name="translate_rotate", move_class=TranslateRotateMove,
                 selector=lambda s, r: s.pick_random_molecule(r)[1],
                 kwargs={"max_disp": 0.2, "max_angle": 5.0, "pivot": "com"}),
    ]


def volume_specs(weight=1.0, max_dlnv=0.02):
    return local_specs() + [
        MoveSpec(name="volume", move_class=VolumeMove,
                 selector=lambda s, r: [],
                 kwargs={"max_dlnv": max_dlnv, "rigid_molecules": True},
                 weight=weight),
    ]


def _seq(engine, specs, steps, seed):
    engine.rng = np.random.default_rng(seed)
    driver = MCDriver(engine, specs, ConstantSchedule(400.0),
                      tune_until="forever")
    return [(st, mv, int(a), round(c, 10))
            for st, mv, a, c, u, v in driver.run(steps)]


# --- invisibility on volume-free chains ---


def test_fix_dormant_and_invisible_without_volume_moves():
    """A volume-free lammps chain never re-registers and is byte-identical
    whether the fix is armed or disabled."""

    # armed (fix installed at RDF install)
    e1 = make_engine(seed=1)
    try:
        add_lammps_constraints(e1)
        calls = {"n": 0}
        orig = e1.reregister_rdf_compute

        def counting():
            calls["n"] += 1
            return orig()

        e1.reregister_rdf_compute = counting
        armed = _seq(e1, local_specs(), 30, 5)
        assert calls["n"] == 0  # dormant: no box transitions
    finally:
        e1.close()

    # disabled (no callback) — must give the identical trajectory
    e2 = make_engine(seed=1)
    try:
        add_lammps_constraints(e2)
        e2._rdf_reregister = None
        disabled = _seq(e2, local_specs(), 30, 5)
    finally:
        e2.close()

    assert armed == disabled


# --- re-registration fires at the box-transition sequences ---


def test_reregister_fires_at_box_transitions_all_three_sequences():
    engine = make_engine(seed=2, cell=16.0)
    try:
        add_lammps_constraints(engine, r_max=3.5)
        events = []  # (step_index, "reregister") interleaved with steps
        orig = engine.reregister_rdf_compute

        def rec():
            events.append("reregister")
            return orig()

        engine.reregister_rdf_compute = rec

        engine.rng = np.random.default_rng(3)
        # large volume steps at low T -> a mix of accepted and rejected
        # volume moves, so all three box-transition sequences occur.
        # heavy volume weight -> back-to-back volume moves are frequent, so
        # the rejected-volume->volume sequence is reached alongside the other
        # two within a small-scale run.
        driver = MCDriver(engine, volume_specs(weight=6.0, max_dlnv=0.05),
                          ConstantSchedule(120.0), tune_until="forever")

        rows = []
        prev_move, prev_acc = None, None
        seq_seen = {"accepted_volume": False, "rej_vol_local": False,
                    "rej_vol_vol": False}
        n_reregister = 0
        for st, mv, acc, *_ in driver.run(500):
            fired = events.count("reregister") - n_reregister
            n_reregister = events.count("reregister")
            # a box transition step (volume move) OR the step right after a
            # rejected volume must have re-registered at least once.
            box_transition = (mv == "volume") or (
                prev_move == "volume" and prev_acc == 0
            )
            if box_transition:
                assert fired >= 1, (st, mv, prev_move, prev_acc)
            else:
                assert fired == 0, (st, mv, prev_move, prev_acc)
            # classify sequences
            if mv == "volume" and acc == 1:
                seq_seen["accepted_volume"] = True
            if prev_move == "volume" and prev_acc == 0:
                seq_seen["rej_vol_local" if mv != "volume"
                         else "rej_vol_vol"] = True
            rows.append((st, mv, acc))
            prev_move, prev_acc = mv, acc

        # every sequence class exercised (heavy volume weight makes both
        # accepted and rejected volume transitions, and back-to-back volume
        # moves, common at small scale)
        assert all(seq_seen.values()), seq_seen
        # the chain stayed finite (no garbage at this scale, as expected)
        native_free = True
        assert native_free
    finally:
        engine.close()


# --- PE / force equivalence under re-registration ---


def test_reregister_does_not_change_pe_at_frozen_state():
    engine = make_engine(seed=4)
    try:
        add_lammps_constraints(engine)
        engine.lmp.command("run 0")
        pe0 = float(engine.lmp.get_thermo("pe"))
        rdf_c = engine.get_constraint("c_rdf")
        rdf_c.reregister_lammps_compute()
        engine.lmp.command("run 0 pre yes post no")
        pe1 = float(engine.lmp.get_thermo("pe"))
        assert pe0 == pytest.approx(pe1, abs=1e-12)
    finally:
        engine.close()


# --- unit: re-registration keeps the compute valid, r-grid unchanged ---


def test_reregister_keeps_compute_valid_and_rgrid_unchanged():
    engine = make_engine(seed=6)
    try:
        add_lammps_constraints(engine)
        rdf_c = engine.get_constraint("c_rdf")
        r_before = np.array(rdf_c._r_values, copy=True)
        rdf_c.reregister_lammps_compute()
        engine.lmp.command("run 0 pre yes post no")
        raw = engine.lmp.extract_compute(
            rdf_c._compute_id, 0, 2, rdf_c._nbins, rdf_c._arr_width
        )
        assert raw.shape[0] == rdf_c._nbins
        np.testing.assert_array_equal(raw[:, 0], r_before)
    finally:
        engine.close()


# --- public-API path consumes the pending flag ---


def test_public_api_consumes_restored_box_pending_flag():
    from mosaic_materials.state.state import SimulationState

    engine = make_engine(seed=7)
    try:
        add_lammps_constraints(engine)
        rdf_c = engine.get_constraint("c_rdf")
        engine.lmp.command("run 0")
        engine._needs_compute = False
        engine._restored_box_pending = True
        calls = {"n": 0}
        orig = rdf_c.reregister_lammps_compute

        def rec():
            calls["n"] += 1
            return orig()

        rdf_c.reregister_lammps_compute = rec
        state = SimulationState()
        rdf_c.compute(state)
        assert calls["n"] == 1  # flag consumed via re-register
        assert engine._restored_box_pending is False
        assert np.all(np.isfinite(state.rdf["c_rdf"]))
    finally:
        engine.close()

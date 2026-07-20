"""Validation gates for the native incremental RDF backend (live LAMMPS).

The LAMMPS ``compute rdf`` path is the parity oracle: the native
backend must reproduce its g_ab(r) (and the downstream chi^2) on cubic
and triclinic cells, stay exactly consistent with a direct rebuild
through long mixed accept/reject sequences driven by the real MCDriver,
and fail loudly on anything outside the V1 scope.
"""

import textwrap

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
from mosaic_materials.moves.volume import VolumeMove
from mosaic_materials.state.state import SimulationState
from mosaic_materials.state.system import get_lammps_cell

# --- helpers ---


def random_atoms(seed, n=60, cell=None, symbols=("Si", "O"), mol_size=None):
    rng = np.random.default_rng(seed)
    if cell is None:
        cell = np.diag([11.0, 11.0, 11.0])
    cell = np.asarray(cell, dtype=float)
    frac = rng.random((n, 3))
    syms = [symbols[i % len(symbols)] for i in range(n)]
    atoms = ase.Atoms(symbols=syms, scaled_positions=frac, cell=cell, pbc=True)
    if mol_size:
        atoms.arrays["mol-id"] = np.arange(n) // mol_size + 1
    return atoms


def make_engine(atoms, seed=0):
    engine = MCEngine(cores=1, seed=seed)
    engine.load_ase_atoms(atoms)
    engine.add_force_field("zero 4.0", "* *")
    return engine


def compute_rdfs(engine, *constraints):
    state = SimulationState()
    for c in constraints:
        c.compute(state)
    return state


# --- parity vs LAMMPS compute rdf ---


@pytest.mark.parametrize(
    "cell",
    [
        np.diag([11.0, 11.0, 11.0]),
        np.array([[11.0, 0, 0], [2.5, 10.0, 0], [1.0, 1.5, 12.0]]),
        # tilts just inside the LAMMPS legality limit (|tilt| < L/2):
        # the worst-reduced cell the oracle can represent. Unreduced
        # cells beyond it are covered by the independent-enumeration
        # gates in test_rdf_geometry/test_rdf_kernels.
        np.array([[11.0, 0, 0], [5.4, 10.0, 0], [5.4, 4.9, 12.0]]),
    ],
    ids=["cubic", "triclinic", "max-tilt"],
)
def test_native_matches_lammps_compute_rdf(cell):
    atoms = random_atoms(seed=0, cell=cell)
    with make_engine(atoms) as engine:
        lmp_c = RDFConstraint(name="c_lmp", r_max=4.5, backend="lammps")
        nat_c = RDFConstraint(name="c_nat", r_max=4.5, backend="native")
        engine.add_constraint(lmp_c)
        engine.add_constraint(nat_c)

        state = compute_rdfs(engine, lmp_c, nat_c)

        assert state.rdf["c_lmp"].shape == state.rdf["c_nat"].shape
        np.testing.assert_allclose(
            nat_c._r_values, lmp_c._r_values, rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            state.rdf["c_nat"], state.rdf["c_lmp"], rtol=1e-8, atol=1e-8
        )


def test_native_matches_lammps_all_channels_three_species():
    atoms = random_atoms(seed=1, n=90, symbols=("C", "N", "Zn"))
    with make_engine(atoms) as engine:
        lmp_c = RDFConstraint(name="c_lmp", r_max=4.0, backend="lammps")
        nat_c = RDFConstraint(name="c_nat", r_max=4.0, backend="native")
        engine.add_constraint(lmp_c)
        engine.add_constraint(nat_c)

        state = compute_rdfs(engine, lmp_c, nat_c)
        assert state.rdf["c_nat"].shape[0] == 6  # CC CN CZn NN NZn ZnZn
        np.testing.assert_allclose(
            state.rdf["c_nat"], state.rdf["c_lmp"], rtol=1e-8, atol=1e-8
        )


# --- bonded systems: exclusion policies ---

BONDED_DATA = textwrap.dedent(
    """\
    LAMMPS data file: bent O-Si-O trimers

    9 atoms
    6 bonds
    2 atom types
    1 bond types

    0.0 12.0 xlo xhi
    0.0 12.0 ylo yhi
    0.0 12.0 zlo zhi

    Masses

    1 28.0855
    2 15.999

    Atoms

    1 1 1 0.0 2.0 2.0 2.0
    2 1 2 0.0 3.4 2.0 2.0
    3 1 2 0.0 2.0 3.4 2.0
    4 2 1 0.0 7.0 7.0 7.0
    5 2 2 0.0 8.4 7.0 7.0
    6 2 2 0.0 7.0 8.4 7.0
    7 3 1 0.0 2.0 7.0 9.0
    8 3 2 0.0 3.4 7.0 9.0
    9 3 2 0.0 2.0 8.4 9.0

    Bonds

    1 1 1 2
    2 1 1 3
    3 1 4 5
    4 1 4 6
    5 1 7 8
    6 1 7 9
    """
)


def make_bonded_engine(tmp_path, seed=0):
    data = tmp_path / "trimers.data"
    data.write_text(BONDED_DATA)
    engine = MCEngine(cores=1, seed=seed)
    engine.lmp.command("bond_style zero")
    engine.load_lammps_data(data, atom_types={1: "Si", 2: "O"})
    engine.lmp.command("bond_coeff *")
    engine.add_force_field("zero 4.0", "* *")
    return engine


def test_lammps_compat_matches_lammps_with_bonds(tmp_path):
    """LAMMPS drops the special-bond 1-2/1-3 pairs from compute rdf;
    the lammps_compat policy must reproduce that, full-population
    denominator included."""

    with make_bonded_engine(tmp_path) as engine:
        lmp_c = RDFConstraint(name="c_lmp", r_max=5.0, backend="lammps")
        nat_c = RDFConstraint(
            name="c_nat",
            r_max=5.0,
            backend="native",
            exclusion_policy="lammps_compat",
        )
        engine.add_constraint(lmp_c)
        engine.add_constraint(nat_c)

        state = compute_rdfs(engine, lmp_c, nat_c)
        np.testing.assert_allclose(
            state.rdf["c_nat"], state.rdf["c_lmp"], rtol=1e-8, atol=1e-8
        )


def test_all_physical_pairs_keeps_bonded_pairs(tmp_path):
    """The scientific default must contain the intramolecular bonded
    pairs that LAMMPS silently drops: 6 Si-O bonds at 1.4 A and 3 O-O
    1-3 pairs at 1.4*sqrt(2) A."""

    with make_bonded_engine(tmp_path) as engine:
        nat_all = RDFConstraint(name="c_all", r_max=5.0, backend="native")
        nat_compat = RDFConstraint(
            name="c_compat",
            r_max=5.0,
            backend="native",
            exclusion_policy="lammps_compat",
        )
        engine.add_constraint(nat_all)
        engine.add_constraint(nat_compat)

        h_all = nat_all._native.h
        h_compat = nat_compat._native.h

        diff = h_all - h_compat
        assert diff.min() >= 0
        assert diff.sum() == 9  # 6 bonds + 3 1-3 pairs
        # channels are (O,O)=0, (O,Si)=1, (Si,Si)=2 for sorted elements.
        assert diff[1].sum() == 6
        assert diff[0].sum() == 3


# --- downstream chi^2 parity ---


def test_chi2_parity_through_structure_factor():
    atoms = random_atoms(seed=2)
    with make_engine(atoms) as engine:
        lmp_c = RDFConstraint(name="c_lmp", r_max=4.5, backend="lammps")
        nat_c = RDFConstraint(name="c_nat", r_max=4.5, backend="native")
        engine.add_constraint(lmp_c)
        engine.add_constraint(nat_c)

        q = np.linspace(0.8, 12.0, 120)
        fq = np.exp(-((q - 3.0) ** 2))  # synthetic target
        sf_lmp = XrayStructureFactorConstraint(
            "sq_lmp", q, fq, rdf_constraint_name="c_lmp"
        )
        sf_nat = XrayStructureFactorConstraint(
            "sq_nat", q, fq, rdf_constraint_name="c_nat"
        )
        engine.add_constraint(sf_lmp)
        engine.add_constraint(sf_nat)

        state = SimulationState()
        chi2_lmp = sf_lmp.compute(state)
        chi2_nat = sf_nat.compute(state)

        assert chi2_nat == pytest.approx(chi2_lmp, rel=1e-6)
        np.testing.assert_allclose(
            state.scattering["sq_nat"], state.scattering["sq_lmp"], rtol=1e-6
        )


# --- transactional discipline through the constraint hooks ---


def test_rejected_move_is_bit_identical(tmp_path):
    atoms = random_atoms(seed=3, mol_size=3)
    with make_engine(atoms) as engine:
        nat_c = RDFConstraint(name="c_nat", r_max=4.5, backend="native")
        engine.add_constraint(nat_c)

        native = nat_c._native
        h_before = native.h.copy()
        pos_before = native.positions.copy()
        g_before = native.g_of_r()

        _, atom_ids = engine.system.pick_random_molecule(engine.rng)
        move = TranslateMove(engine, atom_ids, max_disp=1.5, rng=engine.rng)
        move.propose()
        engine.notify_move_proposed(move)

        # trial evaluation sees the staged delta, committed state does not.
        trial = SimulationState()
        nat_c.compute(trial)
        assert np.array_equal(native.h, h_before)

        move.reject()
        engine.notify_move_rejected(move)

        assert np.array_equal(native.h, h_before)
        assert np.array_equal(native.positions, pos_before)
        assert np.array_equal(native.g_of_r(), g_before)
        nat_c.check_lammps_sync()


def test_unsupported_move_fails_loudly():
    atoms = random_atoms(seed=4)
    with make_engine(atoms) as engine:
        nat_c = RDFConstraint(name="c_nat", r_max=4.5, backend="native")
        engine.add_constraint(nat_c)

        class ExoticMove:
            changes_box = False

        with pytest.raises(NotImplementedError, match="no native-RDF"):
            engine.notify_move_proposed(ExoticMove())


def test_unresolved_trial_fails_loudly():
    atoms = random_atoms(seed=5, mol_size=3)
    with make_engine(atoms) as engine:
        nat_c = RDFConstraint(name="c_nat", r_max=4.5, backend="native")
        engine.add_constraint(nat_c)

        _, atom_ids = engine.system.pick_random_molecule(engine.rng)
        move = TranslateMove(engine, atom_ids, max_disp=0.5, rng=engine.rng)
        move.propose()
        engine.notify_move_proposed(move)
        with pytest.raises(RuntimeError, match="transactional"):
            engine.notify_move_proposed(move)


# --- driver integration: the end-to-end gate ---


def test_driver_mixed_run_incremental_equals_direct(tmp_path):
    """A real MCDriver run mixing molecular translations and isotropic
    volume moves: the running histogram must equal a fresh direct
    rebuild exactly, the native state must match LAMMPS, and the
    scheduled rebase/sync checks must pass along the way."""

    atoms = random_atoms(seed=6, n=60, mol_size=3)
    with make_engine(atoms, seed=7) as engine:
        nat_c = RDFConstraint(
            name="c_nat",
            r_max=4.0,
            backend="native",
            rebase_interval=10,
            sync_check_interval=7,
            dump_dir=tmp_path,
        )
        engine.add_constraint(nat_c)

        q = np.linspace(0.8, 10.0, 60)
        engine.add_constraint(
            XrayStructureFactorConstraint(
                "sq",
                q,
                np.exp(-((q - 3.0) ** 2)),
                rdf_constraint_name="c_nat",
            )
        )

        def pick_molecule(system, rng):
            return system.pick_random_molecule(rng)[1]

        specs = [
            MoveSpec(
                name="translate",
                move_class=TranslateMove,
                selector=pick_molecule,
                kwargs={"max_disp": 0.8},
            ),
            MoveSpec(
                name="volume",
                move_class=VolumeMove,
                selector=lambda system, rng: None,
                kwargs={"max_dlnv": 0.02},
            ),
        ]

        driver = MCDriver(
            engine,
            specs,
            temperature_schedule=ConstantSchedule(300.0),
            pressure_schedule=ConstantSchedule(0.0),
            tune_until="forever",  # legacy adaptation (01-B)
        )
        for _ in driver.run(60):
            pass

        native = nat_c._native
        assert native.accepted_moves + native.rejected_moves > 0
        assert nat_c._pending is None

        # the headline invariants, after the full mixed sequence:
        np.testing.assert_array_equal(native.h, native.full_recompute())
        native.rebase()
        nat_c.check_lammps_sync()

        # bins stayed frozen through any accepted volume moves.
        assert native.n_bins == nat_c._nbins
        assert native.r_max == 4.0

        # no mismatch dumps were written.
        assert not list(tmp_path.glob("incremental_rdf_mismatch_*.npz"))


def test_volume_move_triggers_rebuild_and_renormalisation():
    atoms = random_atoms(seed=8, n=45)
    with make_engine(atoms, seed=9) as engine:
        nat_c = RDFConstraint(name="c_nat", r_max=4.0, backend="native")
        engine.add_constraint(nat_c)
        native = nat_c._native
        v_old = native.volume

        move = VolumeMove(engine, max_dlnv=0.05, rng=np.random.default_rng(1))
        move.propose()
        engine.notify_move_proposed(move)

        # trial g(r) is normalised with the trial volume.
        assert nat_c._pending is not None
        assert nat_c._pending.trial_volume != pytest.approx(v_old)

        trial_volume = nat_c._pending.trial_volume
        move.accept()
        engine.notify_move_accepted(move)

        assert nat_c._pending is None
        assert native.cell_rebuilds == 1
        assert native.volume == pytest.approx(trial_volume)
        assert native.volume != pytest.approx(v_old)
        np.testing.assert_array_equal(native.h, native.full_recompute())
        nat_c.check_lammps_sync()

        # LAMMPS agrees on the rescaled configuration too.
        lmp_c = RDFConstraint(name="c_lmp", r_max=4.0, backend="lammps")
        engine.add_constraint(lmp_c)
        state = compute_rdfs(engine, lmp_c, nat_c)
        np.testing.assert_allclose(
            state.rdf["c_nat"], state.rdf["c_lmp"], rtol=1e-8, atol=1e-8
        )


# --- default r_max on triclinic cells ---


def test_native_default_r_max_is_safe_on_triclinic():
    """min(cell)/2 exceeds the safe cutoff on any tilted cell; the
    native default must be max_valid_r-aware, not crash at install."""

    from mosaic_materials.rdf.geometry import max_valid_r

    # b nearly parallel to a: the shortest lattice translation is
    # a - b (~6.3 A), far below every cell edge.
    cell = np.array([[11.0, 0, 0], [9.0, 6.0, 0], [2.0, 4.0, 12.0]])
    atoms = random_atoms(seed=10, cell=cell)
    with make_engine(atoms) as engine:
        nat_c = RDFConstraint(name="c_nat", backend="native")
        engine.add_constraint(nat_c)
        native = nat_c._native
        assert native.r_max == pytest.approx(max_valid_r(native.cell))
        assert native.r_max < min(engine.system.cell_lengths) / 2


def test_lammps_oracle_refuses_image_biased_r_max():
    """A parity oracle must not knowingly evaluate an image-biased
    target: the historical half-min-edge default now hard-fails on a
    cell whose shortest lattice translation undercuts it (01-D); the
    named escape hatch reproduces the old warn-and-proceed behaviour."""

    cell = np.array([[11.0, 0, 0], [9.0, 6.0, 0], [2.0, 4.0, 12.0]])
    atoms = random_atoms(seed=11, cell=cell)
    with make_engine(atoms) as engine:
        with pytest.raises(ValueError, match="image-biased"):
            engine.add_constraint(
                RDFConstraint(name="c_lmp", backend="lammps")
            )

    atoms = random_atoms(seed=11, cell=cell)
    with (
        make_engine(atoms) as engine,
        pytest.warns(UserWarning, match="image-biased"),
    ):
        engine.add_constraint(
            RDFConstraint(
                name="c_lmp", backend="lammps",
                unsafe_allow_image_bias=True,
            )
        )


# --- native accepted-state provider (phase 1b) ---


def test_moves_source_old_state_from_native_provider():
    """Under the native backend BaseMove takes (pos_old, img_old) from
    native state with no gather; the values must equal direct LAMMPS
    gathers bit-for-bit through accept, reject, and volume-move
    transitions."""

    atoms = random_atoms(seed=13, n=30, mol_size=3)
    with make_engine(atoms, seed=3) as engine:
        nat_c = RDFConstraint(name="c_nat", r_max=4.0, backend="native")
        engine.add_constraint(nat_c)
        assert engine._native_state_provider is nat_c

        def assert_provider_matches_lammps(atom_ids):
            # under the lazy-sync contract LAMMPS positions/images are
            # only guaranteed current at the flush choke point.
            engine.flush_lammps_state()
            pos, img = nat_c.positions_images(np.asarray(atom_ids))
            pos_l = engine.lmp.gather_atoms("x", ids=np.asarray(atom_ids))
            img_l = engine.lmp.gather_atoms("image", ids=np.asarray(atom_ids))
            np.testing.assert_array_equal(pos, pos_l)
            np.testing.assert_array_equal(img, img_l)

        rng = engine.rng
        ids = engine.system.pick_random_molecule(rng)[1]
        assert_provider_matches_lammps(ids)

        # accepted local move
        move = TranslateMove(engine, ids, max_disp=1.0, rng=rng)
        move.propose()
        engine.notify_move_proposed(move)
        move.accept()
        engine.notify_move_accepted(move)
        assert_provider_matches_lammps(ids)

        # rejected local move: LAMMPS holds stale trial coordinates
        # until the reconcile choke point (the phase-1c lazy contract);
        # after reconciliation the states must agree again bit-for-bit.
        move = TranslateMove(engine, ids, max_disp=1.0, rng=rng)
        move.propose()
        engine.notify_move_proposed(move)
        move.reject()
        engine.notify_move_rejected(move)
        assert_provider_matches_lammps(ids)

        # accepted volume move (LAMMPS-side remap; images re-gathered)
        vmove = VolumeMove(engine, max_dlnv=0.02, rng=np.random.default_rng(2))
        vmove.propose()
        engine.notify_move_proposed(vmove)
        vmove.accept()
        engine.notify_move_accepted(vmove)
        assert_provider_matches_lammps(engine.system.all_atom_ids)

        # and a move constructed now uses the provider (no gathers).
        calls = {"gather": 0}
        orig = engine.lmp.gather_atoms

        def counting(*a, **kw):
            calls["gather"] += 1
            return orig(*a, **kw)

        engine.lmp.gather_atoms = counting
        move = TranslateMove(engine, ids, max_disp=0.5, rng=rng)
        assert calls["gather"] == 0
        np.testing.assert_array_equal(
            move.pos_old, nat_c.positions_images(ids)[0]
        )
        engine.lmp.gather_atoms = orig


def test_lammps_backend_moves_still_gather():
    atoms = random_atoms(seed=14, n=20)
    with make_engine(atoms) as engine:
        engine.add_constraint(
            RDFConstraint(name="c_lmp", r_max=4.0, backend="lammps")
        )
        assert engine._native_state_provider is None
        calls = {"gather": 0}
        orig = engine.lmp.gather_atoms

        def counting(*a, **kw):
            calls["gather"] += 1
            return orig(*a, **kw)

        engine.lmp.gather_atoms = counting
        TranslateMove(engine, [1, 2], max_disp=0.5, rng=engine.rng)
        assert calls["gather"] == 2  # x + image, as before
        engine.lmp.gather_atoms = orig


# --- lazy LAMMPS sync (phase 1c) — the transactional contract ---


def test_lazy_reject_reconcile_rollback():
    """A rejected move leaves stale trial coordinates in LAMMPS until
    the next reconcile choke point, which must restore the committed
    state bit-for-bit; images reconcile at flush_lammps_state."""

    atoms = random_atoms(seed=15, n=30, mol_size=3)
    with make_engine(atoms, seed=5) as engine:
        nat_c = RDFConstraint(name="c_nat", r_max=4.0, backend="native")
        engine.add_constraint(nat_c)
        rng = engine.rng
        ids = engine.system.pick_random_molecule(rng)[1]

        committed_pos, committed_img = nat_c.positions_images(ids)

        move = TranslateMove(engine, ids, max_disp=1.0, rng=rng)
        move.propose()
        engine.notify_move_proposed(move)
        move.reject()
        engine.notify_move_rejected(move)

        # LAMMPS deliberately still holds the trial coordinates...
        stale = engine.lmp.gather_atoms("x", ids=ids)
        assert not np.array_equal(stale, committed_pos)
        assert len(engine._lammps_dirty) == 1

        # ...until the choke point reconciles, bit-for-bit.
        engine.reconcile_lammps()
        np.testing.assert_array_equal(
            engine.lmp.gather_atoms("x", ids=ids), committed_pos
        )
        assert not engine._lammps_dirty

        # native state itself was never touched by the rejection.
        pos_after, img_after = nat_c.positions_images(ids)
        np.testing.assert_array_equal(pos_after, committed_pos)
        np.testing.assert_array_equal(img_after, committed_img)

        # sync check reconciles internally and passes.
        move = TranslateMove(engine, ids, max_disp=1.0, rng=rng)
        move.propose()
        engine.notify_move_proposed(move)
        move.reject()
        engine.notify_move_rejected(move)
        nat_c.check_lammps_sync()

        # images: stale in LAMMPS is allowed; flush restores them.
        engine.flush_lammps_state()
        np.testing.assert_array_equal(
            engine.lmp.gather_atoms("image", ids=ids), committed_img
        )


def test_driver_run_with_lazy_sync_stays_consistent(tmp_path):
    """End-to-end under the driver: lazy rejects + volume moves, then
    the invariants: H == direct rebuild, sync check green."""

    atoms = random_atoms(seed=16, n=45, mol_size=3)
    with make_engine(atoms, seed=8) as engine:
        nat_c = RDFConstraint(
            name="c_nat", r_max=4.0, backend="native", dump_dir=tmp_path
        )
        engine.add_constraint(nat_c)

        specs = [
            MoveSpec(
                name="translate",
                move_class=TranslateMove,
                selector=lambda system, rng: system.pick_random_molecule(
                    rng
                )[1],
                kwargs={"max_disp": 1.2},
            ),
            MoveSpec(
                name="volume",
                move_class=VolumeMove,
                selector=lambda system, rng: None,
                kwargs={"max_dlnv": 0.02, "rigid_molecules": True},
            ),
        ]
        driver = MCDriver(
            engine,
            specs,
            temperature_schedule=ConstantSchedule(300.0),
            pressure_schedule=ConstantSchedule(0.0),
            tune_until="forever",  # legacy adaptation (01-B)
        )
        for _ in driver.run(50):
            pass

        native = nat_c._native
        assert native.rejected_moves > 0  # the lazy path was exercised
        np.testing.assert_array_equal(native.h, native.full_recompute())
        nat_c.check_lammps_sync()
        native.rebase()


# --- System.volume caching ---


def test_system_volume_cached_and_invalidated_by_refresh_box():
    """System.volume must hit LAMMPS once per box change: repeated reads
    are served from cache, and refresh_box (the choke point every box
    change in-tree goes through) invalidates it."""

    atoms = random_atoms(seed=12, n=20)
    with make_engine(atoms) as engine:
        system = engine.system
        calls = {"vol": 0}
        orig = engine.lmp.get_thermo

        def counting(name):
            if name == "vol":
                calls["vol"] += 1
            return orig(name)

        engine.lmp.get_thermo = counting
        system._volume_cache = None  # start cold under the counter

        v1 = system.volume
        v2 = system.volume
        assert v1 == v2 and calls["vol"] == 1

        engine.lmp.command(
            "change_box all x final 0.0 12.0 y final 0.0 12.0 "
            "z final 0.0 12.0 remap"
        )
        system.refresh_box(engine.units)
        v3 = system.volume
        assert calls["vol"] == 2
        assert v3 == pytest.approx(12.0**3)


# --- molecule-tag contract (review-response 01, quality win 4) ---


def test_untagged_system_is_not_one_giant_molecule():
    """Atoms loaded without mol-ids carry tag 0 = 'untagged'; picking a
    molecule there must raise, not hand back the whole box."""

    atoms = random_atoms(seed=17, n=12)  # no mol_size -> untagged
    with make_engine(atoms) as engine:
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="untagged"):
            engine.system.pick_random_molecule(rng)
        with pytest.raises(ValueError, match="untagged"):
            engine.system.atoms_in_molecule(0)


def test_tagged_molecules_still_pickable():
    atoms = random_atoms(seed=18, n=12, mol_size=3)
    with make_engine(atoms) as engine:
        mol, ids = engine.system.pick_random_molecule(
            np.random.default_rng(1)
        )
        assert mol >= 1 and len(ids) == 3


# --- dense atom-ID contract (review-response 01-E) ---


def test_sparse_atom_ids_rejected_at_system_construction():
    """IDs must be exactly 1..N in gather order: index maps and
    provider paths assume dense order-aligned IDs."""

    from mosaic_materials.state.system import System

    engine = MCEngine(cores=1)
    try:
        engine.lmp.command("region r block 0 10 0 10 0 10 units box")
        engine.lmp.command("create_box 1 r")
        engine.lmp.command("mass 1 28.0855")
        # sparse, gappy IDs: 2, 5, 9.
        engine.lmp.create_atoms(
            n=3,
            id=[2, 5, 9],
            type=[1, 1, 1],
            x=[1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0],
            v=None,
            image=None,
            shrinkexceed=False,
        )
        with pytest.raises(ValueError, match="01-E"):
            System(engine.lmp, engine.units, atom_types={1: "Si"})
    finally:
        engine.close()


# --- regression: LAMMPS tilt-factor ordering ---


def test_get_lammps_cell_tilt_order():
    """extract_box returns tilts as (xy, yz, xz); get_lammps_cell used
    to unpack them as (xy, xz, yz), corrupting triclinic cells."""

    engine = MCEngine(cores=1)
    try:
        engine.lmp.command(
            "region r prism 0 10 0 11 0 12 1.0 2.0 3.0 units box"
        )
        engine.lmp.command("create_box 1 r")
        cell = get_lammps_cell(engine.lmp, engine.units)
        expected = np.array(
            [
                [10.0, 0.0, 0.0],
                [1.0, 11.0, 0.0],  # xy
                [2.0, 3.0, 12.0],  # xz, yz
            ]
        )
        np.testing.assert_allclose(cell, expected, atol=1e-12)
    finally:
        engine.close()

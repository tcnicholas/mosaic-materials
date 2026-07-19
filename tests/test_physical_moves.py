"""Physical-move correctness (review-response 01-A).

A class of test distinct from RDF self-parity: RDF incremental-vs-direct
and LAMMPS parity all evaluate the *same* proposed configuration, so a
physically wrong proposal (orthorhombic unwrap arithmetic applied to a
skewed cell) passes every one of them. These tests check the proposal
itself: absolute displacements of a boundary-spanning molecule against
an independent unwrapped calculation, and the skew rejection at every
guarded entry point.
"""

import ase
import numpy as np
import pytest
from rdf_reference import enumerate_min_image

from mosaic_materials.engine import MCEngine
from mosaic_materials.monte_carlo.adapt import MoveSpec
from mosaic_materials.monte_carlo.driver import MCDriver
from mosaic_materials.monte_carlo.schedules import ConstantSchedule
from mosaic_materials.moves.rotate import RotateMove
from mosaic_materials.moves.translate import TranslateMove
from mosaic_materials.moves.utils import random_vector

CELL = np.diag([10.0, 12.0, 14.0])


def boundary_spanning_engine():
    """Three-atom rigid 'molecule' straddling the x=0 face, plus padding
    atoms so LAMMPS has a well-defined system."""

    positions = np.array(
        [
            [9.4, 6.0, 7.0],   # one side of the boundary
            [0.3, 6.0, 7.0],   # wrapped across (0.9 A away through the face)
            [9.9, 6.8, 7.0],
            [5.0, 2.0, 3.0],   # spectator molecule
            [5.8, 2.0, 3.0],
            [5.0, 2.8, 3.0],
        ]
    )
    atoms = ase.Atoms(
        symbols=["Si", "O", "O", "Si", "O", "O"],
        positions=positions,
        cell=CELL,
        pbc=True,
    )
    atoms.arrays["mol-id"] = np.array([1, 1, 1, 2, 2, 2])
    engine = MCEngine(cores=1, seed=11)
    engine.load_ase_atoms(atoms)
    engine.add_force_field("zero 4.0", "* *")
    return engine


def unwrapped(engine, ids):
    """Independent unwrapped coordinates: LAMMPS state, plain arithmetic."""

    pos = engine.lmp.gather_atoms("x", ids=np.asarray(ids))
    img = engine.lmp.gather_atoms("image", ids=np.asarray(ids))
    lengths = np.diag(np.asarray(engine.system.cell))
    return pos + img * lengths


def test_rigid_translation_of_boundary_spanning_molecule():
    """Every atom of the molecule must move by exactly the same vector,
    reproduced independently from the seeded RNG draws."""

    engine = boundary_spanning_engine()
    try:
        ids = engine.system.atoms_in_molecule(1)
        before = unwrapped(engine, ids)

        # replay the move's RNG draws independently to get THE expected
        # displacement (TranslateMove: direction from two uniforms, then
        # length = max_disp * uniform).
        rng_replay = np.random.default_rng(99)
        direction = random_vector(rng_replay.random(), rng_replay.random())
        expected = direction * (0.7 * rng_replay.random())

        move = TranslateMove(
            engine, ids, max_disp=0.7, rng=np.random.default_rng(99)
        )
        move.propose()
        after = unwrapped(engine, ids)

        displacements = after - before
        # rigid: all atoms displaced identically, by the replayed vector.
        np.testing.assert_allclose(
            displacements, np.tile(expected, (len(ids), 1)), atol=1e-12
        )
        # and the internal geometry is exactly preserved (min-image
        # distances via the independent enumeration reference).
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                d_before = enumerate_min_image(before[j] - before[i], CELL)[0]
                d_after = enumerate_min_image(after[j] - after[i], CELL)[0]
                assert d_after == pytest.approx(d_before, abs=1e-12)
    finally:
        engine.close()


def test_rotation_preserves_boundary_spanning_geometry():
    engine = boundary_spanning_engine()
    try:
        ids = engine.system.atoms_in_molecule(1)
        before = unwrapped(engine, ids)
        move = RotateMove(
            engine, ids, max_angle=25.0, pivot="centroid",
            rng=np.random.default_rng(5),
        )
        move.propose()
        after = unwrapped(engine, ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                d_before = np.linalg.norm(before[j] - before[i])
                d_after = np.linalg.norm(after[j] - after[i])
                assert d_after == pytest.approx(d_before, abs=1e-9)
        # the centroid is a fixed point of the rotation.
        np.testing.assert_allclose(
            after.mean(axis=0), before.mean(axis=0), atol=1e-9
        )
    finally:
        engine.close()


# --- skew rejection ---

TRICLINIC = np.array([[10.0, 0, 0], [3.0, 11.0, 0], [1.0, 2.0, 12.0]])


def triclinic_engine(with_molecules=False):
    rng = np.random.default_rng(0)
    atoms = ase.Atoms(
        symbols=["Si"] * 8,
        scaled_positions=rng.random((8, 3)),
        cell=TRICLINIC,
        pbc=True,
    )
    if with_molecules:
        atoms.arrays["mol-id"] = np.arange(8) // 2 + 1
    engine = MCEngine(cores=1)
    return engine, atoms


def test_driver_rejects_skewed_cell():
    engine, atoms = triclinic_engine()
    try:
        engine.load_ase_atoms(atoms)
        engine.add_force_field("zero 4.0", "* *")
        spec = MoveSpec(
            name="translate",
            move_class=TranslateMove,
            selector=lambda system, rng: [system.pick_random_atom(rng)],
            kwargs={"max_disp": 0.1},
        )
        with pytest.raises(ValueError, match="01-correctness-gate"):
            MCDriver(engine, [spec], ConstantSchedule(300.0))
    finally:
        engine.close()


def test_unwrap_rejects_skewed_cell():
    engine, atoms = triclinic_engine()
    try:
        engine.load_ase_atoms(atoms)
        with pytest.raises(ValueError, match="01-correctness-gate"):
            engine.system.unwrap()
    finally:
        engine.close()


def test_load_ase_atoms_with_molecules_rejects_skewed_cell():
    """load_ase_atoms unwraps molecular systems at load time; on a
    skewed cell that must now refuse rather than corrupt geometry."""

    engine, atoms = triclinic_engine(with_molecules=True)
    try:
        with pytest.raises(ValueError, match="01-correctness-gate"):
            engine.load_ase_atoms(atoms)
    finally:
        engine.close()

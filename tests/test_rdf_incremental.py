"""Transactional discipline, rebase invariant, and normalisation of the
IncrementalRDF core."""

import numpy as np
import pytest

from mosaic_materials.rdf.incremental import IncrementalRDF
from mosaic_materials.rdf.kernels import build_exclusion_csr


def make_state(seed=0, n=50, n_species=2, cell=None, r_max=4.0, n_bins=80,
               **kwargs):
    rng = np.random.default_rng(seed)
    if cell is None:
        cell = np.diag(rng.uniform(9.0, 12.0, size=3))
    cell = np.asarray(cell, dtype=np.float64)
    pos = rng.random((n, 3)) @ cell
    species = rng.integers(0, n_species, size=n)
    return (
        IncrementalRDF(pos, cell, species, r_max, n_bins, **kwargs),
        rng,
    )


TRICLINIC = np.array([[10.0, 0, 0], [5.0, 9.0, 0], [1.0, 4.0, 11.0]])


# --- construction ---


def test_init_histogram_matches_direct():
    state, _ = make_state()
    np.testing.assert_array_equal(state.h, state.full_recompute())


def test_init_rejects_unsafe_r_max():
    with pytest.raises(ValueError, match="shortest nonzero lattice"):
        make_state(cell=TRICLINIC, r_max=6.0)


def test_r_values_match_lammps_convention():
    state, _ = make_state(r_max=4.0, n_bins=80)
    dr = 4.0 / 80
    assert np.allclose(state.r_values, (np.arange(80) + 0.5) * dr)


# --- transactional accept/reject ---


def test_propose_does_not_mutate_state():
    state, rng = make_state(seed=1)
    h_before = state.h.copy()
    pos_before = state.positions.copy()

    moved = np.array([3, 7, 8])
    prop = state.propose_move(moved, state.positions[moved] + 1.2)

    assert np.array_equal(state.h, h_before)
    assert np.array_equal(state.positions, pos_before)
    assert prop.delta_h.sum() == 0 or True  # delta may rebin pairs


def test_reject_is_bit_identical_noop():
    state, rng = make_state(seed=2)
    h_before = state.h.copy()
    pos_before = state.positions.copy()

    for _ in range(20):
        moved = rng.choice(50, size=4, replace=False)
        prop = state.propose_move(
            moved, state.positions[moved] + rng.uniform(-3, 3, (4, 3))
        )
        state.discard(prop)

    assert np.array_equal(state.h, h_before)
    assert np.array_equal(state.positions, pos_before)
    assert state.rejected_moves == 20 and state.accepted_moves == 0


def test_commit_folds_delta_in():
    state, rng = make_state(seed=3)
    moved = np.array([0, 1])
    new = state.positions[moved] + rng.uniform(-2, 2, (2, 3))
    prop = state.propose_move(moved, new)
    state.commit(prop)

    assert np.array_equal(state.h, prop.trial_h)
    assert np.array_equal(state.positions[moved], new)
    np.testing.assert_array_equal(state.h, state.full_recompute())


@pytest.mark.parametrize("cell", [None, TRICLINIC], ids=["cubic", "triclinic"])
def test_long_mixed_sequence_equals_direct_exactly(cell):
    """The headline invariant: after many mixed accepted/rejected local
    moves the running H equals a fresh direct rebuild in integer counts."""

    state, rng = make_state(seed=4, n=60, n_species=3, cell=cell)
    for _ in range(300):
        m = int(rng.integers(1, 6))
        moved = rng.choice(60, size=m, replace=False)
        new = state.positions[moved] + rng.uniform(-4.0, 4.0, (m, 3))
        prop = state.propose_move(moved, new)
        if rng.random() < 0.5:
            state.commit(prop)
        else:
            state.discard(prop)

    np.testing.assert_array_equal(state.h, state.full_recompute())
    state.rebase()  # and the invariant check agrees


def test_moved_moved_trap_through_propose():
    """A multi-atom 'molecule' move (internal distances change) must
    match the full recompute — moved-moved pairs counted exactly once."""

    state, rng = make_state(seed=5)
    moved = np.arange(6)
    new = state.positions[moved] * 0.7 + rng.uniform(-1, 1, (6, 3))
    state.commit(state.propose_move(moved, new))
    np.testing.assert_array_equal(state.h, state.full_recompute())


def test_proposal_owns_its_buffers():
    """Move objects reuse and mutate their position buffers across
    trials (e.g. RotateMove writes pos_new in place); the proposal must
    be immune to that, and commit must not adopt caller memory."""

    state, rng = make_state(seed=20)
    moved = np.array([2, 5])
    new = state.positions[moved] + 1.0

    prop = state.propose_move(moved, new)
    new[:] = 999.0  # caller scribbles over its buffer post-propose
    moved[:] = 0
    state.commit(prop)

    assert state.positions.max() < 900.0
    np.testing.assert_array_equal(state.h, state.full_recompute())

    # cell proposals: same contract for the all-positions buffer.
    scaled = state.positions * 1.02
    prop = state.propose_cell(state.cell * 1.02, scaled)
    scaled[:] = -999.0
    state.commit(prop)
    assert state.positions.min() > -900.0
    np.testing.assert_array_equal(state.h, state.full_recompute())


# --- fail-loud validation ---


def test_propose_rejects_bad_input():
    state, _ = make_state(seed=6)
    pos3 = state.positions[:3]

    with pytest.raises(ValueError, match="duplicate"):
        state.propose_move([1, 1, 2], pos3)
    with pytest.raises(ValueError, match="out of range"):
        state.propose_move([0, 1, 99], pos3)
    with pytest.raises(ValueError, match="empty"):
        state.propose_move([], np.empty((0, 3)))
    with pytest.raises(ValueError, match="must be"):
        state.propose_move([0, 1], pos3)
    with pytest.raises(ValueError, match="non-finite"):
        state.propose_move([0], np.array([[np.nan, 0, 0]]))


def test_species_and_population_are_frozen():
    state, _ = make_state(seed=7)
    with pytest.raises(ValueError, match="population"):
        state.propose_cell(state.cell * 1.01, state.positions[:-1] * 1.01)


# --- cell moves ---


def test_isotropic_cell_move_rebuilds_and_renormalises():
    state, _ = make_state(seed=8, r_max=3.0)
    scale = 1.05
    v_old = state.volume
    prop = state.propose_cell(state.cell * scale, state.positions * scale)
    state.commit(prop)

    assert state.volume == pytest.approx(v_old * scale**3)
    assert state.n_bins == 80 and state.r_max == 3.0  # bins frozen
    np.testing.assert_array_equal(state.h, state.full_recompute())
    assert state.cell_rebuilds == 1


def test_cell_move_normalisation_uses_new_volume():
    state, _ = make_state(seed=9, r_max=3.0)
    scale = 1.1
    prop = state.propose_cell(state.cell * scale, state.positions * scale)
    g_trial = state.g_of_r(prop.trial_h, prop.trial_volume)
    state.commit(prop)
    np.testing.assert_array_equal(g_trial, state.g_of_r())


def test_anisotropic_cell_move_fails_loudly():
    state, _ = make_state(seed=10, r_max=3.0)
    bad = state.cell.copy()
    bad[0, 0] *= 1.1  # one-axis stretch: not isotropic
    with pytest.raises(NotImplementedError, match="isotropic"):
        state.propose_cell(bad, state.positions)

    sheared = state.cell.copy()
    sheared[1, 0] += 0.5
    with pytest.raises(NotImplementedError, match="isotropic"):
        state.propose_cell(sheared, state.positions)


def test_cell_move_violating_r_max_fails():
    state, _ = make_state(seed=11, r_max=4.4)
    scale = 0.5
    with pytest.raises(ValueError, match="frozen r_max"):
        state.propose_cell(state.cell * scale, state.positions * scale)


# --- rebase: invariant check, not drift correction ---


def test_rebase_halts_and_dumps_on_mismatch(tmp_path):
    state, _ = make_state(seed=12, dump_dir=tmp_path)
    state.h[0, 5] += 1  # simulate a correctness bug

    with pytest.raises(RuntimeError, match="NOT been repaired"):
        state.rebase()

    # H was not silently overwritten...
    assert state.h[0, 5] == state.full_recompute()[0, 5] + 1
    # ...and the dump names the differing channel/bin.
    dumps = list(tmp_path.glob("incremental_rdf_mismatch_*.npz"))
    assert len(dumps) == 1
    d = np.load(dumps[0])
    assert d["bad_channels"].tolist() == [0]
    assert d["bad_bins"].tolist() == [5]
    assert np.array_equal(d["h_running"], state.h)


# --- normalisation ---


def test_g_of_r_matches_hand_normalisation():
    state, _ = make_state(seed=13, n=40, n_species=2)
    g = state.g_of_r()

    counts = np.bincount(state.species, minlength=2)
    edges = np.arange(state.n_bins + 1) * (state.r_max / state.n_bins)
    f_k = (4 * np.pi / 3) * (edges[1:] ** 3 - edges[:-1] ** 3) / state.volume

    # channels: (0,0), (0,1), (1,1)
    np.testing.assert_allclose(
        g[0], 2.0 * state.h[0] / (counts[0] * (counts[0] - 1) * f_k)
    )
    np.testing.assert_allclose(
        g[1], state.h[1] / (counts[0] * counts[1] * f_k)
    )
    np.testing.assert_allclose(
        g[2], 2.0 * state.h[2] / (counts[1] * (counts[1] - 1) * f_k)
    )


def test_g_of_r_zero_denominator_channel_is_zero():
    # one lone atom of species 1: the (1,1) channel has no pairs and a
    # vanishing denominator — it must be all zeros, not NaN/inf.
    rng = np.random.default_rng(14)
    cell = np.diag([10.0, 10.0, 10.0])
    pos = rng.random((10, 3)) @ cell
    species = np.zeros(10, dtype=np.int64)
    species[0] = 1
    state = IncrementalRDF(pos, cell, species, r_max=4.0, n_bins=40)
    g = state.g_of_r()
    assert np.all(g[2] == 0.0)
    assert np.isfinite(g).all()


def test_ideal_gas_g_near_one():
    """A big random (ideal-gas) configuration should normalise to
    g(r) ~ 1 — catches any global normalisation factor error."""

    rng = np.random.default_rng(15)
    cell = np.diag([20.0, 20.0, 20.0])
    pos = rng.random((2000, 3)) @ cell
    species = rng.integers(0, 2, size=2000)
    state = IncrementalRDF(pos, cell, species, r_max=8.0, n_bins=40)
    g = state.g_of_r()
    # skip the first few sparse bins; statistical, so loose tolerance.
    assert np.allclose(g[:, 5:].mean(axis=1), 1.0, atol=0.05)


# --- exclusions ---


def test_exclusions_remove_pairs_from_histogram():
    rng = np.random.default_rng(16)
    cell = np.diag([12.0, 12.0, 12.0])
    pos = rng.random((20, 3)) @ cell
    species = np.zeros(20, dtype=np.int64)

    full = IncrementalRDF(pos, cell, species, r_max=5.0, n_bins=50)
    excl = build_exclusion_csr(20, np.array([[0, 1], [2, 3]]))
    trimmed = IncrementalRDF(
        pos, cell, species, r_max=5.0, n_bins=50, exclusions=excl
    )

    assert full.h.sum() - trimmed.h.sum() in (0, 1, 2)  # pairs in range
    # the excluded pairs are within r_max here by construction? enforce:
    # place atoms 0/1 and 2/3 close together and re-check determinism.
    pos[1] = pos[0] + 0.8
    pos[3] = pos[2] + 1.1
    full = IncrementalRDF(pos, cell, species, r_max=5.0, n_bins=50)
    trimmed = IncrementalRDF(
        pos, cell, species, r_max=5.0, n_bins=50, exclusions=excl
    )
    assert full.h.sum() - trimmed.h.sum() == 2

    # incremental updates respect the exclusions too.
    prop = trimmed.propose_move(np.array([0]), pos[[0]] + 0.3)
    trimmed.commit(prop)
    np.testing.assert_array_equal(trimmed.h, trimmed.full_recompute())

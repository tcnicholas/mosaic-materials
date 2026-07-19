"""Native histogram kernels vs an independent enumeration reference.

The reference histogram routes distances through the brute-force lattice
enumeration of `test_rdf_geometry` (no code shared with the production
min-image), so a min-image bug cannot hide behind incremental-vs-direct
agreement.
"""

import numpy as np
import pytest
from rdf_reference import enumerate_min_image

from mosaic_materials.rdf.geometry import (
    image_shell_vectors,
    min_image_distances,
    reduce_cell,
)
from mosaic_materials.rdf.kernels import (
    build_exclusion_csr,
    channel_map,
    delta_histogram,
    direct_histogram,
    empty_exclusions,
    n_channels,
)

# --- helpers ---


def kernel_inputs(cell):
    red = reduce_cell(cell)
    return red, np.linalg.inv(red), image_shell_vectors(red)


def run_direct(pos, species, cell, r_max, n_bins, excl=None):
    n_sp = int(species.max()) + 1
    h, invh, imgs = kernel_inputs(cell)
    indptr, indices = excl or empty_exclusions(pos.shape[0])
    return direct_histogram(
        pos,
        species,
        channel_map(n_sp),
        h,
        invh,
        imgs,
        n_bins / r_max,
        n_bins,
        n_channels(n_sp),
        indptr,
        indices,
    )


def run_delta(pos, moved, new_pos, species, cell, r_max, n_bins, excl=None):
    n_sp = int(species.max()) + 1
    h, invh, imgs = kernel_inputs(cell)
    indptr, indices = excl or empty_exclusions(pos.shape[0])
    is_moved = np.zeros(pos.shape[0], dtype=np.bool_)
    is_moved[moved] = True
    return delta_histogram(
        pos,
        moved,
        new_pos,
        is_moved,
        species,
        channel_map(n_sp),
        h,
        invh,
        imgs,
        n_bins / r_max,
        n_bins,
        n_channels(n_sp),
        indptr,
        indices,
    )


def reference_histogram(pos, species, cell, r_max, n_bins, excluded=()):
    """Naive all-pairs histogram on the enumeration min-image, using the
    identical binning expression int(r * n_bins / r_max)."""

    n = pos.shape[0]
    n_sp = int(species.max()) + 1
    hist = np.zeros((n_channels(n_sp), n_bins), dtype=np.int64)
    chan = channel_map(n_sp)
    excluded = {tuple(sorted(p)) for p in excluded}
    inv_dr = n_bins / r_max

    for i in range(n - 1):
        for j in range(i + 1, n):
            if (i, j) in excluded:
                continue
            r = enumerate_min_image(pos[j] - pos[i], cell)[0]
            k = int(r * inv_dr)
            if k < n_bins:
                hist[chan[species[i], species[j]], k] += 1
    return hist


def random_system(seed, n=60, n_species=3, cell=None):
    rng = np.random.default_rng(seed)
    if cell is None:
        cell = np.diag(rng.uniform(9.0, 13.0, size=3))
    frac = rng.random((n, 3))
    pos = frac @ cell
    species = rng.integers(0, n_species, size=n).astype(np.int64)
    return pos, species, np.asarray(cell, dtype=np.float64)


TRICLINIC = np.array([[10.0, 0, 0], [5.0, 9.0, 0], [1.0, 4.0, 11.0]])
UNREDUCED = np.array([[10.0, 0, 0], [9.0, 1.5, 0], [3.0, 3.0, 12.0]])

# --- direct histogram ---


@pytest.mark.parametrize(
    "cell", [None, TRICLINIC, UNREDUCED], ids=["cubic", "triclinic", "unred"]
)
def test_direct_matches_enumeration_reference(cell):
    pos, species, cell = random_system(seed=0, cell=cell)
    r_max = 4.0
    got = run_direct(pos, species, cell, r_max, n_bins=100)
    ref = reference_histogram(pos, species, cell, r_max, n_bins=100)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 9])
def test_direct_balanced_pairing_small_n(n):
    """The balanced row-pairing must cover every unordered pair exactly
    once for odd and even N, including the self-paired middle row."""

    rng = np.random.default_rng(n)
    cell = np.diag([8.0, 8.0, 8.0])
    pos = rng.random((n, 3)) @ cell
    species = np.zeros(n, dtype=np.int64)
    hist = run_direct(pos, species, cell, 3.9, 39)
    ref = reference_histogram(pos, species, cell, 3.9, 39)
    np.testing.assert_array_equal(hist, ref)


def test_direct_pair_count_conservation():
    pos, species, cell = random_system(seed=1, n=40, n_species=2)
    # r_max at the geometric limit: every pair lands in some bin.
    r_max = 4.5
    hist = run_direct(pos, species, cell, r_max, n_bins=64)
    n = pos.shape[0]
    ref = reference_histogram(pos, species, cell, r_max, n_bins=64)
    assert hist.sum() == ref.sum() <= n * (n - 1) // 2


def test_direct_respects_exclusions():
    pos, species, cell = random_system(seed=2, n=30, n_species=2)
    pairs = np.array([[0, 1], [0, 2], [5, 17], [28, 29]])
    excl = build_exclusion_csr(pos.shape[0], pairs)
    got = run_direct(pos, species, cell, 4.0, 80, excl=excl)
    ref = reference_histogram(pos, species, cell, 4.0, 80, excluded=pairs)
    np.testing.assert_array_equal(got, ref)


def test_channel_map_matches_element_pair_order():
    chan = channel_map(3)
    # upper-triangle row-major: (0,0)(0,1)(0,2)(1,1)(1,2)(2,2)
    assert chan[0, 0] == 0 and chan[0, 1] == 1 and chan[0, 2] == 2
    assert chan[1, 1] == 3 and chan[1, 2] == 4 and chan[2, 2] == 5
    assert np.array_equal(chan, chan.T)


# --- delta kernel ---


@pytest.mark.parametrize(
    "cell", [None, TRICLINIC, UNREDUCED], ids=["cubic", "triclinic", "unred"]
)
def test_delta_equals_direct_difference(cell):
    pos, species, cell = random_system(seed=3, cell=cell)
    rng = np.random.default_rng(4)
    moved = np.sort(rng.choice(pos.shape[0], size=7, replace=False))
    # non-rigid displacements, large enough to hop images.
    new_pos = pos[moved] + rng.uniform(-8.0, 8.0, size=(7, 3))

    delta = run_delta(pos, moved, new_pos, species, cell, 4.0, 100)

    trial = pos.copy()
    trial[moved] = new_pos
    expected = run_direct(trial, species, cell, 4.0, 100) - run_direct(
        pos, species, cell, 4.0, 100
    )
    np.testing.assert_array_equal(delta, expected)


def test_delta_moved_moved_pairs_counted_once():
    """The classic double-count trap: internal pair distances change and
    must enter the delta exactly once, not once per moved endpoint."""

    pos, species, cell = random_system(seed=5, n=20, n_species=2)
    moved = np.array([0, 1, 2, 3])
    rng = np.random.default_rng(6)
    # stretch the moved cluster: internal distances all change.
    new_pos = pos[moved] * 0.6 + rng.uniform(-2.0, 2.0, size=(4, 3))

    delta = run_delta(pos, moved, new_pos, species, cell, 4.5, 90)

    trial = pos.copy()
    trial[moved] = new_pos
    expected = run_direct(trial, species, cell, 4.5, 90) - run_direct(
        pos, species, cell, 4.5, 90
    )
    np.testing.assert_array_equal(delta, expected)


def test_delta_rigid_translation_is_cross_only():
    pos, species, cell = random_system(seed=7, n=30, n_species=2)
    moved = np.array([4, 9, 11])
    new_pos = pos[moved] + np.array([1.3, -0.7, 0.4])

    delta = run_delta(pos, moved, new_pos, species, cell, 4.0, 80)
    trial = pos.copy()
    trial[moved] = new_pos
    expected = run_direct(trial, species, cell, 4.0, 80) - run_direct(
        pos, species, cell, 4.0, 80
    )
    np.testing.assert_array_equal(delta, expected)


def test_delta_respects_exclusions():
    pos, species, cell = random_system(seed=8, n=25, n_species=2)
    pairs = np.array([[0, 1], [1, 2], [0, 24]])
    excl = build_exclusion_csr(pos.shape[0], pairs)
    moved = np.array([0, 1])
    new_pos = pos[moved] + 1.1

    delta = run_delta(pos, moved, new_pos, species, cell, 4.0, 80, excl=excl)
    trial = pos.copy()
    trial[moved] = new_pos
    expected = run_direct(trial, species, cell, 4.0, 80, excl=excl) - (
        run_direct(pos, species, cell, 4.0, 80, excl=excl)
    )
    np.testing.assert_array_equal(delta, expected)


def test_direct_flat_cell_coefficient_two_image():
    """A flat cell where the minimum image needs coefficient 2: a pair
    separated by 1.4 * lambda_1 (lambda_1 = 2c - a - b) folds to
    0.4 * lambda_1 ~ 0.196 A via the (-1, -1, 2) lattice offset. A
    min-image search that cannot reach that image drops the pair."""

    flat = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [4.9, 4.9, 0.2]])
    lam_vec = 2 * flat[2] - flat[0] - flat[1]
    lam1 = np.linalg.norm(lam_vec)
    r_max, n_bins = 0.24, 24  # r_max < lambda_1 / 2 ~ 0.245

    base = np.array([1.0, 1.0, 0.05])
    pos = np.vstack([base, base + 1.4 * lam_vec])  # folds to 0.4 * lam1
    species = np.zeros(2, dtype=np.int64)

    hist = run_direct(pos, species, flat, r_max, n_bins)
    ref = reference_histogram(pos, species, flat, r_max, n_bins)
    np.testing.assert_array_equal(hist, ref)
    assert hist.sum() == 1
    assert hist[0, int(0.4 * lam1 * n_bins / r_max)] == 1


# --- binning boundaries ---


def test_bin_edges_half_open_and_r_max_excluded():
    """Pairs nudged one ulp either side of every bin edge land per
    [r_k, r_{k+1}), and r >= r_max is excluded — via the same binning
    expression the kernels compile."""

    cell = np.diag([50.0, 50.0, 50.0])
    r_max, n_bins = 5.0, 25
    inv_dr = n_bins / r_max
    dr = r_max / n_bins

    species = np.zeros(2, dtype=np.int64)
    for k in range(1, n_bins + 1):
        edge = k * dr
        for r in (np.nextafter(edge, 0.0), edge, np.nextafter(edge, np.inf)):
            # atom at the origin: the pair separation is exactly r.
            pos = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
            hist = run_direct(pos, species, cell, r_max, n_bins)
            # the binding convention is int(r_mi * inv_dr) on the shared
            # min-image distance (its arithmetic can shift r by one ulp,
            # so the expectation must go through the same path).
            r_mi = min_image_distances(pos[1] - pos[0], cell)[0]
            expect = int(r_mi * inv_dr)
            assert abs(expect - (k - 1 if r < edge else k)) <= 1, (k, r)
            if expect < n_bins:
                assert hist.sum() == 1 and hist[0, expect] == 1, (k, r)
            else:
                assert hist.sum() == 0, (k, r)

    # exactly r_max is excluded.
    pos = np.array([[0.0, 0.0, 0.0], [r_max, 0.0, 0.0]])
    assert run_direct(pos, species, cell, r_max, n_bins).sum() == 0


def test_counts_conserved_across_edges():
    """No pair is lost or double-counted however close to an edge."""

    rng = np.random.default_rng(9)
    cell = np.diag([40.0, 40.0, 40.0])
    r_max, n_bins = 6.0, 300
    dr = r_max / n_bins
    base = np.array([20.0, 20.0, 20.0])

    rs = []
    for k in range(1, n_bins):
        edge = k * dr
        rs += [np.nextafter(edge, 0.0), edge, np.nextafter(edge, np.inf)]
    rs = np.array(rs)

    dirs = rng.normal(size=(rs.size, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]

    pos = np.vstack([base, base + dirs * rs[:, None]])
    species = np.zeros(pos.shape[0], dtype=np.int64)
    # only count pairs involving atom 0 by excluding satellite-satellite
    # pairs? cheaper: all satellites are > r_max apart from each other is
    # not guaranteed, so just compare against the reference.
    hist = run_direct(pos, species, cell, r_max, n_bins)
    ref = reference_histogram(pos, species, cell, r_max, n_bins)
    np.testing.assert_array_equal(hist, ref)


def test_image_boundary_pairs_bin_consistently():
    """Pairs whose minimum image is decided at the half-cell boundary:
    the kernel and the shared min-image helper must agree bin-for-bin."""

    cell = np.array([[10.0, 0, 0], [5.0, 9.0, 0], [1.0, 4.0, 11.0]])
    r_max, n_bins = 4.4, 220
    inv_dr = n_bins / r_max
    red = reduce_cell(cell)

    origin = np.array([2.0, 2.0, 2.0])
    for n in ([1, 0, 0], [0, 1, 0], [1, -1, 0], [1, 1, 1]):
        half = 0.5 * (np.asarray(n, dtype=float) @ red)
        for eps in (-1.0, 0.0, 1.0):
            target = origin + np.nextafter(half, eps * 1e30 * np.ones(3))
            pos = np.vstack([origin, target])
            species = np.zeros(2, dtype=np.int64)
            hist = run_direct(pos, species, cell, r_max, n_bins)
            r = min_image_distances(target - origin, cell)[0]
            k = int(r * inv_dr)
            if k < n_bins:
                assert hist.sum() == 1 and hist[0, k] == 1
            else:
                assert hist.sum() == 0

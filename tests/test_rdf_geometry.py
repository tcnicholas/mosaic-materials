"""Triclinic minimum-image geometry vs independent lattice enumeration.

The incremental and direct native histograms share one min-image
function, so incremental-vs-direct parity cannot catch a min-image bug.
These tests compare against a brute-force enumeration over a wide shell
of raw-basis lattice translations — sharing no code with the production
kernel — on reduced, deliberately unreduced, and pathological cells.
"""

import numpy as np
import pytest
from rdf_reference import enumerate_min_image, enumerate_shortest_vector

from mosaic_materials.rdf.geometry import (
    image_shell_vectors,
    max_valid_r,
    min_image_distances,
    reduce_cell,
    shortest_lattice_vector,
)


def random_unimodular(rng, n_shears=6):
    """Product of random elementary shears: integer, det = +1."""

    u = np.eye(3, dtype=np.int64)
    for _ in range(n_shears):
        i, j = rng.choice(3, size=2, replace=False)
        s = np.eye(3, dtype=np.int64)
        s[i, j] = rng.integers(-2, 3)
        u = u @ s
    return u


def random_cells(seed, n=25):
    """Reduced-ish random cells and unimodular-scrambled versions."""

    rng = np.random.default_rng(seed)
    cells = []
    for _ in range(n):
        base = np.diag(rng.uniform(8.0, 15.0, size=3))
        base[1, 0] = rng.uniform(-4.0, 4.0)
        base[2, 0] = rng.uniform(-4.0, 4.0)
        base[2, 1] = rng.uniform(-4.0, 4.0)
        cells.append(("reduced-ish", base))
        cells.append(("unreduced", random_unimodular(rng) @ base))
    return cells


# --- reduce_cell ---


@pytest.mark.parametrize("kind,cell", random_cells(seed=0, n=10))
def test_reduce_cell_spans_same_lattice(kind, cell):
    red = reduce_cell(cell)
    m = cell @ np.linalg.inv(red)
    assert np.allclose(m, np.rint(m), atol=1e-8), kind
    assert abs(abs(np.linalg.det(np.rint(m))) - 1.0) < 1e-8
    assert np.isclose(abs(np.linalg.det(red)), abs(np.linalg.det(cell)))


def test_reduce_cell_shortens_scrambled_basis():
    cell = np.array([[10.0, 0, 0], [9.0, 1.0, 0], [3.0, 3.0, 12.0]])
    red = reduce_cell(cell)
    # a - b = (1, -1, 0) is shorter than either input vector.
    assert np.linalg.norm(red, axis=1).max() <= 13.0


def test_reduce_cell_rejects_singular():
    with pytest.raises(ValueError, match="singular"):
        reduce_cell(np.array([[1.0, 0, 0], [2.0, 0, 0], [0, 0, 1.0]]))


# --- shortest lattice vector / r_max bound ---


@pytest.mark.parametrize("kind,cell", random_cells(seed=1, n=15))
def test_shortest_lattice_vector_matches_enumeration(kind, cell):
    assert shortest_lattice_vector(cell) == pytest.approx(
        enumerate_shortest_vector(cell), rel=1e-12
    ), kind


def test_max_valid_r_is_not_half_min_edge():
    # a - b is far shorter than any basis vector: half the shortest cell
    # edge would be a wrong (too large) cutoff.
    cell = np.array([[10.0, 0, 0], [9.0, 1.0, 0], [0, 0, 12.0]])
    assert max_valid_r(cell) == pytest.approx(np.sqrt(2.0) / 2)
    assert max_valid_r(cell) < 0.5 * np.linalg.norm(cell, axis=1).min()


def test_max_valid_r_cubic():
    assert max_valid_r(np.eye(3) * 12.0) == pytest.approx(6.0)


# --- image shell ---


def test_image_shell_collapses_for_orthorhombic():
    imgs = image_shell_vectors(np.diag([10.0, 11.0, 12.0]))
    assert imgs.shape == (1, 3)
    assert np.all(imgs == 0.0)


def test_image_shell_full_for_triclinic():
    cell = reduce_cell(
        np.array([[10.0, 0, 0], [3.0, 11.0, 0], [2.0, 2.0, 12.0]])
    )
    imgs = image_shell_vectors(cell)
    assert imgs.shape == (27, 3)
    assert np.all(imgs[0] == 0.0)


# --- minimum image vs enumeration ---


@pytest.mark.parametrize("kind,cell", random_cells(seed=2, n=12))
def test_min_image_matches_enumeration(kind, cell):
    rng = np.random.default_rng(3)
    # raw displacements far outside the cell to exercise the folding.
    deltas = rng.uniform(-40.0, 40.0, size=(400, 3))
    got = min_image_distances(deltas, cell)
    ref = enumerate_min_image(deltas, cell)
    assert np.allclose(got, ref, rtol=0.0, atol=1e-9), kind


def test_ortho_specialisation_bitwise_equals_generic_path():
    """The diagonal fast path inside _min_image_r2 must be bit-identical
    to the generic 3x3 path on the same cell: force the generic branch
    by handing it the full 27-image shell of the diagonal cell."""

    from mosaic_materials.rdf.geometry import _min_image_batch

    cell = np.diag([10.0, 13.0, 17.0])
    invcell = np.linalg.inv(cell)
    imgs_fast = image_shell_vectors(cell)  # single zero row -> fast path
    assert imgs_fast.shape == (1, 3)
    rng27 = np.arange(-1, 2)
    ns = np.array(np.meshgrid(rng27, rng27, rng27)).T.reshape(-1, 3)
    imgs_generic = (ns @ cell).astype(np.float64)  # 27 rows -> generic

    rng = np.random.default_rng(7)
    deltas = rng.uniform(-40.0, 40.0, size=(500, 3))
    # boundary probes: half-edges and their ulp neighbours, plus exact
    # zeros and negative-zero components.
    probes = []
    for frac in (0.5, -0.5, 1.0, 1.5):
        base = frac * np.diag(cell)
        probes += [base, np.nextafter(base, -np.inf),
                   np.nextafter(base, np.inf)]
    probes += [np.array([0.0, -0.0, 5.0]), np.array([-0.0, -0.0, -0.0])]
    deltas = np.vstack([deltas, probes])

    out_fast = np.empty(len(deltas))
    out_generic = np.empty(len(deltas))
    d = np.ascontiguousarray(deltas, dtype=np.float64)
    _min_image_batch(d, cell, invcell, imgs_fast, out_fast)
    _min_image_batch(d, cell, invcell, imgs_generic, out_generic)
    # bitwise, not approx: the specialisation must not change a single ulp.
    np.testing.assert_array_equal(out_fast, out_generic)


def test_min_image_orthorhombic_matches_enumeration():
    cell = np.diag([10.0, 14.0, 17.0])
    rng = np.random.default_rng(4)
    deltas = rng.uniform(-30.0, 30.0, size=(200, 3))
    assert np.allclose(
        min_image_distances(deltas, cell),
        enumerate_min_image(deltas, cell),
        atol=1e-9,
    )


def test_min_image_competing_image_boundaries():
    """Displacements straddling the half-lattice-translation boundary,
    nudged by one ulp to either side, must match enumeration exactly."""

    cells = [
        np.diag([10.0, 12.0, 14.0]),
        np.array([[10.0, 0, 0], [5.0, 9.0, 0], [1.0, 4.0, 11.0]]),
        np.array([[10.0, 0, 0], [9.0, 1.0, 0], [3.0, 3.0, 12.0]]),
    ]
    for cell in cells:
        red = reduce_cell(cell)
        deltas = []
        for n in ([1, 0, 0], [0, 1, 0], [1, -1, 0], [1, 1, 1], [1, 1, -1]):
            half = 0.5 * (np.asarray(n, dtype=float) @ red)
            for eps in (-1, 0, 1):
                deltas.append(np.nextafter(half, eps * 1e30 * np.ones(3)))
        deltas = np.array(deltas)
        got = min_image_distances(deltas, cell)
        ref = enumerate_min_image(deltas, cell)
        assert np.allclose(got, ref, rtol=0.0, atol=1e-9)


FLAT = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [4.9, 4.9, 0.2]])
"""A flat cell whose shortest lattice vector needs coefficient 2:
lambda_1 = 2c - a - b = (-0.2, -0.2, 0.4) ~ 0.49 — the class of cell
that defeats naive (single-pass) pairwise-reduction claims."""


def test_flat_cell_shortest_vector_needs_coefficient_two():
    lam1 = np.linalg.norm(2 * FLAT[2] - FLAT[0] - FLAT[1])
    assert lam1 == pytest.approx(np.sqrt(0.24))
    assert shortest_lattice_vector(FLAT) == pytest.approx(lam1, rel=1e-12)
    assert enumerate_shortest_vector(FLAT) == pytest.approx(lam1, rel=1e-12)
    assert max_valid_r(FLAT) == pytest.approx(lam1 / 2)
    # Minkowski reduction must surface lambda_1 as a basis vector.
    red = reduce_cell(FLAT)
    assert np.linalg.norm(red, axis=1).min() == pytest.approx(lam1)


def test_flat_cell_min_image_matches_enumeration():
    rng = np.random.default_rng(6)
    deltas = rng.uniform(-30.0, 30.0, size=(400, 3))
    got = min_image_distances(deltas, FLAT)
    ref = enumerate_min_image(deltas, FLAT)
    assert np.allclose(got, ref, rtol=0.0, atol=1e-9)

    # probes along the coefficient-2 direction, straddling half-lambda_1.
    lam_vec = 2 * FLAT[2] - FLAT[0] - FLAT[1]
    probes = []
    for t in (0.3, 0.5, 0.7, 1.0, 1.4, 2.5):
        for eps in (-1, 0, 1):
            probes.append(np.nextafter(t * lam_vec, eps * 1e30 * np.ones(3)))
    probes = np.array(probes)
    assert np.allclose(
        min_image_distances(probes, FLAT),
        enumerate_min_image(probes, FLAT),
        rtol=0.0,
        atol=1e-9,
    )


def test_min_image_shorter_combination_than_any_basis_vector():
    """A cell whose shortest lattice vector is a - b: componentwise
    rounding alone (no image search) would get these wrong."""

    cell = np.array([[10.0, 0, 0], [9.5, 1.0, 0], [0, 0, 12.0]])
    rng = np.random.default_rng(5)
    deltas = rng.uniform(-15.0, 15.0, size=(300, 3))
    got = min_image_distances(deltas, cell)
    ref = enumerate_min_image(deltas, cell)
    assert np.allclose(got, ref, rtol=0.0, atol=1e-9)

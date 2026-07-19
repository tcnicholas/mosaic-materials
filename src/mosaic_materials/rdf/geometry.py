"""Triclinic-safe periodic geometry for the native RDF backend.

Componentwise fractional rounding ``s -= round(s)`` is *not* the nearest
Euclidean image for a general (unreduced) cell: the shortest lattice
translation can be a combination such as ``a - b``. The strategy here is:

1. reduce the cell basis once per cell change (`reduce_cell`, pairwise
   Lagrange reduction — Minkowski-reduced in 3D);
2. round componentwise in the *reduced* basis, then search the 3x3x3
   shell of candidate lattice translations (`image_shell_vectors`);
3. only trust distances below ``r_max <= 0.5 * min ||h.n||`` over nonzero
   integer combinations (`max_valid_r`) — below that bound two distinct
   images cannot both fall inside the histogram, so any candidate found
   under ``r_max`` is *the* minimum image.

All cells are row-vector matrices (row ``i`` is lattice vector ``i``,
Cartesian = fractional @ cell), matching `System.cartesian_coordinates`.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numba import njit


def reduce_cell(cell: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Return a reduced basis spanning the same lattice as `cell`.

    Pairwise Lagrange (size) reduction iterated to a fixed point: each
    basis vector is shortened against the others by integer multiples
    until no step helps. In 3D this yields a Minkowski-reduced basis, for
    which componentwise rounding plus a 3x3x3 image search is a correct
    nearest-image rule (validated against independent lattice enumeration
    in the test suite).
    """

    b = np.array(cell, dtype=np.float64)
    if b.shape != (3, 3):
        raise ValueError(f"cell must be 3x3, got {b.shape}")
    if abs(np.linalg.det(b)) < 1e-12:
        raise ValueError("cell is singular")

    changed = True
    while changed:
        changed = False

        # shortest vectors first, so long vectors reduce against short.
        order = np.argsort(np.einsum("ij,ij->i", b, b), kind="stable")
        b = b[order]

        for j in range(1, 3):
            for i in range(j):
                mu = np.rint(b[j] @ b[i] / (b[i] @ b[i]))
                if mu != 0.0:
                    b[j] = b[j] - mu * b[i]
                    changed = True

    return b


def shortest_lattice_vector(
    cell: npt.NDArray[np.floating], shell: int = 3
) -> float:
    """Length of the shortest nonzero lattice translation ``||h.n||``.

    Enumerated over the ``(2*shell+1)^3 - 1`` integer combinations of the
    *reduced* basis; for a Minkowski-reduced basis the shortest vector is
    a basis vector, so any ``shell >= 1`` is sufficient — the wider
    default is defence in depth, not a tuning knob.
    """

    b = reduce_cell(cell)
    rng = np.arange(-shell, shell + 1)
    ns = np.array(np.meshgrid(rng, rng, rng)).T.reshape(-1, 3)
    ns = ns[np.any(ns != 0, axis=1)]
    return float(np.min(np.linalg.norm(ns @ b, axis=1)))


def max_valid_r(cell: npt.NDArray[np.floating]) -> float:
    """The geometrically safe RDF cutoff: half the shortest nonzero
    lattice translation — *not* half the shortest cell edge."""

    return 0.5 * shortest_lattice_vector(cell)


def image_shell_vectors(
    reduced_cell: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Candidate Cartesian lattice translations to search after rounding.

    For a diagonal (orthorhombic) reduced cell componentwise rounding is
    already exact, so the shell collapses to the zero vector; otherwise
    the full 3x3x3 shell of the reduced basis is returned (zero vector
    first).
    """

    b = np.asarray(reduced_cell, dtype=np.float64)

    if np.allclose(b - np.diag(np.diag(b)), 0.0, atol=1e-12):
        return np.zeros((1, 3), dtype=np.float64)

    rng = np.arange(-1, 2)
    ns = np.array(np.meshgrid(rng, rng, rng)).T.reshape(-1, 3)
    # zero vector first: it is the most likely minimum for reduced cells.
    order = np.argsort(np.einsum("ij,ij->i", ns, ns), kind="stable")
    return (ns[order] @ b).astype(np.float64)


@njit(inline="always", cache=True)
def _min_image_r2(
    d0: float,
    d1: float,
    d2: float,
    h: npt.NDArray[np.float64],
    invh: npt.NDArray[np.float64],
    imgs: npt.NDArray[np.float64],
) -> float:
    """Squared minimum-image length of the raw pair displacement (d0,d1,d2).

    `h`/`invh` must be the *reduced* cell and its inverse, and `imgs` the
    matching `image_shell_vectors` output. Exact for distances below
    `max_valid_r`; no fastmath so the direct and incremental kernels bin
    bit-identically.
    """

    if imgs.shape[0] == 1:
        # orthorhombic specialisation: a single-row shell is emitted
        # only for diagonal reduced cells (image_shell_vectors), where
        # the off-diagonal terms of the generic path multiply exact
        # zeros. Dropping them is bit-identical: a +-0.0 difference in
        # the products washes out through the rint subtraction, and the
        # zero image vector adds nothing. Proven by the ortho-vs-generic
        # equality gate in the test suite.
        s0 = d0 * invh[0, 0]
        s1 = d1 * invh[1, 1]
        s2 = d2 * invh[2, 2]

        s0 -= np.rint(s0)
        s1 -= np.rint(s1)
        s2 -= np.rint(s2)

        c0 = s0 * h[0, 0]
        c1 = s1 * h[1, 1]
        c2 = s2 * h[2, 2]

        return c0 * c0 + c1 * c1 + c2 * c2

    s0 = d0 * invh[0, 0] + d1 * invh[1, 0] + d2 * invh[2, 0]
    s1 = d0 * invh[0, 1] + d1 * invh[1, 1] + d2 * invh[2, 1]
    s2 = d0 * invh[0, 2] + d1 * invh[1, 2] + d2 * invh[2, 2]

    s0 -= np.rint(s0)
    s1 -= np.rint(s1)
    s2 -= np.rint(s2)

    c0 = s0 * h[0, 0] + s1 * h[1, 0] + s2 * h[2, 0]
    c1 = s0 * h[0, 1] + s1 * h[1, 1] + s2 * h[2, 1]
    c2 = s0 * h[0, 2] + s1 * h[1, 2] + s2 * h[2, 2]

    best = np.inf
    for k in range(imgs.shape[0]):
        e0 = c0 + imgs[k, 0]
        e1 = c1 + imgs[k, 1]
        e2 = c2 + imgs[k, 2]
        r2 = e0 * e0 + e1 * e1 + e2 * e2
        if r2 < best:
            best = r2

    return best


def min_image_distances(
    deltas: npt.NDArray[np.floating], cell: npt.NDArray[np.floating]
) -> npt.NDArray[np.float64]:
    """Minimum-image lengths of raw displacement vectors (test/API helper).

    Reduces the cell and dispatches to the same `_min_image_r2` kernel the
    histogram kernels use, so tests of this function test the production
    path.
    """

    b = reduce_cell(cell)
    invb = np.linalg.inv(b)
    imgs = image_shell_vectors(b)
    d = np.ascontiguousarray(np.atleast_2d(deltas), dtype=np.float64)

    out = np.empty(d.shape[0], dtype=np.float64)
    _min_image_batch(d, b, invb, imgs, out)
    return out


@njit(cache=True)
def _min_image_batch(deltas, h, invh, imgs, out) -> None:
    for i in range(deltas.shape[0]):
        out[i] = np.sqrt(
            _min_image_r2(
                deltas[i, 0], deltas[i, 1], deltas[i, 2], h, invh, imgs
            )
        )

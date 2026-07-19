"""Independent minimum-image reference for the native-RDF test suite.

Deliberately shares no code with `mosaic_materials.rdf`: the basis is
reduced by repeated enumeration (greedily picking the three shortest
linearly independent lattice vectors — the successive minima, which in
3D always form a basis), not by production's pairwise Lagrange
iteration, and distances come from a brute-force enumeration over a
shell of that reduced basis. So a bug in the production reduction or
min-image cannot cancel out of a comparison against these helpers.

Folding in a *raw* basis with a fixed shell is itself wrong for flat or
heavily-scrambled cells, so every search here asserts its minimum was
attained strictly inside the enumerated shell — an inadequate shell
fails loudly instead of silently blaming production.
"""

import numpy as np


def _lattice_vectors(basis, shell):
    """All nonzero integer combinations n @ basis with |n_i| <= shell."""

    rng = np.arange(-shell, shell + 1)
    ns = np.array(np.meshgrid(rng, rng, rng)).T.reshape(-1, 3)
    ns = ns[np.any(ns != 0, axis=1)]
    return ns, ns @ basis


def reduced_basis(cell, shell=2, max_rounds=60):
    """Reduce `cell` to the three shortest independent lattice vectors.

    Each round enumerates the shell around the current basis and picks
    the successive minima; iterating handles cells whose short vectors
    need large coefficients in the original basis. Raises if the picked
    vectors span a proper sublattice or the iteration fails to settle.
    """

    b = np.array(cell, dtype=float)
    target = abs(np.linalg.det(b))

    for _ in range(max_rounds):
        _, vecs = _lattice_vectors(b, shell)
        order = np.argsort(np.einsum("ij,ij->i", vecs, vecs), kind="stable")

        picked = []
        for i in order:
            candidate = np.array(picked + [vecs[i]])
            if np.linalg.matrix_rank(candidate) == len(candidate):
                picked.append(vecs[i])
                if len(picked) == 3:
                    break
        new = np.array(picked)

        if not np.isclose(abs(np.linalg.det(new)), target, rtol=1e-8):
            raise RuntimeError(
                "reference reduction picked a sublattice basis; widen shell"
            )

        norms_old = np.sort(np.linalg.norm(b, axis=1))
        norms_new = np.sort(np.linalg.norm(new, axis=1))
        if np.allclose(norms_new, norms_old, rtol=1e-12, atol=0.0):
            return new
        b = new

    raise RuntimeError("reference reduction did not converge")


def enumerate_min_image(deltas, cell, shell=4):
    """Brute-force nearest-image lengths over a lattice enumeration in
    an independently reduced basis, with a loud under-search check."""

    red = reduced_basis(cell)
    ns, lattice = _lattice_vectors(red, shell)
    ns = np.vstack([np.zeros((1, 3), dtype=np.int64), ns])
    lattice = np.vstack([np.zeros((1, 3)), lattice])

    deltas = np.atleast_2d(deltas)
    s = deltas @ np.linalg.inv(red)
    folded = (s - np.rint(s)) @ red

    d = folded[:, None, :] + lattice[None, :, :]
    r2 = (d**2).sum(axis=2)
    arg = r2.argmin(axis=1)

    if np.any(np.abs(ns[arg]).max(axis=1) >= shell):
        raise RuntimeError(
            "minimum attained on the enumeration shell boundary: the "
            "shell is too small for this cell — widen it rather than "
            "trusting this reference"
        )
    return np.sqrt(r2[np.arange(arg.size), arg])


def enumerate_shortest_vector(cell, shell=4):
    """Length of the shortest nonzero lattice vector, by enumeration
    over an independently reduced basis (loud under-search check)."""

    red = reduced_basis(cell)
    ns, vecs = _lattice_vectors(red, shell)
    norms = np.linalg.norm(vecs, axis=1)
    i = int(np.argmin(norms))
    if np.abs(ns[i]).max() >= shell:
        raise RuntimeError(
            "shortest vector attained on the enumeration shell boundary; "
            "widen the shell"
        )
    return float(norms[i])

"""Independent minimum-image reference for the native-RDF test suite.

Deliberately shares no code with `mosaic_materials.rdf`: distances come
from a brute-force enumeration over a wide shell of raw-basis lattice
translations, so a bug in the production reduction/min-image cannot
cancel out of a comparison against these helpers.
"""

import numpy as np


def enumerate_min_image(deltas, cell, shell=10):
    """Brute-force nearest-image lengths over a (2*shell+1)^3 lattice
    enumeration in the *raw* (unreduced) basis."""

    rng = np.arange(-shell, shell + 1)
    ns = np.array(np.meshgrid(rng, rng, rng)).T.reshape(-1, 3)
    lattice = ns @ cell  # (K, 3)

    deltas = np.atleast_2d(deltas)
    # fold near the origin first so the shell is guaranteed wide enough
    # even for scrambled bases.
    s = deltas @ np.linalg.inv(cell)
    folded = (s - np.rint(s)) @ cell
    d = folded[:, None, :] + lattice[None, :, :]
    return np.sqrt((d**2).sum(axis=2)).min(axis=1)


def enumerate_shortest_vector(cell, shell=10):
    rng = np.arange(-shell, shell + 1)
    ns = np.array(np.meshgrid(rng, rng, rng)).T.reshape(-1, 3)
    ns = ns[np.any(ns != 0, axis=1)]
    return np.linalg.norm(ns @ cell, axis=1).min()

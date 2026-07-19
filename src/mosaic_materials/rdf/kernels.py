"""Integer pair-histogram kernels for the native RDF backend.

Both kernels produce/consume the same object: an ``int64`` histogram
``H[c, k]`` of unordered pairs ``i < j`` on canonical species channels
``a <= b`` (upper-triangle row-major, `channel_map`), binned by
``k = int(r * n_bins / r_max)`` — the LAMMPS ``compute rdf`` convention,
so bin ``k`` covers ``[r_k, r_{k+1})`` and ``r = r_max`` is excluded.

`direct_histogram` is the authoritative full recompute (blockwise over
atoms, thread-local ``int64`` histograms, exact integer reduction).
`delta_histogram` is the move-local update: cross pairs ``M x F`` plus
internal pairs within ``M``, each differenced old vs new. Because both
route every distance through the same `_min_image_r2` and the same
binning expression, and all arithmetic on ``H`` is integer, the running
histogram equals a fresh rebuild *exactly* after any accepted sequence.

Exclusions arrive as a symmetric CSR adjacency over atom indices
(``excl_indptr``, ``excl_indices`` with each row sorted); pass empty
arrays for the all-physical-pairs policy.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numba import get_num_threads, get_thread_id, njit, prange

from mosaic_materials.rdf.geometry import _min_image_r2


def channel_map(n_species: int) -> npt.NDArray[np.int64]:
    """Symmetric (S, S) lookup: species pair -> canonical channel index.

    Channels are ordered upper-triangle row-major over sorted species,
    matching `System.element_pairs`.
    """

    chan = np.empty((n_species, n_species), dtype=np.int64)
    c = 0
    for a in range(n_species):
        for b in range(a, n_species):
            chan[a, b] = c
            chan[b, a] = c
            c += 1
    return chan


def n_channels(n_species: int) -> int:
    return n_species * (n_species + 1) // 2


def empty_exclusions(n_atoms: int) -> tuple[np.ndarray, np.ndarray]:
    """CSR arrays for the all-physical-pairs policy (nothing excluded)."""

    return (
        np.zeros(n_atoms + 1, dtype=np.int64),
        np.empty(0, dtype=np.int64),
    )


def build_exclusion_csr(
    n_atoms: int, pairs: npt.NDArray[np.integer]
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric CSR adjacency from an (n, 2) array of excluded index
    pairs (duplicates tolerated)."""

    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if pairs.size == 0:
        return empty_exclusions(n_atoms)

    if pairs.min() < 0 or pairs.max() >= n_atoms:
        raise ValueError("excluded pair index out of range")
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("cannot exclude a self-pair")

    both = np.vstack([pairs, pairs[:, ::-1]])
    both = np.unique(both, axis=0)

    indptr = np.zeros(n_atoms + 1, dtype=np.int64)
    np.add.at(indptr, both[:, 0] + 1, 1)
    np.cumsum(indptr, out=indptr)
    return indptr, np.ascontiguousarray(both[:, 1])


@njit(inline="always", cache=True)
def _is_excluded(excl_indices, lo, hi, j) -> bool:
    while lo < hi:
        mid = (lo + hi) // 2
        v = excl_indices[mid]
        if v == j:
            return True
        if v < j:
            lo = mid + 1
        else:
            hi = mid
    return False


@njit(inline="always", cache=True)
def _hist_row(
    pos,
    i,
    species,
    chan_map,
    h,
    invh,
    imgs,
    inv_dr,
    n_bins,
    excl_indptr,
    excl_indices,
    hist_t,
):
    """Accumulate row i's upper-triangle pairs into a thread-local slab."""

    n = pos.shape[0]
    xi0 = pos[i, 0]
    xi1 = pos[i, 1]
    xi2 = pos[i, 2]
    si = species[i]
    e0 = excl_indptr[i]
    e1 = excl_indptr[i + 1]
    for j in range(i + 1, n):
        if e1 > e0 and _is_excluded(excl_indices, e0, e1, j):
            continue
        r2 = _min_image_r2(
            pos[j, 0] - xi0,
            pos[j, 1] - xi1,
            pos[j, 2] - xi2,
            h,
            invh,
            imgs,
        )
        k = int(np.sqrt(r2) * inv_dr)
        if k < n_bins:
            hist_t[chan_map[si, species[j]], k] += 1


@njit(parallel=True)
def direct_histogram(
    pos,
    species,
    chan_map,
    h,
    invh,
    imgs,
    inv_dr,
    n_bins,
    n_chan,
    excl_indptr,
    excl_indices,
):
    """Full O(N^2) histogram of all unordered pairs i < j.

    Balanced pair-block scheduling: row k (n-1-k inner iterations) is
    paired with row n-1-k (k iterations), so each of the ceil(n/2)
    prange iterations does ~n-1 units of work — no triangular tail on
    the static thread partition. Integer accumulation makes the
    reduction order-independent, so the histogram is exactly that of
    the naive triangle.
    """

    n = pos.shape[0]
    hist = np.zeros((get_num_threads(), n_chan, n_bins), dtype=np.int64)

    half = (n + 1) // 2
    for b in prange(half):
        t = get_thread_id()
        _hist_row(pos, b, species, chan_map, h, invh, imgs, inv_dr,
                  n_bins, excl_indptr, excl_indices, hist[t])
        partner = n - 1 - b
        if partner != b:
            _hist_row(pos, partner, species, chan_map, h, invh, imgs,
                      inv_dr, n_bins, excl_indptr, excl_indices, hist[t])

    return hist.sum(axis=0)


@njit(parallel=True)
def delta_histogram(
    pos,
    moved,
    new_pos,
    is_moved,
    species,
    chan_map,
    h,
    invh,
    imgs,
    inv_dr,
    n_bins,
    n_chan,
    excl_indptr,
    excl_indices,
):
    """Move-local histogram change for atoms `moved` -> `new_pos`.

    Old distances are taken from the committed `pos`; the two disjoint
    pair sets (cross M x F, internal within M) are each differenced old
    vs new. The internal term is computed even for rigid moves — it is
    O(m^2), supports flexible moves, and catches rigidity violations.
    """

    m = moved.shape[0]
    n = pos.shape[0]
    delta = np.zeros((get_num_threads(), n_chan, n_bins), dtype=np.int64)

    # --- cross pairs: moved x fixed ---
    for a in prange(m):
        t = get_thread_id()
        i = moved[a]
        si = species[i]
        e0 = excl_indptr[i]
        e1 = excl_indptr[i + 1]
        for j in range(n):
            if is_moved[j]:
                continue
            if e1 > e0 and _is_excluded(excl_indices, e0, e1, j):
                continue
            c = chan_map[si, species[j]]

            r2 = _min_image_r2(
                pos[j, 0] - pos[i, 0],
                pos[j, 1] - pos[i, 1],
                pos[j, 2] - pos[i, 2],
                h,
                invh,
                imgs,
            )
            k = int(np.sqrt(r2) * inv_dr)
            if k < n_bins:
                delta[t, c, k] -= 1

            r2 = _min_image_r2(
                pos[j, 0] - new_pos[a, 0],
                pos[j, 1] - new_pos[a, 1],
                pos[j, 2] - new_pos[a, 2],
                h,
                invh,
                imgs,
            )
            k = int(np.sqrt(r2) * inv_dr)
            if k < n_bins:
                delta[t, c, k] += 1

    # --- internal pairs: within the moved set, each once ---
    for a in range(m):
        i = moved[a]
        si = species[i]
        e0 = excl_indptr[i]
        e1 = excl_indptr[i + 1]
        for b in range(a + 1, m):
            j = moved[b]
            if e1 > e0 and _is_excluded(excl_indices, e0, e1, j):
                continue
            c = chan_map[si, species[j]]

            r2 = _min_image_r2(
                pos[j, 0] - pos[i, 0],
                pos[j, 1] - pos[i, 1],
                pos[j, 2] - pos[i, 2],
                h,
                invh,
                imgs,
            )
            k = int(np.sqrt(r2) * inv_dr)
            if k < n_bins:
                delta[0, c, k] -= 1

            r2 = _min_image_r2(
                new_pos[b, 0] - new_pos[a, 0],
                new_pos[b, 1] - new_pos[a, 1],
                new_pos[b, 2] - new_pos[a, 2],
                h,
                invh,
                imgs,
            )
            k = int(np.sqrt(r2) * inv_dr)
            if k < n_bins:
                delta[0, c, k] += 1

    return delta.sum(axis=0)

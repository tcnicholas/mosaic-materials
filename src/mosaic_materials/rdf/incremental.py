"""Transactional incremental partial-RDF state (native backend core).

Ports the validated `irmof-gpu` ``IncrementalScatteringState`` (M9-A)
design to CPU NumPy/Numba: the sufficient statistic is the raw ``int64``
pair-count histogram ``H[c, k]`` on canonical unordered species channels
(`kernels`), a proposal computes its move-local delta *without mutating*
the running state, and only an explicit `commit` folds it in — so a
rejected move is a bit-for-bit no-op by construction.

Supported state changes (V1): local moves of an atom subset, and cell
rebuilds where the new cell is an isotropic scaling of the old. Anything
else — population, species, exclusion-topology, or general shear changes
— raises rather than silently entering the local-move path.

`rebase` is an invariant check, not drift correction: with integer
counts and integer deltas there is nothing to drift, so a mismatch
against the direct rebuild is a correctness bug — it halts and dumps
state; it never overwrites ``H``.

Positions are Cartesian and may be wrapped or unwrapped: every distance
goes through the minimum image, which is invariant under lattice
translations of either atom. Bin edges, ``r_max``, and ``n_bins`` are
frozen for the lifetime of the object.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from mosaic_materials.rdf.geometry import (
    image_shell_vectors,
    max_valid_r,
    reduce_cell,
)
from mosaic_materials.rdf.kernels import (
    channel_map,
    delta_histogram,
    direct_histogram,
    empty_exclusions,
    n_channels,
)


@dataclass(frozen=True)
class RDFProposal:
    """A trial state change held out-of-band until committed.

    Exactly one of the two shapes is populated: a *local* proposal
    carries the moved indices, their new positions, and the histogram
    delta; a *cell* proposal carries the full replacement state (an
    isotropic rebuild is not move-local, so its histogram is rebuilt
    directly rather than patched).
    """

    trial_h: npt.NDArray[np.int64]
    trial_volume: float

    # local move
    moved: npt.NDArray[np.int64] | None = None
    new_positions: npt.NDArray[np.float64] | None = None
    delta_h: npt.NDArray[np.int64] | None = None

    # cell rebuild
    new_cell: npt.NDArray[np.float64] | None = None
    all_positions: npt.NDArray[np.float64] | None = None


class IncrementalRDF:
    """A running partial-RDF configuration with O(mN) move updates.

    Parameters
    ----------
    positions
        (N, 3) Cartesian coordinates of the committed configuration.
    cell
        (3, 3) row-vector cell matrix (row i is lattice vector i).
    species
        (N,) integer scattering-species ID per atom (disjoint channels;
        several force-field types may map to one species).
    n_species
        Number of species (defaults to ``species.max() + 1``).
    r_max, n_bins
        Frozen histogram geometry; ``r_max`` must not exceed half the
        shortest nonzero lattice translation of the cell.
    exclusions
        Optional symmetric CSR ``(indptr, indices)`` over atom indices
        of pairs to exclude (see `kernels.build_exclusion_csr`); omit
        for the all-physical-pairs policy.
    dump_dir
        Where `rebase` writes its diagnostic dump on a mismatch.
    """

    def __init__(
        self,
        positions: npt.NDArray[np.floating],
        cell: npt.NDArray[np.floating],
        species: npt.NDArray[np.integer],
        r_max: float,
        n_bins: int,
        n_species: int | None = None,
        exclusions: tuple[np.ndarray, np.ndarray] | None = None,
        dump_dir: str | Path = ".",
    ):
        positions = np.ascontiguousarray(positions, dtype=np.float64)
        species = np.ascontiguousarray(species, dtype=np.int64)

        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(f"positions must be (N, 3), got {positions.shape}")
        if species.shape != (positions.shape[0],):
            raise ValueError("species must be (N,) aligned with positions")
        if not np.isfinite(positions).all():
            raise ValueError("positions contain non-finite values")
        if n_bins < 1:
            raise ValueError("n_bins must be positive")
        if r_max <= 0.0:
            raise ValueError("r_max must be positive")

        self.positions = positions
        self.species = species
        self.n_species = (
            int(species.max()) + 1 if n_species is None else int(n_species)
        )
        if species.min() < 0 or species.max() >= self.n_species:
            raise ValueError("species IDs out of range")

        self.r_max = float(r_max)
        self.n_bins = int(n_bins)
        self._inv_dr = self.n_bins / self.r_max
        self._chan = channel_map(self.n_species)
        self.n_chan = n_channels(self.n_species)
        self._species_counts = np.bincount(
            species, minlength=self.n_species
        ).astype(np.int64)

        if exclusions is None:
            exclusions = empty_exclusions(positions.shape[0])
        self._excl_indptr, self._excl_indices = exclusions

        self.dump_dir = Path(dump_dir)
        self.accepted_moves = 0
        self.rejected_moves = 0
        self.cell_rebuilds = 0
        self.rebases = 0
        self._last_move: RDFProposal | None = None

        self._set_cell(np.asarray(cell, dtype=np.float64))
        self.h = self.full_recompute()

    # --- geometry ---

    def _set_cell(self, cell: npt.NDArray[np.float64]) -> None:
        limit = max_valid_r(cell)
        if self.r_max > limit + 1e-12:
            raise ValueError(
                f"r_max={self.r_max:.6g} exceeds half the shortest nonzero "
                f"lattice translation ({limit:.6g}); g(r) would be biased "
                "by periodic images. Reduce r_max or reject the cell move."
            )
        self.cell = cell
        self._reduced = reduce_cell(cell)
        self._invreduced = np.linalg.inv(self._reduced)
        self._imgs = image_shell_vectors(self._reduced)

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.cell)))

    @property
    def r_values(self) -> npt.NDArray[np.float64]:
        """Bin centres, matching the LAMMPS ``compute rdf`` convention."""

        dr = self.r_max / self.n_bins
        return (np.arange(self.n_bins) + 0.5) * dr

    # --- full recompute ---

    def full_recompute(
        self,
        positions: npt.NDArray[np.float64] | None = None,
        cell: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.int64]:
        """Authoritative blocked direct O(N^2) histogram build."""

        if cell is None:
            reduced, invreduced, imgs = (
                self._reduced,
                self._invreduced,
                self._imgs,
            )
        else:
            reduced = reduce_cell(cell)
            invreduced = np.linalg.inv(reduced)
            imgs = image_shell_vectors(reduced)

        return direct_histogram(
            self.positions if positions is None else positions,
            self.species,
            self._chan,
            reduced,
            invreduced,
            imgs,
            self._inv_dr,
            self.n_bins,
            self.n_chan,
            self._excl_indptr,
            self._excl_indices,
        )

    # --- proposals ---

    def propose_move(
        self,
        moved: npt.NDArray[np.integer],
        new_positions: npt.NDArray[np.floating],
    ) -> RDFProposal:
        """Trial a local move of atom subset `moved`; running state is
        untouched until `commit`."""

        # the proposal owns its buffers: callers (move objects) reuse and
        # mutate theirs across trials, so copy at the boundary.
        moved = np.array(moved, dtype=np.int64, copy=True).reshape(-1)
        new_positions = np.array(
            new_positions, dtype=np.float64, order="C", copy=True
        )

        n = self.positions.shape[0]
        if moved.size == 0:
            raise ValueError("empty moved set")
        if moved.min() < 0 or moved.max() >= n:
            raise ValueError("moved indices out of range")
        if np.unique(moved).size != moved.size:
            raise ValueError("duplicate moved indices")
        if new_positions.shape != (moved.size, 3):
            raise ValueError(
                f"new_positions must be ({moved.size}, 3), "
                f"got {new_positions.shape}"
            )
        if not np.isfinite(new_positions).all():
            raise ValueError("new_positions contain non-finite values")

        is_moved = np.zeros(n, dtype=np.bool_)
        is_moved[moved] = True

        delta = delta_histogram(
            self.positions,
            moved,
            new_positions,
            is_moved,
            self.species,
            self._chan,
            self._reduced,
            self._invreduced,
            self._imgs,
            self._inv_dr,
            self.n_bins,
            self.n_chan,
            self._excl_indptr,
            self._excl_indices,
        )

        return RDFProposal(
            trial_h=self.h + delta,
            trial_volume=self.volume,
            moved=moved,
            new_positions=new_positions,
            delta_h=delta,
        )

    def propose_cell(
        self,
        new_cell: npt.NDArray[np.floating],
        new_positions: npt.NDArray[np.floating],
    ) -> RDFProposal:
        """Trial an isotropic cell change (full rebuild, not move-local).

        The new cell must be a uniform scaling of the committed cell;
        any other cell change (shear, restyle) fails loudly — V1 has no
        validated path for it.

        A cell that would shrink the box below the frozen ``r_max``
        *raises* rather than signalling a rejection. This is deliberate:
        auto-rejecting such moves would silently impose a hard wall in V
        and bias the NPT ensemble, so the user must instead choose an
        ``r_max`` with enough margin for the intended volume range.
        """

        new_cell = np.array(new_cell, dtype=np.float64, copy=True)
        new_positions = np.array(
            new_positions, dtype=np.float64, order="C", copy=True
        )

        if new_positions.shape != self.positions.shape:
            raise ValueError(
                "cell proposals must carry all atom positions; population "
                "changes are not supported in V1"
            )
        if not np.isfinite(new_positions).all():
            raise ValueError("new_positions contain non-finite values")

        scale = np.cbrt(
            abs(np.linalg.det(new_cell)) / abs(np.linalg.det(self.cell))
        )
        if not np.allclose(new_cell, scale * self.cell, atol=1e-9):
            raise NotImplementedError(
                "only isotropic cell scalings are supported in V1; general "
                "cell changes (shear/tilt) have no validated update path"
            )

        limit = max_valid_r(new_cell)
        if self.r_max > limit + 1e-12:
            raise ValueError(
                f"cell move would shrink the box below the frozen r_max="
                f"{self.r_max:.6g} (safe limit {limit:.6g}). This raises "
                "deliberately: auto-rejecting would silently impose a hard "
                "wall in V and bias the NPT ensemble. Restart with an "
                "r_max that leaves margin for the intended volume range."
            )

        trial_h = self.full_recompute(new_positions, new_cell)

        return RDFProposal(
            trial_h=trial_h,
            trial_volume=float(abs(np.linalg.det(new_cell))),
            new_cell=new_cell,
            all_positions=new_positions,
        )

    def commit(self, proposal: RDFProposal) -> None:
        """Fold a proposal into the running state (the accept branch)."""

        if proposal.new_cell is not None:
            assert proposal.all_positions is not None
            self._set_cell(proposal.new_cell)
            self.positions = proposal.all_positions
            self.h = proposal.trial_h
            self.cell_rebuilds += 1
        else:
            assert proposal.moved is not None
            assert proposal.new_positions is not None
            assert proposal.delta_h is not None
            self.positions[proposal.moved] = proposal.new_positions
            self.h += proposal.delta_h
            self.accepted_moves += 1
        self._last_move = proposal

    def discard(self, proposal: RDFProposal) -> None:
        """The reject branch: nothing was mutated, only count it."""

        del proposal
        self.rejected_moves += 1

    # --- normalisation ---

    def g_of_r(
        self,
        h: npt.NDArray[np.int64] | None = None,
        volume: float | None = None,
    ) -> npt.NDArray[np.float64]:
        """Normalise a histogram to g_ab(r):

        ``g_ab[k] = (1 + delta_ab) H_ab[k] / (N_a (N_b - delta_ab) f_k)``
        with ``f_k = V_k / V`` and the exact cubic-edge shell volume
        ``V_k = (4 pi / 3)(r_{k+1}^3 - r_k^3)``.

        Channels whose population denominator vanishes (fewer than two
        atoms of a like species, or an absent species) return zero, as
        LAMMPS does.
        """

        h = self.h if h is None else h
        v = self.volume if volume is None else volume

        edges = np.arange(self.n_bins + 1) * (self.r_max / self.n_bins)
        shell = (4.0 * np.pi / 3.0) * (edges[1:] ** 3 - edges[:-1] ** 3)
        f_k = shell / v

        g = np.zeros((self.n_chan, self.n_bins), dtype=np.float64)
        counts = self._species_counts
        for a in range(self.n_species):
            for b in range(a, self.n_species):
                c = self._chan[a, b]
                delta = 1 if a == b else 0
                denom = counts[a] * (counts[b] - delta)
                if denom > 0:
                    g[c] = (1 + delta) * h[c] / (denom * f_k)
        return g

    # --- invariant check ---

    def rebase(self) -> None:
        """Assert the running histogram equals a direct rebuild, exactly.

        Integer counts cannot drift; a mismatch is a correctness bug.
        Halt and dump — never overwrite ``H`` with the recompute, which
        would hide the bug.
        """

        self.rebases += 1
        h_direct = self.full_recompute()
        if np.array_equal(self.h, h_direct):
            return

        bad_chan, bad_bin = np.nonzero(self.h != h_direct)
        dump = (
            self.dump_dir
            / f"incremental_rdf_mismatch_{self.accepted_moves:09d}.npz"
        )
        last = self._last_move
        np.savez_compressed(
            dump,
            positions=self.positions,
            cell=self.cell,
            species=self.species,
            h_running=self.h,
            h_direct=h_direct,
            bad_channels=bad_chan,
            bad_bins=bad_bin,
            last_moved=(
                last.moved
                if last is not None and last.moved is not None
                else np.empty(0, dtype=np.int64)
            ),
            last_new_positions=(
                last.new_positions
                if last is not None and last.new_positions is not None
                else np.empty((0, 3))
            ),
        )
        raise RuntimeError(
            "incremental RDF histogram diverged from the direct rebuild "
            f"after {self.accepted_moves} accepted moves: "
            f"{bad_chan.size} (channel, bin) entries differ "
            f"(first: channel {bad_chan[0]}, bin {bad_bin[0]}, "
            f"{self.h[bad_chan[0], bad_bin[0]]} vs "
            f"{h_direct[bad_chan[0], bad_bin[0]]}). State dumped to "
            f"{dump}. This is a correctness bug; H has NOT been repaired."
        )

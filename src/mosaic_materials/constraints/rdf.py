from __future__ import annotations

import logging
import tempfile
import warnings
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from mosaic_materials.constraints.constraint import Constraint
from mosaic_materials.moves.move import BaseMove, MoveStrategy
from mosaic_materials.rdf.geometry import max_valid_r, min_image_distances

logger = logging.getLogger(__name__)

# LAMMPS neighbour skin (`neighbor 1.0 bin`); binsize_optimal = 0.5*(cut+skin).
_LAMMPS_SKIN = 1.0
from mosaic_materials.rdf.incremental import IncrementalRDF, RDFProposal
from mosaic_materials.rdf.kernels import build_exclusion_csr
from mosaic_materials.state.state import SimulationState

if TYPE_CHECKING:
    from mosaic_materials.engine import MCEngine


class RDFConstraint(Constraint):
    """A constraint that calculates the partial radial distribution
    functions g_ab(r).

    Two backends produce the same `state.rdf` object:

    - ``backend="lammps"`` (default): LAMMPS ``compute rdf`` + ``run 1``
      per evaluation — a full recompute, kept as the parity oracle. Its
      pair inclusions are whatever the LAMMPS neighbour list applies
      (``special_bonds`` exclusions included), i.e. inherently the
      ``lammps_compat`` policy.
    - ``backend="native"``: the transactional move-local
      `IncrementalRDF` engine. Native positions and cell are
      authoritative for the histogram; LAMMPS is synced by stable atom
      ID and checked against it periodically. Supported state changes
      are local moves (`BaseMove` subclasses) and isotropic volume moves
      (``changes_box``, full rebuild); anything else fails loudly.

    Native exclusion policies (a scientific choice, stated explicitly):

    - ``all_physical_pairs`` (default): every distinct pair — a total-
      scattering PDF must contain intramolecular bonded pairs;
    - ``lammps_compat``: reproduce LAMMPS's special-bond exclusions
      (for parity only). `special_weights` are the ``special_bonds``
      lj/coul factors for the 1-2/1-3/1-4 shells; shells with weight
      exactly 0.0 are excluded from LAMMPS neighbour lists and hence
      from ``compute rdf``. The g(r) denominator keeps the full
      population either way, exactly as LAMMPS does.
    """

    def __init__(
        self,
        name: str = "c_rdf",
        r_max: float | None = None,
        bin_width: float = 0.02,
        weight: float = 1.0,
        cutoff_buffer: float = 1.0,
        backend: str = "lammps",
        exclusion_policy: str = "all_physical_pairs",
        special_weights: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rebase_interval: int = 100_000,
        sync_check_interval: int = 10_000,
        dump_dir: str | Path = ".",
        unsafe_allow_image_bias: bool = False,
    ):
        super().__init__(weight=weight)

        if backend not in ("lammps", "native"):
            raise ValueError(
                f"backend must be 'lammps' or 'native', got {backend!r}"
            )
        if exclusion_policy not in ("all_physical_pairs", "lammps_compat"):
            raise ValueError(
                "exclusion_policy must be 'all_physical_pairs' or "
                f"'lammps_compat', got {exclusion_policy!r}"
            )

        self.name = name
        self.r_max = r_max
        self.bin_width = bin_width
        self.cutoff_buffer = cutoff_buffer
        self.backend = backend
        self.exclusion_policy = exclusion_policy
        self.special_weights = special_weights
        self.rebase_interval = rebase_interval
        self.sync_check_interval = sync_check_interval
        self.dump_dir = dump_dir
        self.unsafe_allow_image_bias = unsafe_allow_image_bias

        self._r_values: npt.NDArray[np.floating] | None = None
        self._nbins: int | None = None
        self._arr_width: int | None = None
        self._compute_id: str | None = None

        self._native: IncrementalRDF | None = None
        self._pending: RDFProposal | None = None
        self._id_to_index: npt.NDArray[np.int64] | None = None

    # --- install ---

    def install(self, engine: MCEngine):
        super().install(engine)

        assert engine.system is not None, (
            "System must be set before installing RDFConstraint."
        )

        if self.backend == "lammps":
            self._install_lammps(engine)
        else:
            self._install_native(engine)

    def _install_lammps(self, engine: MCEngine) -> None:
        r_max = self.r_max or min(engine.system.cell_lengths) / 2
        n_bins = int(np.floor(r_max / self.bin_width)) + 1

        # the historical half-min-edge default overshoots the safe cutoff
        # on any tilted cell; compute rdf will not complain, it will just
        # silently include biased periodic-image distances. A parity
        # ORACLE must not knowingly evaluate a biased target: hard-fail
        # by default (review-response 01-D); the named escape hatch
        # reproduces the historical warn-and-proceed behaviour.
        limit = max_valid_r(np.asarray(engine.system.cell))
        if r_max > limit + 1e-9:
            message = (
                f"RDF r_max={r_max:.4f} Å exceeds half the shortest "
                f"nonzero lattice translation ({limit:.4f} Å); on this "
                "cell LAMMPS compute rdf would silently include "
                "image-biased distances. Set r_max <= the limit, or pass "
                "unsafe_allow_image_bias=True to reproduce the historical "
                "warn-and-proceed behaviour."
            )
            if not self.unsafe_allow_image_bias:
                raise ValueError(message)
            warnings.warn(message, UserWarning, stacklevel=2)

        self._pair_str = " ".join(
            f"{a} {b}" for a, b in engine.system.element_pair_patterns
        )

        cid = self.name
        engine.register_compute(cid)

        engine.lmp.command("neighbor 1.0 bin")
        engine.lmp.command("neigh_modify delay 0 every 1 check yes")
        engine.lmp.command("neigh_modify one 100000 page 1000000")
        engine.lmp.command(f"comm_modify cutoff {r_max + self.cutoff_buffer}")
        engine.lmp.command(
            f"compute {cid} all rdf {n_bins} {self._pair_str} cutoff {r_max}"
        )
        engine.lmp.command("run 0")

        self._compute_id = cid
        self.r_max = r_max
        self._nbins = n_bins
        self._arr_width = len(engine.system.element_pair_patterns) * 2 + 1

        self._r_values = engine.lmp.extract_compute(
            self._compute_id, 0, 2, self._nbins, self._arr_width
        )[:, 0]

        # B (oracle-defect fix): let the driver force a fresh occasional-
        # list lifecycle on this compute at box transitions.
        engine._rdf_reregister = self.reregister_lammps_compute

        # 06 r_max policy: report NPT contraction headroom + stencil warning.
        self._report_rmax_headroom(engine, lammps_bins=True)

    def _report_rmax_headroom(self, engine: MCEngine,
                              lammps_bins: bool) -> None:
        """Chain-start r_max policy report (06).

        For an NPT chain the box contracts, so r_max must be chosen from the
        EXPECTED MINIMUM box, not the install box: r_max reaches the
        image-bias limit (box/2) once the shortest edge contracts to
        2*r_max. Log the tolerable isotropic volume contraction (≈8% at the
        default r_max = min(L)/2 − 1, skin 1.0), and — on the lammps
        backend — warn if r_max + skin lands on an exact rational fraction
        of min(L), i.e. the box sits on a neighbour bin-count threshold (the
        oracle-defect regime: a small contraction flips the stencil; the B
        fix clears it but the topology edge stays fragile)."""

        r = float(self.r_max)
        lengths = np.asarray(engine.system.cell_lengths, float)
        lmin = float(lengths.min())
        scale_crit = 2.0 * r / lmin
        tol = 1.0 - scale_crit ** 3 if scale_crit < 1.0 else 0.0
        logger.info(
            "[rdf %s] r_max=%.4f Å  min(L)=%.4f Å (box/2=%.4f); NPT headroom: "
            "tolerable isotropic volume contraction ≈ %.1f%% before r_max "
            "hits box/2. Pick r_max from the expected MINIMUM box, not the "
            "install box.", self.name, r, lmin, lmin / 2.0, 100.0 * tol)
        if lammps_bins:
            binsize = 0.5 * (r + _LAMMPS_SKIN)
            ratio = lmin / binsize            # bins along the shortest edge
            nearest = round(ratio)
            if nearest >= 1 and abs(ratio - nearest) < 0.02:
                warnings.warn(
                    f"[rdf {self.name}] r_max+skin={r + _LAMMPS_SKIN:.4f} Å "
                    f"puts min(L)/binsize = {ratio:.5f} within "
                    f"{abs(ratio - nearest):.1e} of integer {nearest}: the box "
                    "sits on a neighbour bin-count threshold, where a small "
                    "NPT contraction flips the stencil (the oracle-defect "
                    "regime — cleared by the B fix but still a fragile edge). "
                    "Nudge r_max so r_max+skin is off exact rational fractions "
                    "of min(L).", UserWarning, stacklevel=2)

    def reregister_lammps_compute(self) -> None:
        """Uncompute + re-register the compute rdf to force a fresh
        occasional-list request lifecycle.

        A change_box (a volume proposal, or the box restore of a rejected
        volume move) can leave stale occasional-list state on the compute
        rdf that survives between same-timestep runs and corrupts the next
        evaluation; re-registering the request clears it. The reviewer's
        stencil-stride account of that state is source-consistent and
        production-consistent but not yet independently reproduced.

        Same n_bins / pairs / cutoff, so the r-grid is unchanged; the
        caller's next run (the driver's existing run 1, or the public-API
        `run 0` below) builds the fresh compute's list — no extra run 1,
        no reset_timestep, no remap, no cutoff/skin change.
        """

        if self.backend != "lammps" or self._compute_id is None:
            return
        lmp = self.engine.lmp
        lmp.command(f"uncompute {self._compute_id}")
        lmp.command(
            f"compute {self._compute_id} all rdf {self._nbins} "
            f"{self._pair_str} cutoff {self.r_max}"
        )

    def _install_native(self, engine: MCEngine) -> None:
        system = engine.system

        ids = np.asarray(engine.lmp.gather_atoms("id"), dtype=np.int64)
        # dense-ID contract (review-response 01-E): the id->index map is
        # allocated at max(id)+1 and every provider path assumes gather
        # order == index order; System validates this at construction,
        # re-checked here because the native state outlives any System
        # cache invalidation.
        if not np.array_equal(
            ids, np.arange(1, ids.size + 1, dtype=np.int64)
        ):
            raise ValueError(
                "native RDF backend requires dense atom IDs 1..N in "
                "gather order (review-response 01-E); renumber the "
                "input before loading."
            )
        types = np.asarray(engine.lmp.gather_atoms("type"), dtype=np.int64)
        positions = np.asarray(
            engine.lmp.gather_atoms("x"), dtype=np.float64
        ).reshape(-1, 3)
        images = np.asarray(
            engine.lmp.gather_atoms("image"), dtype=np.int64
        ).reshape(-1, 3)
        cell = _box_matrix(engine.lmp)

        # one scattering-species ID per atom: LAMMPS types grouped by
        # element symbol, channels ordered as System.element_pairs.
        elements = system.elements
        species_of_type = {
            t: elements.index(sym) for t, sym in system.atom_types.items()
        }
        species = np.array(
            [species_of_type[int(t)] for t in types], dtype=np.int64
        )

        self._id_to_index = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
        self._id_to_index[ids] = np.arange(ids.size)

        exclusions = None
        if self.exclusion_policy == "lammps_compat":
            excluded = _special_bond_pairs(
                engine, ids.size, self._id_to_index, self.special_weights
            )
            if excluded.size:
                exclusions = build_exclusion_csr(ids.size, excluded)

        # default to the geometrically safe cutoff: half the shortest
        # nonzero lattice translation (== half the min edge only for
        # orthorhombic cells; the half-min-edge default would fail
        # IncrementalRDF's validation on any tilted cell).
        r_max = self.r_max or max_valid_r(cell)
        n_bins = int(np.floor(r_max / self.bin_width)) + 1

        self._native = IncrementalRDF(
            positions,
            cell,
            species,
            r_max=r_max,
            n_bins=n_bins,
            n_species=len(elements),
            exclusions=exclusions,
            dump_dir=self.dump_dir,
        )

        self.r_max = r_max
        self._nbins = n_bins
        self._r_values = self._native.r_values

        # 06 r_max policy: NPT contraction headroom (native rebuilds fully,
        # so the stencil warning is lammps-only).
        self._report_rmax_headroom(engine, lammps_bins=False)

        # native state additionally tracks image flags so it can serve
        # moves their old (pos, img) without a LAMMPS round-trip; the
        # min-image histogram itself never needs them.
        self._native_images = images
        self._pending_cell_images: npt.NDArray[np.int64] | None = None
        engine._native_state_provider = self

    # --- native accepted-state provider (positions + images by atom ID) ---

    def positions_images(
        self, atom_ids: npt.NDArray[np.integer]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Committed positions and image flags for `atom_ids`, as copies.

        Bit-identical to gathering from LAMMPS: moves always scatter
        coordinates wrapped into the box, so LAMMPS never rewraps them
        between commits, and the volume path re-gathers after LAMMPS-side
        remaps. The periodic gather-and-compare sync check polices this.
        """

        indices = self._id_to_index[np.asarray(atom_ids)]
        if np.any(indices < 0):
            raise RuntimeError(
                "move references atom IDs unknown to the native state"
            )
        return (
            self._native.positions[indices],
            self._native_images[indices],
        )

    # --- evaluation ---

    def compute(self, state: SimulationState) -> float:
        """
        Compute the partial RDFs and cache them in state.rdf. For now we
        do not support turning the RDF into a cost, so this returns 0.0.
        """

        assert self.installed and self.engine is not None, (
            f"RDFConstraint `{self.name}` must be installed before computing."
        )

        if self.backend == "lammps":
            return self._compute_lammps(state)
        return self._compute_native(state)

    def _compute_lammps(self, state: SimulationState) -> float:
        # public-API path: if a box transition armed the pending flag and
        # no driver re-registered before this call (e.g. compute invoked
        # directly after a terminal rejection), consume it here — fresh
        # request lifecycle + a single build run (run 0 pre yes post no,
        # not a dynamics run 1) so the extract below reads a valid list.
        if self.engine._restored_box_pending:
            self.reregister_lammps_compute()
            self.engine.lmp.command("run 0 pre yes post no")
            self.engine._restored_box_pending = False
            self.engine._needs_compute = False

        if self.engine._needs_compute:
            self.engine.lmp.command("run 1")

        if self.r_max > min(self.engine.system.cell_lengths) / 2 + 1e-9:
            raise RuntimeError(
                f"RDF r_max={self.r_max:.4f} Å exceeds half the smallest "
                "cell length; g(r) would be biased by periodic images. "
                "(Did an NPT run compress the box below 2*r_max?)"
            )

        result = self.engine.lmp.extract_compute(
            self._compute_id, 0, 2, self._nbins, self._arr_width
        )

        raw = result.result() if isinstance(result, Future) else result

        rs = raw[:, 0]
        rdf = raw[:, 1::2].T
        key = self.label()

        state.rs = rs
        state.rdf = state.rdf or {}
        state.rdf[key] = rdf

        return 0.0

    def _compute_native(self, state: SimulationState) -> float:
        native = self._native

        if self._pending is not None:
            # trial evaluation: derive fresh from H + dH, never from a
            # persisted floating-point cache.
            rdf = native.g_of_r(
                self._pending.trial_h, self._pending.trial_volume
            )
        else:
            rdf = native.g_of_r()

        state.rs = self._r_values
        state.rdf = state.rdf or {}
        state.rdf[self.label()] = rdf

        return 0.0

    # --- transactional move hooks (called by the driver/engine) ---

    def on_move_proposed(self, move: MoveStrategy) -> None:
        """Stage the histogram delta for a proposed move. The running
        state is untouched until `on_move_accepted`."""

        if self.backend != "native":
            return

        if self._pending is not None:
            raise RuntimeError(
                "a previous trial move was never accepted or rejected; "
                "the transactional contract is broken"
            )

        if getattr(move, "changes_box", False):
            # isotropic volume move: full rebuild from the LAMMPS state
            # the move just wrote (isotropy and r_max validity are
            # enforced inside propose_cell; anything else raises).
            cell = _box_matrix(self.engine.lmp)
            positions = np.asarray(
                self.engine.lmp.gather_atoms("x"), dtype=np.float64
            ).reshape(-1, 3)
            # image flags: a rigid-molecule volume move scattered fresh
            # ones itself, so gather those; a remap-mode move leaves
            # images physically unchanged (pure rescale of wrapped
            # coordinates) and LAMMPS's stored flags may be stale under
            # the lazy-image contract — keep the committed native ones.
            if getattr(move, "rigid_molecules", False):
                self._pending_cell_images = np.asarray(
                    self.engine.lmp.gather_atoms("image"), dtype=np.int64
                ).reshape(-1, 3)
            else:
                self._pending_cell_images = self._native_images
            self._pending = self._native.propose_cell(cell, positions)
        elif isinstance(move, BaseMove):
            indices = self._id_to_index[np.asarray(move.atom_ids)]
            if np.any(indices < 0):
                raise RuntimeError(
                    "move references atom IDs unknown to the native RDF "
                    "state; population changes are not supported in V1"
                )
            self._pending = self._native.propose_move(indices, move.pos_new)
        else:
            raise NotImplementedError(
                f"move type {type(move).__name__} has no native-RDF "
                "update path; V1 supports local BaseMove subclasses and "
                "isotropic volume moves only"
            )

    def on_move_accepted(self, move: MoveStrategy) -> None:
        if self.backend != "native":
            return
        if self._pending is None:
            raise RuntimeError("accept without a staged trial move")

        pending = self._pending
        self._native.commit(pending)
        if pending.new_cell is not None:
            self._native_images = self._pending_cell_images
        else:
            indices = self._id_to_index[np.asarray(move.atom_ids)]
            self._native_images[indices] = move.img_new
        self._pending = None
        self._pending_cell_images = None

        n_accepted = self._native.accepted_moves
        if (
            self.rebase_interval
            and n_accepted
            and n_accepted % self.rebase_interval == 0
        ):
            self._native.rebase()
        if self.sync_check_interval:
            total = n_accepted + self._native.cell_rebuilds
            if total and total % self.sync_check_interval == 0:
                self.check_lammps_sync()

    def on_move_rejected(self, move: MoveStrategy) -> None:
        if self.backend != "native":
            return
        if self._pending is None:
            raise RuntimeError("reject without a staged trial move")
        self._native.discard(self._pending)
        self._pending = None
        self._pending_cell_images = None

    # --- LAMMPS consistency ---

    def check_lammps_sync(self, tol: float = 1e-7) -> None:
        """Gather-and-compare: rebuilding H from native positions cannot
        detect divergence from LAMMPS, so compare the two states
        explicitly (by stable atom ID, minimum-image — LAMMPS may
        legitimately rewrap atoms across periodic faces)."""

        assert self.backend == "native"

        # a lazily-rejected move may have left stale trial coordinates
        # in LAMMPS; reconcile before comparing.
        self.engine.reconcile_lammps()

        cell = _box_matrix(self.engine.lmp)
        if not np.allclose(cell, self._native.cell, atol=1e-9):
            raise RuntimeError(
                "native cell and LAMMPS box have diverged:\n"
                f"native:\n{self._native.cell}\nLAMMPS:\n{cell}"
            )

        ids = np.asarray(self.engine.lmp.gather_atoms("id"), dtype=np.int64)
        pos = np.asarray(
            self.engine.lmp.gather_atoms("x"), dtype=np.float64
        ).reshape(-1, 3)
        indices = self._id_to_index[ids]
        if np.any(indices < 0):
            raise RuntimeError(
                "LAMMPS contains atom IDs unknown to the native RDF state"
            )

        dev = min_image_distances(
            pos - self._native.positions[indices], self._native.cell
        )
        if dev.max() > tol:
            worst = int(np.argmax(dev))
            raise RuntimeError(
                "native and LAMMPS positions have diverged: atom ID "
                f"{int(ids[worst])} differs by {dev[worst]:.3e} Å "
                f"(tolerance {tol:.1e})"
            )

    # --- misc ---

    def label(self) -> str:
        return self.name

    def teardown(self) -> None:
        """Remove the RDF compute from LAMMPS / drop native state."""

        if self.engine is None:
            return

        if self._compute_id:
            self.engine.lmp.command(f"uncompute {self._compute_id}")
            self.engine.unregister_compute(self._compute_id)
            self._compute_id = None

        if getattr(self.engine, "_rdf_reregister", None) == (
            self.reregister_lammps_compute
        ):
            self.engine._rdf_reregister = None
        if getattr(self.engine, "_native_state_provider", None) is self:
            self.engine._native_state_provider = None
        self._native = None
        self._pending = None


# === native-backend helpers ===


def _box_matrix(lmp) -> npt.NDArray[np.float64]:
    """The LAMMPS box as a row-vector cell matrix, in the LAMMPS frame
    (the same frame as ``gather_atoms('x')``). LAMMPS returns the tilt
    factors in the order xy, yz, xz."""

    boxlo, boxhi, xy, yz, xz, *_ = lmp.extract_box()
    lx, ly, lz = np.asarray(boxhi) - np.asarray(boxlo)
    return np.array(
        [
            [lx, 0.0, 0.0],
            [xy, ly, 0.0],
            [xz, yz, lz],
        ]
    )


def _gather_bond_id_pairs(engine: MCEngine) -> npt.NDArray[np.int64]:
    """Bond topology as an (n_bonds, 2) array of atom IDs.

    pylammpsmpi exposes no bond gather, so round-trip through
    ``write_data`` and parse the Bonds section (topology is frozen in
    V1, so this runs once at install)."""

    n_bonds = int(engine.lmp.extract_global("nbonds"))
    if n_bonds == 0:
        return np.empty((0, 2), dtype=np.int64)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "topology.data"
        engine.lmp.command(f"write_data {path}")
        lines = path.read_text().splitlines()

    try:
        start = next(
            i for i, line in enumerate(lines) if line.strip() == "Bonds"
        )
    except StopIteration as err:
        raise RuntimeError(
            f"LAMMPS reports {n_bonds} bonds but write_data produced no "
            "Bonds section"
        ) from err

    pairs = np.empty((n_bonds, 2), dtype=np.int64)
    row = 0
    for line in lines[start + 1 :]:
        stripped = line.split("#")[0].strip()
        if not stripped:
            if row:
                break
            continue
        fields = stripped.split()
        pairs[row] = (int(fields[2]), int(fields[3]))
        row += 1
        if row == n_bonds:
            break

    if row != n_bonds:
        raise RuntimeError(
            f"expected {n_bonds} bonds in write_data output, parsed {row}"
        )
    return pairs


def _special_bond_pairs(
    engine: MCEngine,
    n_atoms: int,
    id_to_index: npt.NDArray[np.int64],
    special_weights: tuple[float, float, float],
) -> npt.NDArray[np.int64]:
    """Index pairs LAMMPS drops from neighbour lists: the 1-2/1-3/1-4
    shells whose ``special_bonds`` weight is exactly zero."""

    bonds = _gather_bond_id_pairs(engine)
    if bonds.size == 0:
        return np.empty((0, 2), dtype=np.int64)

    adjacency: list[set[int]] = [set() for _ in range(n_atoms)]
    for a, b in id_to_index[bonds]:
        adjacency[a].add(int(b))
        adjacency[b].add(int(a))

    one_two = [set(n) for n in adjacency]
    one_three: list[set[int]] = [set() for _ in range(n_atoms)]
    one_four: list[set[int]] = [set() for _ in range(n_atoms)]

    for i in range(n_atoms):
        for j in one_two[i]:
            one_three[i] |= one_two[j]
        one_three[i] -= one_two[i]
        one_three[i].discard(i)

    for i in range(n_atoms):
        for j in one_three[i]:
            one_four[i] |= one_two[j]
        one_four[i] -= one_two[i] | one_three[i]
        one_four[i].discard(i)

    shells = (one_two, one_three, one_four)
    excluded: set[tuple[int, int]] = set()
    for weight, shell in zip(special_weights, shells):
        if weight != 0.0:
            continue
        for i, partners in enumerate(shell):
            for j in partners:
                excluded.add((i, j) if i < j else (j, i))

    if not excluded:
        return np.empty((0, 2), dtype=np.int64)
    return np.array(sorted(excluded), dtype=np.int64)

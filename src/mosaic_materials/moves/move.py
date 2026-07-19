from abc import ABC, abstractmethod

import numpy as np


class MoveStrategy(ABC):
    """Abstract base class for MC move strategies."""

    changes_box: bool = False
    """Set True on moves that alter the simulation box (used e.g. by the
    trajectory writer to decide whether to store the cell each frame)."""

    @abstractmethod
    def propose(self) -> None:
        """Make a trial change, and send it into LAMMPS."""
        ...

    @abstractmethod
    def accept(self) -> None:
        """Called *after* a move is accepted; e.g. to refresh the box."""
        ...

    @abstractmethod
    def reject(self) -> None:
        """Revert LAMMPS back to the original state."""
        ...


class BaseMove(MoveStrategy):
    """
    Tracks an “old” and a “new” configuration for a set of atoms,
    and knows how to push either into LAMMPS.
    """

    def __init__(
        self,
        engine,
        atom_ids: list[int],
        rng: np.random.Generator | None = None,
    ):
        self.engine = engine
        self.lmp = engine.lmp
        self.system = engine.system
        self.atom_ids = np.asarray(atom_ids, dtype=int)
        self.rng = rng or np.random.default_rng()

        # --- the “old” coords + image flags, once per move ---
        # under the native RDF backend the committed state is held
        # natively and is bit-identical to what LAMMPS would return
        # (moves scatter box-wrapped coordinates, which LAMMPS never
        # rewraps), so skip the two gather round-trips; the periodic
        # gather-and-compare sync check polices the equivalence.
        provider = getattr(engine, "_native_state_provider", None)
        if provider is not None:
            self.pos_old, self.img_old = provider.positions_images(
                self.atom_ids
            )
        else:
            self.pos_old: np.ndarray = self.lmp.gather_atoms(
                "x", ids=self.atom_ids
            )  # shape (n,3)

            self.img_old: np.ndarray = self.lmp.gather_atoms(
                "image", ids=self.atom_ids
            )  # shape (n,3)

        # --- initialize the “new” to a copy of the old ---
        self.pos_new = self.pos_old.copy()
        self.img_new = self.img_old.copy()

    def _apply(self) -> None:
        """Send pos_new (and, without a native provider, img_new) into
        LAMMPS in one place.

        Under the native provider LAMMPS image flags are allowed to go
        stale: the energy never reads them, the provider's images are
        authoritative, and `engine.flush_lammps_state` reconciles them
        before anything externalises LAMMPS state."""

        self.lmp.scatter_atoms("x", self.pos_new, ids=self.atom_ids)
        if getattr(self.engine, "_native_state_provider", None) is None:
            self.lmp.scatter_atoms("image", self.img_new, ids=self.atom_ids)

    def accept(self) -> None:
        """By default, nothing special to do on accept."""
        pass

    def reject(self) -> None:
        """Restore the original coordinates/images.

        Under the native provider the restore is lazy: the atoms are
        marked dirty and reconciled in one scatter at the next driver
        choke point, instead of two scatters per rejection here."""

        if getattr(self.engine, "_native_state_provider", None) is not None:
            self.engine.mark_lammps_dirty(self.atom_ids)
            return
        self.lmp.scatter_atoms("x", self.pos_old, ids=self.atom_ids)
        self.lmp.scatter_atoms("image", self.img_old, ids=self.atom_ids)

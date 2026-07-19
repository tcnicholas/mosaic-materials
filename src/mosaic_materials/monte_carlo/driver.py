from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from ase.units import GPa, kB

from mosaic_materials.monte_carlo.adapt import MoveSpec
from mosaic_materials.monte_carlo.callbacks import DriverCallback
from mosaic_materials.monte_carlo.criteria import npt_accept, nvt_accept
from mosaic_materials.monte_carlo.schedules import Schedule
from mosaic_materials.state.state import SimulationState

MIN_TEMPERATURE: Final[float] = 1e-9  # K


class MCDriver:
    """
    An “adaptive” Metropolis driver:
      - Drives NVT (or NPT, if pressure_schedule provided)
      - Tunes each MoveSpec's tuning parameter to hit its target acceptance
      - Applies temperature/pressure schedules

    Pressure schedules supply values in GPa; they are converted to eV/Å³
    internally so that beta * (dU + P dV) is dimensionless.
    """

    def __init__(
        self,
        engine,
        move_specs: list[MoveSpec],
        temperature_schedule: Schedule,
        pressure_schedule: Schedule | None = None,
        callbacks: Sequence[DriverCallback] = (),
    ):
        # --- engine state ---
        if engine.units != "metal":
            raise ValueError(
                "MCDriver assumes LAMMPS 'metal' units (energies in eV, "
                f"distances in Å); engine has units {engine.units!r}."
            )
        self.engine = engine
        self.system = engine.system
        self.rng = engine.rng

        # move proposals reconstruct unwrapped coordinates with
        # orthorhombic-only arithmetic (pos + img * cell_lengths); on a
        # skewed cell the proposal itself is physically wrong and no
        # downstream gate can catch it (both RDF paths and LAMMPS see
        # the same wrong configuration). Refuse rather than sample
        # garbage. See .plans/review-response/01-correctness-gate.md (A).
        prism = getattr(self.system, "prism", None)
        if prism is not None and prism.is_skewed():
            raise ValueError(
                "MCDriver requires an orthorhombic cell: move proposals "
                "use orthorhombic unwrap arithmetic and are physically "
                "wrong on skewed cells "
                "(.plans/review-response/01-correctness-gate.md, item A)."
            )

        # --- available moves ---
        self.move_specs = list(move_specs)

        # move-type selection probabilities, fixed for the whole chain.
        weights = np.array([s.weight for s in self.move_specs], dtype=float)
        if np.all(weights == weights[0]):
            # uniform weights: keep the legacy selection call, which
            # consumes the RNG stream identically to runs recorded before
            # weights existed — seeded runs stay bit-reproducible.
            self._move_probs: np.ndarray | None = None
        else:
            self._move_probs = weights / weights.sum()

        # --- schedules ---
        self.temperature_schedule = temperature_schedule
        self.pressure_schedule = pressure_schedule

        # --- enthalpy constraint ---
        self._enthalpy_c = engine._enthalpy_constraint

        # --- callbacks ---
        self.callbacks: list[DriverCallback] = list(callbacks)

        # --- public-at-a-glance values for logging/callbacks ---
        self.temperature: float = np.nan
        self.beta: float = np.nan
        self.pressure: float | None = None

        # --- initial MC state ---
        self.state = SimulationState()
        self._chi2 = self._compute_chi2(self.state)
        self._U = (
            self._enthalpy_c.compute(self.state) if self._enthalpy_c else 0.0
        )
        self._V = self.system.volume

    def register_callback(self, cb: DriverCallback) -> None:
        """Add another function to be called every step."""

        self.callbacks.append(cb)

    def _compute_chi2(self, state: SimulationState) -> float:
        """Sum χ² over all non-enthalpy constraints."""

        total = 0.0
        state.costs.clear()
        for c in self.engine._chi2_constraints:
            val = c.compute(state)
            state.costs[c.label()] = float(val)
            total += val
        return total

    def _pick_move_spec(self) -> MoveSpec:
        """Select the next move type (probability proportional to each
        spec's `weight`; uniform default keeps the legacy RNG stream)."""

        if self._move_probs is None:
            return self.rng.choice(self.move_specs)
        i = int(self.rng.choice(len(self.move_specs), p=self._move_probs))
        return self.move_specs[i]

    def _update_thermo_controls(self, step: int) -> None:
        """Update temperature and pressure based on the current step."""

        T = max(self.temperature_schedule.value(step), MIN_TEMPERATURE)
        beta = 1.0 / (kB * T)

        self.temperature = T
        self.beta = beta

        if self._enthalpy_c:
            self._enthalpy_c.update_temperature(T)

        self.pressure = (
            self.pressure_schedule.value(step)
            if self.pressure_schedule
            else None
        )

    def run(self, n_steps: int, start: int = 0):
        """Run `n_steps` of MC."""

        for step in range(1, n_steps + 1):

            # --- reconcile any lazily-rejected coordinates BEFORE the
            # next move reads or perturbs LAMMPS state ---
            self.engine.reconcile_lammps()

            # --- update T & P (if applicable) ---
            self._update_thermo_controls(step + start)

            # --- pick & instantiate a move ---
            spec: MoveSpec = self._pick_move_spec()
            move = spec.instantiate(self.engine, self.rng)

            # --- snapshot old MC stats ---
            χ2_old = self._chi2
            U_old = self._U
            V_old = self._V

            # --- propose ---
            move.propose()
            self.engine.notify_move_proposed(move)
            self.engine.lmp.command("run 1 post no")

            # the run above refreshed forces/computes; constraints must not
            # trigger a second (redundant) force evaluation this step.
            self.engine._needs_compute = False

            # --- compute on a scratch state (trial only) ---
            trial_state = SimulationState()
            χ2_new = self._compute_chi2(trial_state)

            U_new = (
                self._enthalpy_c.compute(trial_state)
                if self._enthalpy_c
                else 0.0
            )
            if self._enthalpy_c:
                trial_state.costs[self._enthalpy_c.label()] = float(U_new)

            # cached in System; box moves invalidate it via refresh_box.
            V_new = self.system.volume

            # --- decide acceptance (NVT or NPT) ---
            if self.pressure is None:
                accept = nvt_accept(
                    U_old,
                    U_new,
                    self.beta,
                    chi2_old=χ2_old,
                    chi2_new=χ2_new,
                    rng=self.rng,
                )
            else:
                # volume moves know how many independent points they scaled
                # (molecules for rigid-molecule scaling, atoms otherwise).
                jac = getattr(move, "jacobian_power", None)
                N = jac() if jac is not None else self.system.all_atom_ids.size
                accept = npt_accept(
                    U_old,
                    U_new,
                    V_old,
                    V_new,
                    N,
                    self.beta,
                    self.pressure * GPa,  # GPa -> eV/Å³
                    chi2_old=χ2_old,
                    chi2_new=χ2_new,
                    rng=self.rng,
                )

            #  --- commit new state if accepted ---
            if accept:

                # commit new MC stats
                self._chi2 = χ2_new
                self._U = U_new
                self._V = V_new

                self.state = trial_state
                if hasattr(move, "accept"):
                    move.accept()
                self.engine.notify_move_accepted(move)

                spec.record(True)
            else:
                move.reject()
                self.engine.notify_move_rejected(move)
                spec.record(False)

            # --- call all callbacks ---
            for cb in self.callbacks:
                cb(
                    self, step + start,
                    spec, accept, self._chi2, self._U, self._V
                )

            yield step + start, spec.name, accept, self._chi2, self._U, self._V

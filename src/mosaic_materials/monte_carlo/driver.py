from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
from ase.units import GPa, kB

from mosaic_materials.monte_carlo.adapt import MoveSpec
from mosaic_materials.monte_carlo.callbacks import DriverCallback
from mosaic_materials.monte_carlo.criteria import (
    npt_accept,
    nvt_accept,
    stage_accept,
)
from mosaic_materials.monte_carlo.schedules import Schedule
from mosaic_materials.state.state import SimulationState

MIN_TEMPERATURE: Final[float] = 1e-9  # K

_TUNING_LOG = logging.getLogger("mosaic.mc.tuning")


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
        tune_until: int | Literal["forever"] | None = None,
        acceptance: Literal["standard", "delayed"] = "standard",
    ):
        """
        tune_until
            Burn-in horizon for proposal-amplitude adaptation, in
            ABSOLUTE chain steps (comparable across chunked restarts via
            `run(..., start=...)`). Tuning runs while step <= tune_until;
            at the first step beyond it the amplitudes freeze bit-exactly
            and the transition is logged with the frozen values —
            continued adaptation does not define a fixed transition
            kernel (.plans/review-response/01-correctness-gate.md, B).
            "forever" retains the legacy perpetual adaptation for
            replaying pre-change seeded runs. None (the default) raises
            if any spec has tuning parameters: the horizon is a sampling
            decision that must be made explicitly.
        """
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

        # --- acceptance protocol ---
        # "delayed" is exact two-stage (delayed) acceptance: cheapest
        # factor first per move type, the expensive factor evaluated only
        # on stage-1 survival. It is an opt-in NEW chain [CHAIN-BREAKING
        # when enabled]: it draws the two stages' uniforms in a fixed
        # per-move-type order, so seeded trajectories differ from the
        # single-stage protocol by construction (05-delayed-acceptance.md).
        if acceptance not in ("standard", "delayed"):
            raise ValueError(
                f"acceptance must be 'standard' or 'delayed', got "
                f"{acceptance!r}"
            )
        # NPT delayed acceptance (06): the thermodynamic stage folds in
        # βPΔV and the (N+1)·ln(V'/V) Jacobian (see _decide_delayed); the
        # NVT path is byte-unchanged. No guard needed.
        self.acceptance = acceptance

        # --- available moves ---
        self.move_specs = list(move_specs)

        # --- burn-in horizon for amplitude adaptation ---
        tunable = [s.name for s in self.move_specs if s._param_names]
        if tune_until is None and tunable:
            raise ValueError(
                "tune_until must be set explicitly when move specs have "
                f"tuning parameters ({tunable}): pass an absolute burn-in "
                "step count (amplitudes freeze beyond it), or 'forever' "
                "for the legacy perpetual adaptation "
                "(.plans/review-response/01-correctness-gate.md, item B)."
            )
        if tune_until is not None and tune_until != "forever":
            tune_until = int(tune_until)
        self.tune_until = tune_until
        # a spec may arrive pre-frozen from a restarted chunk's state.
        self._tuning_frozen = all(s.frozen for s in self.move_specs) if (
            self.move_specs
        ) else True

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

    def _maybe_freeze_tuning(self, absolute_step: int) -> None:
        """Freeze all specs' amplitudes once the burn-in horizon passes;
        log the transition step and the frozen values exactly once."""

        if self._tuning_frozen or self.tune_until == "forever":
            return
        if self.tune_until is not None and absolute_step > self.tune_until:
            frozen = {s.name: s.freeze() for s in self.move_specs}
            self._tuning_frozen = True
            self.tuning_frozen_at = absolute_step
            self.tuning_frozen_values = frozen
            _TUNING_LOG.info(
                "proposal adaptation frozen at step %d (tune_until=%d): %s",
                absolute_step, self.tune_until, frozen,
            )

    def _pick_move_spec(self) -> MoveSpec:
        """Select the next move type (probability proportional to each
        spec's `weight`; uniform default keeps the legacy RNG stream)."""

        if self._move_probs is None:
            return self.rng.choice(self.move_specs)
        i = int(self.rng.choice(len(self.move_specs), p=self._move_probs))
        return self.move_specs[i]

    def _thermo_factor(self, move, U_old, V_old, U_new):
        """Log-acceptance factor for the thermodynamic (energy) stage.

        NVT (``self.pressure is None``): ``β·ΔU`` — byte-identical to the
        pre-06 behaviour. NPT: the full isothermal-isobaric factor
        ``β(ΔU + PΔV) − (N+1)·ln(V'/V)`` (06), mirroring `npt_accept`
        exactly (same GPa conversion, same ``jacobian_power``, same
        log-volume Jacobian power N+1 — verified against
        ``VolumeMove.propose``'s ln-V-symmetric draw). For a local move
        under NPT the box is unchanged, so ΔV = 0 and ln(V'/V) = 0 and it
        collapses back to ``β·ΔU``.
        """

        dU = U_new - U_old
        if self.pressure is None:
            return self.beta * dU
        V_new = self.system.volume
        dV = V_new - V_old
        ln_ratio = np.log(V_new) - np.log(V_old)
        jac = getattr(move, "jacobian_power", None)
        n = jac() if jac is not None else self.system.all_atom_ids.size
        jpow = n + 1  # log-volume proposal (Δ = ln V), matches npt_accept
        return self.beta * (dU + self.pressure * GPa * dV) - jpow * ln_ratio

    def _decide_delayed(self, move, chi2_old, U_old, V_old):
        """Two-stage (delayed) acceptance for an already-proposed move.

        Cheapest factor first per move type — χ² for local moves (the
        RDF delta is cheap; the energy is a LAMMPS force call), energy for
        volume moves (a cheap thermodynamic rejection skips the O(N²)
        histogram rebuild). The expensive factor's computation is DEFERRED
        and only runs on stage-1 survival, so a stage-1 rejection never
        triggers it (for χ²-first this means the LAMMPS ``run 1`` is
        skipped entirely).

        The thermodynamic stage factor is ``β·ΔU`` under NVT and the full
        ``β(ΔU + PΔV) − (N+1)ln(V'/V)`` under NPT (06, via
        ``_thermo_factor``); summed with the χ² factor it reproduces the
        single-stage ``npt_accept`` cost, so DA is distributionally (not
        step-) equivalent to standard. NVT is byte-unchanged.

        RNG order (frozen): the two stages draw their uniforms in the
        per-move-type order above, each stage drawing only when its factor
        is strictly positive (`stage_accept`).

        Returns ``(accept, chi2_new, U_new, trial_state, rdf_staged)``;
        ``rdf_staged`` records whether ``notify_move_proposed`` ran, so the
        caller can match commit/discard exactly.
        """

        cache: dict = {}

        def eval_chi2():
            if "chi2" not in cache:
                self.engine.notify_move_proposed(move)
                cache["rdf_staged"] = True
                ts = SimulationState()
                cache["chi2"] = (self._compute_chi2(ts), ts)
            return cache["chi2"]

        def eval_energy():
            if "energy" not in cache:
                self.engine.lmp.command("run 1 post no")
                self.engine._needs_compute = False
                if self._enthalpy_c:
                    u = self._enthalpy_c.compute(SimulationState())
                else:
                    u = 0.0
                cache["energy"] = u
            return cache["energy"]

        stages = (
            ("energy", "chi2")
            if getattr(move, "changes_box", False)
            else ("chi2", "energy")
        )

        chi2_new, U_new, trial_state = chi2_old, U_old, None
        accept = True
        for kind in stages:
            if kind == "chi2":
                chi2_new, trial_state = eval_chi2()
                factor = chi2_new - chi2_old
            else:
                U_new = eval_energy()
                factor = self._thermo_factor(move, U_old, V_old, U_new)
            if not stage_accept(factor, self.rng):
                accept = False
                break
        return accept, chi2_new, U_new, trial_state, cache.get(
            "rdf_staged", False
        )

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

            # --- burn-in horizon (absolute steps; restart-safe) ---
            self._maybe_freeze_tuning(step + start)

            # --- pick & instantiate a move ---
            spec: MoveSpec = self._pick_move_spec()
            move = spec.instantiate(self.engine, self.rng)

            # --- snapshot old MC stats ---
            χ2_old = self._chi2
            U_old = self._U
            V_old = self._V

            # --- propose ---
            move.propose()

            # --- delayed (two-stage) acceptance: separate path ---
            if self.acceptance == "delayed":
                (accept, χ2_new, U_new, da_trial_state,
                 rdf_staged) = self._decide_delayed(move, χ2_old, U_old,
                                                     V_old)
                V_new = self.system.volume
                if accept:
                    self._chi2 = χ2_new
                    self._U = U_new
                    self._V = V_new
                    if da_trial_state is not None:
                        self.state = da_trial_state
                    if hasattr(move, "accept"):
                        move.accept()
                    self.engine.notify_move_accepted(move)
                    spec.record(True)
                else:
                    move.reject()
                    if rdf_staged:
                        self.engine.notify_move_rejected(move)
                    spec.record(False)
                for cb in self.callbacks:
                    cb(self, step + start, spec, accept,
                       self._chi2, self._U, self._V)
                yield (step + start, spec.name, accept,
                       self._chi2, self._U, self._V)
                continue

            self.engine.notify_move_proposed(move)

            # B (oracle-defect fix): a change_box (this volume proposal, or
            # a prior rejected volume's box restore) can leave stale
            # occasional-list state on the lammps RDF compute; re-register
            # the request BEFORE the run 1 that rebuilds its list. No-op
            # for the native backend (_rdf_reregister is None there), so
            # the volume-free / native paths are byte-unchanged.
            if self.engine._rdf_reregister is not None and (
                getattr(move, "changes_box", False)
                or self.engine._restored_box_pending
            ):
                self.engine.reregister_rdf_compute()
                self.engine._restored_box_pending = False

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
                # B: a rejected volume move restores the box via change_box,
                # leaving stale occasional-list state for the NEXT
                # evaluation — arm the flag (lammps backend only).
                if (
                    self.engine._rdf_reregister is not None
                    and getattr(move, "changes_box", False)
                ):
                    self.engine._restored_box_pending = True
                spec.record(False)

            # --- call all callbacks ---
            for cb in self.callbacks:
                cb(
                    self, step + start,
                    spec, accept, self._chi2, self._U, self._V
                )

            yield step + start, spec.name, accept, self._chi2, self._U, self._V

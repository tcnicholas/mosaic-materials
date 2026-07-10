from __future__ import annotations

from mosaic_materials.constraints import Constraint
from mosaic_materials.state.state import SimulationState


class EnthalpyConstraint(Constraint):
    def __init__(self, temperature_Kelvin: float, weight: float = 1.0):
        super().__init__(weight=weight)
        self.temperature = temperature_Kelvin

    def compute(self, state: SimulationState) -> float:
        """Return the raw potential energy (LAMMPS "pe", in engine units)."""
        return self.engine.lmp.get_thermo("pe")  # type: ignore[no-any-return]

    def label(self):
        return "c_enthalpy"

    def update_temperature(self, temperature_Kelvin: float):
        """Record the current temperature (no energy scaling is stored here)."""
        self.temperature = temperature_Kelvin

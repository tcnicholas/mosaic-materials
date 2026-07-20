from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from ase.data import atomic_numbers

from mosaic_materials.constraints.total_scattering import (
    StructureFactorConstraint,
    TotalRDFConstraint,
)
from mosaic_materials.data.xray_form_factors import XRAY_SCATTERING_FACTORS
from mosaic_materials.state.composition import Composition

__all__ = [
    "XRAY_SCATTERING_FACTORS",  # re-exported; the data lives in
    # mosaic_materials.data.xray_form_factors (01 quality win 3)
    "XrayStructureFactorConstraint",
    "XrayTotalRDFConstraint",
    "form_factors",
]

if TYPE_CHECKING:
    from mosaic_materials.engine import MCEngine


class XrayStructureFactorConstraint(StructureFactorConstraint):
    """
    Total X-ray scattering structure factor constraint.

    Uses:
      S_ij(Q) = 4πp Z_i Z_j ∫ [g_ij(r)-1] (r sin(Qr)/Q) dr
    """

    default_minimise_differences: bool = True

    def __init__(
        self,
        name: str,
        q_exp: np.ndarray,
        fq_exp: np.ndarray,
        rdf_constraint_name: str = "c_rdf",
        sigma: np.ndarray | float = 1.0,
        weight: float = 1.0,
        multiply_by_q: bool = False,
        minimise_differences: bool = True,
    ):
        super().__init__(
            name,
            q_exp,
            fq_exp,
            rdf_constraint_name,
            sigma,
            weight,
            multiply_by_q,
            minimise_differences,
        )

    def install(self, engine: MCEngine) -> None:
        """
        Nothing to install in LAMMPS itself. We compute required constants.
        """

        assert engine.system is not None, (
            "System must be set before installing "
            "XRayStructureFactorConstraint."
        )

        super().install(engine)

        self._constants = (
            form_factors(
                engine.system.elements,
                engine.system.element_pairs,
                self.q_exp,
                engine.system.composition,
            )
            * 4 * np.pi
        )

    def _compute_partials(self, gr: np.ndarray) -> np.ndarray:
        """
        Overrides the base so that
           raw = (g(r)-1)·rsum.T   shape (n_pairs, n_Q)
        is multiplied *elementwise* by a same-shape form-factor matrix.
        """

        rho0 = self.engine.system.atomic_number_density

        diffs = gr - 1.0                    # (n_pairs, n_bins)
        raw = diffs.dot(self._rsum)         # (n_pairs, n_Q)      # type: ignore
        return raw * self._constants * rho0 # elementwise → (n_pairs, n_Q)


class XrayTotalRDFConstraint(TotalRDFConstraint):
    """ Total radial distribution constraint for X-ray scattering data. """

    def __init__(
        self,
        name: str,
        r_exp: npt.NDArray[np.floating],
        gr_exp: npt.NDArray[np.floating],
        rdf_constraint_name: str = "c_rdf",
        sigma: np.ndarray | float = 1.0,
        weight: float = 1.0,
        minimise_differences: bool = False,
        is_dofr: bool = False,
    ):
        super().__init__(
            name=name,
            r_exp=r_exp,
            gr_exp=gr_exp,
            rdf_constraint_name=rdf_constraint_name,
            sigma=sigma,
            weight=weight,
            minimise_differences=minimise_differences,
            is_dofr=is_dofr,
        )
    
    def install(self, engine: MCEngine) -> None:
        """ Install the X-ray scattering constraint. """

        assert engine.system is not None, (
            "System must be set before installing "
            "XrayTotalRDFConstraint."
        )

        super().install(engine)

        norm = np.sum([
            engine.system.composition.atomic_fraction(i) * atomic_numbers[i]
            for i in engine.system.elements
        ]) ** 2

        self._constants = np.array(
            [
                (2 - int(i == j))
                * atomic_numbers[i]
                * atomic_numbers[j]
                * engine.system.composition.atomic_fraction(i)
                * engine.system.composition.atomic_fraction(j)
                for i, j in engine.system.element_pairs
            ]
        ) / norm


def form_factors(
    elements: tuple[str, ...],
    atom_pairs: list[tuple[str, str]],
    q_values: np.ndarray,
    composition: Composition,
) -> np.ndarray:
    """
    Vectorized calculation of pairwise partial X‐ray form-factors p_ij(Q).

    f_i(s) = A e^{−a s²} + B e^{−b s²} + C e^{−c s²} + D e^{−d s²} + E
    with s = Q/(4π).

    Then
      p_ij(Q) = α_{ij} c_i c_j f_i(s) f_j(s)
                / [ ∑_k c_k f_k(s) ]²

    Returns
    -------
    ppff : ndarray shape (n_pairs, n_q)
    """

    n_q = q_values.size

    s2 = (q_values / (4 * np.pi)) ** 2
    coeffs = np.array(
        [XRAY_SCATTERING_FACTORS[atomic_numbers[el]] for el in elements],
        dtype=float,
    )

    if np.isnan(coeffs).any():
        missing = [
            el for el, row in zip(elements, coeffs) if np.isnan(row).any()
        ]
        raise ValueError(
            "No X-ray form-factor coefficients tabulated for element(s): "
            f"{missing}. Add them to XRAY_SCATTERING_FACTORS."
        )

    A, a, B, b, C, c, D, d, E = coeffs.T  # each is shape (n_el,)

    ff = (
        A[:, None] * np.exp(-a[:, None] * s2[None, :])
        + B[:, None] * np.exp(-b[:, None] * s2[None, :])
        + C[:, None] * np.exp(-c[:, None] * s2[None, :])
        + D[:, None] * np.exp(-d[:, None] * s2[None, :])
        + E[:, None]
    )

    conc = np.array([composition.atomic_fraction(el) for el in elements])
    denom = np.sum(conc[:, None] * ff, axis=0) ** 2

    n_pairs = len(atom_pairs)
    ppff = np.empty((n_pairs, n_q), dtype=float)

    for idx, (i_sym, j_sym) in enumerate(atom_pairs):
        i = elements.index(i_sym)
        j = elements.index(j_sym)
        alpha = 2 - int(i == j)
        ppff[idx] = alpha * conc[i] * conc[j] * ff[i] * ff[j]

    ppff /= denom[None, :]

    return ppff

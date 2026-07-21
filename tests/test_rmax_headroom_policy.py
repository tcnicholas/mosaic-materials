"""06 workstream 2 — r_max headroom policy at chain start.

At install the RDFConstraint logs the tolerable isotropic volume
contraction before r_max hits box/2 (choose r_max from the expected
minimum box), and — on the lammps backend — warns when r_max + skin sits
on a neighbour bin-count threshold (r_max + skin an exact rational
fraction of min(L)), the fragile stencil edge the oracle defect lived on.
"""

import logging

import ase
import numpy as np
import pytest

from mosaic_materials.constraints.rdf import RDFConstraint
from mosaic_materials.engine import MCEngine


def make_engine(n=12, seed=0, cell=12.0):
    rng = np.random.default_rng(seed)
    atoms = ase.Atoms(
        symbols=["Ar"] * n,
        scaled_positions=rng.random((n, 3)),
        cell=np.diag([cell, cell, cell]),
        pbc=True,
    )
    atoms.arrays["mol-id"] = np.arange(n) + 1
    engine = MCEngine(cores=1, seed=seed)
    engine.load_ase_atoms(atoms)
    engine.add_force_field("zero 4.0", "* *")
    return engine


def test_headroom_reported_and_contraction_value(caplog):
    # r_max=5, min(L)=12 -> scale_crit=10/12, tol=1-(10/12)^3 = 0.421
    engine = make_engine(cell=12.0)
    try:
        with caplog.at_level(logging.INFO,
                             logger="mosaic_materials.constraints.rdf"):
            engine.add_constraint(
                RDFConstraint(name="c_rdf", r_max=5.3, backend="lammps"))
        msg = "\n".join(r.message for r in caplog.records)
        assert "tolerable isotropic volume contraction" in msg
        scale = 2 * 5.3 / 12.0
        pct = 100.0 * (1.0 - scale ** 3)
        assert f"{pct:.1f}%" in msg
    finally:
        engine.close()


def test_stencil_warning_fires_on_bin_threshold():
    # r_max=5, skin=1 -> binsize=3; min(L)/binsize = 12/3 = 4.0 (integer)
    engine = make_engine(cell=12.0)
    try:
        with pytest.warns(UserWarning, match="bin-count threshold"):
            engine.add_constraint(
                RDFConstraint(name="c_rdf", r_max=5.0, backend="lammps"))
    finally:
        engine.close()


def test_no_stencil_warning_off_threshold(recwarn):
    # r_max=5.3 -> binsize=3.15; 12/3.15 = 3.81 (well off any integer)
    engine = make_engine(cell=12.0)
    try:
        engine.add_constraint(
            RDFConstraint(name="c_rdf", r_max=5.3, backend="lammps"))
        assert not any("bin-count threshold" in str(w.message)
                       for w in recwarn.list)
    finally:
        engine.close()


def test_native_reports_headroom_without_stencil_warning(caplog, recwarn):
    engine = make_engine(cell=12.0)
    try:
        with caplog.at_level(logging.INFO,
                             logger="mosaic_materials.constraints.rdf"):
            engine.add_constraint(
                RDFConstraint(name="c_rdf", r_max=5.0, backend="native"))
        msg = "\n".join(r.message for r in caplog.records)
        assert "tolerable isotropic volume contraction" in msg
        # native rebuilds fully -> no stencil (bin-topology) warning
        assert not any("bin-count threshold" in str(w.message)
                       for w in recwarn.list)
    finally:
        engine.close()

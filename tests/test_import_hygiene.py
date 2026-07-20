"""Import hygiene (review-response 01, quality win 1).

matplotlib costs ~0.5 s of import time and belongs nowhere near the
sampling hot path: importing the constraints (or the driver) must not
pull it in. Checked in a subprocess so this test is immune to whatever
the rest of the suite already imported.
"""

import subprocess
import sys

CHECK = (
    "import sys;"
    "import mosaic_materials.constraints;"
    "import mosaic_materials.monte_carlo.driver;"
    "import mosaic_materials.data;"
    "sys.exit(1 if 'matplotlib' in sys.modules else 0)"
)


def test_hot_path_does_not_import_matplotlib():
    result = subprocess.run(
        [sys.executable, "-c", CHECK], capture_output=True, text=True
    )
    assert result.returncode == 0, (
        "importing the constraints/driver hot path pulled in matplotlib:\n"
        + result.stderr
    )


def test_plotting_still_works_lazily():
    # the plotting helpers must still import and run on demand.
    from mosaic_materials.misc.plot import set_style

    set_style()
    import matplotlib

    assert matplotlib  # imported lazily, on use

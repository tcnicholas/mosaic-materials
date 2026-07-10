"""Shared test configuration.

Force a headless matplotlib backend before any package module imports
pyplot, so the suite runs in CI / over SSH without a display.
"""

import matplotlib

matplotlib.use("Agg")

"""Tests for temperature/pressure schedules."""

import numpy as np
import pytest

from mosaic_materials.monte_carlo.schedules import (
    ConstantSchedule,
    ExponentialDecaySchedule,
    LinearSchedule,
)


def test_constant():
    s = ConstantSchedule(300.0)
    assert s.value(0) == s.value(10_000) == 300.0


def test_linear_endpoints_and_midpoint():
    s = LinearSchedule(start=1000.0, stop=100.0, n_steps=1000)
    assert s.value(0) == pytest.approx(1000.0)
    assert s.value(500) == pytest.approx(550.0)
    assert s.value(1000) == pytest.approx(100.0)


def test_linear_clamps_beyond_n_steps():
    s = LinearSchedule(start=1000.0, stop=100.0, n_steps=1000)
    assert s.value(5000) == pytest.approx(100.0)
    assert s.value(-50) == pytest.approx(1000.0)


def test_exponential_decay():
    s = ExponentialDecaySchedule(start=500.0, decay=0.01)
    assert s.value(0) == pytest.approx(500.0)
    assert s.value(100) == pytest.approx(500.0 * np.exp(-1.0))

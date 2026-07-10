"""Tests for MoveSpec acceptance-rate tuning."""

import pytest

from mosaic_materials.monte_carlo.adapt import MoveSpec


class DummyMove:
    tuning_param = "max_disp"


class DummyTwoParamMove:
    tuning_params = ("max_disp", "max_angle")


def _spec(**overrides):
    defaults = dict(
        name="dummy",
        move_class=DummyMove,
        selector=lambda system, rng: [1],
        kwargs={"max_disp": 1.0},
        target_acceptance=0.5,
        adjustment_factor=2.0,
        interval=10,
    )
    defaults.update(overrides)
    return MoveSpec(**defaults)


def test_param_grows_when_acceptance_above_target():
    spec = _spec()
    for _ in range(10):
        spec.record(True)  # 100% > 50% target
    assert spec.kwargs["max_disp"] == pytest.approx(2.0)


def test_param_shrinks_when_acceptance_below_target():
    spec = _spec()
    for _ in range(10):
        spec.record(False)  # 0% < 50% target
    assert spec.kwargs["max_disp"] == pytest.approx(0.5)


def test_no_adjustment_before_interval():
    spec = _spec()
    for _ in range(9):
        spec.record(True)
    assert spec.kwargs["max_disp"] == pytest.approx(1.0)


def test_counters_reset_after_adjustment():
    spec = _spec()
    for _ in range(10):
        spec.record(True)
    assert spec._trial_count == 0 and spec._accept_count == 0
    # a fresh window of rejections halves the (now doubled) parameter
    for _ in range(10):
        spec.record(False)
    assert spec.kwargs["max_disp"] == pytest.approx(1.0)


def test_min_and_max_clamps():
    spec = _spec(min_values={"max_disp": 0.8}, max_values={"max_disp": 1.5})
    for _ in range(10):
        spec.record(False)
    assert spec.kwargs["max_disp"] == pytest.approx(0.8)  # clamped, not 0.5
    for _ in range(20):
        spec.record(True)
    assert spec.kwargs["max_disp"] == pytest.approx(1.5)  # clamped, not 1.6+


def test_tuning_param_discovered_from_move_class():
    spec = _spec()
    assert spec._param_names == ["max_disp"]


def test_alternate_mode_updates_one_param_per_window():
    spec = _spec(
        move_class=DummyTwoParamMove,
        kwargs={"max_disp": 1.0, "max_angle": 10.0},
        adjust_mode="alternate",
    )
    for _ in range(10):
        spec.record(True)
    # first window touches only the first parameter
    assert spec.kwargs["max_disp"] == pytest.approx(2.0)
    assert spec.kwargs["max_angle"] == pytest.approx(10.0)
    for _ in range(10):
        spec.record(True)
    assert spec.kwargs["max_angle"] == pytest.approx(20.0)


def test_missing_tuning_param_in_kwargs_raises():
    with pytest.raises(ValueError, match="max_disp"):
        _spec(kwargs={})


def test_adjustment_factor_below_one_raises():
    with pytest.raises(ValueError, match="adjustment_factor"):
        _spec(adjustment_factor=0.9)


def test_invalid_adjust_mode_raises():
    with pytest.raises(ValueError, match="adjust_mode"):
        _spec(adjust_mode="bogus")

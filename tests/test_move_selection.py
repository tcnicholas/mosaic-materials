"""Weighted move-type selection (MoveSpec.weight + MCDriver._pick_move_spec).

The uniform-weight default must consume the RNG stream exactly as the
legacy `rng.choice(move_specs)` call did, so seeded runs recorded before
weights existed stay bit-reproducible (and the perf-campaign identity
gates stay valid). The weighted path only engages when weights differ.
"""

import numpy as np
import pytest

from mosaic_materials.monte_carlo.adapt import MoveSpec
from mosaic_materials.monte_carlo.driver import MCDriver
from mosaic_materials.monte_carlo.schedules import ConstantSchedule


class _NoTuneMove:
    """Move class with no tuning parameters."""


class _FakeLmp:
    def get_thermo(self, name):
        assert name == "vol"
        return 1000.0


class _FakeSystem:
    # the driver reads the (cached) volume through System since the
    # perf-campaign phase 1a; model that contract, not lmp.get_thermo.
    volume = 1000.0


class _FakeEngine:
    units = "metal"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.lmp = _FakeLmp()
        self.system = _FakeSystem()
        self._enthalpy_constraint = None
        self._chi2_constraints = []


def _spec(name, weight=1.0):
    return MoveSpec(
        name=name,
        move_class=_NoTuneMove,
        selector=lambda system, rng: [1],
        kwargs={},
        weight=weight,
    )


def _driver(specs, seed=0):
    return MCDriver(_FakeEngine(seed), specs, ConstantSchedule(300.0))


# --- MoveSpec.weight ---


def test_weight_defaults_to_one():
    assert _spec("a").weight == 1.0


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_weight_raises(bad):
    with pytest.raises(ValueError, match="weight"):
        _spec("a", weight=bad)


# --- driver selection ---


class _TunableMove:
    tuning_param = "amp"


def _tunable_spec(name, amp=0.1, interval=5):
    return MoveSpec(
        name=name,
        move_class=_TunableMove,
        selector=lambda system, rng: [1],
        kwargs={"amp": amp},
        interval=interval,
    )


# --- burn-in horizon (review-response 01-B) ---


def test_tune_until_required_for_tunable_specs():
    with pytest.raises(ValueError, match="tune_until"):
        MCDriver(
            _FakeEngine(), [_tunable_spec("a")], ConstantSchedule(300.0)
        )


def test_tune_until_not_required_without_tunable_specs():
    _driver([_spec("a")])  # kwargs={} -> nothing to tune


def test_amplitudes_adjust_before_horizon_and_freeze_after(caplog):
    spec = _tunable_spec("a", amp=0.1, interval=5)
    driver = MCDriver(
        _FakeEngine(), [spec], ConstantSchedule(300.0), tune_until=100
    )

    # before the horizon: tuning as today.
    for _ in range(5):
        spec.record(True)
    tuned = spec.kwargs["amp"]
    assert tuned != 0.1

    # crossing the horizon freezes once, logs step + frozen values.
    with caplog.at_level("INFO", logger="mosaic.mc.tuning"):
        driver._maybe_freeze_tuning(100)
        assert not spec.frozen
        driver._maybe_freeze_tuning(101)
        assert spec.frozen
        driver._maybe_freeze_tuning(102)  # idempotent, no second log
    freeze_logs = [r for r in caplog.records if "frozen" in r.message]
    assert len(freeze_logs) == 1
    assert driver.tuning_frozen_at == 101
    assert driver.tuning_frozen_values == {"a": {"amp": tuned}}

    # after: amplitudes are bit-frozen through any outcome pattern.
    for accepted in (True, True, False, True, False) * 4:
        spec.record(accepted)
    assert spec.kwargs["amp"] == tuned


def test_tune_forever_is_legacy_perpetual_adaptation():
    spec = _tunable_spec("a", interval=5)
    driver = MCDriver(
        _FakeEngine(), [spec], ConstantSchedule(300.0),
        tune_until="forever",
    )
    driver._maybe_freeze_tuning(10**9)
    assert not spec.frozen
    for _ in range(5):
        spec.record(True)
    assert spec.kwargs["amp"] != 0.1  # still adapting


def test_prefrozen_restart_state_stays_frozen():
    spec = _tunable_spec("a")
    spec.frozen = True  # as restored from a chunk's moves_state.json
    driver = MCDriver(
        _FakeEngine(), [spec], ConstantSchedule(300.0), tune_until=100
    )
    assert driver._tuning_frozen
    amp = spec.kwargs["amp"]
    for _ in range(10):
        spec.record(True)
    assert spec.kwargs["amp"] == amp


def test_uniform_weights_keep_legacy_rng_stream():
    specs = [_spec("a"), _spec("b"), _spec("c")]
    driver = _driver(specs, seed=7)
    assert driver._move_probs is None

    picked = [driver._pick_move_spec().name for _ in range(200)]
    reference_rng = np.random.default_rng(7)
    expected = [reference_rng.choice(specs).name for _ in range(200)]
    assert picked == expected


def test_equal_nonunit_weights_also_use_legacy_path():
    driver = _driver([_spec("a", 2.0), _spec("b", 2.0)])
    assert driver._move_probs is None


def test_weighted_probabilities_normalised():
    driver = _driver([_spec("a", 1.0), _spec("b", 1.0), _spec("c", 0.04)])
    np.testing.assert_allclose(
        driver._move_probs, np.array([1.0, 1.0, 0.04]) / 2.04
    )


def test_weighted_selection_frequencies():
    specs = [
        _spec("translate", 1.0),
        _spec("translate_rotate", 1.0),
        _spec("volume", 0.04),  # ~2% of trials, the literature-guided mix
    ]
    driver = _driver(specs, seed=11)

    n = 20_000
    counts = {"translate": 0, "translate_rotate": 0, "volume": 0}
    for _ in range(n):
        counts[driver._pick_move_spec().name] += 1

    assert counts["volume"] / n == pytest.approx(0.04 / 2.04, abs=0.005)
    assert counts["translate"] / n == pytest.approx(1.0 / 2.04, abs=0.015)
    assert sum(counts.values()) == n

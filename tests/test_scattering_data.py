"""Tests for the ScatteringData container."""

import numpy as np
import pytest

from mosaic_materials.data.total_scattering import ScatteringData


def _data(n=50):
    q = np.linspace(0.5, 25.0, n)
    y = np.sin(q) / q
    return np.column_stack((q, y))


def test_scalar_sigma_broadcast():
    sd = ScatteringData(data=_data(), sigmas=0.5)
    assert sd.single_weight
    assert np.allclose(sd.weight_array, 0.5)
    assert sd.weight_array.shape == (50,)


def test_sigma_array_shape_validated():
    with pytest.raises(ValueError):
        ScatteringData(data=_data(50), sigmas=np.ones(49))


def test_data_shape_validated():
    with pytest.raises(ValueError):
        ScatteringData(data=np.arange(10.0), sigmas=1.0)


def test_x_y_views():
    arr = _data()
    sd = ScatteringData(data=arr, sigmas=1.0)
    assert np.array_equal(sd.x, arr[:, 0])
    assert np.array_equal(sd.y, arr[:, 1])


def test_multiply_divide_q_roundtrip():
    sd = ScatteringData(data=_data(), sigmas=1.0)
    y0 = sd.y.copy()
    sd.multiply_by_q()
    assert sd.multiply_q
    assert np.allclose(sd.y, y0 * sd.x)
    sd.multiply_by_q()  # idempotent
    assert np.allclose(sd.y, y0 * sd.x)
    sd.divide_by_q()
    assert not sd.multiply_q
    assert np.allclose(sd.y, y0)


def test_scale_intensity_adjusts_sigmas_inversely():
    sd = ScatteringData(data=_data(), sigmas=2.0)
    sd.scale_intensity(4.0)
    assert np.allclose(sd.weight_array, 0.5)


def test_restrict_x_bounds():
    sd = ScatteringData(data=_data(), sigmas=1.0)
    out = sd.restrict_x(xmin=5.0, xmax=10.0)
    assert out.x.min() >= 5.0 and out.x.max() <= 10.0
    assert out is not sd  # default is a copy


def test_restrict_x_inplace_returns_self():
    sd = ScatteringData(data=_data(), sigmas=1.0)
    out = sd.restrict_x(xmin=5.0, inplace=True)
    assert out is sd
    assert sd.x.min() >= 5.0


def test_restrict_x_empty_raises():
    sd = ScatteringData(data=_data(), sigmas=1.0)
    with pytest.raises(ValueError):
        sd.restrict_x(xmin=100.0)


def test_from_file_two_columns(tmp_path):
    p = tmp_path / "fq.dat"
    np.savetxt(p, _data())
    sd = ScatteringData.from_file(p, sigmas=0.1)
    assert sd.x.shape == (50,)
    assert np.allclose(sd.weight_array, 0.1)


def test_from_file_three_columns_uses_sigma_column(tmp_path):
    arr = np.column_stack((_data(), np.full(50, 0.25)))
    p = tmp_path / "fq3.dat"
    np.savetxt(p, arr)
    sd = ScatteringData.from_file(p)
    assert np.allclose(sd.weight_array, 0.25)


def test_save_roundtrip(tmp_path):
    sd = ScatteringData(data=_data(), sigmas=0.3)
    p = tmp_path / "out.dat"
    sd.save(p, include_sigmas=True)
    back = np.loadtxt(p)
    assert back.shape == (50, 3)
    assert np.allclose(back[:, 2], 0.3, atol=1e-6)

"""Tests for move geometry helpers and move-class metadata."""

import numpy as np
import pytest

from mosaic_materials.moves import (
    RotateMove,
    TranslateMove,
    TranslateRotateMove,
    VolumeMove,
)
from mosaic_materials.moves.move import MoveStrategy
from mosaic_materials.moves.utils import (
    _rotate_cluster_inplace,
    random_vector,
    rodrigues,
    unit_vector,
)

# --- changes_box metadata (used by the trajectory writer) ---


def test_volume_move_declares_box_change():
    assert VolumeMove.changes_box is True


@pytest.mark.parametrize(
    "cls", [TranslateMove, RotateMove, TranslateRotateMove]
)
def test_fixed_box_moves_do_not_declare_box_change(cls):
    assert cls.changes_box is False


def test_base_default_is_false():
    assert MoveStrategy.changes_box is False


# --- vector helpers ---


def test_unit_vector_normalises():
    v = unit_vector(np.array([3.0, 4.0, 0.0]))
    assert np.linalg.norm(v) == pytest.approx(1.0)
    assert v == pytest.approx(np.array([0.6, 0.8, 0.0]))


@pytest.mark.parametrize("r1,r2", [(0.0, 0.5), (0.3, 0.7), (0.99, 0.01)])
def test_random_vector_is_unit_length(r1, r2):
    v = random_vector(r1, r2)
    assert np.linalg.norm(v) == pytest.approx(1.0)


def test_rodrigues_quarter_turn_about_z():
    x = np.array([1.0, 0.0, 0.0])
    z = np.array([0.0, 0.0, 1.0])
    assert rodrigues(x, z, np.pi / 2) == pytest.approx(
        np.array([0.0, 1.0, 0.0]), abs=1e-12
    )


def test_rodrigues_preserves_norm():
    rng = np.random.default_rng(1)
    a = rng.normal(size=3)
    b = unit_vector(rng.normal(size=3))
    out = rodrigues(a, b, 0.7)
    assert np.linalg.norm(out) == pytest.approx(np.linalg.norm(a))


# --- cluster rotation kernel ---


def _cluster(n=6, seed=2, L=10.0):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, L, size=(n, 3))
    img = rng.integers(-2, 3, size=(n, 3)).astype(np.int64)
    return pos, img


def test_rotate_cluster_zero_angle_is_identity():
    L = np.array([10.0, 10.0, 10.0])
    pos, img = _cluster()
    w = np.ones(len(pos))
    pos_new = np.empty_like(pos)
    img_new = np.empty_like(img)
    axis = np.array([0.0, 0.0, 1.0])

    _rotate_cluster_inplace(pos, img, L, axis, 0.0, w, pos_new, img_new)

    unwrapped_old = pos + img * L
    unwrapped_new = pos_new + img_new * L
    assert unwrapped_new == pytest.approx(unwrapped_old, abs=1e-10)


def test_rotate_cluster_preserves_internal_distances():
    L = np.array([10.0, 12.0, 14.0])
    pos, img = _cluster(n=8, seed=3)
    w = np.ones(len(pos))
    pos_new = np.empty_like(pos)
    img_new = np.empty_like(img)
    axis = unit_vector(np.array([1.0, 1.0, 0.5]))

    _rotate_cluster_inplace(pos, img, L, axis, 1.1, w, pos_new, img_new)

    old = pos + img * L
    new = pos_new + img_new * L
    d_old = np.linalg.norm(old[:, None] - old[None, :], axis=-1)
    d_new = np.linalg.norm(new[:, None] - new[None, :], axis=-1)
    assert d_new == pytest.approx(d_old, abs=1e-9)


def test_rotate_cluster_preserves_weighted_centroid():
    L = np.array([10.0, 10.0, 10.0])
    pos, img = _cluster(n=5, seed=4)
    w = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # mass-weighted (COM pivot)
    pos_new = np.empty_like(pos)
    img_new = np.empty_like(img)
    axis = unit_vector(np.array([0.2, -0.4, 0.9]))

    _rotate_cluster_inplace(pos, img, L, axis, 2.3, w, pos_new, img_new)

    old = pos + img * L
    new = pos_new + img_new * L
    com_old = (w[:, None] * old).sum(axis=0) / w.sum()
    com_new = (w[:, None] * new).sum(axis=0) / w.sum()
    assert com_new == pytest.approx(com_old, abs=1e-9)


def test_rotate_cluster_output_is_wrapped():
    L = np.array([10.0, 10.0, 10.0])
    pos, img = _cluster(n=6, seed=5)
    w = np.ones(len(pos))
    pos_new = np.empty_like(pos)
    img_new = np.empty_like(img)

    _rotate_cluster_inplace(
        pos, img, L, np.array([0.0, 1.0, 0.0]), 0.9, w, pos_new, img_new
    )

    assert (pos_new >= 0.0).all() and (pos_new < L).all()

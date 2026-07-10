"""Tests for the Composition dataclass."""

import pytest

from mosaic_materials.state.composition import Composition


def test_natoms_and_fractions():
    c = Composition({"Zn": 4, "C": 24, "N": 16, "H": 12})
    assert c.natoms == 56
    assert c.atomic_fraction("Zn") == pytest.approx(4 / 56)
    assert sum(c.fractional_composition.values()) == pytest.approx(1.0)


def test_elements_sorted():
    c = Composition({"Zn": 1, "C": 1, "H": 1})
    assert c.elements == ["C", "H", "Zn"]


def test_unknown_element_raises():
    with pytest.raises(KeyError):
        Composition({"C": 1}).atomic_fraction("Si")


def test_zero_counts_dropped():
    c = Composition({"C": 5, "H": 0})
    assert "H" not in c.species_counts


def test_negative_count_raises():
    with pytest.raises(ValueError):
        Composition({"C": -1})


def test_non_integer_count_raises():
    with pytest.raises(TypeError):
        Composition({"C": 1.5})


def test_empty_composition_raises():
    with pytest.raises(ValueError):
        Composition({"C": 0})


def test_reduced_formula():
    c = Composition({"Zn": 4, "C": 24, "N": 16, "H": 12})
    formula, factor = c.reduced_formula_and_factor
    assert factor == 4
    assert formula == "C6 H3 N4 Zn1"


def test_add_merges_counts():
    total = Composition({"C": 1}) + Composition({"C": 2, "H": 3})
    assert total.as_dict() == {"C": 3, "H": 3}

"""Tests for unit/boundary validation and atom-type grouping helpers."""

import pytest

from mosaic_materials.state.styles import (
    boundary_str,
    normalise_boundary,
    validate_atom_style,
    validate_unit_style,
)
from mosaic_materials.state.system import sort_atom_types, unique_pairs

# --- boundary normalisation ---


def test_single_style_broadcasts():
    assert normalise_boundary("p") == ("p", "p", "p")


def test_space_separated_string():
    assert normalise_boundary("p f s") == ("p", "f", "s")


def test_tuple_and_list_inputs():
    assert normalise_boundary(("p", "f", "s")) == ("p", "f", "s")
    assert normalise_boundary(["m"]) == ("m", "m", "m")


def test_invalid_boundary_style_message_renders_choices():
    # regression: the allowed-styles list used to print as the literal
    # "{sorted(allowed)}" because of a missing f-string prefix.
    with pytest.raises(ValueError) as exc:
        normalise_boundary("p q p")
    assert "{sorted(allowed)}" not in str(exc.value)
    assert "'f'" in str(exc.value)


def test_wrong_length_boundary_raises():
    with pytest.raises(ValueError):
        normalise_boundary("p f")


def test_boundary_str():
    assert boundary_str(("p", "f", "s")) == "p f s"


# --- unit / atom style validation ---


def test_valid_unit_style_passthrough():
    assert validate_unit_style("metal") == "metal"


def test_invalid_unit_style_suggests_closest():
    with pytest.raises(ValueError, match="metal"):
        validate_unit_style("metel")


def test_invalid_atom_style_raises():
    with pytest.raises(ValueError):
        validate_atom_style("not-a-style")


# --- atom-type grouping ---


def test_sort_atom_types_patterns():
    groups, elements, pairs, patterns = sort_atom_types(
        {1: "C", 2: "C", 3: "H", 4: "Zn"}
    )
    assert elements == ("C", "H", "Zn")
    assert groups["C"]["pattern"] == "1*2"
    assert groups["H"]["pattern"] == "3"
    assert pairs == [("C", "C"), ("C", "H"), ("C", "Zn"),
                     ("H", "H"), ("H", "Zn"), ("Zn", "Zn")]
    assert patterns[0] == ("1*2", "1*2")
    assert patterns[2] == ("1*2", "4")


def test_sort_atom_types_rejects_interleaved_types():
    # regression: '1*3' for C would silently include H's type 2 and
    # corrupt every partial RDF.
    with pytest.raises(ValueError, match="not contiguous"):
        sort_atom_types({1: "C", 3: "C", 2: "H"})


def test_unique_pairs_sorted_with_self_pairs():
    assert unique_pairs(["Zn", "C", "C"]) == [
        ("C", "C"), ("C", "Zn"), ("Zn", "Zn")
    ]

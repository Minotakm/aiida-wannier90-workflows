"""Tests for the selection of the projectors from the scores of their shells, `utils.projector_selection`."""

import numpy as np
import pytest

from aiida import orm

from aiida_wannier90_workflows.utils.projector_selection import (
    format_ranges,
    get_projector_shells,
    select_projector_shells,
    select_shells,
)

BASE_PROJECTORS = {
    "Rb": [
        {"label": "5S", "l": 0, "j": 0.5},
        {"label": "4S", "l": 0, "j": 0.5},
        {"label": "4P", "l": 1, "j": 0.5},
        {"label": "4P", "l": 1, "j": 1.5},
    ],
    "Cl": [
        {"label": "3S", "l": 0, "j": 0.5},
        {"label": "3P", "l": 1, "j": 0.5},
        {"label": "3P", "l": 1, "j": 1.5},
    ],
}
# The extended set: the 4d of Rb and the 3d of Cl added
EXTENDED_PROJECTORS = {
    "Rb": BASE_PROJECTORS["Rb"]
    + [{"label": "4d", "l": 2, "j": 1.5}, {"label": "4d", "l": 2, "j": 2.5}],
    "Cl": BASE_PROJECTORS["Cl"]
    + [{"label": "3D", "l": 2, "j": 1.5}, {"label": "3D", "l": 2, "j": 2.5}],
}


@pytest.fixture
def rbcl_structure():
    """Return a structure with two Rb and one Cl, the Cl between the Rb."""
    structure = orm.StructureData(cell=np.eye(3) * 5.0)
    structure.append_atom(position=(0.0, 0.0, 0.0), symbols="Rb", name="Rb")
    structure.append_atom(position=(2.5, 2.5, 2.5), symbols="Cl", name="Cl")
    structure.append_atom(position=(2.5, 0.0, 0.0), symbols="Rb", name="Rb")
    return structure


@pytest.fixture
def shells(rbcl_structure):
    """Return the shells of the extended set with spinors: 20 projectors per Rb, 18 for Cl."""
    return get_projector_shells(
        rbcl_structure, True, EXTENDED_PROJECTORS, BASE_PROJECTORS
    )


def _scores(columns_and_scores, n_projectors):
    """Return the output of `wannier projector-shells` for these shells."""
    return {
        "n_projectors": n_projectors,
        "energy_max": 7.5,
        "shells": [
            {
                "projectors": list(columns),
                "score": score,
                "band": 3,
                "kpoint": 2,
                "energy": 1.5,
            }
            for columns, score in columns_and_scores
        ],
    }


def test_get_projector_shells(rbcl_structure, shells):
    """The shells hold the projectors of each label of each kind, in the order of the sites."""
    assert shells["num_projectors"] == 58
    by_name = {(s["kind"], s["label"]): s for s in shells["shells"]}
    assert list(by_name) == [
        ("Rb", "5S"),
        ("Rb", "4S"),
        ("Rb", "4P"),
        ("Rb", "4D"),
        ("Cl", "3S"),
        ("Cl", "3P"),
        ("Cl", "3D"),
    ]
    assert by_name[("Rb", "5S")]["projectors"] == [1, 2, 39, 40]
    assert by_name[("Rb", "4P")]["projectors"] == list(range(5, 11)) + list(range(43, 49))
    assert by_name[("Rb", "4D")]["projectors"] == list(range(11, 21)) + list(range(49, 59))
    assert by_name[("Cl", "3D")]["projectors"] == list(range(29, 39))
    assert {name for name, shell in by_name.items() if shell["added"]} == {
        ("Rb", "4D"),
        ("Cl", "3D"),
    }

    # Without spinors and without `j`: 2l + 1 projectors per orbital
    scalar = {
        element: [{"label": o["label"], "l": o["l"]} for o in orbitals if o.get("j", 0.5) != 1.5 or o["l"] == 2]
        for element, orbitals in EXTENDED_PROJECTORS.items()
    }
    scalar = {
        element: [o for i, o in enumerate(orbitals) if o not in orbitals[:i]]
        for element, orbitals in scalar.items()
    }
    result = get_projector_shells(rbcl_structure, False, scalar, BASE_PROJECTORS)
    assert result["num_projectors"] == 10 + 9 + 10
    assert result["shells"][3]["projectors"] == list(range(6, 11)) + list(range(25, 30))

    # The base set must be part of the extended one
    with pytest.raises(ValueError, match="not in the extended set"):
        get_projector_shells(rbcl_structure, True, BASE_PROJECTORS, EXTENDED_PROJECTORS)


def test_format_ranges():
    """The indices are written as the ranges of `select_projections`."""
    assert format_ranges([10, 1, 2, 3, 7, 9]) == "1-3, 7, 9-10"
    assert format_ranges([4]) == "4"
    assert format_ranges([]) == ""


def test_select_shells(shells):
    """The base shells are kept, the added ones if their score reaches the threshold."""
    # The semicore 4s and 4p of Rb are excluded: 16 projectors, so that the files have 42 columns
    excluded = list(range(3, 11)) + list(range(41, 49))
    scores = _scores(
        [
            ([1, 2, 31, 32], 0.9),  # Rb 5S
            (list(range(3, 13)) + list(range(33, 43)), 0.25),  # Rb 4D
            ([13, 14], 0.8),  # Cl 3S
            (range(15, 21), 0.95),  # Cl 3P
            (range(21, 31), 0.04),  # Cl 3D
        ],
        42,
    )
    selection = select_shells(scores, shells, excluded, 0.1)
    assert selection["num_projectors"] == 42
    assert selection["num_wann"] == 32
    assert selection["select_projections"] == "1-20, 31-42"
    assert selection["projectors"] == list(range(1, 21)) + list(range(31, 43))
    assert selection["threshold"] == 0.1 and selection["energy_max"] == 7.5
    summary = [(s["kind"], s["label"], s["added"], s["kept"]) for s in selection["shells"]]
    assert summary == [
        ("Rb", "5S", False, True),
        ("Rb", "4D", True, True),
        ("Cl", "3S", False, True),
        ("Cl", "3P", False, True),
        ("Cl", "3D", True, False),
    ]
    assert selection["shells"][4]["score"] == 0.04
    assert selection["shells"][4]["num_projectors"] == 10
    assert (selection["shells"][4]["band"], selection["shells"][4]["kpoint"]) == (3, 2)

    # A base shell is kept whatever its score; a higher threshold leaves out the 4d of Rb as well
    scores["shells"][0]["score"] = 0.01
    selection = select_shells(scores, shells, excluded, 0.3)
    assert selection["select_projections"] == "1-2, 13-20, 31-32"
    assert selection["num_wann"] == 12

    # All the shells kept: nothing to select
    selection = select_shells(scores, shells, excluded, 0.04)
    assert selection["select_projections"] is None
    assert selection["num_wann"] == 42

    # The shells of the files are not those of the inputs
    with pytest.raises(ValueError, match="the files have 42 projectors, the inputs 58"):
        select_shells(scores, shells, [], 0.1)
    with pytest.raises(ValueError, match="only partly excluded"):
        select_shells(scores, shells, excluded[:-1] + [58], 0.1)
    wrong = _scores([(s["projectors"], s["score"]) for s in scores["shells"]], 42)
    wrong["shells"][3]["projectors"] = list(range(15, 20))
    wrong["shells"][4]["projectors"] = list(range(20, 31))
    with pytest.raises(ValueError, match="Cl 3P are not a shell of the orb file"):
        select_shells(wrong, shells, excluded, 0.1)


def test_select_projector_shells(shells):
    """The calcfunction returns the selection as a node."""
    scores = _scores(
        [
            ([1, 2, 39, 40], 0.9),
            ([3, 4, 41, 42], 0.9),
            (list(range(5, 11)) + list(range(43, 49)), 0.9),
            (list(range(11, 21)) + list(range(49, 59)), 0.05),
            ([21, 22], 0.8),
            (range(23, 29), 0.95),
            (range(29, 39), 0.5),
        ],
        58,
    )
    node = select_projector_shells(
        orm.Dict(scores), orm.Dict(shells), orm.List([]), orm.Float(0.1)
    )
    assert node.get_dict() == select_shells(scores, shells, [], 0.1)
    assert node["select_projections"] == "1-10, 21-48"

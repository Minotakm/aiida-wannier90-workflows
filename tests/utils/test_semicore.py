"""Tests for the selection of the semicore bands from their character, `utils.semicore`."""

import io

import numpy as np
import pytest

from aiida import orm

from aiida_wannier90_workflows.utils.pseudo import (
    get_semicore_list,
    get_semicore_list_ext,
)
from aiida_wannier90_workflows.utils.semicore import (
    get_character_parameters,
    get_number_of_occupied_bands,
    get_semicore_shells,
    group_columns,
    parse_amn_weights,
    parse_orb,
    select_semicore_bands,
    select_semicore_exclusion,
    set_nnkp_exclude_bands,
)

# The orbitals of two kinds: the semicore 4s and 4p of Rb are not its first orbitals in its own list
PSEUDO_ORBITALS = {
    "Rb": {"pswfcs": ["5S", "4S", "4P", "4D"], "semicores": ["4S", "4P"]},
    "Cl": {"pswfcs": ["3S", "3P"], "semicores": []},
}
EXTERNAL_PROJECTORS = {
    "Rb": [
        {"label": "5S", "l": 0, "j": 0.5},
        {"label": "4S", "l": 0, "j": 0.5},
        {"label": "4P", "l": 1, "j": 0.5},
        {"label": "4P", "l": 1, "j": 1.5},
        {"label": "4D", "l": 2, "j": 1.5},
        {"label": "4D", "l": 2, "j": 2.5},
    ],
    "Cl": [
        {"label": "3S", "l": 0, "j": 0.5},
        {"label": "3P", "l": 1, "j": 0.5},
        {"label": "3P", "l": 1, "j": 1.5},
    ],
}


@pytest.fixture
def rbcl_structure():
    """Return a structure with two Rb and one Cl, the Cl between the Rb."""
    structure = orm.StructureData(cell=np.eye(3) * 5.0)
    structure.append_atom(position=(0.0, 0.0, 0.0), symbols="Rb", name="Rb")
    structure.append_atom(position=(2.5, 2.5, 2.5), symbols="Cl", name="Cl")
    structure.append_atom(position=(2.5, 0.0, 0.0), symbols="Rb", name="Rb")
    return structure


@pytest.mark.parametrize("spin_non_collinear", (False, True))
def test_get_semicore_shells(rbcl_structure, spin_non_collinear):
    """The shells hold the projectors of `get_semicore_list`, grouped by kind and label."""
    shells = get_semicore_shells(rbcl_structure, PSEUDO_ORBITALS, spin_non_collinear)
    projectors = sorted(p for shell in shells["shells"] for p in shell["projectors"])
    assert projectors == get_semicore_list(
        rbcl_structure, PSEUDO_ORBITALS, spin_non_collinear
    )
    assert [(s["kind"], s["label"]) for s in shells["shells"]] == [
        ("Rb", "4S"),
        ("Rb", "4P"),
    ]
    nspin = 2 if spin_non_collinear else 1
    # 1 + 1 + 3 + 5 orbitals per Rb, 1 + 3 per Cl
    assert shells["num_projectors"] == (2 * 10 + 4) * nspin
    # The 4s of the first Rb is its second orbital, that of the second Rb follows the 10 + 4 others
    assert shells["shells"][0]["projectors"] == [
        p * nspin + i for p in (1, 15) for i in range(1, nspin + 1)
    ]


def test_get_semicore_shells_external(rbcl_structure):
    """With external projectors, the shells hold the projectors of `get_semicore_list_ext`, both j together."""
    shells = get_semicore_shells(
        rbcl_structure, PSEUDO_ORBITALS, True, EXTERNAL_PROJECTORS
    )
    projectors = sorted(p for shell in shells["shells"] for p in shell["projectors"])
    assert projectors == get_semicore_list_ext(
        rbcl_structure, EXTERNAL_PROJECTORS, PSEUDO_ORBITALS, True
    )
    rb_4p = shells["shells"][1]
    assert rb_4p["label"] == "4P"
    # j = 1/2 and 3/2 of the 4p of both Rb: 2 x 6 states
    assert rb_4p["projectors"] == list(range(5, 11)) + list(range(33, 39))
    assert shells["num_projectors"] == 2 * 20 + 8


def test_get_number_of_occupied_bands():
    """One electron per band with spinors, two otherwise; partial occupations count."""
    assert get_number_of_occupied_bands(24.0, True) == 24
    assert get_number_of_occupied_bands(24.0, False) == 12
    assert get_number_of_occupied_bands(23.0, False) == 12
    assert get_number_of_occupied_bands(24.0000001, False) == 12


ORB = """\
# Atomic projectors of the atom_proj amn
     3       2
     1     1 Rb    0.0 0.0 0.0     2     0  j=0.5 m_j=-0.5
   0.0 0.0 1.0 0.0
     2     1 Rb    0.0 0.0 0.0     3     1  j=0.5 m_j=-0.5
   0.0 0.0 1.0 0.0
   0.0 0.0 1.0 0.0
   0.0 0.0 1.0 0.0
     3     2 Rb    0.5 0.0 0.0     2     0  j=0.5 m_j=-0.5
   0.0 0.0 1.0 0.0
"""


def _amn(weights):
    """Return the text of an amn whose |A|^2 are the `weights` (num_kpoints, num_bands, num_projectors)."""
    num_kpoints, num_bands, num_projectors = weights.shape
    lines = ["header", f"{num_bands} {num_kpoints} {num_projectors}"]
    for k in range(num_kpoints):
        for n in range(num_projectors):
            for m in range(num_bands):
                # A = sqrt(w) e^{i phi}
                phase = np.exp(1j * (m + n + k))
                value = np.sqrt(weights[k, m, n]) * phase
                lines.append(f"{m + 1} {n + 1} {k + 1} {value.real:.12f} {value.imag:.12f}")
    return "\n".join(lines) + "\n"


def test_parse_amn_and_orb():
    """The amn gives |A|^2 for each k-point, band and projector; the orb file the projectors."""
    rng = np.random.default_rng(0)
    weights = rng.random((2, 4, 3))
    parsed = parse_amn_weights(io.StringIO(_amn(weights)))
    assert np.allclose(parsed, weights)

    projectors = parse_orb(ORB)
    assert projectors == [(1, "Rb", 2, 0), (1, "Rb", 3, 1), (2, "Rb", 2, 0)]

    grouped, group_of_column = group_columns(parsed, projectors)
    assert group_of_column.tolist() == [0, 1, 2]
    assert np.allclose(grouped, weights)

    with pytest.raises(ValueError, match="entries"):
        parse_amn_weights(io.StringIO(_amn(weights).rsplit("\n", 2)[0] + "\n"))


def _shell_weights(num_kpoints, num_bands, bands_of_shell):
    """Return weights where each shell (column) carries 0.9 on its bands, at each k-point."""
    weights = np.full((num_kpoints, num_bands, len(bands_of_shell)), 0.01)
    for shell, bands_per_k in enumerate(bands_of_shell):
        for k in range(num_kpoints):
            for band in bands_per_k[k]:
                weights[k, band - 1, shell] = 0.9
    return weights


def test_select_semicore_bands():
    """A shell is excluded with its bands if they are the same at all k-points."""
    shells = [
        {"kind": "Rb", "label": "4S", "projectors": [1]},
        {"kind": "Rb", "label": "4P", "projectors": [2, 3]},
        {"kind": "Sn", "label": "4D", "projectors": [4, 5]},
    ]
    # 4s: band 1; 4p: bands 4-5, above the valence bands 2-3; 4d: bands 6-7 at k1, 6 and 8 at k2
    weights = _shell_weights(
        2, 8, [[[1], [1]], [[4, 5], [4, 5]], [[6, 7], [6, 8]]]
    )
    results = select_semicore_bands(weights, np.arange(3), [1, 2, 4], shells)
    assert [r["bands"] for r in results] == [[1], [4, 5], [6, 7]]
    assert [r["excluded"] for r in results] == [True, True, False]
    assert results[2]["same_at_all_kpoints"] is False
    assert results[1]["min_weight_in"] == pytest.approx(0.9)
    assert results[1]["max_weight_out"] == pytest.approx(0.01)

    # Two shells with the same bands are both kept
    weights = _shell_weights(2, 8, [[[1], [1]], [[1, 2], [1, 2]], [[6, 7], [6, 7]]])
    results = select_semicore_bands(weights, np.arange(3), [1, 2, 4], shells)
    assert [r["excluded"] for r in results] == [False, False, True]

    with pytest.raises(ValueError, match="not a semicore"):
        select_semicore_bands(weights, np.arange(3), [1, 2, 9], shells)


NNKP = """\
begin auto_projections
8
0
end auto_projections

begin exclude_bands
3
1
2
3
end exclude_bands
"""


def test_set_nnkp_exclude_bands():
    """The exclude_bands block and the number of Wannier functions are replaced."""
    content = set_nnkp_exclude_bands(NNKP, [1, 4, 5], 10)
    assert "begin exclude_bands\n3\n1\n4\n5\nend exclude_bands" in content
    assert "begin auto_projections\n10\n0\n" in content

    content = set_nnkp_exclude_bands(NNKP, [])
    assert "begin exclude_bands\n0\nend exclude_bands" in content
    assert "begin auto_projections\n8\n" in content

    with pytest.raises(ValueError, match="exclude_bands"):
        set_nnkp_exclude_bands("no blocks", [1])


def test_get_character_parameters():
    """Only the amn of the semicore projectors is computed."""
    shells = {
        "num_projectors": 6,
        "shells": [{"kind": "Rb", "label": "4S", "projectors": [1, 4]}],
    }
    parameters, semicore = get_character_parameters(
        {
            "inputpp": {
                "atom_proj": True,
                "atom_proj_exclude": [1, 4],
                "atom_proj_frozen": [2],
            }
        },
        shells,
    )
    inputpp = parameters["inputpp"]
    assert semicore == [1, 4]
    assert inputpp["atom_proj_exclude"] == [2, 3, 5, 6]
    assert "atom_proj_frozen" not in inputpp
    assert inputpp["write_mmn"] is False and inputpp["write_amn"] is True


@pytest.mark.usefixtures("aiida_profile")
def test_select_semicore_exclusion_highest_bands():
    """The highest bands of the nscf, excluded besides the semicore bands, stay excluded."""
    shells = {
        "shells": [
            {"kind": "Rb", "label": "4S", "projectors": [1]},
            {"kind": "Rb", "label": "4P", "projectors": [2, 3]},
        ]
    }
    # 4s: band 1, excluded; 4p: bands 2-3 at the first k-point, 2 and 4 at the second, kept
    character = orm.ArrayData()
    character.set_array("weights", _shell_weights(2, 6, [[[1], [1]], [[2, 3], [2, 4]]]))
    character.set_array("group_of_column", np.array([0, 1, 1]))
    nnkp_file = orm.SinglefileData(io.BytesIO(NNKP.encode()), filename="aiida.nnkp")

    def _select(exclude_bands, num_bands):
        parameters = orm.Dict({"num_wann": 8, "num_bands": num_bands, "exclude_bands": exclude_bands})
        results = select_semicore_exclusion(character, orm.Dict(shells), parameters, nnkp_file)
        return results["semicore_selection"].get_dict(), results["nnkp_file"].get_content()

    # Only the semicore bands excluded: as before
    selection, content = _select([1, 2, 3], 17)
    assert selection["exclude_bands"] == [1]
    assert (selection["num_wann"], selection["num_bands"]) == (10, 19)

    # With the two highest of the 20 bands of the nscf excluded too
    selection, content = _select([1, 2, 3, 19, 20], 15)
    assert selection["exclude_bands"] == [1, 19, 20]
    assert (selection["num_wann"], selection["num_bands"]) == (10, 17)
    assert "begin exclude_bands\n3\n1\n19\n20\nend exclude_bands" in content

"""Selection of the semicore bands to exclude from their character, i.e. their projection on the semicore projectors.

Excluding the semicore states removes their projectors and as many bands. Which bands are the semicore
ones is not known from their index: a semicore shell can lie above a valence shell of another element,
e.g. Rb 4p above Cl 3s, so that the lowest bands are not always the semicore ones.

The bands of a semicore shell are found from the amn of `pw2wannier90.x` with the atomic projectors of
the semicore shells: for a shell of N states, the N bands with the largest weight on its projectors at
each k-point. The shell is excluded with these bands if they are the same at all k-points, otherwise it
is kept as Wannier functions. There is no threshold: the selection is a ranking of the bands.
"""

import re
import typing as ty

import numpy as np

from aiida import orm
from aiida.engine import calcfunction

__all__ = (
    "get_semicore_shells",
    "get_number_of_occupied_bands",
    "parse_orb",
    "parse_amn_weights",
    "group_columns",
    "select_semicore_bands",
    "set_nnkp_exclude_bands",
    "get_character_parameters",
    "select_semicore_exclusion",
)

_NUM_ORBITALS = {"S": 1, "P": 3, "D": 5, "F": 7}


def get_semicore_shells(
    structure: orm.StructureData,
    pseudo_orbitals: dict,
    spin_non_collinear: bool,
    external_projectors: ty.Optional[dict] = None,
) -> dict:
    """Return the semicore shells, with the indices of their projectors in the list of `pw2wannier90.x`.

    A shell is one orbital label (e.g. `4P`) of one kind, on all the sites of the kind, with both `j` of a
    spin-orbit shell. The indices are those of `get_semicore_list`, or `get_semicore_list_ext` with
    `external_projectors`, grouped by shell.

    :param structure: the structure, whose sites are in the order of the projectors.
    :param pseudo_orbitals: the orbitals of the pseudopotentials, from `get_pseudo_orbitals`.
    :param spin_non_collinear: whether the calculation is non-collinear, i.e. with spinor projectors.
    :param external_projectors: the external projectors of each element, with their `label`, `l` and
        optionally `j`, if the projectors are external.
    :return: a dictionary with the total number of projectors `num_projectors` and the list of
        `shells`, each with its `kind`, `label` and `projectors` (indices from 1).
    """
    nspin = 2 if spin_non_collinear else 1
    shells = {}
    num_projectors = 0

    for site in structure.sites:
        kind = site.kind_name
        semicores = {label.upper() for label in pseudo_orbitals[kind]["semicores"]}

        if external_projectors is not None:
            symbol = structure.get_kind(kind).symbol
            orbitals = []
            for orb in external_projectors[symbol]:
                if "j" in orb:
                    num = round(2 * orb["j"] + 1)
                else:
                    num = (2 * orb["l"] + 1) * nspin
                orbitals.append((orb["label"].upper(), num))
        else:
            orbitals = [
                (label.upper(), _NUM_ORBITALS[label[-1].upper()] * nspin)
                for label in pseudo_orbitals[kind]["pswfcs"]
            ]

        for label, num in orbitals:
            if label in semicores:
                shell = shells.setdefault(
                    (kind, label), {"kind": kind, "label": label, "projectors": []}
                )
                shell["projectors"].extend(
                    range(num_projectors + 1, num_projectors + num + 1)
                )
            num_projectors += num

    return {"num_projectors": num_projectors, "shells": list(shells.values())}


def get_number_of_occupied_bands(number_of_electrons: float, spinors: bool) -> int:
    """Return the number of bands which hold the electrons: the semicore bands are among them."""
    per_band = 1 if spinors else 2
    return int(np.ceil(number_of_electrons / per_band - 1e-6))


def parse_orb(content: str) -> ty.List[ty.Tuple[int, str, int, int]]:
    """Return the projectors of the `.orb` file of an `atom_proj` amn: (atom, species, radial key, l).

    The projectors are the columns of the amn, in their order.
    """
    lines = [line for line in content.splitlines() if not line.startswith("#")]
    num_projectors = int(lines[0].split()[0])
    projectors = []
    index = 1
    while len(projectors) < num_projectors:
        fields = lines[index].split()
        atom, species, radial_key, l = (
            int(fields[1]),
            fields[2],
            int(fields[6]),
            int(fields[7]),
        )
        projectors.append((atom, species, radial_key, l))
        index += 1 + (2 * l + 1)
    return projectors


def parse_amn_weights(handle: ty.TextIO) -> np.ndarray:
    """Return the weights |A_mn(k)|^2 of an amn file, as an array of shape (num_kpoints, num_bands, num_projectors)."""
    handle.readline()
    num_bands, num_kpoints, num_projectors = (int(x) for x in handle.readline().split())
    data = np.loadtxt(handle, ndmin=2)
    if data.shape[0] != num_bands * num_kpoints * num_projectors:
        raise ValueError(
            f"the amn has {data.shape[0]} entries instead of {num_bands} x {num_kpoints} x {num_projectors}"
        )
    weights = np.zeros((num_kpoints, num_bands, num_projectors))
    m, n, k = (data[:, i].astype(int) - 1 for i in range(3))
    weights[k, m, n] = data[:, 3] ** 2 + data[:, 4] ** 2
    return weights


def group_columns(
    weights: np.ndarray, projectors: ty.List[ty.Tuple[int, str, int, int]]
) -> ty.Tuple[np.ndarray, np.ndarray]:
    """Sum the weights of the projectors of the same atom and radial function (one shell of one atom, one `j`).

    :return: the weights of the groups, of shape (num_kpoints, num_bands, num_groups), and the group of
        each column of the amn.
    """
    keys = []
    group_of_column = np.zeros(len(projectors), dtype=int)
    for column, (atom, _, radial_key, l) in enumerate(projectors):
        key = (atom, radial_key, l)
        if key not in keys:
            keys.append(key)
        group_of_column[column] = keys.index(key)

    grouped = np.zeros(weights.shape[:2] + (len(keys),))
    for column, group in enumerate(group_of_column):
        grouped[:, :, group] += weights[:, :, column]
    return grouped, group_of_column


def select_semicore_bands(
    weights: np.ndarray,
    group_of_column: np.ndarray,
    column_projectors: ty.Sequence[int],
    shells: ty.List[dict],
) -> ty.List[dict]:
    """Find the bands of each semicore shell from its weight, and whether the shell can be excluded.

    The bands of a shell of N states are, at each k-point, the N bands with the largest weight on its
    projectors. The shell is excluded with them if they are the same at all k-points, and are not also
    the bands of another shell; otherwise it is kept as Wannier functions.

    :param weights: the weights of the groups of projectors, of shape (num_kpoints, num_bands, num_groups).
    :param group_of_column: the group of each column of the amn.
    :param column_projectors: the index of the projector of each column of the amn, in the list of
        all the projectors.
    :param shells: the semicore shells, from `get_semicore_shells`.
    :return: for each shell, its `kind`, `label`, number of states, `bands` (indices from 1, those of the
        first k-point if they differ), `same_at_all_kpoints`, the smallest weight of its bands
        `min_weight_in`, the largest weight of another band `max_weight_out`, and `excluded`.
    """
    shell_of_projector = {
        projector: index
        for index, shell in enumerate(shells)
        for projector in shell["projectors"]
    }
    num_kpoints, num_bands, _ = weights.shape
    shell_weights = np.zeros((num_kpoints, num_bands, len(shells)))
    shell_of_group = {}
    for column, projector in enumerate(column_projectors):
        if projector not in shell_of_projector:
            raise ValueError(f"the projector {projector} of the amn is not a semicore one")
        group = int(group_of_column[column])
        shell = shell_of_projector[projector]
        if shell_of_group.setdefault(group, shell) != shell:
            raise ValueError(f"the projectors of the group {group} belong to two shells")
    for group, shell in shell_of_group.items():
        shell_weights[:, :, shell] += weights[:, :, group]

    results = []
    for index, shell in enumerate(shells):
        num_states = len(shell["projectors"])
        weight = shell_weights[:, :, index]
        order = np.argsort(-weight, axis=1, kind="stable")
        band_sets = [frozenset(order[k, :num_states].tolist()) for k in range(num_kpoints)]
        same = all(bands == band_sets[0] for bands in band_sets)
        min_in = min(weight[k, sorted(band_sets[k])].min() for k in range(num_kpoints))
        max_out = max(
            np.delete(weight[k], sorted(band_sets[k])).max(initial=0.0)
            for k in range(num_kpoints)
        )
        results.append(
            {
                "kind": shell["kind"],
                "label": shell["label"],
                "num_states": num_states,
                "bands": [band + 1 for band in sorted(band_sets[0])],
                "same_at_all_kpoints": same,
                "min_weight_in": float(min_in),
                "max_weight_out": float(max_out),
                "excluded": same,
            }
        )

    # Two shells cannot be excluded with the same bands: both are then kept
    for first in results:
        for second in results:
            if first is not second and first["excluded"] and second["excluded"]:
                if set(first["bands"]) & set(second["bands"]):
                    first["excluded"] = second["excluded"] = False

    return results


def set_nnkp_exclude_bands(
    content: str, exclude_bands: ty.Sequence[int], num_wann: ty.Optional[int] = None
) -> str:
    """Return the nnkp `content` with the `exclude_bands`, and the `num_wann` of its auto_projections."""
    block = "\n".join(
        ["begin exclude_bands", str(len(exclude_bands))]
        + [str(band) for band in exclude_bands]
        + ["end exclude_bands"]
    )
    content, count = re.subn(
        r"begin exclude_bands\s*\n.*?end exclude_bands", block, content, flags=re.S
    )
    if count != 1:
        raise ValueError("the nnkp has no exclude_bands block")

    if num_wann is not None:
        content, count = re.subn(
            r"(begin auto_projections\s*\n\s*)\d+",
            lambda match: f"{match.group(1)}{num_wann}",
            content,
        )
        if count != 1:
            raise ValueError("the nnkp has no auto_projections block")
    return content


def get_character_parameters(
    parameters: dict, semicore_shells: dict
) -> ty.Tuple[dict, ty.List[int]]:
    """Return the pw2wannier90 parameters of the amn of the semicore projectors, and these projectors.

    Only the amn is computed, with the semicore projectors only: the other projectors are excluded.
    The frozen projectors are removed, since their indices refer to the list without exclusion.
    """
    from aiida_wannier90_workflows.utils.workflows.pw import get_namelist

    parameters = {key: dict(value) for key, value in parameters.items()}
    inputpp = get_namelist(parameters, "inputpp")
    semicore = sorted(
        projector
        for shell in semicore_shells["shells"]
        for projector in shell["projectors"]
    )
    kept = set(semicore)
    inputpp["atom_proj_exclude"] = [
        projector
        for projector in range(1, semicore_shells["num_projectors"] + 1)
        if projector not in kept
    ]
    inputpp.pop("atom_proj_frozen", None)
    inputpp.update(
        {"write_amn": True, "write_mmn": False, "write_spn": False, "write_eig": False}
    )
    return parameters, semicore


@calcfunction
def get_character_nnkp(
    nnkp_file: orm.SinglefileData, num_occupied: orm.Int, num_bands: orm.Int
) -> orm.SinglefileData:
    """Return the nnkp for the amn of the semicore projectors: without the empty bands, which cannot be semicore."""
    import io

    content = nnkp_file.get_content()
    exclude = list(range(num_occupied.value + 1, num_bands.value + 1))
    content = set_nnkp_exclude_bands(content, exclude)
    return orm.SinglefileData(io.BytesIO(content.encode()), filename="aiida.nnkp")


@calcfunction
def select_semicore_exclusion(
    character: orm.ArrayData,
    semicore_shells: orm.Dict,
    win_parameters: orm.Dict,
    nnkp_file: orm.SinglefileData,
) -> dict:
    """Select the semicore shells to exclude from the character of the bands.

    :param character: the output of the `Pw2wannier90AmnCalculation`: the `weights` of the groups of
        semicore projectors and the `group_of_column` of the amn.
    :param semicore_shells: the semicore shells, from `get_semicore_shells`.
    :param win_parameters: the parameters of the win file of the nnkp step, with all the semicore
        shells excluded. The `exclude_bands` beyond those of the semicore shells (the highest bands
        of the nscf) are kept.
    :param nnkp_file: the nnkp file of these win parameters.
    :return: the `semicore_selection`, with the result for each shell (`shells`) and the resulting
        `exclude_bands`, `num_wann`, `num_bands` and `atom_proj_exclude`; and the `nnkp_file` with the
        selected `exclude_bands`.
    """
    import io

    shells = semicore_shells.get_dict()["shells"]
    column_projectors = sorted(
        projector for shell in shells for projector in shell["projectors"]
    )
    results = select_semicore_bands(
        character.get_array("weights"),
        character.get_array("group_of_column"),
        column_projectors,
        shells,
    )

    parameters = win_parameters.get_dict()
    kept_states = sum(r["num_states"] for r in results if not r["excluded"])
    # The bands excluded besides those of the semicore shells stay excluded: these are the highest
    # bands of the nscf, see `exclude_highest_bands`
    other_bands = sorted(parameters.get("exclude_bands", []))[len(column_projectors) :]
    exclude_bands = sorted(
        [band for result in results if result["excluded"] for band in result["bands"]]
        + other_bands
    )
    exclude_projectors = sorted(
        projector
        for shell, result in zip(shells, results)
        if result["excluded"]
        for projector in shell["projectors"]
    )
    selection = {
        "shells": results,
        "exclude_bands": exclude_bands,
        "atom_proj_exclude": exclude_projectors,
        "num_wann": parameters["num_wann"] + kept_states,
        "num_bands": parameters["num_bands"] + kept_states,
    }
    content = set_nnkp_exclude_bands(
        nnkp_file.get_content(), exclude_bands, selection["num_wann"]
    )

    return {
        "semicore_selection": orm.Dict(selection),
        "nnkp_file": orm.SinglefileData(
            io.BytesIO(content.encode()), filename="aiida.nnkp"
        ),
    }

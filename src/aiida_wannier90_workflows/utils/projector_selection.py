"""Selection of the atomic projectors to wannierize, from the score of their shells on the bands.

The nscf and `pw2wannier90.x` run once with an extended set of projectors: the base set, which is always
wannierized, plus added shells, e.g. the next empty d shell, which only some compounds need. Which of
the added shells a compound needs is read from the files: `wannier projector-shells` scores each shell,
its largest share of a single state up to the top of the frozen window, and an added shell is kept if
its score reaches a threshold. The Wannierization then uses the projectors of the kept shells only
(`select_projections` of the win file).

For the projectors of the kept shells to be those of a run with these shells only, `pw2wannier90.x`
writes raw projections and the overlaps of the projectors (`atom_proj_ortho = .false.`,
`atom_proj_write_ovl = .true.`), and Wannier.jl orthonormalizes the projectors it selects.
"""

import typing as ty

from aiida import orm
from aiida.engine import calcfunction

__all__ = (
    "get_projector_shells",
    "format_ranges",
    "select_shells",
    "select_projector_shells",
)


def get_projector_shells(
    structure: orm.StructureData,
    spin_non_collinear: bool,
    external_projectors: dict,
    base_projectors: dict,
) -> dict:
    """Return the shells of the external projectors, with their projectors and whether they are added ones.

    A shell is one orbital label (e.g. `4D`) of one kind, on all the sites of the kind, with both `j` of
    a spin-orbit shell. The indices are those of the list of `pw2wannier90.x`: the sites in the order of
    the structure, and for each site the `external_projectors` of its element in their order, as for
    `get_semicore_shells`. A shell is added if its label is not in the `base_projectors` of the element.

    :param structure: the structure, whose sites are in the order of the projectors.
    :param spin_non_collinear: whether the calculation is non-collinear, i.e. with spinor projectors.
    :param external_projectors: the extended set, the projectors of each element with their `label`,
        `l` and optionally `j`: the ones of the calculation.
    :param base_projectors: the base set, in the same form. Each of its labels must be in the extended set.
    :return: a dictionary with the total number of projectors `num_projectors` and the list of
        `shells`, each with its `kind`, `label`, `added` and `projectors` (indices from 1).
    """
    nspin = 2 if spin_non_collinear else 1
    shells = {}
    num_projectors = 0

    for site in structure.sites:
        kind = site.kind_name
        symbol = structure.get_kind(kind).symbol
        labels = {orb["label"].upper() for orb in external_projectors[symbol]}
        base_labels = {orb["label"].upper() for orb in base_projectors[symbol]}
        if not base_labels <= labels:
            raise ValueError(
                f"{symbol}: the base projectors {sorted(base_labels - labels)} are not in the extended set"
            )

        for orb in external_projectors[symbol]:
            if "j" in orb:
                num = round(2 * orb["j"] + 1)
            else:
                num = (2 * orb["l"] + 1) * nspin
            label = orb["label"].upper()
            shell = shells.setdefault(
                (kind, label),
                {
                    "kind": kind,
                    "label": label,
                    "added": label not in base_labels,
                    "projectors": [],
                },
            )
            shell["projectors"].extend(
                range(num_projectors + 1, num_projectors + num + 1)
            )
            num_projectors += num

    return {"num_projectors": num_projectors, "shells": list(shells.values())}


def format_ranges(indices: ty.Iterable[int]) -> str:
    """Return the indices as ranges, e.g. `1-3, 7, 9-10`: the form of `select_projections` in the win file."""
    ranges = []
    start = previous = None
    for index in sorted(indices):
        if previous is not None and index == previous + 1:
            previous = index
            continue
        if previous is not None:
            ranges.append(f"{start}" if start == previous else f"{start}-{previous}")
        start = previous = index
    if previous is not None:
        ranges.append(f"{start}" if start == previous else f"{start}-{previous}")
    return ", ".join(ranges)


def select_shells(
    scores: dict, projector_shells: dict, excluded: ty.Iterable[int], threshold: float
) -> dict:
    """Return the projectors to wannierize: the base shells, and the added shells with a score >= `threshold`.

    The projectors of `projector_shells` are numbered in the whole list of `pw2wannier90.x`, while the
    columns of its files are the projectors which are not `excluded` (`atom_proj_exclude`, the semicore
    shells). Each shell which is not excluded must be, with the same columns, one of the shells which
    `wannier projector-shells` found in the `orb` file: otherwise the indices are not those of the
    files, and a `ValueError` is raised.

    :param scores: the output of `wannier projector-shells`: `n_projectors`, `energy_max` and the
        `shells` with their `projectors` (columns of the files) and `score`.
    :param projector_shells: the shells, from `get_projector_shells`.
    :param excluded: the projectors excluded from the files (`atom_proj_exclude`).
    :param threshold: the score from which an added shell is kept.
    :return: a dictionary with `num_wann` and `select_projections` (None if all the projectors are
        kept) for the win file, the selected columns `projectors`, and for each of the `shells` its
        score, the state of this score and whether it is kept.
    """
    excluded = set(excluded)
    included = [
        projector
        for projector in range(1, projector_shells["num_projectors"] + 1)
        if projector not in excluded
    ]
    column = {projector: index for index, projector in enumerate(included, start=1)}
    if scores["n_projectors"] != len(included):
        raise ValueError(
            f"the files have {scores['n_projectors']} projectors, the inputs {len(included)} "
            f"({projector_shells['num_projectors']} with {len(excluded)} excluded)"
        )
    found = {tuple(sorted(shell["projectors"])): shell for shell in scores["shells"]}

    shells = []
    selected = []
    for shell in projector_shells["shells"]:
        name = f"{shell['kind']} {shell['label']}"
        columns = [column[p] for p in shell["projectors"] if p in column]
        if not columns:
            continue  # a semicore shell, excluded
        if len(columns) != len(shell["projectors"]):
            raise ValueError(f"the shell {name} is only partly excluded")
        scored = found.get(tuple(sorted(columns)), None)
        if scored is None:
            raise ValueError(
                f"the projectors {format_ranges(columns)} of the shell {name} are not a shell of the orb file"
            )
        kept = not shell["added"] or scored["score"] >= threshold
        if kept:
            selected.extend(columns)
        shells.append(
            {
                "kind": shell["kind"],
                "label": shell["label"],
                "added": shell["added"],
                "num_projectors": len(columns),
                "score": scored["score"],
                "band": scored["band"],
                "kpoint": scored["kpoint"],
                "energy": scored["energy"],
                "kept": kept,
            }
        )

    if len({c for shell in found for c in shell}) != sum(s["num_projectors"] for s in shells):
        raise ValueError("some projectors of the files are in no shell of the inputs")

    selected = sorted(selected)
    return {
        "threshold": threshold,
        "energy_max": scores["energy_max"],
        "num_projectors": len(included),
        "num_wann": len(selected),
        "select_projections": (
            None if len(selected) == len(included) else format_ranges(selected)
        ),
        "projectors": selected,
        "shells": shells,
    }


@calcfunction
def select_projector_shells(
    scores: orm.Dict,
    projector_shells: orm.Dict,
    excluded: orm.List,
    threshold: orm.Float,
) -> orm.Dict:
    """Return the selection of `select_shells`, from the scores of the shells, as a node."""
    return orm.Dict(
        select_shells(
            scores.get_dict(),
            projector_shells.get_dict(),
            excluded.get_list(),
            threshold.value,
        )
    )

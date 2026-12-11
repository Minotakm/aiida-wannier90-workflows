"""Scan of the projectability thresholds of the disentanglement, `dis_proj_max` and `dis_proj_min`.

A state is frozen when its projectability reaches `dis_proj_max` and left out when it is below
`dis_proj_min`. The default pair, 0.95 and 0.01, works for most compounds. When the bands of the
Wannier functions are too far from the DFT ones, or when the localization fails with it, e.g. with
more frozen states than Wannier functions, the localization is repeated with the other pairs of a
grid, until the distance of the bands is below a threshold; otherwise the pair with the smallest
distance is kept. This is the optimization of the thresholds of Qiao et al., npj Comput. Mater. 9,
206 (2023), with the grid of Jiang et al., npj Comput. Mater. 11, 353 (2025).

Only the localization is repeated: the files of pw2wannier90 do not depend on the thresholds.
"""

import typing as ty

from aiida import orm
from aiida.engine import calcfunction

__all__ = (
    "DIS_PROJ_MAX_RANGE",
    "DIS_PROJ_MIN_RANGE",
    "get_threshold_grid",
    "get_pending_thresholds",
    "select_attempt",
    "select_threshold_attempt",
)

# The grid of Jiang et al. for projectors completed with hydrogenic orbitals
DIS_PROJ_MAX_RANGE = (0.99, 0.95, 0.90, 0.85)
DIS_PROJ_MIN_RANGE = (0.02, 0.01, 0.005, 0.0025, 0.0)

_TOLERANCE = 1e-8


def get_threshold_grid(
    max_range: ty.Iterable[float], min_range: ty.Iterable[float]
) -> ty.List[ty.Tuple[float, float]]:
    """Return the pairs (`dis_proj_max`, `dis_proj_min`) of the grid, in the order in which they are tried.

    `dis_proj_max` changes the fastest, as in the `Wannier90OptimizeWorkChain`.
    """
    return [
        (float(dis_proj_max), float(dis_proj_min))
        for dis_proj_min in min_range
        for dis_proj_max in max_range
    ]


def _same(first: ty.Optional[float], second: ty.Optional[float]) -> bool:
    if first is None or second is None:
        return first is second
    return abs(first - second) < _TOLERANCE


def get_pending_thresholds(
    attempts: ty.List[dict],
    max_range: ty.Iterable[float],
    min_range: ty.Iterable[float],
) -> ty.List[ty.Tuple[float, float]]:
    """Return the pairs of the grid which none of the `attempts` used, in the order of the grid."""
    return [
        (dis_proj_max, dis_proj_min)
        for dis_proj_max, dis_proj_min in get_threshold_grid(max_range, min_range)
        if not any(
            _same(attempt["dis_proj_max"], dis_proj_max)
            and _same(attempt["dis_proj_min"], dis_proj_min)
            for attempt in attempts
        )
    ]


def select_attempt(attempts: ty.List[dict], threshold: float) -> dict:
    """Return the attempt to keep: the successful one with the smallest distance of the bands.

    :param attempts: the localizations, in the order in which they ran, each with its `dis_proj_max`,
        `dis_proj_min`, `exit_status` and `bands_distance` (eV, None if it failed or if there are no
        reference bands).
    :param threshold: the distance of the bands (eV) below which no other pair is tried.
    :return: a dictionary with the `attempts`, the index `best` of the one to keep (None if all
        failed), its `dis_proj_max`, `dis_proj_min` and `bands_distance`, and whether this distance
        is within the threshold (`reached_threshold`). Without any distance, the first successful
        attempt is kept.
    """
    successful = [
        index for index, attempt in enumerate(attempts) if attempt["exit_status"] == 0
    ]
    measured = [
        index for index in successful if attempts[index]["bands_distance"] is not None
    ]

    best = None
    if measured:
        best = min(measured, key=lambda index: attempts[index]["bands_distance"])
    elif successful:
        best = successful[0]

    selection = {
        "threshold": threshold,
        "attempts": attempts,
        "best": best,
        "dis_proj_max": None,
        "dis_proj_min": None,
        "bands_distance": None,
        "reached_threshold": False,
    }
    if best is not None:
        attempt = attempts[best]
        distance = attempt["bands_distance"]
        selection.update(
            {
                "dis_proj_max": attempt["dis_proj_max"],
                "dis_proj_min": attempt["dis_proj_min"],
                "bands_distance": distance,
                "reached_threshold": distance is not None and distance <= threshold,
            }
        )
    return selection


@calcfunction
def select_threshold_attempt(attempts: orm.List, threshold: orm.Float) -> orm.Dict:
    """Return the selection of `select_attempt` among the localizations of a scan, as a node."""
    return orm.Dict(select_attempt(attempts.get_list(), threshold.value))

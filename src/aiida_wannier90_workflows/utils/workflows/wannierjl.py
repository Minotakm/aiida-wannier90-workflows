"""Functions for the `WannierjlIbzWorkChain`: energy windows, reference calculation, folders of the steps."""

from copy import deepcopy
import math
import typing as ty

from aiida import orm
from aiida.engine import calcfunction

from .pw import get_namelist

__all__ = (
    "get_spin_type",
    "get_absolute_magnetization",
    "is_magnetic",
    "match_reference_calculation",
    "update_energy_windows",
    "get_remote_on_computer",
    "get_remote_from_stash",
    "get_distance_reference_energy",
    "get_bands_distance",
    "get_computers",
)

_ENERGY_WINDOW_KEYS = ("dis_froz_min", "dis_froz_max", "dis_win_min", "dis_win_max")
# The `SYSTEM` keys of pw.x which set the magnetization: with any of them time reversal is not a symmetry
_MAGNETIZATION_KEYS = (
    "starting_magnetization",
    "angle1",
    "angle2",
    "tot_magnetization",
)
# A calculation which converges to an absolute magnetization (Bohr magnetons per cell) below this is
# not magnetic
_MAGNETIZATION_THRESHOLD = 0.01
# The `SYSTEM` keys which must agree for two calculations to describe the same electronic structure
_COMPARED_KEYS = ("ecutwfc", "ecutrho", "occupations", "smearing", "degauss")


def get_spin_type(system: dict) -> str:
    """Return the type of spin of the `SYSTEM` namelist of a pw.x calculation."""
    if system.get("lspinorb", False):
        return "spin-orbit"
    if system.get("noncolin", False):
        return "non-collinear"
    if system.get("nspin", 1) == 2:
        return "collinear"
    return "none"


def is_same_value(value, reference) -> bool:
    """Return whether two input values are the same, up to the rounding of numbers."""
    numbers = (int, float)
    if isinstance(value, numbers) and isinstance(reference, numbers):
        return math.isclose(value, reference, rel_tol=1e-8)
    return value == reference


def get_absolute_magnetization(calculation: orm.CalcJobNode) -> ty.Optional[float]:
    """Return the absolute magnetization (Bohr magnetons per cell) of a pw.x calculation, if known.

    A bands or nscf calculation does not compute it: its magnetization is the one of the scf which it
    started from, i.e. of the creator of its parent folder. None is returned if no calculation of
    this chain reports it, as for a calculation without starting magnetization.
    """
    while isinstance(calculation, orm.CalcJobNode):
        if "output_parameters" in calculation.outputs:
            output_parameters = calculation.outputs.output_parameters.get_dict()
            if output_parameters.get("absolute_magnetization", None) is not None:
                return output_parameters["absolute_magnetization"]

        if "parent_folder" not in calculation.inputs:
            break
        calculation = calculation.inputs.parent_folder.creator

    return None


def is_magnetic(calculation: orm.CalcJobNode) -> bool:
    """Return whether a pw.x calculation is magnetic.

    A starting magnetization does not make it magnetic: it is not if it converged to a state without
    magnetization. If the magnetization it converged to is not known, its inputs decide.
    """
    magnetization = get_absolute_magnetization(calculation)
    if magnetization is not None:
        return magnetization > _MAGNETIZATION_THRESHOLD

    system = get_namelist(calculation.inputs.parameters.get_dict(), "SYSTEM")
    return any(key in system for key in _MAGNETIZATION_KEYS)


def match_reference_calculation(
    parameters: dict, reference_parameters: dict, magnetic: bool = True
) -> ty.Tuple[dict, ty.List[str]]:
    """Return the pw.x `parameters` with the magnetization of a reference calculation.

    The reference calculation is the one of the band structure which the workchain comes from (the
    creator of the `reference_bands`). The Wannier functions must describe the same electronic
    structure, with the same symmetries: a starting magnetization which the reference calculation
    does not have makes pw.x drop time reversal.
    Hence the magnetization keys of the `SYSTEM` namelist are replaced with those of the reference
    calculation, or removed if it has none or is not `magnetic`.

    :param parameters: the parameters of the scf or nscf calculation.
    :param reference_parameters: the parameters of the reference calculation.
    :param magnetic: whether the reference calculation converged to a magnetic state. If not, its
        starting magnetization is not used.
    :return: the new parameters, and the other differences found (cutoffs, occupations), which are
        not changed, as `key: value, reference value` strings.
    :raises ValueError: if the two calculations do not have the same type of spin.
    """
    parameters = deepcopy(parameters)
    system = get_namelist(parameters, "SYSTEM")
    reference = get_namelist(reference_parameters, "SYSTEM")

    spin_type = get_spin_type(system)
    reference_spin_type = get_spin_type(reference)
    if spin_type != reference_spin_type:
        raise ValueError(
            "The calculation of the reference bands does not have the same type of spin as the "
            f"workchain: {reference_spin_type} instead of {spin_type}."
        )

    for key in _MAGNETIZATION_KEYS:
        system.pop(key, None)
        if magnetic and key in reference:
            system[key] = deepcopy(reference[key])

    differences = []
    for key in _COMPARED_KEYS:
        value = system.get(key, None)
        reference_value = reference.get(key, None)
        if not is_same_value(value, reference_value):
            differences.append(f"{key}: {value}, reference {reference_value}")

    return parameters, differences


def get_max_frozen_energy(energies, num_wann: int) -> float:
    """Return the highest `dis_froz_max` for which no k-point has more than `num_wann` frozen states.

    :param energies: the band energies, an array of shape (number of k-points, number of bands).
    """
    num_bands = energies.shape[1]
    # The energy up to which all the first `num_wann` bands are frozen
    max_energy = energies[:, min(num_wann, num_bands) - 1].max()
    if num_bands > num_wann:
        # The next band must stay out of the frozen window, with a small margin
        max_energy = min(max_energy, energies[:, num_wann].min() - 1e-4)
    return float(max_energy)


def update_energy_windows(
    parameters: dict,
    bands: ty.Optional[orm.BandsData] = None,
    shift_energy_windows: bool = False,
) -> dict:
    """Return the win `parameters` with the energy windows which the `Wannier90BaseWorkChain` would use.

    This is what `Wannier90BaseWorkChain.prepare_inputs` does at runtime, so that the Wannier.jl
    calculations see the same windows as a wannier90 calculation launched with the same inputs:

    * with `shift_energy_windows`, the windows are relative to the Fermi energy for metals, or to
      the bottom of the conduction bands for insulators (found from `bands`);
    * `dis_froz_max` is lowered if needed, so that no k-point has more than `num_wann` frozen states.

    :param parameters: the win parameters, must contain `fermi_energy` when `shift_energy_windows`.
    :param bands: the bands of the scf or nscf calculation.
    :param shift_energy_windows: whether the windows are relative energies.
    """
    from aiida_wannier90_workflows.utils.bands import (
        get_homo_lumo,
        remove_exclude_bands,
    )

    parameters = deepcopy(parameters)
    energies = None if bands is None else bands.get_bands()

    if shift_energy_windows:
        shift = parameters["fermi_energy"]
        if energies is not None:
            homo, lumo = get_homo_lumo(energies, shift)
            if lumo - homo > 1e-3:
                shift = lumo
        for key in _ENERGY_WINDOW_KEYS:
            if key in parameters:
                parameters[key] += shift

    if "dis_froz_max" in parameters and energies is not None:
        if parameters.get("exclude_bands", None):
            # The indices of `exclude_bands` are 1-based. The highest bands of the nscf may be
            # excluded too (`exclude_highest_bands`): the bands of the scf do not have them.
            excluded = [
                index - 1
                for index in parameters["exclude_bands"]
                if index <= energies.shape[1]
            ]
            energies = remove_exclude_bands(bands=energies, exclude_bands=excluded)
        max_energy = get_max_frozen_energy(energies, parameters["num_wann"])
        parameters["dis_froz_max"] = min(parameters["dis_froz_max"], max_energy)

    return parameters


@calcfunction
def get_remote_on_computer(
    remote: orm.RemoteData, computer_label: orm.Str
) -> orm.RemoteData:
    """Return a `RemoteData` for the same path as `remote`, on another computer.

    This only makes sense if the two computers share the filesystem of the folder, with the same
    path: AiiDA cannot copy or link files between two computers, but once the folder is declared on
    the computer of a calculation, the calculation can use it as any other folder of that computer.
    """
    computer = orm.load_computer(computer_label.value)
    return orm.RemoteData(remote_path=remote.get_remote_path(), computer=computer)


@calcfunction
def get_remote_from_stash(stash: orm.RemoteStashFolderData) -> orm.RemoteData:
    """Return a `RemoteData` for the folder of the files stashed by a calculation.

    A `PwCalculation` only starts from a `RemoteData`. With the charge density of an scf stashed with
    its relative path, i.e. `out/aiida.save/charge-density.dat` (or `.hdf5`), the returned folder can
    be the `parent_folder` of another scf or nscf.
    """
    return orm.RemoteData(remote_path=stash.target_basepath, computer=stash.computer)


def get_distance_reference_energy(energies, fermi_energy: float) -> ty.Tuple[float, bool]:
    """Return the energy from which the bands distance is measured, and whether the bands have a gap.

    It is the Fermi energy for a metal, and the bottom of the conduction bands for bands with a gap,
    as in Jiang et al., npj Comput. Mater. 11, 353 (2025): any energy of the gap is a valid Fermi
    energy, so with the Fermi energy the distance would cover a part of the conduction bands which
    depends on where in the gap the calculation happened to put it.

    The bands have a gap if no band crosses the Fermi energy, i.e. each band is, at all the k-points,
    either below or above it.

    :param energies: the band energies, of shape (number of k-points, number of bands), or with a
        first axis for the two spins of a collinear calculation. Sorted at each k-point.
    :param fermi_energy: the Fermi energy, in the units of `energies`.
    """
    import numpy as np

    energies = np.asarray(energies, dtype=float)
    if energies.ndim == 2:
        energies = energies[np.newaxis]

    conduction = []
    for spin_energies in energies:
        highest = spin_energies.max(axis=0)
        lowest = spin_energies.min(axis=0)
        if np.any((lowest <= fermi_energy) & (highest > fermi_energy)):
            # a band crosses the Fermi energy
            return float(fermi_energy), False
        conduction.extend(lowest[lowest > fermi_energy])

    if not conduction:
        # no band above the Fermi energy: nothing to measure the distance of
        return float(fermi_energy), False
    return float(min(conduction)), True


@calcfunction
def get_bands_distance(
    reference_bands: orm.BandsData, bands: orm.BandsData, parameters: orm.Dict
) -> orm.Float:
    """Return the average distance (eV) between two band structures, for the states up to 2 eV above a reference.

    The reference is the Fermi energy for a metal, and the bottom of the conduction bands of the
    `reference_bands` when these have a gap, see `get_distance_reference_energy`. For a metal this
    is the `bands_distance` of the `Wannier90OptimizeWorkChain`, which measures from the Fermi
    energy also with a gap.

    :param reference_bands: the DFT bands.
    :param bands: the Wannier-interpolated bands, on the same k-points.
    :param parameters: the win parameters, for the `fermi_energy` and the `exclude_bands`.
    """
    from aiida_wannier90_workflows.utils.bands.distance import bands_distance

    reference_energy, _ = get_distance_reference_energy(
        reference_bands.get_bands(), parameters["fermi_energy"]
    )
    exclude_bands = parameters.get_dict().get("exclude_bands", None)
    distances = bands_distance(
        reference_bands, bands, reference_energy, exclude_bands
    )
    # Row `i` is for the states up to the reference + i eV, column 1 is the average distance
    return orm.Float(distances[2, 1])


def get_computers(inputs) -> ty.Dict[str, str]:
    """Return the label of the computer of each step of a `WannierjlIbzWorkChain` with the `inputs`.

    The steps are in the order in which they run. A folder with the results of a previous
    calculation, from which the scf starts, or the nscf when the scf is skipped, counts as a step.
    """
    pw2wannier90 = inputs["pw2wannier90"]["pw2wannier90"]

    nodes = {}
    if "scf" in inputs:
        nodes["scf.pw.parent_folder"] = inputs["scf"]["pw"].get("parent_folder", None)
        nodes["scf"] = inputs["scf"]["pw"]["code"]
    elif "nscf" in inputs:
        nodes["nscf.pw.parent_folder"] = inputs["nscf"]["pw"].get("parent_folder", None)
    if "nscf" in inputs:
        nodes["nscf"] = inputs["nscf"]["pw"]["code"]
    else:
        nodes["pw2wannier90.pw2wannier90.parent_folder"] = pw2wannier90.get(
            "parent_folder", None
        )
    nodes["pw2wannier90"] = pw2wannier90["code"]
    nodes["wannierjl"] = inputs["wannierjl"]["code"]
    if "code" in inputs.get("stash", {}):
        nodes["stash"] = inputs["stash"]["code"]

    computers = {}
    for step, node in nodes.items():
        computer = getattr(node, "computer", None)
        if computer is not None:
            computers[step] = computer.label
    return computers

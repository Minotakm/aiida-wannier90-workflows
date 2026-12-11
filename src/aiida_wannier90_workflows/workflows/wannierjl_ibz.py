"""Workchain for symmetry-adapted Wannier functions from the irreducible Brillouin zone, with Wannier.jl."""

# pylint: disable=protected-access
from copy import deepcopy
import math
import pathlib
import typing as ty
import warnings

from aiida import orm
from aiida.common import AttributeDict
from aiida.common.datastructures import StashMode
from aiida.engine import ProcessBuilder, ToContext, if_, while_
from aiida.orm.nodes.data.base import to_aiida_type

from aiida_quantumespresso.common.types import SpinType
from aiida_quantumespresso.utils.mapping import prepare_process_inputs
from aiida_quantumespresso.workflows.pw.base import PwBaseWorkChain

from aiida_wannier90_workflows.calculations.pw2wannier90_amn import (
    Pw2wannier90AmnCalculation,
)
from aiida_wannier90_workflows.calculations.wannierjl import WannierjlCalculation
from aiida_wannier90_workflows.calculations.wannierjl_stash import (
    WannierjlStashCalculation,
)
from aiida_wannier90_workflows.common.types import (
    WannierFrozenType,
    WannierProjectionType,
)
from aiida_wannier90_workflows.utils.projector_selection import (
    get_projector_shells,
    select_projector_shells,
    select_shells,
)
from aiida_wannier90_workflows.utils.semicore import (
    get_character_nnkp,
    get_character_parameters,
    get_number_of_occupied_bands,
    get_semicore_shells,
    select_semicore_exclusion,
)
from aiida_wannier90_workflows.utils.threshold_scan import (
    DIS_PROJ_MAX_RANGE,
    DIS_PROJ_MIN_RANGE,
    get_pending_thresholds,
    select_attempt,
    select_threshold_attempt,
)
from aiida_wannier90_workflows.utils.workflows.pw import get_fermi_energy, get_namelist
from aiida_wannier90_workflows.utils.workflows.wannierjl import (
    get_bands_distance,
    get_computers,
    get_distance_reference_energy,
    get_remote_from_stash,
    get_remote_on_computer,
    get_spin_type,
    is_magnetic,
    match_reference_calculation,
    update_energy_windows,
)

from .bands import Wannier90BandsWorkChain
from .wannier90 import Wannier90WorkChain
from .base.pw2wannier90 import Pw2wannier90BaseWorkChain

__all__ = (
    "validate_inputs",
    "exclude_highest_bands",
    "WannierjlIbzWorkChain",
    "get_namelist",
    "match_reference_calculation",
    "update_energy_windows",
    "get_bands_distance",
    "get_remote_on_computer",
    "get_remote_from_stash",
    "get_computers",
    "get_restart_gauge",
)

SEEDNAME = WannierjlCalculation._SEEDNAME
OUT_PREFIX = WannierjlCalculation._DEFAULT_OUT_PREFIX

# The inputs which define the win file, common to the `WannierjlCalculation` and the `Wannier90Calculation`
_WIN_INPUT_KEYS = (
    "structure",
    "parameters",
    "kpoints",
    "kpoint_path",
    "bands_kpoints",
    "projections",
)
# The arguments of the builder which set the path of the interpolated bands
_BAND_PATH_ARGUMENTS = ("kpoint_path", "bands_kpoints", "bands_kpoints_distance")
_ATOMIC_PROJECTORS = (
    WannierProjectionType.ATOMIC_PROJECTORS_QE,
    WannierProjectionType.ATOMIC_PROJECTORS_EXTERNAL,
)


def validate_nscf(  # pylint: disable=inconsistent-return-statements
    nscf, mp_grid: ty.Optional[list]
) -> ty.Optional[str]:
    """Validate the `nscf` inputs: pw.x must reduce the mesh of the Wannier functions by symmetry."""
    system = get_namelist(nscf["pw"]["parameters"].get_dict(), "SYSTEM")
    for key in ("nosym", "noinv"):
        if system.get(key, False):
            return (
                f"`{key} = True` in the nscf parameters: the nscf must use the symmetries to run on "
                "the irreducible Brillouin zone."
            )

    if "kpoints" not in nscf:
        return "`nscf.kpoints` is required, as the mesh of the Wannierization."
    try:
        mesh, offset = nscf["kpoints"].get_kpoints_mesh()
    except AttributeError:
        return (
            "`nscf.kpoints` must be a mesh, not an explicit list of k-points, for pw.x to reduce it "
            "to the irreducible Brillouin zone."
        )
    if any(offset):
        return "`nscf.kpoints` must be a mesh without offset."
    if mp_grid is not None and list(mp_grid) != list(mesh):
        return f"The `nscf.kpoints` mesh {list(mesh)} differs from the `mp_grid` {list(mp_grid)} of wannier90."


def validate_semicore_shells(  # pylint: disable=inconsistent-return-statements
    inputs, inputpp: dict
) -> ty.Optional[str]:
    """Validate the `semicore_shells`: they are those excluded by the inputs, for the structure of the inputs."""
    if not any(key in inputs for key in ("kpoint_path", "bands_kpoints")):
        return (
            "`semicore_shells` requires `kpoint_path` or `bands_kpoints`: otherwise seekpath may "
            "change the structure, and with it the indices of the projectors."
        )
    if "nscf" not in inputs:
        return "`semicore_shells` requires the nscf, for the number of electrons."

    shells = inputs["semicore_shells"].get_dict()
    projectors = sorted(
        projector for shell in shells["shells"] for projector in shell["projectors"]
    )
    if not projectors:
        return "`semicore_shells` has no semicore projectors."
    if projectors != sorted(inputpp.get("atom_proj_exclude", [])):
        return (
            "The projectors of `semicore_shells` must be the `atom_proj_exclude` of the pw2wannier90 "
            "parameters: the semicore shells are excluded unless their bands are found otherwise."
        )
    parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
    exclude_bands = sorted(parameters.get("exclude_bands", []))
    if len(exclude_bands) < len(projectors):
        return (
            "The `exclude_bands` of the wannier90 parameters must have as many bands as the projectors "
            "of `semicore_shells`."
        )
    # Besides the semicore bands, only the highest bands of the nscf (`exclude_highest_bands`)
    highest = exclude_bands[len(projectors) :]
    if highest:
        nscf_parameters = inputs["nscf"]["pw"]["parameters"].get_dict()
        nbnd = get_namelist(nscf_parameters, "SYSTEM").get("nbnd", None)
        if nbnd is None or highest != list(range(nbnd - len(highest) + 1, nbnd + 1)):
            return (
                "The `exclude_bands` of the wannier90 parameters must be as many bands as the projectors "
                f"of `semicore_shells`, and otherwise only the highest bands of the nscf (`nbnd` = {nbnd})."
            )


def exclude_highest_bands(builder: ProcessBuilder, number: int) -> None:
    """Exclude the `number` highest bands of the nscf from the Wannier functions, in the `builder`.

    The highest bands of an iterative diagonalization are the least converged ones. With the
    conjugate-gradient diagonalization, to which the nscf falls back where Davidson fails, their
    little-group matrices may violate the group law, and the symmetric gauge is then refused. They
    are empty bands far above the frozen window: they are left out instead.

    The nscf computes the same bands. In the win parameters `num_bands` is lowered by `number` and
    these bands are added to the `exclude_bands`, after those of the semicore shells.
    """
    if number <= 0:
        return
    nscf_parameters = builder.nscf["pw"]["parameters"].get_dict()
    nbnd = get_namelist(nscf_parameters, "SYSTEM").get("nbnd", None)
    parameters = builder.wannier90["wannier90"]["parameters"].get_dict()
    excluded = [int(band) for band in parameters.get("exclude_bands", [])]
    if nbnd is None or nbnd != parameters["num_bands"] + len(excluded):
        raise ValueError(
            f"The `nbnd` of the nscf ({nbnd}) is not the `num_bands` ({parameters['num_bands']}) plus "
            f"the {len(excluded)} `exclude_bands` of the wannier90 parameters."
        )
    highest = list(range(nbnd - number + 1, nbnd + 1))
    if set(highest) & set(excluded):
        raise ValueError(f"The {number} highest bands of the nscf are already excluded.")
    if parameters["num_bands"] - number <= parameters["num_wann"]:
        raise ValueError(
            f"Without the {number} highest bands there are {parameters['num_bands'] - number} bands "
            f"for {parameters['num_wann']} Wannier functions."
        )
    parameters["num_bands"] -= number
    parameters["exclude_bands"] = sorted(excluded + highest)
    builder.wannier90["wannier90"]["parameters"] = orm.Dict(parameters)


# The values of `diagonalization` of pw.x
PW_DIAGONALIZATIONS = ("david", "cg", "ppcg", "paro", "rmm-davidson", "rmm-paro")


def get_nscf_extra_bands(nbnd: int, fraction: float) -> int:
    """Return the number of bands to add to an nscf of `nbnd` bands which failed: an even number.

    It is the `fraction` of `nbnd`, rounded up to an even number so that the Kramers pairs of a
    calculation with spin-orbit coupling are not split.
    """
    extra = math.ceil(fraction * nbnd)
    return extra + extra % 2


def validate_nscf_fallbacks(  # pylint: disable=inconsistent-return-statements
    inputs,
) -> ty.Optional[str]:
    """Validate `nscf_extra_bands` and `nscf_fallback_diagonalization`, for an nscf which fails."""
    keys = [key for key in ("nscf_extra_bands", "nscf_fallback_diagonalization") if key in inputs]
    if not keys:
        return
    if "nscf" not in inputs:
        return f"`{keys[0]}` requires the nscf."
    parameters = inputs["nscf"]["pw"]["parameters"].get_dict()

    if "nscf_extra_bands" in inputs:
        fraction = inputs["nscf_extra_bands"].value
        if not 0 < fraction <= 1:
            return (
                "`nscf_extra_bands` is a fraction of the bands of the nscf, above 0 and at most 1: "
                f"got {fraction}."
            )
        if get_namelist(parameters, "SYSTEM").get("nbnd", None) is None:
            return "`nscf_extra_bands` requires `nbnd` in the nscf parameters."

    if "nscf_fallback_diagonalization" in inputs:
        diagonalization = inputs["nscf_fallback_diagonalization"].value
        if diagonalization not in PW_DIAGONALIZATIONS:
            return (
                f"`nscf_fallback_diagonalization` must be one of {', '.join(PW_DIAGONALIZATIONS)}: "
                f"got {diagonalization!r}."
            )
        current = get_namelist(parameters, "ELECTRONS").get("diagonalization", "david")
        if diagonalization == current.lower():
            return f"`nscf_fallback_diagonalization` is the diagonalization of the nscf itself, {diagonalization!r}."


def validate_projector_shells(  # pylint: disable=inconsistent-return-statements
    inputs, inputpp: dict
) -> ty.Optional[str]:
    """Validate the `projector_shells`: shells of the projectors of the inputs, for the structure of the inputs."""
    if not any(key in inputs for key in ("kpoint_path", "bands_kpoints")):
        return (
            "`projector_shells` requires `kpoint_path` or `bands_kpoints`: otherwise seekpath may "
            "change the structure, and with it the indices of the projectors."
        )
    shells = inputs["projector_shells"].get_dict()
    projectors = sorted(
        projector for shell in shells.get("shells", []) for projector in shell["projectors"]
    )
    if projectors != list(range(1, shells.get("num_projectors", 0) + 1)):
        return "The shells of `projector_shells` must hold each of its `num_projectors` projectors once."
    if not any(shell["added"] for shell in shells["shells"]):
        return "`projector_shells` has no added shell: there is nothing to select."
    parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
    num_wann = len(projectors) - len(inputpp.get("atom_proj_exclude", []))
    if parameters.get("num_wann", None) != num_wann:
        return (
            f"`num_wann = {parameters.get('num_wann', None)}` of the wannier90 parameters is not the "
            f"number of projectors of `projector_shells` which are not excluded, {num_wann}."
        )
    if "projector_score_threshold" in inputs:
        threshold = inputs["projector_score_threshold"].value
        if not 0 <= threshold <= 1:
            return f"`projector_score_threshold` must be between 0 and 1, got {threshold}."


TB_FORMATS = ("h5", "dat")


def validate_threshold_scan(  # pylint: disable=inconsistent-return-statements
    inputs,
) -> ty.Optional[str]:
    """Validate the inputs of the scan of the projectability thresholds (`optimize_disproj`)."""
    optimize = inputs.get("optimize_disproj", None)
    if optimize is None or not optimize.value:
        return

    if "reference_bands" not in inputs:
        return (
            "`optimize_disproj` needs the `reference_bands`: the thresholds are judged by the distance "
            "of the interpolated bands from them."
        )
    parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
    missing = [key for key in ("dis_proj_max", "dis_proj_min") if key not in parameters]
    if missing:
        return (
            f"`optimize_disproj` needs {' and '.join(missing)} in the wannier90 parameters: without "
            "projectability disentanglement there is no threshold to scan."
        )
    # The inputs of a builder do not hold the defaults: nothing to validate for those
    for key in ("optimize_disprojmax_range", "optimize_disprojmin_range"):
        if key not in inputs:
            continue
        values = inputs[key].get_list()
        if not values or any(
            not isinstance(value, (int, float)) or not 0 <= value <= 1 for value in values
        ):
            return f"`{key}` must be a list of numbers between 0 and 1, got {values}."
    threshold = inputs.get("optimize_bands_distance_threshold", None)
    if threshold is not None and threshold.value <= 0:
        return "`optimize_bands_distance_threshold` must be positive."


def validate_stash(  # pylint: disable=inconsistent-return-statements
    inputs,
) -> ty.Optional[str]:
    """Validate the stash options of the `WannierjlIbzWorkChain`.

    The stash option of the localization stashes after each localization: with the scan of the
    thresholds that would be one copy per pair. The `stash` inputs stash once, the one which is kept.
    """
    options = inputs["wannierjl"].get("metadata", {}).get("options", {})
    stash_each = bool(options.get("stash", None))
    stash_kept = "code" in inputs.get("stash", {})

    if stash_each and stash_kept:
        return (
            "Specify either `wannierjl.metadata.options.stash`, which stashes the files of each "
            "localization as they are, or the `stash` inputs, which stash those of the localization "
            "which is kept, compressed: not both."
        )
    optimize = inputs.get("optimize_disproj", None)
    if stash_each and optimize is not None and optimize.value:
        return (
            "With `optimize_disproj`, `wannierjl.metadata.options.stash` would stash the files of "
            "each localization of the scan: use the `stash` inputs, which stash the one which is kept."
        )
    if not stash_kept:
        return

    stash = inputs["stash"].get("metadata", {}).get("options", {}).get("stash", None) or {}
    target_base = stash.get("target_base", None)
    if not isinstance(target_base, str) or not pathlib.PurePosixPath(target_base).is_absolute():
        return (
            "`stash.metadata.options.stash.target_base` is required: the absolute path of the folder "
            f"of the stash, got {target_base!r}."
        )
    others = sorted(set(stash) - {"target_base"})
    if others:
        return (
            f"`stash.metadata.options.stash`: {others} cannot be specified, the files are gathered in "
            "the `stash.folders`, which are stashed with the `copy` mode."
        )


def validate_tb_format(value, _) -> ty.Optional[str]:
    """Validate the `tb_format`: one of `TB_FORMATS`."""
    if value is not None and value.value not in TB_FORMATS:
        return f"`tb_format` must be one of {', '.join(TB_FORMATS)}, not `{value.value}`."
    return None


def validate_inputs(  # pylint: disable=inconsistent-return-statements,too-many-return-statements
    inputs, ctx=None  # pylint: disable=unused-argument
):
    """Validate the inputs of the entire input namespace of `WannierjlIbzWorkChain`."""
    from .bands import validate_inputs as parent_validate_inputs

    message = parent_validate_inputs(inputs)
    if message is not None:
        return message

    for namespace in ("projwfc", "open_grid"):
        if namespace in inputs:
            return f"The `{namespace}` step is not supported by the `WannierjlIbzWorkChain`."

    if not inputs.get("shared_filesystem", False):
        computers = get_computers(inputs)
        if len(set(computers.values())) > 1:
            return (
                f"The steps are on different computers, {computers}, while each step reads the files "
                "of the previous one. If these computers share the filesystem of their working "
                "directories, with the same paths, set `shared_filesystem` to True."
            )

    pw2wannier90_parameters = inputs["pw2wannier90"]["pw2wannier90"]["parameters"]
    inputpp = get_namelist(pw2wannier90_parameters.get_dict(), "inputpp")
    if not inputpp.get("irr_bz", False):
        return "`irr_bz = True` is required in the pw2wannier90 parameters."
    if not inputpp.get("atom_proj", False):
        return (
            "`atom_proj = True` is required in the pw2wannier90 parameters: the symmetry-adapted "
            "Wannier functions start from pseudo-atomic projectors."
        )

    if inputs["wannier90"].get("auto_energy_windows", False):
        return "`auto_energy_windows` is not supported, since it requires the projwfc step."

    for namespace in ("scf", "nscf"):
        if namespace in inputs:
            parameters = inputs[namespace]["pw"]["parameters"].get_dict()
            if get_spin_type(get_namelist(parameters, "SYSTEM")) == "collinear":
                return "Collinear spin-polarized calculations are not supported."

    for key in ("max_localization_restarts", "checkpoint_interval"):
        if key in inputs and inputs[key].value < 0:
            return f"`{key}` must not be negative, got {inputs[key].value}."

    if "semicore_shells" in inputs:
        message = validate_semicore_shells(inputs, inputpp)
        if message is not None:
            return message

    if "projector_shells" in inputs:
        message = validate_projector_shells(inputs, inputpp)
        if message is not None:
            return message

    message = validate_threshold_scan(inputs)
    if message is not None:
        return message

    message = validate_stash(inputs)
    if message is not None:
        return message

    message = validate_nscf_fallbacks(inputs)
    if message is not None:
        return message

    if "nscf" in inputs:
        win_parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
        return validate_nscf(inputs["nscf"], win_parameters.get("mp_grid", None))


def get_restart_gauge(calculation: orm.CalcJobNode) -> ty.Optional[str]:
    """Return the gauge file with which an unfinished localization can be continued, if any.

    This is the gauge it wrote at its end if it stopped at its iteration limit, or the last gauge it
    saved on the way (`wannier localize --checkpoint-interval`) if it was interrupted, e.g. by the
    time limit of its job. A localization which failed for any other reason cannot be continued.

    :param calculation: the `WannierjlCalculation` of the localization.
    :return: the name of the gauge file in the working directory of the calculation, or None.
    """
    exit_codes = WannierjlCalculation.exit_codes
    outputs = calculation.outputs
    if "remote_folder" not in outputs or "output_parameters" not in outputs:
        return None
    parameters = outputs.output_parameters.get_dict()

    if calculation.exit_status == exit_codes.ERROR_LOCALIZATION_INTERRUPTED.status:
        return parameters.get("checkpoint_file", None)
    if calculation.exit_status == exit_codes.ERROR_LOCALIZATION_NOT_CONVERGED.status:
        if parameters.get("termination_reason", None) == "iteration_limit":
            return f"{OUT_PREFIX}_u_ibz.mat"
    return None


def fit_resources_to_fft_planes(
    resources: dict, num_planes: int
) -> ty.Optional[dict]:
    """Return the `resources` with at most `num_planes` MPI processes, or None if they already fit.

    QE distributes the FFT grid over the processes by planes of its third dimension, and stops when a
    process has none ("Too few processes for given FFT dimensions ... there are processes with no
    planes"). The processes per machine are reduced, the number of machines is kept.

    :param resources: the `resources` of the options of a calculation.
    :param num_planes: the third dimension of the FFT grid.
    """
    if "num_mpiprocs_per_machine" not in resources:
        total = resources.get("tot_num_mpiprocs", None)
        if total is None or total <= num_planes:
            return None
        return {**resources, "tot_num_mpiprocs": num_planes}

    num_machines = resources.get("num_machines", 1)
    if num_machines * resources["num_mpiprocs_per_machine"] <= num_planes:
        return None
    fitted = {
        **resources,
        "num_mpiprocs_per_machine": max(1, num_planes // num_machines),
    }
    fitted.pop("tot_num_mpiprocs", None)
    return fitted


def check_builder_arguments(codes, tb2h5_project, kwargs) -> None:
    """Raise if the arguments of `WannierjlIbzWorkChain.get_builder_from_protocol` are not supported."""
    if "wannierjl" not in codes:
        raise ValueError("`codes` does not contain the required key: wannierjl")
    if ("julia" in codes) != (tb2h5_project is not None):
        raise ValueError(
            "The `julia` code and `tb2h5_project` must be specified together."
        )

    projection_type = kwargs["projection_type"]
    if projection_type not in _ATOMIC_PROJECTORS:
        raise ValueError(
            f"Only atomic projectors are supported, got `projection_type = {projection_type}`."
        )
    if kwargs.get("frozen_type", None) == WannierFrozenType.ENERGY_AUTO:
        raise ValueError(
            "`WannierFrozenType.ENERGY_AUTO` is not supported, since it requires the projwfc step."
        )
    if kwargs.get("spin_type", SpinType.NONE) == SpinType.COLLINEAR:
        raise NotImplementedError(
            "Collinear spin-polarized calculations are not supported."
        )
    if kwargs.get("run_open_grid", False):
        raise ValueError("`run_open_grid` is not supported.")


def load_code(code: ty.Union[str, int, orm.AbstractCode]) -> orm.AbstractCode:
    """Return the code, loaded if it is given as a label or a pk."""
    if isinstance(code, (int, str)):
        return orm.load_code(code)
    return code


def get_reference_kpoints(
    reference_bands: orm.BandsData,
) -> ty.Optional[orm.KpointsData]:
    """Return the k-points of the reference bands with their labels, or None if they have no labels."""
    if reference_bands.labels is None:
        return None

    kpoints = orm.KpointsData()
    kpoints.set_kpoints(reference_bands.get_kpoints())
    kpoints.labels = reference_bands.labels
    return kpoints


def set_parent_folder(
    builder: ProcessBuilder,
    parent_folder: ty.Union[orm.RemoteData, orm.RemoteStashData],
    restart_scf: bool,
) -> None:
    """Start the scf of the builder, or its nscf without scf, from the charge density of a folder."""
    if isinstance(parent_folder, orm.RemoteStashData):
        if not isinstance(parent_folder, orm.RemoteStashFolderData):
            raise ValueError(
                "The `parent_folder` is a stash which is not a folder: only the files stashed with "
                "`StashMode.COPY` can be used."
            )
        parent_folder = get_remote_from_stash(parent_folder)

    if not restart_scf:
        builder.pop("scf", None)
        builder.nscf["pw"]["parent_folder"] = parent_folder
        return

    parameters = builder.scf["pw"]["parameters"].get_dict()
    get_namelist(parameters, "ELECTRONS")["startingpot"] = "file"
    builder.scf["pw"]["parameters"] = orm.Dict(parameters)
    builder.scf["pw"]["parent_folder"] = parent_folder


def set_reference_calculation(
    builder: ProcessBuilder, calculation: orm.CalcJobNode
) -> bool:
    """Give the scf and the nscf of the builder the magnetization of the reference `calculation`.

    Its starting magnetization is used if it converged to a magnetic state, none otherwise.

    :return: whether the reference calculation is magnetic.
    """
    reference_parameters = calculation.inputs.parameters.get_dict()
    magnetic = is_magnetic(calculation)
    differences = []

    for namespace in ("scf", "nscf"):
        if namespace not in builder or "pw" not in builder[namespace]:
            continue
        parameters, differences = match_reference_calculation(
            builder[namespace]["pw"]["parameters"].get_dict(),
            reference_parameters,
            magnetic,
        )
        builder[namespace]["pw"]["parameters"] = orm.Dict(parameters)

    if differences:
        warnings.warn(
            "The inputs differ from those of the calculation of the reference bands "
            f"{calculation.process_label}<{calculation.pk}>: {'; '.join(differences)}."
        )
    return magnetic


class WannierjlIbzWorkChain(Wannier90BandsWorkChain):
    """Workchain for symmetry-adapted Wannier functions (SAWF) from the irreducible Brillouin zone (IBZ).

    The DFT runs only on the irreducible k-points, and Wannier.jl builds from them Wannier functions
    which transform under the crystal symmetries as the pseudo-atomic orbitals they start from:

        scf -> nscf on the IBZ -> `wannier nnkp` -> pw2wannier90 with `irr_bz`
            -> `wannier localize --symmetric`, `spread`, `tb --format h5 --win-file`

    The last step writes the tight-binding model as the lossless HDF5 file `wjl_tb.h5` and the
    interpolated band structure, see the `tb_format` input.

    The `wannier90` input namespace holds the parameters of the win file, which all the steps
    share: wannier90 itself is not run.

    The scf can start from the charge density of a previous calculation, e.g. a stashed one, in
    `scf.pw.parent_folder`, with `startingpot = 'file'` in its parameters: it then converges in a few
    iterations. The scf is skipped if the `scf` namespace is not specified: the nscf then starts from
    the charge density in `nscf.pw.parent_folder`.

    The steps can be on different computers which share a filesystem, e.g. the nscf on GPU nodes and
    the rest on CPU nodes, see the `shared_filesystem` input.

    The localization saves its gauge every `checkpoint_interval` seconds. If it stops at its iteration
    limit, or is interrupted by the time limit of its job, it is continued in a new job from its last
    gauge, up to `max_localization_restarts` times.

    With `semicore_shells`, the semicore bands to exclude are found from their character instead of
    being the lowest bands: a short pw2wannier90 run computes the amn of the semicore projectors on the
    occupied bands, and each shell is excluded with the bands which carry it if these are the same at all
    k-points, or kept as Wannier functions otherwise (see `utils.semicore`).

    An nscf which fails can be repeated, in this order. With `nscf_extra_bands`, once with that
    fraction more bands, which are left out of the Wannier functions: the Davidson diagonalization of
    pw.x stops for some compounds (e.g. with In) depending on where the highest band ends, and ends
    well with more bands. Then, with `nscf_fallback_diagonalization`, once with that diagonalization
    and the bands of the inputs. With either input, the `PwBaseWorkChain` of the nscf does not change
    the diagonalization on its own.

    With the `stash` inputs, a last job gathers the files of the localization which is kept, the only
    one or the best of the scan of the thresholds, compresses them with gzip and stashes them in two
    folders side by side: `overlaps` (immn, ispn, iamn) and `model` (the HDF5 model, the gauge, ieig,
    isym, nnkp, win and orb), see `get_stash_folders`. These are the files from which Wannier.jl can
    build the model, or other operators, again.
    """

    @classmethod
    def define(cls, spec):
        """Define the process spec."""
        super().define(spec)

        spec.expose_inputs(
            WannierjlCalculation,
            namespace="wannierjl",
            include=("code", "metadata", "settings", "tb2h5"),
            namespace_options={
                "help": (
                    "Inputs for the `WannierjlCalculation`s: the `wannier` code of Wannier.jl, its "
                    "`metadata`, and optionally `tb2h5` to convert the tight-binding model to HDF5. "
                    "The stash options and `tb2h5` only apply to the localization step."
                )
            },
        )
        spec.input(
            "max_iter",
            valid_type=orm.Int,
            required=False,
            serializer=to_aiida_type,
            help=(
                "Maximum number of iterations of the localization. "
                "Defaults to the `num_iter` of the wannier90 parameters."
            ),
        )
        spec.input(
            "max_localization_restarts",
            valid_type=orm.Int,
            default=lambda: orm.Int(2),
            serializer=to_aiida_type,
            help=(
                "Maximum number of times the localization is continued in a new job, from its last "
                "gauge, when it stops at its iteration limit (`max_iter`, which applies to each job) or "
                "is interrupted, e.g. by the time limit of its job. 0 to never continue it."
            ),
        )
        spec.input(
            "checkpoint_interval",
            valid_type=orm.Int,
            default=lambda: orm.Int(1800),
            serializer=to_aiida_type,
            help=(
                "Time in seconds between two saves of the gauge during the localization "
                "(`wannier localize --checkpoint-interval`), from which an interrupted localization "
                "is continued. 0 to not save it: an interrupted localization then starts again."
            ),
        )
        spec.input(
            "tb_format",
            valid_type=orm.Str,
            default=lambda: orm.Str("h5"),
            serializer=to_aiida_type,
            validator=validate_tb_format,
            help=(
                "Format of the tight-binding model of the localization. `h5`: one `wannier tb --format h5 "
                "--win-file` writes the lossless HDF5 file `wjl_tb.h5` and the band structure from the "
                "model in memory, without the text files (the `tb2h5` inputs are then not used). `dat`: "
                "`wannier tb` writes the wannier90 text files `wjl_tb.dat` and `wjl_wsvec.dat`, "
                "`wannier band-structure` reads them back, and `tb2h5`, if specified, converts them."
            ),
        )
        spec.input(
            "semicore_shells",
            valid_type=orm.Dict,
            required=False,
            help=(
                "The semicore shells, from `utils.semicore.get_semicore_shells`: `num_projectors` and the "
                "`shells`, each with its `kind`, `label` and `projectors`. If specified, the bands of "
                "each shell are found from their projection on its projectors, and the shell is excluded "
                "with them if they are the same at all k-points, kept as Wannier functions otherwise. "
                "The inputs must exclude all these shells, as the lowest bands."
            ),
        )
        spec.input(
            "projector_shells",
            valid_type=orm.Dict,
            required=False,
            help=(
                "The shells of the projectors, from `utils.projector_selection.get_projector_shells`: "
                "`num_projectors` and the `shells`, each with its `kind`, `label`, `projectors` and "
                "whether it is `added` to the base set. If specified, pw2wannier90 writes raw "
                "projections with the overlaps of the projectors, `wannier projector-shells` scores "
                "each shell on the states up to `dis_froz_max`, and the Wannier functions are those "
                "of the base shells and of the added shells whose score reaches the "
                "`projector_score_threshold` (`select_projections` of the win file)."
            ),
        )
        spec.input(
            "projector_score_threshold",
            valid_type=orm.Float,
            default=lambda: orm.Float(0.1),
            serializer=to_aiida_type,
            help=(
                "With `projector_shells`: an added shell is kept if its score, the largest share it has "
                "of a single state up to `dis_froz_max`, is at least this."
            ),
        )
        spec.input(
            "nscf_extra_bands",
            valid_type=orm.Float,
            required=False,
            serializer=to_aiida_type,
            help=(
                "If given, an nscf which fails is repeated once with this fraction more bands (`nbnd`), "
                "rounded up to an even number. The added bands, the highest ones, are left out of the "
                "Wannier functions (`exclude_bands`): `num_bands` does not change."
            ),
        )
        spec.input(
            "nscf_fallback_diagonalization",
            valid_type=orm.Str,
            required=False,
            serializer=to_aiida_type,
            help=(
                "If given, an nscf which fails, also with the `nscf_extra_bands` if these are given, is "
                "repeated once with this `diagonalization` of pw.x, e.g. `cg`, and the bands of the "
                "inputs. With this input or `nscf_extra_bands`, the failure of a diagonalization comes "
                "back to this workchain instead of being handled by the `PwBaseWorkChain` with another "
                "diagonalization (`handle_diagonalization_errors`), unless the `nscf.handler_overrides` "
                "say otherwise."
            ),
        )
        spec.input(
            "reference_bands",
            valid_type=orm.BandsData,
            required=False,
            help=(
                "DFT bands on the k-points of `bands_kpoints`, to compute the distance of the "
                "interpolated bands from them."
            ),
        )
        spec.input(
            "optimize_disproj",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            serializer=to_aiida_type,
            help=(
                "If True, and the distance of the interpolated bands from the `reference_bands` is "
                "above `optimize_bands_distance_threshold`, or the localization fails, the "
                "localization is repeated with the other pairs of `dis_proj_max` and `dis_proj_min` "
                "of the grid, until a pair is within the threshold. Otherwise the pair with the "
                "smallest distance is kept. Only the localization is repeated."
            ),
        )
        spec.input(
            "optimize_disprojmax_range",
            valid_type=orm.List,
            default=lambda: orm.List(list(DIS_PROJ_MAX_RANGE)),
            serializer=to_aiida_type,
            help="With `optimize_disproj`: the values of `dis_proj_max` of the grid. It changes the fastest.",
        )
        spec.input(
            "optimize_disprojmin_range",
            valid_type=orm.List,
            default=lambda: orm.List(list(DIS_PROJ_MIN_RANGE)),
            serializer=to_aiida_type,
            help="With `optimize_disproj`: the values of `dis_proj_min` of the grid.",
        )
        spec.input(
            "optimize_bands_distance_threshold",
            valid_type=orm.Float,
            default=lambda: orm.Float(0.01),
            serializer=to_aiida_type,
            help=(
                "With `optimize_disproj`: the distance of the bands (eV) up to which the thresholds "
                "are accepted and no other pair is tried."
            ),
        )
        spec.input(
            "shared_filesystem",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(False),
            serializer=to_aiida_type,
            help=(
                "Set to True if the computers of the steps differ but share the filesystem of their "
                "working directories, with the same paths, e.g. to run the nscf on GPU nodes and the "
                "rest on CPU nodes of clusters sharing a scratch. A step then reads the folder of the "
                "previous step through a `RemoteData` with the same path on its own computer. "
                "If False, all the steps must be on the same computer."
            ),
        )
        spec.expose_inputs(
            WannierjlStashCalculation,
            namespace="stash",
            exclude=("source_folder",),
            namespace_options={
                "required": False,
                "populate_defaults": False,
                # The inputs are completed by the workchain, and validated by `validate_stash`
                "validator": None,
                "help": (
                    "If specified, the files of the localization which is kept are gathered in folders, "
                    "compressed, and stashed, by a `WannierjlStashCalculation`: the `code` is `bash`, "
                    "and `metadata.options.stash.target_base` the folder of the stash, the only stash "
                    "option to specify. The `folders` default to `overlaps` and `model`, see "
                    "`get_stash_folders`."
                ),
            },
        )
        spec.inputs["stash"]["folders"].required = False
        # `source_list` and `stash_mode` are set by the workchain
        spec.inputs["stash"]["metadata"]["options"]["stash"].validator = None
        spec.inputs.validator = validate_inputs

        spec.outline(
            cls.setup,
            if_(cls.should_run_seekpath)(
                cls.run_seekpath,
            ),
            if_(cls.should_run_scf)(
                cls.run_scf,
                cls.inspect_scf,
            ),
            while_(cls.should_run_nscf)(
                cls.run_nscf,
                cls.inspect_nscf,
            ),
            cls.run_nnkp,
            cls.inspect_nnkp,
            if_(cls.should_select_semicore)(
                cls.run_semicore_character,
                cls.inspect_semicore_character,
            ),
            cls.run_pw2wannier90,
            cls.inspect_pw2wannier90,
            if_(cls.should_select_projectors)(
                cls.run_projector_shells,
                cls.inspect_projector_shells,
            ),
            while_(cls.should_run_wannierjl)(
                cls.run_wannierjl,
                cls.inspect_wannierjl,
            ),
            cls.inspect_localization,
            while_(cls.should_scan_thresholds)(
                cls.prepare_threshold_scan,
                while_(cls.should_run_wannierjl)(
                    cls.run_wannierjl,
                    cls.inspect_wannierjl,
                ),
                cls.inspect_localization,
            ),
            if_(cls.should_run_stash)(
                cls.run_stash,
                cls.inspect_stash,
            ),
            cls.results,
        )

        for namespace in ("wannierjl_nnkp", "wannierjl_projector_shells", "wannierjl"):
            spec.expose_outputs(
                WannierjlCalculation,
                namespace=namespace,
                namespace_options={"required": False},
            )
        spec.expose_outputs(
            WannierjlStashCalculation,
            namespace="stash",
            namespace_options={"required": False},
        )
        spec.output(
            "bands_distance",
            valid_type=orm.Float,
            required=False,
            help=(
                "Average distance (eV) of the SAWF-interpolated bands from the `reference_bands`, "
                "for the states up to 2 eV above the Fermi energy, or above the bottom of the "
                "conduction bands if the `reference_bands` have a gap."
            ),
        )
        spec.output(
            "threshold_scan",
            valid_type=orm.Dict,
            required=False,
            help=(
                "With `optimize_disproj`: the localizations with their `dis_proj_max`, `dis_proj_min` "
                "and distance of the bands, and the one which is kept (`best`), whose results are "
                "the outputs."
            ),
        )
        spec.output(
            "semicore_selection",
            valid_type=orm.Dict,
            required=False,
            help=(
                "For each semicore shell, the bands which carry it and whether it is excluded, and the "
                "resulting `exclude_bands`, `atom_proj_exclude`, `num_wann` and `num_bands`."
            ),
        )

        spec.output(
            "projector_selection",
            valid_type=orm.Dict,
            required=False,
            help=(
                "With `projector_shells`: for each shell its score, the state of this score and "
                "whether it is kept, and the resulting `num_wann` and `select_projections`."
            ),
        )

        spec.exit_code(
            510,
            "ERROR_SUB_PROCESS_FAILED_NNKP",
            message="the `wannier nnkp` WannierjlCalculation sub process failed",
        )
        spec.exit_code(
            520,
            "ERROR_SUB_PROCESS_FAILED_WANNIERJL",
            message="the localization WannierjlCalculation sub process failed",
        )
        spec.exit_code(
            530,
            "ERROR_NO_INTERPOLATED_BANDS",
            message="the localization WannierjlCalculation did not output the interpolated bands",
        )
        spec.exit_code(
            540,
            "ERROR_SUB_PROCESS_FAILED_SEMICORE",
            message="the pw2wannier90 calculation of the character of the semicore bands failed",
        )
        spec.exit_code(
            550,
            "ERROR_SUB_PROCESS_FAILED_PROJECTOR_SHELLS",
            message="the `wannier projector-shells` WannierjlCalculation sub process failed",
        )
        spec.exit_code(
            560,
            "ERROR_PROJECTOR_SHELLS_MISMATCH",
            message="the shells of `projector_shells` are not those of the files of pw2wannier90: {message}",
        )
        spec.exit_code(
            570,
            "ERROR_SUB_PROCESS_FAILED_STASH",
            message=(
                "the `WannierjlStashCalculation` sub process failed: the results are in the outputs, "
                "but the files of the localization were not stashed"
            ),
        )

    @classmethod
    def get_protocol_filepath(cls) -> pathlib.Path:
        """Return ``pathlib.Path`` to the ``.yaml`` file that defines the protocols."""
        from importlib_resources import files

        from . import protocols

        return files(protocols) / "wannierjl_ibz.yaml"

    @classmethod
    def get_builder_from_protocol(  # pylint: disable=arguments-differ,too-many-locals
        cls,
        codes: ty.Mapping[str, ty.Union[str, int, orm.Code]],
        structure: orm.StructureData,
        *,
        max_iter: int = None,
        reference_bands: orm.BandsData = None,
        tb2h5_project: str = None,
        parent_folder: ty.Union[orm.RemoteData, orm.RemoteStashData] = None,
        restart_scf: bool = True,
        shared_filesystem: bool = False,
        select_semicore: bool = True,
        base_projectors: dict = None,
        projector_score_threshold: float = None,
        **kwargs,
    ) -> ProcessBuilder:
        """Return a builder prepopulated with inputs selected according to the specified arguments.

        The arguments are those of `Wannier90BandsWorkChain.get_builder_from_protocol`, except that
        the `projection_type` defaults to `ATOMIC_PROJECTORS_QE` and that only the atomic projectors
        (`ATOMIC_PROJECTORS_QE`, `ATOMIC_PROJECTORS_EXTERNAL`) are supported.

        :param codes: a dictionary of codes for `pw`, `pw2wannier90` , `wannierjl`,
            `wannier90` and optionally `julia` (the `julia` executable, to convert the tight-binding model to
            HDF5, see `tb2h5_project`).
        :param structure: the ``StructureData`` instance to use.
        :param max_iter: maximum number of iterations of the localization, defaults to the `num_iter`
            of the wannier90 parameters.
        :param reference_bands: DFT bands, to compute the bands distance. Unless a band path is
            specified (`kpoint_path`, `bands_kpoints` or `bands_kpoints_distance`), the bands are
            interpolated on the k-points of the reference bands, if these have labels: the
            `structure` is then used as it is, without reduction to the primitive cell by seekpath. If
            they are the output of a pw.x calculation, the scf and the nscf use the magnetization of
            that calculation instead of the one of the protocol, so that the Wannier functions
            describe the same electronic structure: its starting magnetization if it converged to a
            magnetic state, none if it converged to a state without magnetization.
        :param tb2h5_project: absolute path, on the computer of the `julia` code, of a Julia project
            with the `Wannier` and `HDF5` packages. Required with the `julia` code.
        :param parent_folder: folder with the charge density of a previous scf calculation of the
            same structure, with the same pseudopotentials and cutoffs, i.e. with the subfolder
            `out/aiida.save`. It is either the `remote_folder` of the calculation or its
            `remote_stash`, stashed as a folder with the relative paths of the files.
        :param restart_scf: what to do with the `parent_folder`. If True the scf starts from its
            charge density (`startingpot = 'file'`), so that it converges in a few iterations and the
            nscf reads a density which is self-consistent for the inputs and the pw.x of this
            workchain. If False the scf is skipped and the nscf starts from this density.
        :param shared_filesystem: set to True if the codes, or the `parent_folder`, are on different
            computers which share the filesystem of their working directories, with the same paths.
        :param select_semicore: if the semicore states are excluded (`exclude_semicore`, the default),
            find their bands from their character at runtime (`semicore_shells`), instead of
            excluding the lowest bands. Only if the band path is specified (or taken from the
            `reference_bands`), since seekpath could change the structure and the projector indices.
        :param base_projectors: the projectors of each element which are always wannierized, in the
            form of the `external_projectors`, which are then an extended set: the base set and added
            shells. The nscf and pw2wannier90 run with the extended set, and the added shells are
            wannierized only where their score on the bands reaches the `projector_score_threshold`
            (`projector_shells`). Only with `ATOMIC_PROJECTORS_EXTERNAL` and a specified band path.
        :param projector_score_threshold: the score from which an added shell is kept, 0.1 by default.
        :return: a process builder instance with all inputs defined and ready for launch.
        """
        from aiida_quantumespresso.workflows.protocols.utils import recursive_merge

        kwargs.setdefault("projection_type", WannierProjectionType.ATOMIC_PROJECTORS_QE)
        check_builder_arguments(codes, tb2h5_project, kwargs)
        summary = kwargs.pop("summary", {})
        print_summary = kwargs.pop("print_summary", True)

        # The overrides of the `wannierjl` namespace are for this class only
        overrides = deepcopy(kwargs.pop("overrides", None) or {})
        wannierjl_overrides = overrides.pop("wannierjl", {})
        protocol_inputs = cls.get_protocol_inputs(protocol=kwargs.get("protocol", None))
        wannierjl_inputs = recursive_merge(
            protocol_inputs["wannierjl"], wannierjl_overrides
        )

        has_band_path = any(
            kwargs.get(key, None) is not None for key in _BAND_PATH_ARGUMENTS
        )
        if reference_bands is not None and not has_band_path:
            # The bands are interpolated on the k-points of the reference bands, to compare them
            kwargs["bands_kpoints"] = get_reference_kpoints(reference_bands)

        builder = super().get_builder_from_protocol(
            codes,
            structure,
            overrides=overrides,
            summary=summary,
            print_summary=False,
            **kwargs,
        )

        # The nscf runs on the irreducible k-points of the mesh of the Wannier functions, instead
        # of the explicit list of all its k-points without symmetry
        win_parameters = builder.wannier90["wannier90"]["parameters"].get_dict()
        kpoints = orm.KpointsData()
        kpoints.set_kpoints_mesh(win_parameters["mp_grid"])
        builder.nscf["kpoints"] = kpoints
        parameters = builder.nscf["pw"]["parameters"].get_dict()
        system = get_namelist(parameters, "SYSTEM")
        system.pop("nosym", None)
        system.pop("noinv", None)
        builder.nscf["pw"]["parameters"] = orm.Dict(parameters)

        # pw2wannier90 writes the IBZ files, with the spin matrices for spinor calculations
        parameters = builder.pw2wannier90["pw2wannier90"]["parameters"].get_dict()
        inputpp = get_namelist(parameters, "inputpp")
        inputpp["irr_bz"] = True
        if kwargs.get("spin_type", None) in (
            SpinType.NON_COLLINEAR,
            SpinType.SPIN_ORBIT,
        ):
            inputpp.setdefault("write_spn", True)
            inputpp.setdefault("spn_formatted", True)
        builder.pw2wannier90["pw2wannier90"]["parameters"] = orm.Dict(parameters)

        # The parent builder knows nothing of the `wannierjl` namespace, so that it is set as a whole
        wannierjl = {
            "code": load_code(codes["wannierjl"]),
            "metadata": wannierjl_inputs["metadata"],
        }
        if wannierjl_inputs.get("settings", None):
            wannierjl["settings"] = orm.Dict(wannierjl_inputs["settings"])
        if "julia" in codes:
            wannierjl["tb2h5"] = {
                "code": load_code(codes["julia"]),
                "project": orm.Str(tb2h5_project),
            }
        builder.wannierjl = wannierjl

        # The projector indices of the shells are those of the input structure: only if seekpath
        # does not replace it, i.e. if the band path is specified
        structure_kept = any(key in builder for key in ("kpoint_path", "bands_kpoints"))
        if select_semicore and structure_kept:
            shells = cls.get_semicore_shells_of_builder(builder, structure, kwargs)
            if shells is not None:
                builder.semicore_shells = orm.Dict(shells)
                summary["SemicoreSelection"] = ", ".join(
                    f"{shell['kind']} {shell['label']}" for shell in shells["shells"]
                )

        if base_projectors is not None:
            if kwargs["projection_type"] != WannierProjectionType.ATOMIC_PROJECTORS_EXTERNAL:
                raise ValueError(
                    "`base_projectors` requires the `ATOMIC_PROJECTORS_EXTERNAL` projection type."
                )
            if not structure_kept:
                raise ValueError(
                    "`base_projectors` requires a band path (`kpoint_path`, `bands_kpoints` or "
                    "`reference_bands`): otherwise seekpath may change the structure, and with it the "
                    "indices of the projectors."
                )
            shells = get_projector_shells(
                structure,
                kwargs.get("spin_type", SpinType.NONE)
                in (SpinType.NON_COLLINEAR, SpinType.SPIN_ORBIT),
                kwargs["external_projectors"],
                base_projectors,
            )
            added = [shell for shell in shells["shells"] if shell["added"]]
            if added:
                # Without added shells the extended set is the base set: nothing to select
                builder.projector_shells = orm.Dict(shells)
                if projector_score_threshold is not None:
                    builder.projector_score_threshold = orm.Float(
                        projector_score_threshold
                    )
                summary["ProjectorSelection"] = ", ".join(
                    f"{shell['kind']} {shell['label']}" for shell in added
                )

        if max_iter is not None:
            builder.max_iter = orm.Int(max_iter)
        builder.shared_filesystem = orm.Bool(shared_filesystem)

        if parent_folder is not None:
            set_parent_folder(builder, parent_folder, restart_scf)

        if reference_bands is not None:
            builder.reference_bands = reference_bands
            # The workchain does the same calculation as the one of the band structure it comes from
            creator = reference_bands.creator
            if creator is not None and "parameters" in creator.inputs:
                magnetic = set_reference_calculation(builder, creator)
                summary["ReferenceCalculation"] = (
                    f"{creator.process_label}<{creator.pk}>"
                )
                summary["MagneticReference"] = magnetic

        summary["IrreducibleBrillouinZone"] = True
        summary["RunScf"] = "scf" in builder
        summary["ScfFromChargeDensity"] = parent_folder is not None and restart_scf
        summary["SharedFilesystem"] = shared_filesystem

        if print_summary:
            cls.print_summary(summary)

        return builder

    @staticmethod
    def get_semicore_shells_of_builder(
        builder: ProcessBuilder, structure: orm.StructureData, kwargs: dict
    ) -> ty.Optional[dict]:
        """Return the semicore shells which the `builder` excludes, or None if it excludes none."""
        from aiida_wannier90_workflows.utils.pseudo import get_pseudo_orbitals

        parameters = builder.pw2wannier90["pw2wannier90"]["parameters"].get_dict()
        excluded = get_namelist(parameters, "inputpp").get("atom_proj_exclude", [])
        if not excluded:
            return None

        namespace = "scf" if "scf" in builder else "nscf"
        pseudo_orbitals = get_pseudo_orbitals(builder[namespace]["pw"]["pseudos"])
        spin_non_collinear = kwargs.get("spin_type", SpinType.NONE) in (
            SpinType.NON_COLLINEAR,
            SpinType.SPIN_ORBIT,
        )
        external_projectors = None
        if kwargs["projection_type"] == WannierProjectionType.ATOMIC_PROJECTORS_EXTERNAL:
            external_projectors = kwargs["external_projectors"]

        shells = get_semicore_shells(
            structure, pseudo_orbitals, spin_non_collinear, external_projectors
        )
        projectors = sorted(p for shell in shells["shells"] for p in shell["projectors"])
        if projectors != sorted(excluded):
            raise ValueError(
                f"The semicore shells {shells['shells']} are not the excluded projectors {excluded}."
            )
        return shells

    # ------------------------------------------------------------------ inputs of the steps

    def get_folder_on_computer(
        self, folder: orm.RemoteData, code: orm.AbstractCode
    ) -> orm.RemoteData:
        """Return the `folder` as a folder of the computer of the `code`.

        This is the `folder` itself, unless it is on another computer: the inputs are then only valid
        with `shared_filesystem`, and the same path is used on the computer of the `code`.
        """
        computer = code.computer
        if computer is None or folder.computer.uuid == computer.uuid:
            return folder

        self.report(
            f"using the folder {folder.get_remote_path()} of {folder.computer.label} on {computer.label}"
        )
        return get_remote_on_computer(folder, orm.Str(computer.label))

    def prepare_win_inputs(self) -> AttributeDict:
        """Return the inputs which define the win file: structure, parameters, k-points and band path.

        The parameters are those which a `Wannier90BaseWorkChain` would use, with the Fermi energy of
        the scf and the energy windows shifted accordingly.

        If the scf is skipped, the Fermi energy is, in this order: the `fermi_energy` of the input
        parameters, the scf Fermi energy which pw.x prints in the nscf stdout, the Fermi energy of
        the nscf itself. The bands which set the reference of the energy windows are those of the
        scf if it is run, of the nscf otherwise.
        """
        base_inputs = self.prepare_wannier90_pp_inputs()
        inputs = base_inputs["wannier90"]
        parameters = inputs["parameters"].get_dict()

        fermi_energy = parameters.get("fermi_energy", None)
        if fermi_energy is None and "workchain_nscf" in self.ctx:
            nscf_parameters = self.ctx.workchain_nscf.outputs.output_parameters
            fermi_energy = get_fermi_energy(nscf_parameters)
        if fermi_energy is None:
            raise ValueError("Cannot retrieve Fermi energy from scf or nscf output")
        parameters["fermi_energy"] = fermi_energy

        if "nscf_added_bands" in self.ctx:
            # The bands added to the nscf which was repeated (`nscf_extra_bands`): the highest ones,
            # left out. The exclusion of the semicore selection below holds them as well.
            parameters["exclude_bands"] = sorted(
                [int(band) for band in parameters.get("exclude_bands", [])]
                + list(self.ctx.nscf_added_bands)
            )

        if "semicore_selection" in self.ctx:
            # The exclusion found from the character of the bands, before the frozen window is
            # lowered to `num_wann` states of the remaining bands
            selection = self.ctx.semicore_selection.get_dict()
            parameters["num_wann"] = selection["num_wann"]
            parameters["num_bands"] = selection["num_bands"]
            if selection["exclude_bands"]:
                parameters["exclude_bands"] = selection["exclude_bands"]
            else:
                parameters.pop("exclude_bands", None)

        if "projector_selection" in self.ctx:
            # The projectors of the kept shells, before the frozen window is lowered to their number
            selection = self.ctx.projector_selection.get_dict()
            if selection["select_projections"] is not None:
                parameters["num_wann"] = selection["num_wann"]
                parameters["select_projections"] = selection["select_projections"]

        parameters = update_energy_windows(
            parameters,
            bands=base_inputs.get("bands", None),
            shift_energy_windows=bool(base_inputs["shift_energy_windows"]),
        )

        win_inputs = {key: inputs[key] for key in _WIN_INPUT_KEYS if key in inputs}
        win_inputs["parameters"] = orm.Dict(parameters)
        return AttributeDict(win_inputs)

    def _get_nnkp_win_inputs(self) -> dict:
        """Return the nodes which defined the win file of the nnkp step, for all the steps to share them.

        The parameters are those of the semicore exclusion found from the character of the bands, if any.
        """
        nnkp_inputs = self.ctx.calc_nnkp.inputs
        inputs = {key: nnkp_inputs[key] for key in _WIN_INPUT_KEYS if key in nnkp_inputs}
        if "win_parameters" in self.ctx:
            inputs["parameters"] = self.ctx.win_parameters
        return inputs

    def _get_nnkp_file(self) -> orm.SinglefileData:
        """Return the nnkp file, with the semicore exclusion found from the character of the bands, if any."""
        if "nnkp_file" in self.ctx:
            return self.ctx.nnkp_file
        return self.ctx.calc_nnkp.outputs.nnkp_file

    def prepare_wannierjl_inputs(
        self,
        commands: ty.List[ty.List[str]],
        link_label: str,
        is_localization: bool = False,
    ) -> AttributeDict:
        """Return the inputs of a `WannierjlCalculation` running the `commands`.

        :param commands: the subcommands to run.
        :param link_label: the call link label.
        :param is_localization: whether this is the localization step, the only one for which the
            stash options and the `tb2h5` conversion apply.
        """
        inputs = AttributeDict(
            self.exposed_inputs(WannierjlCalculation, namespace="wannierjl")
        )
        inputs["commands"] = orm.List(commands)
        inputs["metadata"] = deepcopy(dict(inputs["metadata"]))
        inputs["metadata"]["call_link_label"] = link_label

        if not is_localization:
            inputs["metadata"]["options"].pop("stash", None)
        if (
            not is_localization
            or "code" not in inputs.get("tb2h5", {})
            or self.inputs.tb_format.value == "h5"
        ):
            # The `h5` format writes the HDF5 file itself: there is no text model to convert
            inputs.pop("tb2h5", None)

        if "calc_nnkp" not in self.ctx:
            # The nnkp step itself
            inputs.update(self.prepare_win_inputs())
            return inputs

        inputs.update(self._get_nnkp_win_inputs())
        inputs["nnkp_file"] = self._get_nnkp_file()
        if "folder_ibz" in self.ctx:
            inputs["remote_input_folder"] = self.get_folder_on_computer(
                self.ctx.folder_ibz, inputs["code"]
            )
        return inputs

    def get_localize_commands(self, continued: bool = False) -> ty.List[ty.List[str]]:
        """Return the `wannier` subcommands of the localization step.

        :param continued: whether the localization starts from the `initial_gauge` of the calculation,
            instead of the projections.
        """
        gauge = f"{OUT_PREFIX}_u_ibz.mat"

        if "max_iter" in self.inputs:
            max_iter = self.inputs.max_iter.value
        else:
            max_iter = self.ctx.calc_nnkp.inputs.parameters.get_dict().get("num_iter")

        localize = ["localize", SEEDNAME, "--symmetric"]
        if max_iter:
            localize += ["--max-iter", str(max_iter)]
        checkpoint_interval = self.inputs.checkpoint_interval.value
        if checkpoint_interval > 0:
            localize += ["--checkpoint-interval", str(checkpoint_interval)]
        if continued:
            localize += ["--initial-gauge", WannierjlCalculation._INITIAL_GAUGE]

        spread = ["spread", SEEDNAME, gauge, "--symmetric"]
        tight_binding = ["tb", SEEDNAME, gauge, "--symmetric"]
        if self.inputs.tb_format.value == "h5":
            # One process: the model in memory, written to HDF5 and interpolated on the band path
            return [
                localize,
                spread,
                tight_binding
                + ["--format", "h5", "--win-file", f"{SEEDNAME}.win"],
            ]
        return [
            localize,
            spread,
            tight_binding,
            ["band-structure", OUT_PREFIX, "--win-file", f"{SEEDNAME}.win"],
        ]

    def prepare_pw2wannier90_inputs(self, character: bool = False):
        """Override the parent method: the nnkp file is that of the `wannier nnkp` step.

        The MPI processes are reduced to the number of planes of the FFT grid of the nscf, if more.
        With `projector_shells`, the projections are written raw, with the overlaps of the
        projectors: Wannier.jl orthonormalizes the projectors of the shells which are kept.

        :param character: whether the inputs are for the amn of the semicore projectors, which is
            orthonormalized by pw2wannier90 as usual.
        """
        base_inputs = AttributeDict(
            self.exposed_inputs(Pw2wannier90BaseWorkChain, namespace="pw2wannier90")
        )
        inputs = base_inputs["pw2wannier90"]
        inputs["parent_folder"] = self.get_folder_on_computer(
            self.ctx.current_folder, inputs["code"]
        )
        inputs["nnkp_file"] = self._get_nnkp_file()
        self._fit_pw2wannier90_processes(inputs)

        parameters = inputs["parameters"].get_dict()
        inputpp = get_namelist(parameters, "inputpp")
        if "semicore_selection" in self.ctx:
            excluded = self.ctx.semicore_selection["atom_proj_exclude"]
            if excluded:
                inputpp["atom_proj_exclude"] = excluded
            else:
                inputpp.pop("atom_proj_exclude", None)
        if self.should_select_projectors() and not character:
            inputpp["atom_proj_ortho"] = False
            inputpp["atom_proj_write_ovl"] = True
        if parameters != inputs["parameters"].get_dict():
            inputs["parameters"] = orm.Dict(parameters)
        return base_inputs

    def _get_excluded_projectors(self) -> ty.List[int]:
        """Return the projectors which pw2wannier90 excludes (`atom_proj_exclude`): the semicore shells."""
        if "semicore_selection" in self.ctx:
            return list(self.ctx.semicore_selection["atom_proj_exclude"])
        parameters = self.inputs["pw2wannier90"]["pw2wannier90"]["parameters"].get_dict()
        return list(get_namelist(parameters, "inputpp").get("atom_proj_exclude", []))

    def _fit_pw2wannier90_processes(self, inputs: AttributeDict) -> None:
        """Reduce the MPI processes of pw2wannier90 to the planes of the FFT grid of the nscf, if more.

        The grid is the smooth one of the nscf, which pw2wannier90 reads; without an nscf in the
        workchain, the processes are not changed.
        """
        if "workchain_nscf" not in self.ctx:
            return
        nscf_outputs = self.ctx.workchain_nscf.outputs
        if "output_parameters" not in nscf_outputs:
            return
        nscf_parameters = nscf_outputs.output_parameters.get_dict()
        grid = nscf_parameters.get("smooth_fft_grid", nscf_parameters.get("fft_grid"))
        if not grid:
            return

        options = inputs["metadata"]["options"]
        if not options.get("resources", None):
            return
        resources = dict(options["resources"])
        fitted = fit_resources_to_fft_planes(resources, int(grid[2]))
        if fitted is None:
            return
        options["resources"] = fitted
        requested = resources.get(
            "tot_num_mpiprocs",
            resources.get("num_machines", 1) * resources.get("num_mpiprocs_per_machine", 1),
        )
        running = fitted.get(
            "tot_num_mpiprocs",
            fitted.get("num_machines", 1) * fitted.get("num_mpiprocs_per_machine", 1),
        )
        self.report(
            f"pw2wannier90: {requested} MPI processes requested, but the FFT grid {list(grid)} of the "
            f"nscf has {grid[2]} planes: running with {running}"
        )

    # ------------------------------------------------------------------ steps of the outline

    def _submit_wannierjl(
        self, inputs: AttributeDict, description: str
    ) -> orm.CalcJobNode:
        """Submit a `WannierjlCalculation` and report it."""
        running = self.submit(WannierjlCalculation, **inputs)
        self.report(
            f"launching {running.process_label}<{running.pk}> for the {description}"
        )
        return running

    def _has_failed(self, process: orm.ProcessNode, name: str) -> bool:
        """Return whether a sub process failed, reporting it if so."""
        if process.is_finished_ok:
            return False
        self.report(
            f"{name} {process.process_label}<{process.pk}> failed with exit status {process.exit_status}"
        )
        return True

    def run_scf(self):
        """Run the `PwBaseWorkChain` in scf mode, from scratch or from the charge density of the inputs."""
        inputs = AttributeDict(self.exposed_inputs(PwBaseWorkChain, namespace="scf"))
        inputs.pw.structure = self.ctx.current_structure
        inputs.metadata.call_link_label = "scf"

        start = "scratch"
        if "parent_folder" in inputs.pw:
            start = "the charge density of the inputs"
            inputs.pw.parent_folder = self.get_folder_on_computer(
                inputs.pw.parent_folder, inputs.pw.code
            )

        inputs = prepare_process_inputs(PwBaseWorkChain, inputs)
        running = self.submit(PwBaseWorkChain, **inputs)
        self.report(
            f"launching {running.process_label}<{running.pk}> in scf mode, from {start}"
        )
        return ToContext(workchain_scf=running)

    def should_run_nscf(self) -> bool:
        """Return whether to run the nscf: once, and again if it failed and the inputs say how to repeat it."""
        return super().should_run_nscf() and "nscf_ended" not in self.ctx

    def _get_nscf_fallbacks(self) -> ty.List[str]:
        """Return the ways to repeat an nscf which failed, in the order in which they are tried."""
        return [
            key
            for key in ("nscf_extra_bands", "nscf_fallback_diagonalization")
            if key in self.inputs
        ]

    def run_nscf(self):
        """Run the `PwBaseWorkChain` in nscf mode, from the folder of the scf or of the inputs.

        An nscf which is repeated has more bands (`nscf_extra_bands`), or another diagonalization
        with the bands of the inputs (`nscf_fallback_diagonalization`). With either input, the
        failure of a diagonalization is not handled by the `PwBaseWorkChain` with another one.
        """
        self.ctx.current_folder = self.get_folder_on_computer(
            self.ctx.current_folder, self.inputs["nscf"]["pw"]["code"]
        )
        inputs = AttributeDict(self.exposed_inputs(PwBaseWorkChain, namespace="nscf"))
        inputs.pw.structure = self.ctx.current_structure
        inputs.pw.parent_folder = self.ctx.current_folder
        inputs.metadata.call_link_label = "nscf"
        description = ""

        if self._get_nscf_fallbacks():
            overrides = {}
            if "handler_overrides" in inputs:
                overrides = inputs.handler_overrides.get_dict()
            overrides.setdefault("handle_diagonalization_errors", {"enabled": False})
            inputs.handler_overrides = orm.Dict(overrides)

        if "nscf_added_bands" in self.ctx:
            parameters = inputs.pw.parameters.get_dict()
            system = get_namelist(parameters, "SYSTEM")
            system["nbnd"] += len(self.ctx.nscf_added_bands)
            inputs.pw.parameters = orm.Dict(parameters)
            inputs.metadata.call_link_label = "nscf_more_bands"
            description = f", with nbnd = {system['nbnd']}"
        elif "nscf_diagonalization" in self.ctx:
            parameters = inputs.pw.parameters.get_dict()
            if not any(key.lower() == "electrons" for key in parameters):
                parameters["ELECTRONS"] = {}
            get_namelist(parameters, "ELECTRONS")["diagonalization"] = self.ctx.nscf_diagonalization
            inputs.pw.parameters = orm.Dict(parameters)
            inputs.metadata.call_link_label = "nscf_diagonalization"
            description = f", with the {self.ctx.nscf_diagonalization} diagonalization"

        inputs = prepare_process_inputs(PwBaseWorkChain, inputs)
        running = self.submit(PwBaseWorkChain, **inputs)
        self.report(
            f"launching {running.process_label}<{running.pk}> in nscf mode{description}"
        )
        return ToContext(workchain_nscf=running)

    def inspect_nscf(self):  # pylint: disable=inconsistent-return-statements
        """Verify the nscf. If it failed, it is repeated in the next of the ways which the inputs give.

        First with more bands (`nscf_extra_bands`), then with another diagonalization and the bands
        of the inputs (`nscf_fallback_diagonalization`).
        """
        workchain = self.ctx.workchain_nscf
        if "nscf_fallbacks" not in self.ctx:
            self.ctx.nscf_fallbacks = self._get_nscf_fallbacks()
        if workchain.is_finished_ok or not self.ctx.nscf_fallbacks:
            self.ctx.nscf_ended = True
            return super().inspect_nscf()

        fallback = self.ctx.nscf_fallbacks[0]
        self.ctx.nscf_fallbacks = self.ctx.nscf_fallbacks[1:]
        failed = (
            f"nscf {workchain.process_label}<{workchain.pk}> failed with exit status "
            f"{workchain.exit_status}: repeating it with"
        )
        parameters = self.inputs["nscf"]["pw"]["parameters"].get_dict()
        nbnd = get_namelist(parameters, "SYSTEM").get("nbnd", None)

        if fallback == "nscf_extra_bands":
            extra = get_nscf_extra_bands(nbnd, self.inputs.nscf_extra_bands.value)
            self.ctx.nscf_added_bands = list(range(nbnd + 1, nbnd + extra + 1))
            self.report(
                f"{failed} {extra} more bands, {nbnd + extra} instead of {nbnd}. The added bands, "
                f"{nbnd + 1}-{nbnd + extra}, are left out of the Wannier functions."
            )
            return

        # The bands of the inputs again: none is added, none is left out
        if "nscf_added_bands" in self.ctx:
            del self.ctx["nscf_added_bands"]
        self.ctx.nscf_diagonalization = self.inputs.nscf_fallback_diagonalization.value
        bands = "the bands of the inputs" if nbnd is None else f"the {nbnd} bands of the inputs"
        self.report(
            f"{failed} the {self.ctx.nscf_diagonalization} diagonalization and {bands}."
        )

    def run_nnkp(self):
        """Write the nnkp file with `wannier nnkp`, instead of the postproc run of wannier90."""
        inputs = self.prepare_wannierjl_inputs([["nnkp", SEEDNAME]], "wannierjl_nnkp")
        return ToContext(calc_nnkp=self._submit_wannierjl(inputs, "nnkp"))

    def inspect_nnkp(self):  # pylint: disable=inconsistent-return-statements
        """Verify that the `WannierjlCalculation` for the nnkp successfully finished."""
        if self._has_failed(self.ctx.calc_nnkp, "nnkp"):
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_NNKP

    def should_select_semicore(self) -> bool:
        """Return whether to find the semicore bands to exclude from their character."""
        return "semicore_shells" in self.inputs

    def run_semicore_character(self):
        """Compute the amn of the semicore projectors on the occupied bands, without the mmn.

        The semicore bands are occupied: the empty ones are excluded, which keeps the amn small.
        """
        base_inputs = self.prepare_pw2wannier90_inputs(character=True)["pw2wannier90"]
        parameters, _ = get_character_parameters(
            base_inputs["parameters"].get_dict(), self.inputs.semicore_shells.get_dict()
        )

        nscf_parameters = self.ctx.workchain_nscf.outputs.output_parameters.get_dict()
        win_parameters = self.ctx.calc_nnkp.inputs.parameters.get_dict()
        num_occupied = get_number_of_occupied_bands(
            nscf_parameters["number_of_electrons"], win_parameters.get("spinors", False)
        )
        nnkp_file = get_character_nnkp(
            self.ctx.calc_nnkp.outputs.nnkp_file,
            orm.Int(num_occupied),
            orm.Int(nscf_parameters["number_of_bands"]),
            metadata={"call_link_label": "semicore_nnkp"},
        )

        inputs = {
            "code": base_inputs["code"],
            "parameters": orm.Dict(parameters),
            "nnkp_file": nnkp_file,
            "parent_folder": base_inputs["parent_folder"],
            "metadata": deepcopy(dict(base_inputs["metadata"])),
        }
        for key in ("external_projectors_path", "external_projectors_list", "settings"):
            if key in base_inputs:
                inputs[key] = base_inputs[key]
        inputs["metadata"]["call_link_label"] = "pw2wannier90_semicore"
        options = dict(inputs["metadata"].get("options", {}))
        options.pop("parser_name", None)
        # Only the amn: a short job, which the scheduler can fit in sooner
        options["max_wallclock_seconds"] = min(
            options.get("max_wallclock_seconds", 3600), 3600
        )
        inputs["metadata"]["options"] = options

        running = self.submit(Pw2wannier90AmnCalculation, **inputs)
        self.report(
            f"launching {running.process_label}<{running.pk}> for the character of the "
            f"semicore bands, on the {num_occupied} occupied bands"
        )
        return ToContext(calc_semicore=running)

    def inspect_semicore_character(self):  # pylint: disable=inconsistent-return-statements
        """Select the semicore shells to exclude, and the inputs of the next steps accordingly."""
        calculation = self.ctx.calc_semicore
        if self._has_failed(calculation, "semicore character"):
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_SEMICORE

        results = select_semicore_exclusion(
            calculation.outputs.character,
            self.inputs.semicore_shells,
            self.ctx.calc_nnkp.inputs.parameters,
            self.ctx.calc_nnkp.outputs.nnkp_file,
            metadata={"call_link_label": "select_semicore_exclusion"},
        )
        self.ctx.semicore_selection = results["semicore_selection"]
        self.ctx.nnkp_file = results["nnkp_file"]
        self.ctx.win_parameters = self.prepare_win_inputs()["parameters"].store()

        selection = results["semicore_selection"].get_dict()
        for shell in selection["shells"]:
            bands = shell["bands"]
            state = "excluded" if shell["excluded"] else "kept as Wannier functions"
            consistent = "" if shell["same_at_all_kpoints"] else ", not the same bands at all k-points"
            self.report(
                f"semicore {shell['kind']} {shell['label']}: bands {bands[0]}-{bands[-1]}{consistent}, "
                f"weight >= {shell['min_weight_in']:.3f} against <= {shell['max_weight_out']:.3f} "
                f"elsewhere: {state}"
            )
        self.report(
            f"num_wann = {selection['num_wann']}, num_bands = {selection['num_bands']}, "
            f"{len(selection['exclude_bands'])} excluded bands"
        )

    def inspect_pw2wannier90(self):  # pylint: disable=inconsistent-return-statements
        """Verify that the `Pw2wannier90BaseWorkChain` successfully finished."""
        workchain = self.ctx.workchain_pw2wannier90
        if self._has_failed(workchain, "pw2wannier90"):
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_PW2WANNIER90

        # The folder with the IBZ files, for the localization and the reconstruction
        self.ctx.current_folder = workchain.outputs.remote_folder
        self.ctx.folder_ibz = workchain.outputs.remote_folder

    def should_select_projectors(self) -> bool:
        """Return whether to select the projectors to wannierize from the scores of their shells."""
        return "projector_shells" in self.inputs

    def run_projector_shells(self):
        """Score the shells of the projectors on the bands, with `wannier projector-shells`.

        It reads the files of pw2wannier90 and the win file of the nnkp step, whose `dis_froz_max`
        is the energy up to which the states count.
        """
        inputs = self.prepare_wannierjl_inputs(
            [["projector-shells", SEEDNAME, "--symmetric"]], "wannierjl_projector_shells"
        )
        # It reads two files and diagonalizes the overlaps: a short job, which the scheduler can fit in sooner
        options = inputs["metadata"]["options"]
        options["max_wallclock_seconds"] = min(
            options.get("max_wallclock_seconds", 1800), 1800
        )
        running = self._submit_wannierjl(inputs, "scores of the projector shells")
        return ToContext(calc_projector_shells=running)

    def inspect_projector_shells(self):  # pylint: disable=inconsistent-return-statements
        """Select the shells to wannierize from their scores, and the win parameters accordingly."""
        calculation = self.ctx.calc_projector_shells
        if self._has_failed(calculation, "projector shells"):
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_PROJECTOR_SHELLS

        scores = calculation.outputs.projector_shells
        excluded = self._get_excluded_projectors()
        threshold = self.inputs.projector_score_threshold
        try:
            # The same selection as the calcfunction below, to stop here if the shells do not match
            select_shells(
                scores.get_dict(),
                self.inputs.projector_shells.get_dict(),
                excluded,
                threshold.value,
            )
        except ValueError as exception:
            return self.exit_codes.ERROR_PROJECTOR_SHELLS_MISMATCH.format(
                message=str(exception)
            )
        self.ctx.projector_selection = select_projector_shells(
            scores,
            self.inputs.projector_shells,
            orm.List(excluded),
            threshold,
            metadata={"call_link_label": "select_projector_shells"},
        )

        selection = self.ctx.projector_selection.get_dict()
        for shell in selection["shells"]:
            if not shell["added"]:
                state = "base shell, kept"
            elif shell["kept"]:
                state = f"added shell, kept (score >= {threshold.value})"
            else:
                state = f"added shell, left out (score < {threshold.value})"
            self.report(
                f"projectors {shell['kind']} {shell['label']}: score {shell['score']:.3f} (band "
                f"{shell['band']} at k-point {shell['kpoint']}, {shell['energy']:.3f} eV): {state}"
            )

        previous = self._get_nnkp_win_inputs()["parameters"].get_dict()
        if selection["select_projections"] is None:
            self.report(
                f"all the {selection['num_projectors']} projectors are kept: num_wann = {previous['num_wann']}"
            )
            return
        # The windows again, for the smaller number of Wannier functions
        self.ctx.win_parameters = self.prepare_win_inputs()["parameters"].store()
        parameters = self.ctx.win_parameters.get_dict()
        self.report(
            f"num_wann = {parameters['num_wann']} of the {selection['num_projectors']} projectors, "
            f"select_projections = {parameters['select_projections']}, dis_froz_max = "
            f"{parameters.get('dis_froz_max', None)} ({previous.get('dis_froz_max', None)} with all of them)"
        )

    def should_run_wannierjl(self) -> bool:
        """Return whether to run the localization: once, then again as long as it is to be continued."""
        return not self.ctx.get("localization_finished", False)

    def run_wannierjl(self):
        """Localize the symmetry-adapted Wannier functions and build their tight-binding model.

        The localization starts from the projections, or continues a previous one from its last gauge.
        """
        restarts = self.ctx.get("localization_restarts", 0)
        continued = restarts > 0
        # The localizations of the scan of the thresholds, after the first one, have their own labels
        attempt = len(self.ctx.get("attempts", []))
        link_label = "wannierjl" if attempt == 0 else f"wannierjl_scan_{attempt}"
        if continued:
            link_label += f"_restart_{restarts}"
        inputs = self.prepare_wannierjl_inputs(
            self.get_localize_commands(continued), link_label, is_localization=True
        )
        description = "localization"

        if continued:
            previous = self.ctx.calc_wannierjl
            filename = self.ctx.restart_gauge
            inputs["initial_gauge"] = {
                "folder": self.get_folder_on_computer(
                    previous.outputs.remote_folder, inputs["code"]
                ),
                "filename": orm.Str(filename),
            }
            description = (
                f"localization, continued from the gauge `{filename}` of "
                f"{previous.process_label}<{previous.pk}> (restart {restarts})"
            )

        return ToContext(calc_wannierjl=self._submit_wannierjl(inputs, description))

    def inspect_wannierjl(self):  # pylint: disable=inconsistent-return-statements
        """Verify that the `WannierjlCalculation` for the localization successfully finished.

        A localization which stopped at its iteration limit, or which was interrupted after saving its
        gauge, is continued, unless it was already continued `max_localization_restarts` times.
        """
        calculation = self.ctx.calc_wannierjl
        if calculation.is_finished_ok:
            self.ctx.localization_finished = True
            self.ctx.current_folder = calculation.outputs.remote_folder
            return

        self._has_failed(calculation, "localization")
        gauge = get_restart_gauge(calculation)
        restarts = self.ctx.get("localization_restarts", 0)
        max_restarts = self.inputs.max_localization_restarts.value

        if gauge is None:
            self.report("the localization left no gauge to continue it from")
            return self._handle_failed_localization(calculation)
        if restarts >= max_restarts:
            self.report(
                f"the localization was already continued {restarts} times, the maximum "
                "(`max_localization_restarts`)"
            )
            return self._handle_failed_localization(calculation)

        self.ctx.localization_restarts = restarts + 1
        self.ctx.restart_gauge = gauge

    def _handle_failed_localization(self, calculation: orm.CalcJobNode):
        """Return the exit code for a localization which failed, or None if other thresholds are tried.

        With `optimize_disproj`, a localization which Wannier.jl refused or could not converge, e.g.
        with more frozen states than Wannier functions, counts as a failed attempt of its thresholds.
        Any other failure, e.g. a job which was interrupted, stops the workchain: it would repeat
        itself with the other thresholds.
        """
        exit_codes = WannierjlCalculation.exit_codes
        from_thresholds = (
            exit_codes.ERROR_COMMAND_FAILED.status,
            exit_codes.ERROR_LOCALIZATION_NOT_CONVERGED.status,
        )
        if (
            self.inputs.optimize_disproj.value
            and calculation.exit_status in from_thresholds
        ):
            self.ctx.localization_finished = True
            return None
        return self.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL

    def inspect_localization(self):
        """Record the localization which ended, with its thresholds and the distance of its bands."""
        calculation = self.ctx.calc_wannierjl
        parameters = self._get_nnkp_win_inputs()["parameters"]
        attempt = {
            "dis_proj_max": parameters.get_dict().get("dis_proj_max", None),
            "dis_proj_min": parameters.get_dict().get("dis_proj_min", None),
            "calculation": calculation.uuid,
            "win_parameters": parameters.uuid,
            "exit_status": calculation.exit_status,
            "bands_distance": None,
            "bands_distance_node": None,
        }
        if calculation.is_finished_ok and "reference_bands" in self.inputs:
            distance = self._get_bands_distance(calculation, parameters)
            if distance is not None:
                attempt["bands_distance"] = distance.value
                attempt["bands_distance_node"] = distance.uuid
        self.ctx.attempts = [*self.ctx.get("attempts", []), attempt]

    def should_scan_thresholds(self) -> bool:
        """Return whether to repeat the localization with the next pair of projectability thresholds."""
        if not self.inputs.optimize_disproj.value:
            return False

        threshold = self.inputs.optimize_bands_distance_threshold.value
        selection = select_attempt(self.ctx.attempts, threshold)
        if selection["reached_threshold"]:
            if len(self.ctx.attempts) > 1:
                self.report(
                    f"dis_proj_max = {selection['dis_proj_max']}, dis_proj_min = "
                    f"{selection['dis_proj_min']}: bands distance {selection['bands_distance']:.6f} eV, "
                    f"within {threshold} eV"
                )
            return False
        if selection["best"] is not None and selection["bands_distance"] is None:
            self.report(
                "the thresholds are not scanned: there is no bands distance to judge them with"
            )
            return False

        if not self._get_pending_thresholds():
            self.report("all the pairs of projectability thresholds were tried")
            return False
        return True

    def _get_pending_thresholds(self) -> ty.List[ty.Tuple[float, float]]:
        """Return the pairs (`dis_proj_max`, `dis_proj_min`) of the grid which were not tried yet."""
        return get_pending_thresholds(
            self.ctx.attempts,
            self.inputs.optimize_disprojmax_range.get_list(),
            self.inputs.optimize_disprojmin_range.get_list(),
        )

    def prepare_threshold_scan(self):
        """Set the win parameters of the next localization: those of the last one, with the next thresholds."""
        dis_proj_max, dis_proj_min = self._get_pending_thresholds()[0]
        parameters = self._get_nnkp_win_inputs()["parameters"].get_dict()
        parameters["dis_proj_max"] = dis_proj_max
        parameters["dis_proj_min"] = dis_proj_min
        self.ctx.win_parameters = orm.Dict(parameters).store()

        # A new localization, from the projections
        self.ctx.localization_finished = False
        self.ctx.localization_restarts = 0

        last = self.ctx.attempts[-1]
        if last["exit_status"] != 0:
            reason = f"the localization failed (exit status {last['exit_status']})"
        else:
            reason = f"bands distance {last['bands_distance']:.6f} eV"
        self.report(
            f"dis_proj_max = {last['dis_proj_max']}, dis_proj_min = {last['dis_proj_min']}: {reason}; "
            f"trying dis_proj_max = {dis_proj_max}, dis_proj_min = {dis_proj_min}"
        )

    def get_stash_folders(self) -> ty.Dict[str, ty.List[str]]:
        """Return the default folders of the stash, with the names of their files.

        `overlaps` has the large files of pw2wannier90, `model` the model with the small files which
        Wannier.jl needs, with the overlaps, to build it again. Only the files which this workchain
        writes are listed: the ispn with `write_spn`, the overlaps of the projectors (iaovl) with
        `projector_shells`, since the projections are then raw, and the text files of the model
        instead of the HDF5 one if only they are written.
        """
        overlaps = [f"{SEEDNAME}.immn", f"{SEEDNAME}.iamn"]
        parameters = self.inputs["pw2wannier90"]["pw2wannier90"]["parameters"]
        if get_namelist(parameters.get_dict(), "inputpp").get("write_spn", False):
            overlaps.insert(1, f"{SEEDNAME}.ispn")
        if self.should_select_projectors():
            overlaps.append(f"{SEEDNAME}.iaovl")

        has_h5 = (
            self.inputs.tb_format.value == "h5"
            or "code" in self.inputs["wannierjl"].get("tb2h5", {})
        )
        if has_h5:
            model = [f"{OUT_PREFIX}_tb.h5"]
        else:
            model = [f"{OUT_PREFIX}_tb.dat", f"{OUT_PREFIX}_wsvec.dat"]
        model += [f"{OUT_PREFIX}_u_ibz.mat"]
        model += [f"{SEEDNAME}.{suffix}" for suffix in ("ieig", "isym", "nnkp", "win", "orb")]
        return {"overlaps": overlaps, "model": model}

    def _select_localization(self) -> ty.Tuple[dict, ty.Optional[dict]]:
        """Return the selection among the localizations, and the one to keep: None if all of them failed.

        The localization to keep is the only one, or the best of the scan of the thresholds.
        """
        threshold = self.inputs.optimize_bands_distance_threshold.value
        selection = select_attempt(self.ctx.attempts, threshold)
        if selection["best"] is None:
            return selection, None
        return selection, self.ctx.attempts[selection["best"]]

    def should_run_stash(self) -> bool:
        """Return whether to stash the files of the localization which is kept: with the `stash` inputs."""
        if "code" not in self.inputs.get("stash", {}):
            return False
        return self._select_localization()[1] is not None

    def run_stash(self):
        """Gather the files of the localization which is kept in the folders of the stash, compressed.

        The folders are stashed at the end of the `WannierjlStashCalculation`, as its `remote_stash`.
        """
        best = self._select_localization()[1]
        calculation = orm.load_node(best["calculation"])

        inputs = AttributeDict(
            self.exposed_inputs(WannierjlStashCalculation, namespace="stash")
        )
        inputs["source_folder"] = self.get_folder_on_computer(
            calculation.outputs.remote_folder, inputs["code"]
        )
        if "folders" not in inputs:
            inputs["folders"] = orm.Dict(self.get_stash_folders())

        inputs["metadata"] = deepcopy(dict(inputs["metadata"]))
        inputs["metadata"]["call_link_label"] = "stash"
        options = inputs["metadata"]["options"]
        options["stash"] = {
            "target_base": options["stash"]["target_base"],
            "source_list": list(inputs["folders"].get_dict()),
            "stash_mode": StashMode.COPY.value,
        }

        running = self.submit(WannierjlStashCalculation, **inputs)
        self.report(
            f"launching {running.process_label}<{running.pk}> to stash the files of "
            f"{calculation.process_label}<{calculation.pk}> in {options['stash']['target_base']}"
        )
        return ToContext(calc_stash=running)

    def inspect_stash(self):
        """Report a `WannierjlStashCalculation` which failed: `results` returns its exit code at the end.

        The workchain goes on, since its results do not depend on the stash.
        """
        self._has_failed(self.ctx.calc_stash, "stash")

    def on_terminated(self):
        """Clean the working directories of the jobs, with `clean_workdir`, only if the workchain ended well.

        The folders of a workchain which failed, including one whose files could not be stashed
        (`stash` inputs), or which was killed, are kept: to find the cause, and to restart from them.
        """
        if self.inputs.clean_workdir and self.node.exit_status != 0:
            # Not the cleaning of the `Wannier90WorkChain`
            super(Wannier90WorkChain, self).on_terminated()
            self.report(
                "remote folders are kept: the workchain did not end with exit status 0"
            )
            return
        super().on_terminated()

    def results(self):  # pylint: disable=inconsistent-return-statements,too-many-branches
        """Attach the desired output nodes directly as outputs of the workchain."""
        exposed = [
            ("workchain_scf", PwBaseWorkChain, "scf"),
            ("workchain_nscf", PwBaseWorkChain, "nscf"),
            ("workchain_pw2wannier90", Pw2wannier90BaseWorkChain, "pw2wannier90"),
            ("calc_nnkp", WannierjlCalculation, "wannierjl_nnkp"),
            (
                "calc_projector_shells",
                WannierjlCalculation,
                "wannierjl_projector_shells",
            ),
            ("calc_wannierjl", WannierjlCalculation, "wannierjl"),
        ]
        stash_failed = "calc_stash" in self.ctx and not self.ctx.calc_stash.is_finished_ok
        if "calc_stash" in self.ctx and not stash_failed:
            exposed.append(("calc_stash", WannierjlStashCalculation, "stash"))

        # The localization to keep: the only one, or the best of the scan of the thresholds
        threshold = self.inputs.optimize_bands_distance_threshold
        selection, best = self._select_localization()
        if best is None:
            self.report("all the localizations failed")
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL
        calculation = orm.load_node(best["calculation"])
        self.ctx.calc_wannierjl = calculation
        self.ctx.current_folder = calculation.outputs.remote_folder
        if len(self.ctx.attempts) > 1:
            self.ctx.win_parameters = orm.load_node(best["win_parameters"])
            if selection["bands_distance"] is None:
                result = "no bands distance"
            else:
                result = f"bands distance {selection['bands_distance']:.6f} eV"
            self.report(
                f"keeping {calculation.process_label}<{calculation.pk}>, dis_proj_max = "
                f"{best['dis_proj_max']}, dis_proj_min = {best['dis_proj_min']}: {result}, the "
                f"smallest of {len(self.ctx.attempts)} localizations"
            )

        for key, process_class, namespace in exposed:
            if key in self.ctx:
                outputs = self.exposed_outputs(
                    self.ctx[key], process_class, namespace=namespace
                )
                self.out_many(outputs)

        if "semicore_selection" in self.ctx:
            self.out("semicore_selection", self.ctx.semicore_selection)
        if "projector_selection" in self.ctx:
            self.out("projector_selection", self.ctx.projector_selection)

        outputs = self.ctx.calc_wannierjl.outputs
        if "interpolated_bands" not in outputs:
            return self.exit_codes.ERROR_NO_INTERPOLATED_BANDS
        self.out("band_structure", outputs.interpolated_bands)

        if best["bands_distance_node"] is not None:
            self.out("bands_distance", orm.load_node(best["bands_distance_node"]))
        if self.inputs.optimize_disproj.value:
            scan = select_threshold_attempt(
                orm.List(self.ctx.attempts),
                threshold,
                metadata={"call_link_label": "select_threshold_attempt"},
            )
            self.out("threshold_scan", scan)

        if stash_failed:
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_STASH

        self.report(f"{self.get_name()} successfully completed")

    def _get_bands_distance(
        self, calculation: orm.CalcJobNode, win_parameters: orm.Dict
    ) -> ty.Optional[orm.Float]:
        """Return the distance of the bands of a localization from the `reference_bands`.

        None if the localization has no interpolated bands, or not on the k-points of the reference.
        """
        if "interpolated_bands" not in calculation.outputs:
            return None
        bands = calculation.outputs.interpolated_bands
        reference_bands = self.inputs.reference_bands
        num_kpoints = bands.get_bands().shape[0]
        num_kpoints_reference = reference_bands.get_bands().shape[0]

        if num_kpoints != num_kpoints_reference:
            self.report(
                "cannot compute the bands distance: the interpolated bands have "
                f"{num_kpoints} k-points, the `reference_bands` {num_kpoints_reference}"
            )
            return None

        distance = get_bands_distance(reference_bands, bands, win_parameters)
        reference_energy, has_gap = get_distance_reference_energy(
            reference_bands.get_bands(), win_parameters["fermi_energy"]
        )
        origin = "bottom of the conduction bands" if has_gap else "Fermi energy"
        self.report(
            f"bands distance: {distance.value:.6f} eV, for the states up to 2 eV above the {origin} "
            f"({reference_energy:.4f} eV)"
        )
        return distance

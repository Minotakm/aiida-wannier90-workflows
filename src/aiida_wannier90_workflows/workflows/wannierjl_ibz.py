"""Workchain for symmetry-adapted Wannier functions from the irreducible Brillouin zone, with Wannier.jl."""

# pylint: disable=protected-access
from copy import deepcopy
import pathlib
import typing as ty
import warnings

from aiida import orm
from aiida.common import AttributeDict
from aiida.engine import ProcessBuilder, ToContext, if_
from aiida.orm.nodes.data.base import to_aiida_type

from aiida_quantumespresso.common.types import SpinType
from aiida_quantumespresso.utils.mapping import prepare_process_inputs
from aiida_quantumespresso.workflows.pw.base import PwBaseWorkChain

from aiida_wannier90_workflows.calculations.wannierjl import WannierjlCalculation
from aiida_wannier90_workflows.common.types import (
    WannierFrozenType,
    WannierProjectionType,
)
from aiida_wannier90_workflows.utils.workflows.pw import get_fermi_energy, get_namelist
from aiida_wannier90_workflows.utils.workflows.wannierjl import (
    get_bands_distance,
    get_computers,
    get_remote_from_stash,
    get_remote_on_computer,
    get_spin_type,
    match_reference_calculation,
    update_energy_windows,
)

from .bands import Wannier90BandsWorkChain
from .base.pw2wannier90 import Pw2wannier90BaseWorkChain

__all__ = (
    "validate_inputs",
    "WannierjlIbzWorkChain",
    "get_namelist",
    "match_reference_calculation",
    "update_energy_windows",
    "get_bands_distance",
    "get_remote_on_computer",
    "get_remote_from_stash",
    "get_computers",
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

    if "nscf" in inputs:
        win_parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
        return validate_nscf(inputs["nscf"], win_parameters.get("mp_grid", None))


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
) -> None:
    """Give the scf and the nscf of the builder the magnetization of the reference `calculation`."""
    reference_parameters = calculation.inputs.parameters.get_dict()
    differences = []

    for namespace in ("scf", "nscf"):
        if namespace not in builder or "pw" not in builder[namespace]:
            continue
        parameters, differences = match_reference_calculation(
            builder[namespace]["pw"]["parameters"].get_dict(), reference_parameters
        )
        builder[namespace]["pw"]["parameters"] = orm.Dict(parameters)

    if differences:
        warnings.warn(
            "The inputs differ from those of the calculation of the reference bands "
            f"{calculation.process_label}<{calculation.pk}>: {'; '.join(differences)}."
        )


class WannierjlIbzWorkChain(Wannier90BandsWorkChain):
    """Workchain for symmetry-adapted Wannier functions (SAWF) from the irreducible Brillouin zone (IBZ).

    The DFT runs only on the irreducible k-points, and Wannier.jl builds from them Wannier functions
    which transform under the crystal symmetries as the pseudo-atomic orbitals they start from:

        scf -> nscf on the IBZ -> `wannier nnkp` -> pw2wannier90 with `irr_bz`
            -> `wannier localize --symmetric`, `spread`, `tb`, `band-structure`

    The `wannier90` input namespace holds the parameters of the win file, which all the steps
    share: wannier90 itself is not run.

    The scf can start from the charge density of a previous calculation, e.g. a stashed one, in
    `scf.pw.parent_folder`, with `startingpot = 'file'` in its parameters: it then converges in a few
    iterations. The scf is skipped if the `scf` namespace is not specified: the nscf then starts from
    the charge density in `nscf.pw.parent_folder`.

    The steps can be on different computers which share a filesystem, e.g. the nscf on GPU nodes and
    the rest on CPU nodes, see the `shared_filesystem` input.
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
            "reference_bands",
            valid_type=orm.BandsData,
            required=False,
            help=(
                "DFT bands on the k-points of `bands_kpoints`, to compute the distance of the "
                "interpolated bands from them."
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
            if_(cls.should_run_nscf)(
                cls.run_nscf,
                cls.inspect_nscf,
            ),
            cls.run_nnkp,
            cls.inspect_nnkp,
            cls.run_pw2wannier90,
            cls.inspect_pw2wannier90,
            cls.run_wannierjl,
            cls.inspect_wannierjl,
            cls.results,
        )

        for namespace in ("wannierjl_nnkp", "wannierjl"):
            spec.expose_outputs(
                WannierjlCalculation,
                namespace=namespace,
                namespace_options={"required": False},
            )
        spec.output(
            "bands_distance",
            valid_type=orm.Float,
            required=False,
            help=(
                "Average distance (eV) of the SAWF-interpolated bands from the `reference_bands`, "
                "for the states up to Fermi energy + 2 eV."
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
            that calculation instead of the one of the protocol, so that the
            Wannier functions describe the same electronic structure.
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
                set_reference_calculation(builder, creator)
                summary["ReferenceCalculation"] = (
                    f"{creator.process_label}<{creator.pk}>"
                )

        summary["IrreducibleBrillouinZone"] = True
        summary["RunScf"] = "scf" in builder
        summary["ScfFromChargeDensity"] = parent_folder is not None and restart_scf
        summary["SharedFilesystem"] = shared_filesystem

        if print_summary:
            cls.print_summary(summary)

        return builder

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

        parameters = update_energy_windows(
            parameters,
            bands=base_inputs.get("bands", None),
            shift_energy_windows=bool(base_inputs["shift_energy_windows"]),
        )

        win_inputs = {key: inputs[key] for key in _WIN_INPUT_KEYS if key in inputs}
        win_inputs["parameters"] = orm.Dict(parameters)
        return AttributeDict(win_inputs)

    def _get_nnkp_win_inputs(self) -> dict:
        """Return the nodes which defined the win file of the nnkp step, for all the steps to share them."""
        nnkp_inputs = self.ctx.calc_nnkp.inputs
        return {key: nnkp_inputs[key] for key in _WIN_INPUT_KEYS if key in nnkp_inputs}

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
        if not is_localization or "code" not in inputs.get("tb2h5", {}):
            inputs.pop("tb2h5", None)

        if "calc_nnkp" not in self.ctx:
            # The nnkp step itself
            inputs.update(self.prepare_win_inputs())
            return inputs

        inputs.update(self._get_nnkp_win_inputs())
        inputs["nnkp_file"] = self.ctx.calc_nnkp.outputs.nnkp_file
        if "folder_ibz" in self.ctx:
            inputs["remote_input_folder"] = self.get_folder_on_computer(
                self.ctx.folder_ibz, inputs["code"]
            )
        return inputs

    def get_localize_commands(self) -> ty.List[ty.List[str]]:
        """Return the `wannier` subcommands of the localization step."""
        gauge = f"{OUT_PREFIX}_u_ibz.mat"

        if "max_iter" in self.inputs:
            max_iter = self.inputs.max_iter.value
        else:
            max_iter = self.ctx.calc_nnkp.inputs.parameters.get_dict().get("num_iter")

        localize = ["localize", SEEDNAME, "--symmetric"]
        if max_iter:
            localize += ["--max-iter", str(max_iter)]

        return [
            localize,
            ["spread", SEEDNAME, gauge, "--symmetric"],
            ["tb", SEEDNAME, gauge, "--symmetric"],
            ["band-structure", OUT_PREFIX, "--win-file", f"{SEEDNAME}.win"],
        ]

    def prepare_pw2wannier90_inputs(self):
        """Override the parent method: the nnkp file is that of the `wannier nnkp` step."""
        base_inputs = AttributeDict(
            self.exposed_inputs(Pw2wannier90BaseWorkChain, namespace="pw2wannier90")
        )
        inputs = base_inputs["pw2wannier90"]
        inputs["parent_folder"] = self.get_folder_on_computer(
            self.ctx.current_folder, inputs["code"]
        )
        inputs["nnkp_file"] = self.ctx.calc_nnkp.outputs.nnkp_file
        return base_inputs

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

    def run_nscf(self):
        """Run the `PwBaseWorkChain` in nscf mode, from the folder of the scf or of the inputs."""
        self.ctx.current_folder = self.get_folder_on_computer(
            self.ctx.current_folder, self.inputs["nscf"]["pw"]["code"]
        )
        return super().run_nscf()

    def run_nnkp(self):
        """Write the nnkp file with `wannier nnkp`, instead of the postproc run of wannier90."""
        inputs = self.prepare_wannierjl_inputs([["nnkp", SEEDNAME]], "wannierjl_nnkp")
        return ToContext(calc_nnkp=self._submit_wannierjl(inputs, "nnkp"))

    def inspect_nnkp(self):  # pylint: disable=inconsistent-return-statements
        """Verify that the `WannierjlCalculation` for the nnkp successfully finished."""
        if self._has_failed(self.ctx.calc_nnkp, "nnkp"):
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_NNKP

    def inspect_pw2wannier90(self):  # pylint: disable=inconsistent-return-statements
        """Verify that the `Pw2wannier90BaseWorkChain` successfully finished."""
        workchain = self.ctx.workchain_pw2wannier90
        if self._has_failed(workchain, "pw2wannier90"):
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_PW2WANNIER90

        # The folder with the IBZ files, for the localization and the reconstruction
        self.ctx.current_folder = workchain.outputs.remote_folder
        self.ctx.folder_ibz = workchain.outputs.remote_folder

    def run_wannierjl(self):
        """Localize the symmetry-adapted Wannier functions and build their tight-binding model."""
        inputs = self.prepare_wannierjl_inputs(
            self.get_localize_commands(), "wannierjl", is_localization=True
        )
        return ToContext(calc_wannierjl=self._submit_wannierjl(inputs, "localization"))

    def inspect_wannierjl(self):  # pylint: disable=inconsistent-return-statements
        """Verify that the `WannierjlCalculation` for the localization successfully finished."""
        calculation = self.ctx.calc_wannierjl
        if self._has_failed(calculation, "localization"):
            return self.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL

        self.ctx.current_folder = calculation.outputs.remote_folder

    def results(self):  # pylint: disable=inconsistent-return-statements
        """Attach the desired output nodes directly as outputs of the workchain."""
        exposed = (
            ("workchain_scf", PwBaseWorkChain, "scf"),
            ("workchain_nscf", PwBaseWorkChain, "nscf"),
            ("workchain_pw2wannier90", Pw2wannier90BaseWorkChain, "pw2wannier90"),
            ("calc_nnkp", WannierjlCalculation, "wannierjl_nnkp"),
            ("calc_wannierjl", WannierjlCalculation, "wannierjl"),
        )
        for key, process_class, namespace in exposed:
            if key in self.ctx:
                outputs = self.exposed_outputs(
                    self.ctx[key], process_class, namespace=namespace
                )
                self.out_many(outputs)

        outputs = self.ctx.calc_wannierjl.outputs
        if "interpolated_bands" not in outputs:
            return self.exit_codes.ERROR_NO_INTERPOLATED_BANDS
        self.out("band_structure", outputs.interpolated_bands)

        if "reference_bands" in self.inputs:
            self._output_bands_distance(outputs.interpolated_bands)

        self.report(f"{self.get_name()} successfully completed")

    def _output_bands_distance(self, bands: orm.BandsData) -> None:
        """Output the distance of the `bands` from the `reference_bands`, if they are on the same k-points."""
        reference_bands = self.inputs.reference_bands
        num_kpoints = bands.get_bands().shape[0]
        num_kpoints_reference = reference_bands.get_bands().shape[0]

        if num_kpoints != num_kpoints_reference:
            self.report(
                "cannot compute the bands distance: the interpolated bands have "
                f"{num_kpoints} k-points, the `reference_bands` {num_kpoints_reference}"
            )
            return

        win_parameters = self.ctx.calc_nnkp.inputs.parameters
        distance = get_bands_distance(reference_bands, bands, win_parameters)
        self.out("bands_distance", distance)
        self.report(f"bands distance: {distance.value:.6f} eV")

"""`CalcJob` for the `wannier` command line of Wannier.jl."""

import pathlib
import typing as ty

from aiida import orm
from aiida.common import datastructures
from aiida.common import exceptions as exc
from aiida.engine import CalcJob

from aiida_wannier90.calculations import Wannier90Calculation
from aiida_wannier90.io import write_win

__all__ = ("WannierjlCalculation", "validate_commands")


def validate_commands(  # pylint: disable=inconsistent-return-statements
    value: orm.List, _
) -> ty.Optional[str]:
    """Validate the `commands` input: a list of commands, each a list of strings, each subcommand once."""
    commands = value.get_list()
    if not commands:
        return "`commands` must contain at least one command."

    for command in commands:
        is_list = isinstance(command, (list, tuple)) and len(command) > 0
        if not is_list or not all(isinstance(_, str) and _ for _ in command):
            return f"each command must be a non-empty list of non-empty strings, got {command!r}"
        # The subcommand names the stdout and stderr files of the command
        if not command[0].replace("-", "").replace("_", "").isalnum():
            return f"invalid subcommand name `{command[0]}`"

    subcommands = [command[0] for command in commands]
    if len(set(subcommands)) != len(subcommands):
        return f"each subcommand can only be run once, got {subcommands}"


class WannierjlCalculation(CalcJob):
    """Run a sequence of subcommands of the `wannier` command line of Wannier.jl in one job.

    The `code` is the `wannier` executable (the Julia app installed from Wannier.jl). Each entry of the
    `commands` input is one invocation, e.g. ``['localize', 'aiida', '--symmetric']``. They are run one
    after another in the same working directory, as a shell script would, with the stdout and stderr
    of a command in ``<subcommand>.out`` and ``<subcommand>.err``.

    The win file is written from the same inputs as the `Wannier90Calculation`, with the seedname
    `aiida`, so that the two calculations can share their inputs. The other input files are symlinked
    from the `remote_input_folder`.

    A localization can start from the gauge of a previous one, e.g. one which stopped at its iteration
    limit, or which was interrupted by the time limit of its job and saved its gauge on the way
    (`wannier localize --checkpoint-interval`): the `initial_gauge` file is symlinked as
    `initial_gauge.mat`, to pass to `wannier localize --initial-gauge`.
    """

    _SEEDNAME = "aiida"
    # Default `out_prefix` of the `localize`, `tb` and `band-structure` subcommands
    _DEFAULT_OUT_PREFIX = "wjl"
    _TB2H5_SCRIPT = "tb2h5.jl"
    # Name, in the working directory, of the gauge file of the `initial_gauge` input
    _INITIAL_GAUGE = "initial_gauge.mat"

    # Files of the `remote_input_folder` to symlink, if present: those of a pw2wannier90 run on the
    # full mesh, or on the irreducible Brillouin zone (with `irr_bz`).
    _INPUT_FILE_SUFFIXES = (
        ".amn",
        ".mmn",
        ".eig",
        ".spn",
        ".iamn",
        ".immn",
        ".ieig",
        ".ispn",
        ".isym",
        ".orb",
        # overlaps of the atomic projectors (pw2wannier90 `atom_proj_write_ovl`): with them the amn is
        # raw, and Wannier.jl orthonormalizes the projections it selects
        ".aovl",
        ".iaovl",
    )
    # Small text files which are always retrieved, if present
    _RETRIEVE_PATTERNS = (
        "*_band.dat",
        "*_band.kpt",
        "*_band.labelinfo.dat",
        # the scores of the shells of the atomic projectors (`projector-shells` subcommand)
        "*_shells.toml",
    )
    _SETTINGS_KEYS = ("additional_retrieve_list",)

    @classmethod
    def define(cls, spec):
        """Define the process spec."""
        super().define(spec)

        spec.input(
            "commands",
            valid_type=orm.List,
            validator=validate_commands,
            help=(
                "The `wannier` subcommands to run one after another, each as the list of its command "
                "line arguments, e.g. `[['localize', 'aiida', '--symmetric'], ['spread', 'aiida', "
                "'wjl_u_ibz.mat']]`. The seedname of the input files is `aiida`."
            ),
        )
        spec.input(
            "structure", valid_type=orm.StructureData, help="Input crystal structure."
        )
        spec.input(
            "parameters",
            valid_type=orm.Dict,
            help="Parameters of the win file, as for the `Wannier90Calculation`.",
        )
        spec.input(
            "kpoints",
            valid_type=orm.KpointsData,
            help="The (full) k-point mesh of the win file, as for the `Wannier90Calculation`.",
        )
        spec.input(
            "kpoint_path",
            valid_type=orm.Dict,
            required=False,
            help="The k-point path for bands interpolation, as for the `Wannier90Calculation`.",
        )
        spec.input(
            "bands_kpoints",
            valid_type=orm.KpointsData,
            required=False,
            help="Explicit k-points along a path for bands interpolation, as for the `Wannier90Calculation`.",
        )
        spec.input(
            "projections",
            valid_type=(orm.OrbitalData, orm.Dict, orm.List),
            required=False,
            help="Starting projections, as for the `Wannier90Calculation`.",
        )
        spec.input(
            "nnkp_file",
            valid_type=orm.SinglefileData,
            required=False,
            help="The `.nnkp` file, e.g. written by a previous run of the `nnkp` subcommand.",
        )
        spec.input(
            "remote_input_folder",
            valid_type=orm.RemoteData,
            required=False,
            help=(
                "Remote folder with the input files, e.g. of a `Pw2wannier90Calculation` (`.amn`, `.mmn`, "
                "`.eig`, or `.iamn`, `.immn`, `.ieig`, `.ispn`, `.isym`, `.orb` when run with `irr_bz`)."
            ),
        )
        spec.input(
            "settings",
            valid_type=orm.Dict,
            required=False,
            help=(
                "Additional settings: `additional_retrieve_list`, the files to retrieve on top of the "
                "logs and of the band structure files."
            ),
        )
        spec.input_namespace(
            "initial_gauge",
            required=False,
            populate_defaults=False,
            help=(
                "A gauge file of a previous `WannierjlCalculation` to start the localization from: it is "
                "symlinked in the working directory as `initial_gauge.mat`, for the `--initial-gauge` "
                "option of the `localize` subcommand."
            ),
        )
        spec.input(
            "initial_gauge.folder",
            valid_type=orm.RemoteData,
            required=False,
            help="The remote folder of the previous calculation.",
        )
        spec.input(
            "initial_gauge.filename",
            valid_type=orm.Str,
            required=False,
            help=(
                "The name of the gauge file in the `folder`, e.g. `wjl_u_ibz.mat`, or "
                "`wjl_checkpoint_u_ibz.mat` for the gauge saved by an interrupted localization."
            ),
        )
        spec.input_namespace(
            "tb2h5",
            required=False,
            populate_defaults=False,
            help=(
                "If the `code` is specified, convert the tight-binding model `wjl_tb.dat` to the "
                "(much smaller) lossless HDF5 file `wjl_tb.h5` after the `commands`."
            ),
        )
        spec.input(
            "tb2h5.code",
            valid_type=orm.AbstractCode,
            required=False,
            help="The `julia` executable.",
        )
        spec.input(
            "tb2h5.project",
            valid_type=orm.Str,
            required=False,
            help=(
                "Absolute path, on the computer of the code, of a Julia project in which the `Wannier` and "
                "`HDF5` packages are installed. Passed as `julia --project=<project>`."
            ),
        )
        spec.inputs.validator = cls.validate_inputs

        options = spec.inputs["metadata"]["options"]
        options["parser_name"].default = "wannier90_workflows.wannierjl"
        # The `wannier` command is threaded (`JULIA_NUM_THREADS`).
        options["withmpi"].default = False
        options["resources"].default = {
            "num_machines": 1,
            "num_mpiprocs_per_machine": 1,
        }

        spec.output(
            "output_parameters",
            valid_type=orm.Dict,
            help="Parsed results: spreads and centers of the Wannier functions, convergence, ...",
        )
        spec.output(
            "interpolated_bands",
            valid_type=orm.BandsData,
            required=False,
            help=(
                "The interpolated band structure, if the `band-structure` subcommand, or `tb` with "
                "`--win-file`, was run."
            ),
        )
        spec.output(
            "nnkp_file",
            valid_type=orm.SinglefileData,
            required=False,
            help="The `.nnkp` file, if the `nnkp` subcommand was run.",
        )
        spec.output(
            "projector_shells",
            valid_type=orm.Dict,
            required=False,
            help=(
                "The shells of the atomic projectors with their scores on the bands, if the "
                "`projector-shells` subcommand was run: the content of `wjl_shells.toml`."
            ),
        )
        spec.default_output_node = "output_parameters"

        spec.exit_code(
            200,
            "ERROR_NO_RETRIEVED_FOLDER",
            message="The retrieved folder data node could not be accessed.",
            invalidates_cache=True,
        )
        spec.exit_code(
            210,
            "ERROR_OUTPUT_STDOUT_MISSING",
            message="The stdout of the subcommand `{command}` was not retrieved.",
            invalidates_cache=True,
        )
        spec.exit_code(
            300,
            "ERROR_COMMAND_FAILED",
            message="The subcommand `{command}` failed: {message}",
        )
        spec.exit_code(
            310,
            "ERROR_OUTPUT_FILE_MISSING",
            message="The subcommand `{command}` did not write the expected file `{filename}`.",
        )
        spec.exit_code(
            320,
            "ERROR_OUTPUT_PARSING",
            message="Failed to parse the output of the subcommand `{command}`: {message}",
        )
        spec.exit_code(
            400,
            "ERROR_LOCALIZATION_NOT_CONVERGED",
            message="The localization stopped before reaching convergence: {reason}.",
        )
        spec.exit_code(
            410,
            "ERROR_LOCALIZATION_INTERRUPTED",
            message=(
                "The localization was interrupted before its end, e.g. by the time limit of the job: "
                "{checkpoint}."
            ),
        )

    @classmethod
    def validate_inputs(  # pylint: disable=inconsistent-return-statements
        cls, inputs, _
    ) -> ty.Optional[str]:
        """Validate the entire input namespace."""
        if "kpoint_path" in inputs and "bands_kpoints" in inputs:
            return "Cannot specify both `kpoint_path` and `bands_kpoints`."
        if "bands_kpoints" in inputs and inputs["bands_kpoints"].labels is None:
            return "`bands_kpoints` must contain `labels`."

        tb2h5 = inputs.get("tb2h5", {})
        if "code" in tb2h5:
            if "project" not in tb2h5:
                return "`tb2h5.project` is required when `tb2h5.code` is specified."
            # The two codes run in the same job
            computer = getattr(inputs.get("code", None), "computer", None)
            computer_tb2h5 = getattr(tb2h5["code"], "computer", None)
            if None not in (computer, computer_tb2h5):
                if computer.uuid != computer_tb2h5.uuid:
                    return "`tb2h5.code` must be on the same computer as `code`."

        initial_gauge = inputs.get("initial_gauge", {})
        if ("folder" in initial_gauge) != ("filename" in initial_gauge):
            return "`initial_gauge.folder` and `initial_gauge.filename` must be specified together."
        if "filename" in initial_gauge:
            filename = initial_gauge["filename"].value
            if not filename or pathlib.PurePosixPath(filename).name != filename:
                return f"`initial_gauge.filename` must be the name of a file of the folder, got `{filename}`."

        if "settings" in inputs:
            for key in inputs["settings"].get_dict():
                if key not in cls._SETTINGS_KEYS:
                    return f"Invalid settings: `{key}`, valid keys are: {cls._SETTINGS_KEYS}"

    @staticmethod
    def get_log_names(subcommand: str) -> ty.Tuple[str, str]:
        """Return the names of the stdout and stderr files of a subcommand."""
        return f"{subcommand}.out", f"{subcommand}.err"

    def write_win(self, folder) -> None:
        """Write the win file in the sandbox `folder`."""
        parameters = self.inputs.parameters.get_dict()
        # pylint: disable=protected-access
        blocked_keys = set(Wannier90Calculation._BLOCKED_PARAMETER_KEYS) & set(
            parameters
        )
        if blocked_keys:
            raise exc.InputValidationError(
                f"The following blocked keys were found in the parameters: {sorted(blocked_keys)}"
            )

        write_win(
            filename=folder.get_abs_path(f"{self._SEEDNAME}.win"),
            parameters=parameters,
            structure=self.inputs.structure,
            kpoints=self.inputs.kpoints,
            kpoint_path=self.inputs.get("kpoint_path", None),
            bands_kpoints=self.inputs.get("bands_kpoints", None),
            projections=self.inputs.get("projections", None),
        )

    def get_code_info(
        self, code: orm.AbstractCode, arguments: ty.List[str], name: str
    ) -> datastructures.CodeInfo:
        """Return the `CodeInfo` to run the `code` with the `arguments`, with the logs named `name`."""
        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = code.uuid
        codeinfo.cmdline_params = list(arguments)
        codeinfo.stdout_name, codeinfo.stderr_name = self.get_log_names(name)
        return codeinfo

    def prepare_for_submission(self, folder):
        """Write the win file and prepare the commands to run.

        :param folder: a sandbox folder to temporarily write files on disk.
        :return: :class:`~aiida.common.datastructures.CalcInfo` instance.
        """
        self.write_win(folder)

        calcinfo = datastructures.CalcInfo()
        calcinfo.uuid = self.uuid
        calcinfo.codes_run_mode = datastructures.CodeRunMode.SERIAL
        calcinfo.local_copy_list = []
        calcinfo.remote_copy_list = []
        calcinfo.remote_symlink_list = []
        calcinfo.retrieve_temporary_list = []

        if "nnkp_file" in self.inputs:
            nnkp_file = self.inputs.nnkp_file
            calcinfo.local_copy_list.append(
                (nnkp_file.uuid, nnkp_file.filename, f"{self._SEEDNAME}.nnkp")
            )

        if "remote_input_folder" in self.inputs:
            remote = self.inputs.remote_input_folder
            for suffix in self._INPUT_FILE_SUFFIXES:
                source = f"{remote.get_remote_path()}/*{suffix}"
                calcinfo.remote_symlink_list.append((remote.computer.uuid, source, "."))

        initial_gauge = self.inputs.get("initial_gauge", {})
        if "folder" in initial_gauge:
            remote = initial_gauge["folder"]
            source = f"{remote.get_remote_path()}/{initial_gauge['filename'].value}"
            calcinfo.remote_symlink_list.append(
                (remote.computer.uuid, source, self._INITIAL_GAUGE)
            )

        commands = self.inputs.commands.get_list()
        calcinfo.codes_info = [
            self.get_code_info(self.inputs.code, command, command[0])
            for command in commands
        ]

        tb2h5 = self.inputs.get("tb2h5", {})
        if "code" in tb2h5:
            script = pathlib.Path(__file__).parent / self._TB2H5_SCRIPT
            with folder.open(self._TB2H5_SCRIPT, "w", encoding="utf-8") as handle:
                handle.write(script.read_text(encoding="utf-8"))
            arguments = [
                f"--project={tb2h5['project'].value}",
                self._TB2H5_SCRIPT,
                self._DEFAULT_OUT_PREFIX,
            ]
            calcinfo.codes_info.append(
                self.get_code_info(tb2h5["code"], arguments, "tb2h5")
            )

        calcinfo.retrieve_list = []
        for codeinfo in calcinfo.codes_info:
            calcinfo.retrieve_list += [codeinfo.stdout_name, codeinfo.stderr_name]
        calcinfo.retrieve_list += self._RETRIEVE_PATTERNS
        if "settings" in self.inputs:
            settings = self.inputs.settings.get_dict()
            calcinfo.retrieve_list += settings.get("additional_retrieve_list", [])

        if any(command[0] == "nnkp" for command in commands):
            # The parser stores it as a `SinglefileData`
            calcinfo.retrieve_temporary_list.append(f"{self._SEEDNAME}.nnkp")

        return calcinfo

"""Parser for the `WannierjlCalculation`."""

import pathlib
import re
import typing as ty

from aiida import orm
from aiida.engine import ExitCode
from aiida.parsers import Parser

from aiida_wannier90_workflows.calculations.wannierjl import WannierjlCalculation

__all__ = ("WannierjlParser", "parse_spreads", "parse_localize", "get_error_message")

SEEDNAME = WannierjlCalculation._SEEDNAME  # pylint: disable=protected-access
OUT_PREFIX = (
    WannierjlCalculation._DEFAULT_OUT_PREFIX
)  # pylint: disable=protected-access

_NUMBER = r"([-+0-9.eE]+)"
# `   12  1.88971723  1.09102875  2.85990681   1.03498679`: index, center (x, y, z) and spread
_REGEX_WF = re.compile(
    rf"^\s*(\d+)\s+{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}\s+{_NUMBER}\s*$"
)
# The spread components are labelled with the Greek capital omega (U+03A9), and the
# gauge-dependent part with an omega followed by a combining tilde (U+0303).
_OMEGA = "Ω"
_OMEGA_KEYS = {
    f"{_OMEGA}I": "Omega_I",
    f"{_OMEGA}̃": "Omega_tilde",
    f"{_OMEGA}OD": "Omega_OD",
    f"{_OMEGA}D": "Omega_D",
    _OMEGA: "Omega_total",
}
# `   <Omega>I  = 55.04551699`. The longest labels first, since the alternatives are tried in order.
_OMEGA_LABELS = "|".join(sorted(_OMEGA_KEYS, key=len, reverse=True))
_REGEX_OMEGA = re.compile(rf"^\s*({_OMEGA_LABELS})\s*=\s*{_NUMBER}\s*$")
# `Input gauge: <Omega> = 112.66451693 (before imposing the constraints)`
_REGEX_INPUT_GAUGE = re.compile(rf"^Input gauge:\s*{_OMEGA}\s*=\s*{_NUMBER}")
# `Stopped after 1294 iterations: spread_tolerance, |g| = 5.163e-05`
_REGEX_STOPPED = re.compile(
    rf"^Stopped after\s+(\d+)\s+iterations:\s*(\w+),\s*\|g\|\s*=\s*{_NUMBER}"
)
# `Checkpoint: gauge of iteration 35, objective 81.81969046, written to wjl_checkpoint_u_ibz.mat`
_REGEX_CHECKPOINT = re.compile(
    rf"^Checkpoint: gauge of iteration\s+(\d+),\s*objective\s+{_NUMBER},\s*written to\s+(\S+)"
)
# The termination reasons of the Wannier.jl solver which mean that the minimum was found
_CONVERGED_REASONS = ("spread_tolerance", "gradient_tolerance")


def parse_spreads(lines: ty.Iterable[str]) -> ty.List[dict]:
    """Parse the spread tables of the `spread` and `localize` subcommands.

    A table lists the center and the spread of each Wannier function, followed by the components of
    the total spread. The stdout of `localize` contains two tables, of the initial and of the final
    gauge, that of `spread` only one.

    :param lines: the lines of the stdout.
    :return: one dictionary per table, with the keys `wannier_functions_output` (a list of dictionaries
        with the keys `wf_ids`, `wf_centres` and `wf_spreads`, as in the outputs of the
        `Wannier90Calculation`), `number_wfs`, and `Omega_I`, `Omega_tilde`, `Omega_OD`, `Omega_D`,
        `Omega_total`. Lengths are in angstrom.
    """
    tables = []

    for line in lines:
        if line.lstrip().startswith("WF ") and "spread" in line:
            # Header of a new table
            tables.append({"wannier_functions_output": []})
            continue
        if not tables:
            continue
        table = tables[-1]

        match = _REGEX_WF.match(line)
        if match and "Omega_total" not in table:
            index, x, y, z, spread = match.groups()
            table["wannier_functions_output"].append(
                {
                    "wf_ids": int(index),
                    "wf_centres": [float(x), float(y), float(z)],
                    "wf_spreads": float(spread),
                }
            )
            continue

        match = _REGEX_OMEGA.match(line)
        if match:
            label, value = match.groups()
            table[_OMEGA_KEYS[label]] = float(value)

    for table in tables:
        table["number_wfs"] = len(table["wannier_functions_output"])

    return tables


def parse_localize(lines: ty.Iterable[str]) -> dict:
    """Parse the stdout of the `localize` subcommand.

    The solver reports how it stopped at its end (`Stopped after ...`). Without this line the
    localization was interrupted, e.g. by the time limit of the job: the only table of spreads is then
    that of the initial gauge, and the last gauge which the localization saved on the way, if any
    (`--checkpoint-interval`), is still in the working directory.

    :param lines: the lines of the stdout.
    :return: a dictionary with the spreads of the final gauge (see `parse_spreads`) and, when present
        in the stdout, `Omega_total_input_gauge`, `Omega_*_initial`, `number_of_iterations`,
        `termination_reason`, `gradient_norm` and `converged`. For an interrupted localization, it has
        no spreads of a final gauge, `interrupted` is True, and `checkpoint_file`,
        `checkpoint_iteration` and `checkpoint_objective` describe the last saved gauge, if any.
    """
    lines = list(lines)
    result = {}
    checkpoint = {}

    for line in lines:
        match = _REGEX_INPUT_GAUGE.match(line)
        if match:
            result["Omega_total_input_gauge"] = float(match.group(1))
            continue

        match = _REGEX_STOPPED.match(line)
        if match:
            iterations, reason, gradient_norm = match.groups()
            result["number_of_iterations"] = int(iterations)
            result["termination_reason"] = reason
            result["gradient_norm"] = float(gradient_norm)
            result["converged"] = reason in _CONVERGED_REASONS
            continue

        match = _REGEX_CHECKPOINT.match(line)
        if match:
            iteration, objective, filename = match.groups()
            checkpoint = {
                "checkpoint_file": filename,
                "checkpoint_iteration": int(iteration),
                "checkpoint_objective": float(objective),
            }

    interrupted = "number_of_iterations" not in result
    tables = parse_spreads(lines)
    if tables and (len(tables) > 1 or interrupted):
        for key, value in tables[0].items():
            if key.startswith("Omega_"):
                result[f"{key}_initial"] = value

    if interrupted:
        # The localization removes its checkpoint when it ends: it only exists after an interruption
        result["interrupted"] = True
        result.update(checkpoint)
    elif tables:
        result.update(tables[-1])

    return result


def get_error_message(content: str) -> ty.Optional[str]:
    """Return the error message of a subcommand from the content of its stderr, if it failed.

    A subcommand reports an invalid input as `wannier <subcommand>: <message>`, and Julia reports an
    uncaught exception as `ERROR: <message>` followed by the stack trace. Anything else in the stderr
    (warnings, progress) is not an error.
    """
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("ERROR:") or re.match(r"^wannier [\w-]+: ", stripped):
            return stripped
    return None


def get_band_subcommand(commands: ty.List[ty.List[str]]) -> ty.Optional[str]:
    """Return the subcommand which writes the band structure files, if any.

    That is `band-structure`, or `tb` with a `--win-file`, which interpolates the bands of the model it
    builds, without writing and reading it back.
    """
    for command in commands:
        if command[0] == "band-structure":
            return command[0]
        if command[0] == "tb" and any(
            argument == "--win-file" or argument.startswith("--win-file=")
            for argument in command[1:]
        ):
            return command[0]
    return None


class WannierjlParser(Parser):
    """Parser for the `WannierjlCalculation`."""

    def __init__(self, node):
        """Initialize the parser."""
        super().__init__(node)
        self.filenames = []
        self.temporary_folder = None
        self.band_subcommand = None

    def parse(self, **kwargs):
        """Parse the retrieved files."""
        try:
            self.filenames = self.retrieved.base.repository.list_object_names()
        except Exception:  # pylint: disable=broad-except
            return self.exit_codes.ERROR_NO_RETRIEVED_FOLDER
        self.temporary_folder = kwargs.get("retrieved_temporary_folder", None)

        commands = self.node.inputs.commands.get_list()
        subcommands = [command[0] for command in commands]
        self.band_subcommand = get_band_subcommand(commands)
        if "tb2h5__code" in self.node.base.links.get_incoming().all_link_labels():
            subcommands.append("tb2h5")
        parameters = {"commands": subcommands, "warnings": []}

        # The commands run one after another whatever the outcome of the previous ones, so that the
        # first failure is the one to report: the following ones are most likely its consequences.
        exit_code = None
        for subcommand in subcommands:
            exit_code = self.parse_subcommand(subcommand, parameters)
            if exit_code is not None:
                break

        if "wannier_functions_output" in parameters:
            parameters["length_units"] = "Ang"
        self.out("output_parameters", orm.Dict(parameters))

        if exit_code is not None:
            return exit_code
        if parameters.get("converged", True) is False:
            return self.exit_codes.ERROR_LOCALIZATION_NOT_CONVERGED.format(
                reason=parameters["termination_reason"]
            )
        return ExitCode(0)

    def read(self, filename: str) -> str:
        """Return the content of a retrieved file."""
        return self.retrieved.base.repository.get_object_content(filename)

    def parse_subcommand(
        self, subcommand: str, parameters: dict
    ) -> ty.Optional[ExitCode]:
        """Check the logs of a subcommand and parse its outputs into the `parameters`.

        :return: an exit code if the subcommand failed, None otherwise.
        """
        stdout_name, stderr_name = WannierjlCalculation.get_log_names(subcommand)

        if stderr_name in self.filenames:
            message = get_error_message(self.read(stderr_name))
            if message is not None:
                return self.exit_codes.ERROR_COMMAND_FAILED.format(
                    command=subcommand, message=message
                )
        if stdout_name not in self.filenames:
            return self.exit_codes.ERROR_OUTPUT_STDOUT_MISSING.format(
                command=subcommand
            )

        if subcommand in ("localize", "spread"):
            return self.parse_spreads(subcommand, parameters)
        if subcommand == "nnkp":
            return self.parse_nnkp()
        if subcommand == "projector-shells":
            return self.parse_projector_shells()
        if subcommand == self.band_subcommand:
            return self.parse_bands(parameters)
        return None

    def parse_spreads(  # pylint: disable=inconsistent-return-statements
        self, subcommand: str, parameters: dict
    ) -> ty.Optional[ExitCode]:
        """Parse the spreads in the stdout of `localize` or `spread` into the `parameters`.

        The spreads of the gauge passed to `spread` supersede those of `localize`.
        """
        stdout_name, _ = WannierjlCalculation.get_log_names(subcommand)
        lines = self.read(stdout_name).splitlines()

        if subcommand == "localize":
            parsed = parse_localize(lines)
            if parsed.get("interrupted", False):
                parameters.update(parsed)
                if "checkpoint_file" in parsed:
                    checkpoint = (
                        f"its gauge of iteration {parsed['checkpoint_iteration']} is saved in "
                        f"`{parsed['checkpoint_file']}`"
                    )
                else:
                    checkpoint = "it saved no gauge"
                return self.exit_codes.ERROR_LOCALIZATION_INTERRUPTED.format(
                    checkpoint=checkpoint
                )
        else:
            tables = parse_spreads(lines)
            parsed = tables[-1] if tables else {}

        if not parsed.get("wannier_functions_output"):
            return self.exit_codes.ERROR_OUTPUT_PARSING.format(
                command=subcommand, message="no spreads found in the stdout"
            )
        parameters.update(parsed)

    def parse_nnkp(  # pylint: disable=inconsistent-return-statements
        self,
    ) -> ty.Optional[ExitCode]:
        """Store the `.nnkp` file of the temporary retrieved folder as the output `nnkp_file`."""
        filename = f"{SEEDNAME}.nnkp"
        path = pathlib.Path(self.temporary_folder or "") / filename

        if self.temporary_folder is None or not path.is_file():
            return self.exit_codes.ERROR_OUTPUT_FILE_MISSING.format(
                command="nnkp", filename=filename
            )
        self.out("nnkp_file", orm.SinglefileData(file=str(path)))

    def parse_projector_shells(  # pylint: disable=inconsistent-return-statements
        self,
    ) -> ty.Optional[ExitCode]:
        """Parse the scores of the shells of the atomic projectors into the output `projector_shells`."""
        try:
            import tomllib
        except ModuleNotFoundError:  # Python < 3.11
            import tomli as tomllib

        filename = f"{OUT_PREFIX}_shells.toml"
        if filename not in self.filenames:
            return self.exit_codes.ERROR_OUTPUT_FILE_MISSING.format(
                command="projector-shells", filename=filename
            )
        try:
            table = tomllib.loads(self.read(filename))
            for key in ("n_projectors", "energy_max", "shells"):
                table[key]  # pylint: disable=pointless-statement
            for shell in table["shells"]:
                for key in ("projectors", "score", "band", "kpoint", "energy"):
                    shell[key]  # pylint: disable=pointless-statement
        except (tomllib.TOMLDecodeError, KeyError, TypeError) as exception:
            return self.exit_codes.ERROR_OUTPUT_PARSING.format(
                command="projector-shells", message=repr(exception)
            )
        self.out("projector_shells", orm.Dict(table))

    def parse_bands(  # pylint: disable=inconsistent-return-statements
        self, parameters: dict
    ) -> ty.Optional[ExitCode]:
        """Parse the band structure files into the output `interpolated_bands`."""
        from aiida_wannier90.parsers.wannier90 import band_parser

        band_dat = f"{OUT_PREFIX}_band.dat"
        band_kpt = f"{OUT_PREFIX}_band.kpt"
        band_labelinfo = f"{OUT_PREFIX}_band.labelinfo.dat"

        for filename in (band_dat, band_kpt):
            if filename not in self.filenames:
                return self.exit_codes.ERROR_OUTPUT_FILE_MISSING.format(
                    command=self.band_subcommand, filename=filename
                )

        labelinfo_lines = []
        if band_labelinfo in self.filenames:
            labelinfo_lines = self.read(band_labelinfo).splitlines()

        try:
            bands, warnings = band_parser(
                self.read(band_dat).splitlines(),
                self.read(band_kpt).splitlines(),
                labelinfo_lines,
                self.node.inputs.structure,
            )
        except (ValueError, IndexError) as exception:
            return self.exit_codes.ERROR_OUTPUT_PARSING.format(
                command=self.band_subcommand, message=str(exception)
            )

        parameters["warnings"].extend(warnings)
        self.out("interpolated_bands", bands)

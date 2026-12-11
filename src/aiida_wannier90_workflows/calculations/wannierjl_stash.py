"""`CalcJob` which gathers the files of a localization in the folders to stash, compressed."""

import re
import shlex
import typing as ty

from aiida import orm
from aiida.common import datastructures
from aiida.common import exceptions as exc
from aiida.engine import CalcJob

__all__ = ("WannierjlStashCalculation", "validate_folders", "get_stash_script")

# Names of the folders and of the files: plain names, which need no quoting in the script
_REGEX_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


def validate_folders(  # pylint: disable=inconsistent-return-statements
    value: orm.Dict, _
) -> ty.Optional[str]:
    """Validate the `folders` input: the names of the files of each folder, each file once."""
    folders = value.get_dict()
    if not folders:
        return "`folders` must contain at least one folder."

    files = []
    for folder, names in folders.items():
        if not _REGEX_NAME.fullmatch(folder):
            return f"invalid name of folder `{folder}`"
        if not isinstance(names, (list, tuple)) or not names:
            return f"the folder `{folder}` must be a non-empty list of names of files, got {names!r}"
        for name in names:
            if not isinstance(name, str) or not _REGEX_NAME.fullmatch(name):
                return f"invalid name of file {name!r} in the folder `{folder}`"
        files += names

    duplicates = sorted({name for name in files if files.count(name) > 1})
    if duplicates:
        return f"each file can only be in one folder, got several times {duplicates}"


def get_stash_script(
    source: str,
    folders: ty.Mapping[str, ty.Sequence[str]],
    uncompressed: ty.Sequence[str] = (),
) -> str:
    """Return the shell script which gathers the files of the `source` folder in the `folders`.

    Each file is copied, or compressed with gzip (`pigz` if there is one) as `<name>.gz`, and the
    result is compared with its source. The files are handled in parallel. The folders are written in
    a staging folder and moved to the working directory at the end, only if all the files succeeded:
    a job which failed leaves no folder to stash.

    The script prints one line per file, `STORED <folder>/<name> <size of the source> <size>`,
    `MISSING <name>` or `FAILED <name>`, and `STASH DONE` at the end.

    :param source: absolute path of the folder with the files, which can be symlinks.
    :param folders: the names of the files of each folder.
    :param uncompressed: the names of the files which are copied as they are.
    """
    staging = WannierjlStashCalculation._STAGING  # pylint: disable=protected-access
    lines = [
        "#!/bin/bash",
        "# Written by the `WannierjlStashCalculation`",
        f"SOURCE={shlex.quote(source)}",
        f"STAGING={staging}",
        "",
        "if command -v pigz > /dev/null 2>&1; then",
        "    THREADS=$(nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)",
        '    compress() { pigz -n -c -p "$THREADS" "$1"; }',
        '    expand() { pigz -d -c "$1"; }',
        "else",
        '    compress() { gzip -n -c "$1"; }',
        '    expand() { gzip -d -c "$1"; }',
        "fi",
        "",
        "# store <folder> <file> <1 to compress, 0 to copy>: the result is compared with the source",
        "store() {",
        '    local name="$2" original size',
        '    if [ ! -f "$SOURCE/$2" ]; then',
        '        echo "MISSING $2"',
        "        return 1",
        "    fi",
        '    if [ "$3" = 1 ]; then',
        '        name="$2.gz"',
        '        compress "$SOURCE/$2" > "$STAGING/$1/$name" \\',
        '            && expand "$STAGING/$1/$name" | cmp -s - "$SOURCE/$2"',
        "    else",
        '        cp -L "$SOURCE/$2" "$STAGING/$1/$name" && cmp -s "$STAGING/$1/$name" "$SOURCE/$2"',
        "    fi",
        "    if [ $? -ne 0 ]; then",
        '        echo "FAILED $2"',
        "        return 1",
        "    fi",
        '    original=$(wc -c < "$SOURCE/$2")',
        '    size=$(wc -c < "$STAGING/$1/$name")',
        '    echo "STORED $1/$name $((original)) $((size))"',
        "}",
        "",
        'rm -rf "$STAGING" ' + " ".join(folders),
        "mkdir -p " + " ".join(f'"$STAGING"/{folder}' for folder in folders),
        'PIDS=""',
    ]
    for folder, names in folders.items():
        for name in names:
            compressed = 0 if name in uncompressed else 1
            lines += [f"store {folder} {name} {compressed} &", 'PIDS="$PIDS $!"']
    lines += [
        "",
        "FAILURES=0",
        "for PID in $PIDS; do",
        '    wait "$PID" || FAILURES=$((FAILURES + 1))',
        "done",
        'if [ "$FAILURES" -ne 0 ]; then',
        '    echo "STASH FAILED: $FAILURES files"',
        "    exit 1",
        "fi",
        "",
    ]
    lines += [f'mv "$STAGING"/{folder} {folder} || exit 1' for folder in folders]
    lines += ['rmdir "$STAGING"', 'echo "STASH DONE"', ""]
    return "\n".join(lines)


class WannierjlStashCalculation(CalcJob):
    """Gather the files of a localization in the folders to stash, compressed with gzip.

    The `code` is `bash`: it runs a script which, for each folder of the `folders` input, copies the
    files from the `source_folder`, the working directory of the localization, where the files of
    pw2wannier90 are symlinks. The files are compressed, each on its own as `<name>.gz`, except the
    `uncompressed` ones, e.g. the HDF5 model, which gzip does not reduce. Each copy is compared with
    its source.

    The folders are then stashed as any file of a `CalcJob`, by the `metadata.options.stash` option
    with the `copy` mode and the folders as `source_list`: they end up side by side in the folder
    of the `remote_stash` output. A file which is missing, or whose copy differs, fails the
    calculation and nothing is stashed.
    """

    _SCRIPT = "stash.sh"
    _STDOUT = "stash.out"
    _STDERR = "stash.err"
    _STAGING = "staging"

    @classmethod
    def define(cls, spec):
        """Define the process spec."""
        super().define(spec)

        spec.input(
            "source_folder",
            valid_type=orm.RemoteData,
            help="The remote folder with the files, e.g. that of the localization which is kept.",
        )
        spec.input(
            "folders",
            valid_type=orm.Dict,
            validator=validate_folders,
            help=(
                "The folders to stash, each with the names of its files in the `source_folder`, e.g. "
                "`{'overlaps': ['aiida.immn', 'aiida.ispn', 'aiida.iamn'], 'model': ['wjl_tb.h5', "
                "'wjl_u_ibz.mat']}`. All the files must exist."
            ),
        )
        spec.input(
            "uncompressed",
            valid_type=orm.List,
            default=lambda: orm.List(["wjl_tb.h5"]),
            help="The names of the files which are copied as they are instead of being compressed.",
        )
        spec.inputs.validator = cls.validate_inputs

        options = spec.inputs["metadata"]["options"]
        options["parser_name"].default = "wannier90_workflows.wannierjl_stash"
        options["withmpi"].default = False
        options["resources"].default = {
            "num_machines": 1,
            "num_mpiprocs_per_machine": 1,
        }

        spec.output(
            "output_parameters",
            valid_type=orm.Dict,
            help=(
                "The `files` which were stored, each with its `size` and the `original_size` of its "
                "source in bytes, and their totals."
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
            message="The stdout of the script was not retrieved.",
            invalidates_cache=True,
        )
        spec.exit_code(
            300,
            "ERROR_MISSING_FILES",
            message="Files to stash are not in the source folder: {files}. Nothing was stashed.",
        )
        spec.exit_code(
            310,
            "ERROR_FAILED_FILES",
            message=(
                "Files could not be copied or compressed, or their copy differs from the source: "
                "{files}. Nothing was stashed."
            ),
        )
        spec.exit_code(
            320,
            "ERROR_NOT_FINISHED",
            message="The script did not reach its end. Nothing was stashed.",
        )

    @classmethod
    def validate_inputs(  # pylint: disable=inconsistent-return-statements
        cls, inputs, _
    ) -> ty.Optional[str]:
        """Validate the entire input namespace: the stash options are those of the folders."""
        options = inputs.get("metadata", {}).get("options", {})
        stash = options.get("stash", None)
        if not stash:
            return (
                "`metadata.options.stash` is required, with the `target_base`, the `copy` "
                "`stash_mode` and the folders as `source_list`."
            )
        if "folders" not in inputs:
            return

        folders = sorted(inputs["folders"].get_dict())
        if sorted(stash.get("source_list", [])) != folders:
            return (
                f"`metadata.options.stash.source_list` must be the folders {folders}, got "
                f"{stash.get('source_list', None)}."
            )
        if stash.get("stash_mode", None) != datastructures.StashMode.COPY.value:
            return (
                "`metadata.options.stash.stash_mode` must be `copy`: the files are already "
                f"compressed, got `{stash.get('stash_mode', None)}`."
            )
        if cls._STAGING in folders:
            return f"`{cls._STAGING}` cannot be the name of a folder."

    def prepare_for_submission(self, folder):
        """Write the script and prepare the command which runs it.

        :param folder: a sandbox folder to temporarily write files on disk.
        :return: :class:`~aiida.common.datastructures.CalcInfo` instance.
        """
        source = self.inputs.source_folder
        computer = self.inputs.code.computer
        if computer is not None and source.computer.uuid != computer.uuid:
            raise exc.InputValidationError(
                f"The `source_folder` is on {source.computer.label}, the `code` on {computer.label}: "
                "they must be on the same computer."
            )

        script = get_stash_script(
            source.get_remote_path(),
            self.inputs.folders.get_dict(),
            self.inputs.uncompressed.get_list(),
        )
        with folder.open(self._SCRIPT, "w", encoding="utf-8") as handle:
            handle.write(script)

        codeinfo = datastructures.CodeInfo()
        codeinfo.code_uuid = self.inputs.code.uuid
        codeinfo.cmdline_params = [self._SCRIPT]
        codeinfo.stdout_name = self._STDOUT
        codeinfo.stderr_name = self._STDERR
        codeinfo.withmpi = False

        calcinfo = datastructures.CalcInfo()
        calcinfo.uuid = self.uuid
        calcinfo.codes_info = [codeinfo]
        calcinfo.local_copy_list = []
        calcinfo.remote_copy_list = []
        calcinfo.remote_symlink_list = []
        calcinfo.retrieve_list = [self._STDOUT, self._STDERR]
        return calcinfo

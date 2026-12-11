"""Parser for the `WannierjlStashCalculation`."""

import typing as ty

from aiida import orm
from aiida.common import exceptions
from aiida.engine import ExitCode
from aiida.parsers import Parser

from aiida_wannier90_workflows.calculations.wannierjl_stash import (
    WannierjlStashCalculation,
)

__all__ = ("WannierjlStashParser", "parse_stash")


def parse_stash(lines: ty.Iterable[str]) -> dict:
    """Parse the stdout of the script of the `WannierjlStashCalculation`.

    :param lines: the lines of the stdout.
    :return: a dictionary with the `files` which were stored, each with its `size` and the
        `original_size` of its source in bytes, the totals `size` and `original_size`, the names of
        the `missing` and of the `failed` files, and whether the script reached its end (`finished`).
    """
    result = {"files": {}, "missing": [], "failed": [], "finished": False}

    for line in lines:
        words = line.split()
        if not words:
            continue
        if words[0] == "STORED" and len(words) == 4:
            try:
                original_size, size = int(words[2]), int(words[3])
            except ValueError:
                continue
            result["files"][words[1]] = {"original_size": original_size, "size": size}
        elif words[0] == "MISSING" and len(words) == 2:
            result["missing"].append(words[1])
        elif words[0] == "FAILED" and len(words) == 2:
            result["failed"].append(words[1])
        elif line.strip() == "STASH DONE":
            result["finished"] = True

    result["missing"].sort()
    result["failed"].sort()
    for key in ("original_size", "size"):
        result[key] = sum(sizes[key] for sizes in result["files"].values())
    return result


class WannierjlStashParser(Parser):
    """Parse the output of a `WannierjlStashCalculation`: the files which were stored, with their sizes."""

    def parse(self, **kwargs):  # pylint: disable=inconsistent-return-statements
        """Parse the stdout of the script in the retrieved folder."""
        try:
            retrieved = self.retrieved
        except exceptions.NotExistent:
            return self.exit_codes.ERROR_NO_RETRIEVED_FOLDER

        # pylint: disable=protected-access
        filename = WannierjlStashCalculation._STDOUT
        if filename not in retrieved.base.repository.list_object_names():
            return self.exit_codes.ERROR_OUTPUT_STDOUT_MISSING

        content = retrieved.base.repository.get_object_content(filename)
        result = parse_stash(content.splitlines())
        self.out("output_parameters", orm.Dict(result))

        if result["missing"]:
            return self.exit_codes.ERROR_MISSING_FILES.format(
                files=", ".join(result["missing"])
            )
        if result["failed"]:
            return self.exit_codes.ERROR_FAILED_FILES.format(
                files=", ".join(result["failed"])
            )
        if not result["finished"]:
            return self.exit_codes.ERROR_NOT_FINISHED

        return ExitCode(0)

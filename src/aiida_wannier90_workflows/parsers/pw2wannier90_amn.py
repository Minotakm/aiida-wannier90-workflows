"""Parser of the `Pw2wannier90AmnCalculation`."""

import pathlib

from aiida import orm

from aiida_quantumespresso.parsers.pw2wannier90 import Pw2wannier90Parser

from aiida_wannier90_workflows.utils.semicore import (
    group_columns,
    parse_amn_weights,
    parse_orb,
)

__all__ = ("Pw2wannier90AmnParser",)


class Pw2wannier90AmnParser(Pw2wannier90Parser):
    """Parse the stdout as `Pw2wannier90Parser`, and the temporary amn into the `character` of the bands."""

    def parse(self, **kwargs):
        """Parse the retrieved files, then the weights of the bands on the projectors."""
        exit_code = super().parse(**kwargs)
        if exit_code is not None and exit_code.status != 0:
            return exit_code

        temporary = kwargs.get("retrieved_temporary_folder", None)
        if temporary is None:
            return self.exit_codes.ERROR_MISSING_AMN
        temporary = pathlib.Path(temporary)

        amn = next(
            (
                temporary / name
                for name in ("aiida.iamn", "aiida.amn")
                if (temporary / name).is_file()
            ),
            None,
        )
        orb = temporary / "aiida.orb"
        if amn is None or not orb.is_file():
            return self.exit_codes.ERROR_MISSING_AMN

        try:
            projectors = parse_orb(orb.read_text())
            with amn.open() as handle:
                weights = parse_amn_weights(handle)
            if weights.shape[2] != len(projectors):
                raise ValueError(
                    f"the amn has {weights.shape[2]} projectors, the orb file {len(projectors)}"
                )
            grouped, group_of_column = group_columns(weights, projectors)
        except (ValueError, IndexError, OSError) as exception:
            return self.exit_codes.ERROR_INVALID_AMN.format(exception=exception)

        character = orm.ArrayData()
        character.set_array("weights", grouped)
        character.set_array("group_of_column", group_of_column)
        self.out("character", character)
        return exit_code

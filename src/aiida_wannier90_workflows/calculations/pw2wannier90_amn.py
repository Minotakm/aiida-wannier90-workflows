"""`CalcJob` of pw2wannier90.x for the amn only, which is parsed into the character of the bands."""

from aiida import orm

from aiida_quantumespresso.calculations.pw2wannier90 import Pw2wannier90Calculation

__all__ = ("Pw2wannier90AmnCalculation",)


class Pw2wannier90AmnCalculation(Pw2wannier90Calculation):
    """pw2wannier90.x computing the amn of atomic projectors, to find the character of the bands.

    The amn and the `.orb` file with the projectors are retrieved temporarily: the parser reduces them
    to the weights |A_mn(k)|^2 of the bands on each group of projectors (one radial function of one
    atom), so that the amn itself is not stored. The parameters should only compute the amn
    (`write_mmn = .false.`, ...), with the projectors of interest only (`atom_proj_exclude`).
    """

    _AMN_FILES = (
        f"{Pw2wannier90Calculation._SEEDNAME}.amn",
        f"{Pw2wannier90Calculation._SEEDNAME}.iamn",
        f"{Pw2wannier90Calculation._SEEDNAME}.orb",
    )

    @classmethod
    def define(cls, spec):
        """Define the process specification."""
        super().define(spec)
        spec.inputs["metadata"]["options"][
            "parser_name"
        ].default = "wannier90_workflows.pw2wannier90_amn"
        spec.output(
            "character",
            valid_type=orm.ArrayData,
            help=(
                "The `weights` |A_mn(k)|^2 summed over each group of projectors, of shape (num_kpoints, "
                "num_bands, num_groups), and the `group_of_column` of each column of the amn."
            ),
        )
        spec.exit_code(
            360,
            "ERROR_MISSING_AMN",
            message="The amn or the orb file was not retrieved.",
        )
        spec.exit_code(
            361,
            "ERROR_INVALID_AMN",
            message="The amn or the orb file could not be parsed: {exception}",
        )

    def prepare_for_submission(self, folder):
        """Retrieve the amn and orb files temporarily, for the parser."""
        calcinfo = super().prepare_for_submission(folder)
        calcinfo.retrieve_temporary_list = list(self._AMN_FILES)
        return calcinfo

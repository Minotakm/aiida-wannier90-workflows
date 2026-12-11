"""Workchain which adds projectors to a `WannierjlIbzWorkChain` when its bands are not good enough."""

# pylint: disable=protected-access
import typing as ty

from aiida import orm
from aiida.common import AttributeDict, LinkType
from aiida.engine import ProcessBuilder, ToContext, WorkChain, calcfunction, if_
from aiida.orm.nodes.data.base import to_aiida_type

from aiida_wannier90_workflows.common.types import WannierProjectionType

from .wannierjl_ibz import WannierjlIbzWorkChain

__all__ = (
    "validate_inputs",
    "get_added_projectors",
    "select_projectors",
    "WannierjlIbzProjectorsWorkChain",
)

# The two sets of projectors, in the order in which they are tried: also the names of the input
# namespaces and the link labels of the `WannierjlIbzWorkChain`s
ATTEMPTS = ("base", "extended")


def validate_threshold(value, _) -> ty.Optional[str]:
    """Validate the `bands_distance_threshold` input."""
    if value.value <= 0:
        return f"the `bands_distance_threshold` must be positive, got {value.value}"
    return None


def validate_inputs(inputs, _) -> ty.Optional[str]:
    """Validate the inputs of the entire input namespace.

    The bands distance decides between the two sets of projectors: both need the same reference
    bands, and they must describe the same structure.
    """
    if "base" not in inputs:
        return None  # the namespace was excluded when the inputs were exposed

    for label in ATTEMPTS:
        if label in inputs and "reference_bands" not in inputs[label]:
            return (
                f"`{label}.reference_bands` is required: the bands distance decides which set of "
                "projectors is kept"
            )

    if "extended" in inputs:
        for key in ("structure", "reference_bands"):
            if inputs["base"][key].uuid != inputs["extended"][key].uuid:
                return f"`base.{key}` and `extended.{key}` must be the same node"

    return None


def get_added_projectors(
    structure: orm.StructureData, base: ty.Mapping, extended: ty.Mapping
) -> ty.Dict[str, ty.List[str]]:
    """Return what the `extended` external projectors add to the `base` ones for the `structure`.

    :param structure: the structure.
    :param base: the external projectors of the small set: for each element, the list of its
        projectors, each a dictionary with at least its `label` (the content of `projectors.json`).
    :param extended: the same for the large set.
    :return: for each element of the structure whose projectors differ, the labels of the shells
        which only the large set has. Empty if the two sets are the same for this structure: the
        large set is then not worth a calculation.
    """
    added = {}
    for element in sorted({kind.symbol for kind in structure.kinds}):
        if extended[element] == base[element]:
            continue
        labels = {projector["label"] for projector in base[element]}
        added[element] = sorted(
            {p["label"] for p in extended[element] if p["label"] not in labels}
        )
    return added


@calcfunction
def select_projectors(
    threshold: orm.Float, exit_statuses: orm.Dict, **distances: orm.Float
) -> orm.Dict:
    """Return which set of projectors to keep: the one with the smallest bands distance.

    :param threshold: the bands distance (eV) below which a set of projectors is good enough.
    :param exit_statuses: the exit status of the `WannierjlIbzWorkChain` of each set which was tried.
    :param distances: the bands distance (eV) of each set which gave one.
    :return: `selected` (the name of the set), `bands_distance` (eV, of each set), `exit_status` (of
        each set), `threshold` (eV) and `below_threshold` (whether the selected set is good enough).
    """
    values = {label: distances[label].value for label in ATTEMPTS if label in distances}
    # `min` keeps the first of equal values: the small set
    selected = min(values, key=values.get)
    return orm.Dict(
        {
            "selected": selected,
            "bands_distance": values,
            "exit_status": exit_statuses.get_dict(),
            "threshold": threshold.value,
            "below_threshold": values[selected] <= threshold.value,
        }
    )


class WannierjlIbzProjectorsWorkChain(WorkChain):
    """Workchain which runs the `WannierjlIbzWorkChain` with more projectors if its bands need them.

    The `WannierjlIbzWorkChain` first runs with the inputs of the `base` namespace, the small set of
    projectors. If the distance of its bands from the reference bands is above the
    `bands_distance_threshold`, or if it fails, it runs again with the inputs of the `extended`
    namespace, the large set, when there is one:

        base  ->  bands distance <= threshold: done
              ->  otherwise: extended  ->  the set with the smallest bands distance is kept

    Each run is a complete `WannierjlIbzWorkChain`, and only the compounds which need the large set
    pay for it. The projectors do not enter the scf: with `reuse_scf` the run of the large set skips
    its scf and starts its nscf from the charge density of the scf of the small set, if that scf
    finished and its folder is kept (`base.clean_workdir` False).

    The outputs are those of the `WannierjlIbzWorkChain` of the set which is kept, and
    `projector_selection` says which one it is. If its bands distance is still above the threshold,
    the outputs are attached all the same and the workchain ends with the exit code
    `ERROR_BANDS_DISTANCE_ABOVE_THRESHOLD`.
    """

    @classmethod
    def define(cls, spec):
        """Define the process spec."""
        super().define(spec)

        spec.expose_inputs(
            WannierjlIbzWorkChain,
            namespace="base",
            namespace_options={
                "help": "Inputs of the `WannierjlIbzWorkChain` with the small set of projectors, run first."
            },
        )
        spec.expose_inputs(
            WannierjlIbzWorkChain,
            namespace="extended",
            namespace_options={
                "required": False,
                "populate_defaults": False,
                "help": (
                    "Inputs of the `WannierjlIbzWorkChain` with the large set of projectors, run if the "
                    "bands of the small set are not good enough. Leave it out if the large set adds "
                    "nothing for this structure."
                ),
            },
        )
        spec.input(
            "bands_distance_threshold",
            valid_type=orm.Float,
            default=lambda: orm.Float(0.01),
            serializer=to_aiida_type,
            validator=validate_threshold,
            help=(
                "Bands distance (eV), for the states up to Fermi energy + 2 eV, up to which a set of "
                "projectors is good enough."
            ),
        )
        spec.input(
            "reuse_scf",
            valid_type=orm.Bool,
            default=lambda: orm.Bool(True),
            serializer=to_aiida_type,
            help=(
                "If True, the run of the large set skips its scf and starts its nscf from the charge "
                "density of the scf of the small set, when that scf finished and `base.clean_workdir` is "
                "False. Its energy windows then refer to the bands of its nscf instead of those of an scf."
            ),
        )
        spec.inputs.validator = validate_inputs

        spec.outline(
            cls.run_base,
            cls.inspect_base,
            if_(cls.should_run_extended)(
                cls.run_extended,
                cls.inspect_extended,
            ),
            cls.results,
        )

        spec.expose_outputs(WannierjlIbzWorkChain)
        spec.output(
            "projector_selection",
            valid_type=orm.Dict,
            required=False,
            help=(
                "Which set of projectors the outputs are from (`selected`), the bands distance (eV) and "
                "the exit status of each set which was tried, the `threshold` and whether the selected "
                "set is below it."
            ),
        )

        spec.exit_code(
            600,
            "ERROR_ALL_ATTEMPTS_FAILED",
            message="no `WannierjlIbzWorkChain` finished with a bands distance",
        )
        spec.exit_code(
            610,
            "ERROR_BANDS_DISTANCE_ABOVE_THRESHOLD",
            message=(
                "the bands distance of the best set of projectors ({selected}), {distance:.6f} eV, is "
                "above the threshold of {threshold} eV"
            ),
        )

    @classmethod
    def get_builder_from_protocol(  # pylint: disable=too-many-arguments
        cls,
        codes: ty.Mapping[str, ty.Union[str, int, orm.Code]],
        structure: orm.StructureData,
        *,
        external_projectors_path: str,
        external_projectors: ty.Mapping,
        extended_projectors_path: str,
        extended_projectors: ty.Mapping,
        bands_distance_threshold: float = None,
        **kwargs,
    ) -> ProcessBuilder:
        """Return a builder prepopulated with inputs selected according to the specified arguments.

        The `base` and the `extended` namespaces are those of
        `WannierjlIbzWorkChain.get_builder_from_protocol` with the small and the large set of external
        projectors, and otherwise the same arguments. The `extended` namespace is left out if the
        large set has the same projectors as the small one for the elements of the `structure`.

        :param codes: the codes, see `WannierjlIbzWorkChain.get_builder_from_protocol`.
        :param structure: the ``StructureData`` instance to use.
        :param external_projectors_path: folder, on the computer of pw2wannier90, of the small set.
        :param external_projectors: the projectors of the small set (the content of its
            `projectors.json`).
        :param extended_projectors_path: folder of the large set.
        :param extended_projectors: the projectors of the large set.
        :param bands_distance_threshold: bands distance (eV) up to which the small set is kept,
            defaults to the default of the input.
        :param kwargs: the other arguments of `WannierjlIbzWorkChain.get_builder_from_protocol`; the
            `reference_bands` are required.
        :return: a process builder instance with all inputs defined and ready for launch.
        """
        if kwargs.get("reference_bands", None) is None:
            raise ValueError(
                "the `reference_bands` are required: the bands distance decides which set of "
                "projectors is kept"
            )
        projection_type = kwargs.pop(
            "projection_type", WannierProjectionType.ATOMIC_PROJECTORS_EXTERNAL
        )
        if projection_type != WannierProjectionType.ATOMIC_PROJECTORS_EXTERNAL:
            raise ValueError(
                "the two sets of projectors are external projectors: the `projection_type` must be "
                f"`ATOMIC_PROJECTORS_EXTERNAL`, got `{projection_type}`"
            )
        kwargs.pop("summary", None)
        print_summary = kwargs.pop("print_summary", True)

        sets = {"base": (external_projectors_path, external_projectors)}
        added = get_added_projectors(structure, external_projectors, extended_projectors)
        if added:
            sets["extended"] = (extended_projectors_path, extended_projectors)

        builder = cls.get_builder()
        for label, (path, projectors) in sets.items():
            inputs = WannierjlIbzWorkChain.get_builder_from_protocol(
                codes,
                structure,
                projection_type=projection_type,
                external_projectors_path=path,
                external_projectors=projectors,
                print_summary=print_summary and label == "base",
                **kwargs,
            )
            # Without the empty namespaces of the builder, e.g. the one of the projwfc step: the
            # validation of the `WannierjlIbzWorkChain` takes a namespace which is there as a step
            builder[label] = inputs._inputs(prune=True)
        if bands_distance_threshold is not None:
            builder.bands_distance_threshold = orm.Float(bands_distance_threshold)

        if print_summary:
            what = ", ".join(f"{e} {' '.join(shells)}" for e, shells in added.items())
            print(f"Extended projectors: {what or 'the same as the base ones, not run'}")

        return builder

    # ------------------------------------------------------------------ steps

    def _get_scf_folder(self) -> ty.Optional[orm.RemoteData]:
        """Return the folder of the scf of the small set, if the large set can start from it."""
        if not self.inputs.reuse_scf.value:
            return None
        if "clean_workdir" in self.inputs.base and self.inputs.base.clean_workdir.value:
            return None  # the folder is emptied when the run of the small set ends
        # From the scf itself, not from the outputs of the run: a run which failed after its scf
        # has not attached them
        links = self.ctx.workchain_base.base.links.get_outgoing(
            link_type=LinkType.CALL_WORK, link_label_filter="scf"
        )
        for scf in links.all_nodes():
            if scf.is_finished_ok and "remote_folder" in scf.outputs:
                return scf.outputs.remote_folder
        return None

    def _run(self, label: str) -> ToContext:
        """Run the `WannierjlIbzWorkChain` with the inputs of the namespace `label`."""
        inputs = AttributeDict(
            self.exposed_inputs(WannierjlIbzWorkChain, namespace=label)
        )
        inputs.metadata.call_link_label = label

        start = ""
        folder = self._get_scf_folder() if label == "extended" else None
        if folder is not None and "nscf" in inputs:
            # As `get_builder_from_protocol(parent_folder=..., restart_scf=False)`: no scf, the nscf
            # reads the charge density of the folder
            inputs.pop("scf", None)
            inputs.nscf.pw.parent_folder = folder
            start = f", without scf: nscf from the charge density of RemoteData<{folder.pk}>"

        running = self.submit(WannierjlIbzWorkChain, **inputs)
        self.report(
            f"launching {running.process_label}<{running.pk}> with the {label} projectors{start}"
        )
        return ToContext(**{f"workchain_{label}": running})

    def _inspect(self, label: str) -> ty.Optional[float]:
        """Return the bands distance (eV) of the `WannierjlIbzWorkChain` of `label`, None if it has none."""
        workchain = self.ctx[f"workchain_{label}"]
        name = f"{workchain.process_label}<{workchain.pk}> with the {label} projectors"
        if not workchain.is_finished_ok:
            self.report(f"{name} failed with exit status {workchain.exit_status}")
            return None
        if "bands_distance" not in workchain.outputs:
            self.report(f"{name} has no bands distance")
            return None
        distance = workchain.outputs.bands_distance.value
        self.report(f"{name}: bands distance {distance:.6f} eV")
        return distance

    def run_base(self):
        """Run the `WannierjlIbzWorkChain` with the small set of projectors."""
        return self._run("base")

    def inspect_base(self):
        """Decide whether the bands of the small set of projectors are good enough."""
        distance = self._inspect("base")
        threshold = self.inputs.bands_distance_threshold.value
        self.ctx.base_is_enough = distance is not None and distance <= threshold
        if not self.ctx.base_is_enough and distance is not None:
            self.report(f"the bands distance is above the threshold of {threshold} eV")

    def should_run_extended(self) -> bool:
        """Return whether to run the large set of projectors: if the small one is not enough and there is one."""
        if self.ctx.base_is_enough:
            return False
        if "extended" not in self.inputs:
            self.report("there are no extended projectors for this structure")
            return False
        return True

    def run_extended(self):
        """Run the `WannierjlIbzWorkChain` with the large set of projectors."""
        return self._run("extended")

    def inspect_extended(self):
        """Report the bands distance of the large set of projectors."""
        self._inspect("extended")

    def results(self):  # pylint: disable=inconsistent-return-statements
        """Attach the outputs of the `WannierjlIbzWorkChain` with the smallest bands distance."""
        workchains = {
            label: self.ctx[f"workchain_{label}"]
            for label in ATTEMPTS
            if f"workchain_{label}" in self.ctx
        }
        distances = {
            label: workchain.outputs.bands_distance
            for label, workchain in workchains.items()
            if workchain.is_finished_ok and "bands_distance" in workchain.outputs
        }
        if not distances:
            return self.exit_codes.ERROR_ALL_ATTEMPTS_FAILED

        threshold = self.inputs.bands_distance_threshold
        exit_statuses = orm.Dict(
            {label: workchain.exit_status for label, workchain in workchains.items()}
        )
        selection = select_projectors(threshold, exit_statuses, **distances)
        self.out("projector_selection", selection)

        selected = selection["selected"]
        self.out_many(self.exposed_outputs(workchains[selected], WannierjlIbzWorkChain))
        distance = selection["bands_distance"][selected]
        self.report(
            f"the outputs are those of the {selected} projectors, bands distance {distance:.6f} eV"
        )

        if not selection["below_threshold"]:
            return self.exit_codes.ERROR_BANDS_DISTANCE_ABOVE_THRESHOLD.format(
                selected=selected, distance=distance, threshold=threshold.value
            )

"""Tests for the `WannierjlIbzProjectorsWorkChain` class."""

import pytest

from aiida import orm
from aiida.common import LinkType

from aiida_wannier90_workflows.workflows.wannierjl_ibz import WannierjlIbzWorkChain
from aiida_wannier90_workflows.workflows.wannierjl_ibz_projectors import (
    WannierjlIbzProjectorsWorkChain,
    get_added_projectors,
    select_projectors,
    validate_inputs,
)

from .test_wannierjl_ibz import (  # pylint: disable=unused-import
    _finish,
    generate_inputs_wannierjl_ibz,
)

# pylint: disable=redefined-outer-name,protected-access

ENTRY_POINT = "wannier90_workflows.wannierjl_ibz_projectors"

# The content of two `projectors.json`: the large set adds the 3d of Si and nothing to Ga
BASE = {
    "Si": [{"label": "3S", "l": 0}, {"label": "3P", "l": 1}],
    "Ga": [{"label": "3D", "l": 2}, {"label": "4S", "l": 0}, {"label": "4P", "l": 1}],
}
EXTENDED = {
    "Si": [{"label": "3S", "l": 0}, {"label": "3P", "l": 1}, {"label": "3D", "l": 2}],
    "Ga": [{"label": "3D", "l": 2}, {"label": "4S", "l": 0}, {"label": "4P", "l": 1}],
}


@pytest.fixture
def generate_inputs(generate_inputs_wannierjl_ibz, generate_bands_data):
    """Generate inputs for a `WannierjlIbzProjectorsWorkChain`, with or without the `extended` namespace."""

    def _generate_inputs(extended=True, threshold=None):
        base = generate_inputs_wannierjl_ibz()
        base["reference_bands"] = generate_bands_data().store()
        inputs = {"base": base}
        if extended:
            # the same structure and reference bands, more Wannier functions
            larger = dict(base)
            w90 = dict(base["wannier90"]["wannier90"])
            parameters = w90["parameters"].get_dict()
            w90["parameters"] = orm.Dict({**parameters, "num_wann": 5})
            larger["wannier90"] = {**base["wannier90"], "wannier90": w90}
            inputs["extended"] = larger
        if threshold is not None:
            inputs["bands_distance_threshold"] = threshold
        return inputs

    return _generate_inputs


def _run(workchain, label, distance=None, exit_status=0):
    """Launch the `WannierjlIbzWorkChain` of `label` and mock its end, with the bands `distance` if any."""
    method = {"base": workchain.run_base, "extended": workchain.run_extended}[label]
    node = method()[f"workchain_{label}"]
    assert node.process_label == "WannierjlIbzWorkChain"
    outputs = {}
    if distance is not None:
        bands = orm.BandsData()
        bands.set_kpoints([[0.0, 0.0, 0.0]])
        bands.set_bands([[0.0]])
        bands.label = label
        outputs = {"bands_distance": orm.Float(distance), "band_structure": bands}
    _finish(node, outputs, exit_status=exit_status)
    workchain.ctx[f"workchain_{label}"] = node
    return node


def test_get_added_projectors(generate_structure):
    """Test that only the shells which the large set adds for the elements of the structure are returned."""
    assert get_added_projectors(generate_structure("Si"), BASE, EXTENDED) == {"Si": ["3D"]}
    assert get_added_projectors(generate_structure("GaAs"), {**BASE, "As": []}, {**EXTENDED, "As": []}) == {}  # fmt: skip
    assert get_added_projectors(generate_structure("Si"), BASE, BASE) == {}


def test_select_projectors():
    """Test that the set with the smallest bands distance is selected, the small one if they are equal."""

    def _select(threshold=0.01, statuses=None, **distances):
        statuses = statuses or {label: 0 for label in distances}
        nodes = {label: orm.Float(value) for label, value in distances.items()}
        return select_projectors(orm.Float(threshold), orm.Dict(statuses), **nodes).get_dict()

    selection = _select(base=0.004)
    assert selection == {
        "selected": "base",
        "bands_distance": {"base": 0.004},
        "exit_status": {"base": 0},
        "threshold": 0.01,
        "below_threshold": True,
    }
    selection = _select(base=0.1, extended=0.002)
    assert selection["selected"] == "extended" and selection["below_threshold"]
    assert selection["bands_distance"] == {"base": 0.1, "extended": 0.002}
    # the large set is worse: the small one is kept, although above the threshold
    selection = _select(base=0.02, extended=0.03)
    assert selection["selected"] == "base" and not selection["below_threshold"]
    assert _select(base=0.02, extended=0.02)["selected"] == "base"
    # the small set failed
    selection = _select(statuses={"base": 520, "extended": 0}, extended=0.05)
    assert selection["selected"] == "extended" and not selection["below_threshold"]
    assert selection["exit_status"] == {"base": 520, "extended": 0}
    # the threshold itself is good enough
    assert _select(base=0.01)["below_threshold"]


def test_validate_inputs(generate_inputs, generate_bands_data, generate_structure):
    """Test the validation of the inputs: the reference bands and the same structure for both sets."""
    inputs = generate_inputs()
    assert validate_inputs(inputs, None) is None
    assert validate_inputs({"base": inputs["base"]}, None) is None
    assert validate_inputs({}, None) is None

    for label in ("base", "extended"):
        modified = {key: dict(value) for key, value in inputs.items()}
        modified[label].pop("reference_bands")
        assert f"`{label}.reference_bands` is required" in validate_inputs(modified, None)

    for key, node in (
        ("reference_bands", generate_bands_data().store()),
        ("structure", generate_structure("Si").store()),
    ):
        modified = {label: dict(value) for label, value in inputs.items()}
        modified["extended"][key] = node
        assert f"`base.{key}` and `extended.{key}` must be the same node" in validate_inputs(modified, None)  # fmt: skip

    with pytest.raises(ValueError, match="must be positive"):
        WannierjlIbzProjectorsWorkChain.get_builder().bands_distance_threshold = orm.Float(0.0)


def test_base_is_enough(generate_workchain, generate_inputs):
    """Test that the large set is not run if the bands of the small one are within the threshold."""
    workchain = generate_workchain(ENTRY_POINT, generate_inputs())
    assert workchain.inputs.bands_distance_threshold.value == 0.01

    node = _run(workchain, "base", 0.004)
    assert node.inputs.wannier90.wannier90.parameters["num_wann"] == 4
    assert workchain.inspect_base() is None
    assert workchain.should_run_extended() is False

    assert workchain.results() is None
    outputs = workchain.outputs
    assert outputs["bands_distance"].value == 0.004
    assert outputs["band_structure"].label == "base"
    assert outputs["projector_selection"].get_dict() == {
        "selected": "base",
        "bands_distance": {"base": 0.004},
        "exit_status": {"base": 0},
        "threshold": 0.01,
        "below_threshold": True,
    }


def test_extended_is_better(generate_workchain, generate_inputs):
    """Test that the large set is run when the small one is above the threshold, and kept if it is better."""
    workchain = generate_workchain(ENTRY_POINT, generate_inputs())

    _run(workchain, "base", 0.1)
    workchain.inspect_base()
    assert workchain.should_run_extended() is True
    node = _run(workchain, "extended", 0.002)
    assert node.inputs.wannier90.wannier90.parameters["num_wann"] == 5
    assert workchain.inspect_extended() is None

    assert workchain.results() is None
    outputs = workchain.outputs
    assert outputs["bands_distance"].value == 0.002
    assert outputs["band_structure"].label == "extended"
    selection = outputs["projector_selection"].get_dict()
    assert selection["selected"] == "extended"
    assert selection["bands_distance"] == {"base": 0.1, "extended": 0.002}


def _add_scf(node, remote, exit_status=0):
    """Mock the scf which the `WannierjlIbzWorkChain` of `node` called, with the folder `remote`."""
    scf = orm.WorkChainNode()
    scf.base.links.add_incoming(node, link_type=LinkType.CALL_WORK, link_label="scf")
    scf.store()
    _finish(scf, {"remote_folder": remote}, exit_status=exit_status)
    return scf


@pytest.mark.parametrize(
    "case", ("reuse", "base_failed", "reuse_scf_off", "clean_workdir", "scf_failed", "no_scf")
)
def test_reuse_scf(case, generate_workchain, generate_inputs, fixture_localhost, generate_remote_data):
    """Test that the large set starts its nscf from the scf of the small set, when it can."""
    inputs = generate_inputs()
    if case == "reuse_scf_off":
        inputs["reuse_scf"] = False
    if case == "clean_workdir":
        inputs["base"]["clean_workdir"] = orm.Bool(True)
    workchain = generate_workchain(ENTRY_POINT, inputs)

    # the small set never skips its scf
    failed = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL.status
    if case == "base_failed":
        base = _run(workchain, "base", exit_status=failed)  # after its scf: no outputs attached
    else:
        base = _run(workchain, "base", 0.1)
    assert "scf" in base.inputs and "parent_folder" not in base.inputs.nscf.pw
    remote = generate_remote_data(computer=fixture_localhost, remote_path="/path/scf")
    if case != "no_scf":
        _add_scf(base, remote, exit_status=300 if case == "scf_failed" else 0)
    workchain.inspect_base()
    assert workchain.should_run_extended() is True

    extended = workchain.run_extended()["workchain_extended"]
    if case in ("reuse", "base_failed"):
        assert "scf" not in extended.inputs
        assert extended.inputs.nscf.pw.parent_folder.uuid == remote.uuid
    else:
        assert "scf" in extended.inputs
        assert "parent_folder" not in extended.inputs.nscf.pw
    # the rest of the inputs is that of the namespace
    assert extended.inputs.wannier90.wannier90.parameters["num_wann"] == 5


def test_threshold(generate_workchain, generate_inputs):
    """Test that the `bands_distance_threshold` of the inputs decides."""
    workchain = generate_workchain(ENTRY_POINT, generate_inputs(threshold=0.2))
    _run(workchain, "base", 0.1)
    workchain.inspect_base()
    assert workchain.should_run_extended() is False


def test_extended_is_worse(generate_workchain, generate_inputs):
    """Test that the small set is kept if the large one is worse, with the exit code of the threshold."""
    workchain = generate_workchain(ENTRY_POINT, generate_inputs())

    _run(workchain, "base", 0.02)
    workchain.inspect_base()
    assert workchain.should_run_extended() is True
    _run(workchain, "extended", 0.05)
    workchain.inspect_extended()

    exit_code = workchain.results()
    exit_codes = WannierjlIbzProjectorsWorkChain.exit_codes
    assert exit_code.status == exit_codes.ERROR_BANDS_DISTANCE_ABOVE_THRESHOLD.status
    assert "(base), 0.020000 eV, is above the threshold of 0.01 eV" in exit_code.message
    # the best bands are attached all the same
    outputs = workchain.outputs
    assert outputs["band_structure"].label == "base"
    assert outputs["projector_selection"]["below_threshold"] is False


def test_failures(generate_workchain, generate_inputs):
    """Test the failures of the `WannierjlIbzWorkChain`s: the large set is tried, the one which worked is kept."""
    exit_codes = WannierjlIbzProjectorsWorkChain.exit_codes
    failed = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL.status

    # the small set fails, the large one works
    workchain = generate_workchain(ENTRY_POINT, generate_inputs())
    _run(workchain, "base", exit_status=failed)
    workchain.inspect_base()
    assert workchain.should_run_extended() is True
    _run(workchain, "extended", 0.003)
    workchain.inspect_extended()
    assert workchain.results() is None
    selection = workchain.outputs["projector_selection"].get_dict()
    assert selection["selected"] == "extended"
    assert selection["exit_status"] == {"base": failed, "extended": 0}

    # the small set is above the threshold, the large one fails: the small one is kept
    workchain = generate_workchain(ENTRY_POINT, generate_inputs())
    _run(workchain, "base", 0.03)
    workchain.inspect_base()
    _run(workchain, "extended", exit_status=failed)
    workchain.inspect_extended()
    exit_code = workchain.results()
    assert exit_code.status == exit_codes.ERROR_BANDS_DISTANCE_ABOVE_THRESHOLD.status
    assert workchain.outputs["projector_selection"]["selected"] == "base"

    # both fail
    workchain = generate_workchain(ENTRY_POINT, generate_inputs())
    _run(workchain, "base", exit_status=failed)
    workchain.inspect_base()
    _run(workchain, "extended", exit_status=failed)
    workchain.inspect_extended()
    assert workchain.results() == exit_codes.ERROR_ALL_ATTEMPTS_FAILED
    assert "projector_selection" not in workchain.outputs


def test_no_extended(generate_workchain, generate_inputs):
    """Test a structure for which the large set adds nothing: only the small set is run."""
    exit_codes = WannierjlIbzProjectorsWorkChain.exit_codes

    workchain = generate_workchain(ENTRY_POINT, generate_inputs(extended=False))
    assert "extended" not in workchain.inputs
    _run(workchain, "base", 0.03)
    workchain.inspect_base()
    assert workchain.should_run_extended() is False
    exit_code = workchain.results()
    assert exit_code.status == exit_codes.ERROR_BANDS_DISTANCE_ABOVE_THRESHOLD.status
    assert workchain.outputs["bands_distance"].value == 0.03

    workchain = generate_workchain(ENTRY_POINT, generate_inputs(extended=False))
    _run(workchain, "base", exit_status=400)
    workchain.inspect_base()
    assert workchain.should_run_extended() is False
    assert workchain.results() == exit_codes.ERROR_ALL_ATTEMPTS_FAILED


def test_get_builder_from_protocol(
    monkeypatch, generate_inputs, generate_structure, generate_bands_data
):
    """Test that the builder has one namespace per set of projectors, the large one only if it adds any."""
    inputs = generate_inputs(extended=False)["base"]
    calls = []

    def _get_builder_from_protocol(codes, structure, **kwargs):
        calls.append(kwargs)
        builder = WannierjlIbzWorkChain.get_builder()
        builder._update(inputs)
        return builder

    monkeypatch.setattr(
        WannierjlIbzWorkChain,
        "get_builder_from_protocol",
        _get_builder_from_protocol,
    )
    arguments = {
        "external_projectors_path": "/path/base",
        "external_projectors": BASE,
        "extended_projectors_path": "/path/extended",
        "extended_projectors": EXTENDED,
        "reference_bands": inputs["reference_bands"],
        "print_summary": False,
    }

    builder = WannierjlIbzProjectorsWorkChain.get_builder_from_protocol(
        {}, generate_structure("Si"), bands_distance_threshold=0.02, **arguments
    )
    assert [call["external_projectors_path"] for call in calls] == ["/path/base", "/path/extended"]  # fmt: skip
    assert [call["external_projectors"] for call in calls] == [BASE, EXTENDED]
    assert all(call["reference_bands"].uuid == inputs["reference_bands"].uuid for call in calls)  # fmt: skip
    assert builder.bands_distance_threshold.value == 0.02
    assert "structure" in builder.base and "structure" in builder.extended

    # nothing is added for this structure: no `extended` namespace
    calls.clear()
    builder = WannierjlIbzProjectorsWorkChain.get_builder_from_protocol(
        {}, generate_structure("Si"), **{**arguments, "extended_projectors": BASE}
    )
    assert len(calls) == 1
    assert "structure" in builder.base and "structure" not in builder.extended

    with pytest.raises(ValueError, match="`reference_bands` are required"):
        WannierjlIbzProjectorsWorkChain.get_builder_from_protocol(
            {}, generate_structure("Si"), **{**arguments, "reference_bands": None}
        )

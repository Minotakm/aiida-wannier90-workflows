"""Tests for the ``WannierjlIbzWorkChain.get_builder_from_protocol`` method."""

import pytest

from aiida import orm
from aiida.engine import ProcessBuilder
from aiida.plugins import WorkflowFactory

from aiida_quantumespresso.common.types import SpinType

from aiida_wannier90_workflows.common.types import (
    WannierFrozenType,
    WannierProjectionType,
)
from aiida_wannier90_workflows.workflows.wannierjl_ibz import get_namelist

# pylint: disable=redefined-outer-name

WannierjlIbzWorkChain = WorkflowFactory("wannier90_workflows.wannierjl_ibz")


@pytest.fixture
def generate_builder_inputs_ibz(generate_builder_inputs, fixture_code):
    """Generate default inputs for the ``WannierjlIbzWorkChain.get_builder_from_protocol()`` method."""

    def _generate_builder_inputs_ibz(structure_id="Si"):
        inputs = generate_builder_inputs(structure_id)
        for key in ("projwfc", "open_grid"):
            inputs["codes"].pop(key)
        inputs["codes"]["wannierjl"] = fixture_code("wannier90_workflows.wannierjl")
        return inputs

    return _generate_builder_inputs_ibz


def test_get_available_protocols():
    """Test ``WannierjlIbzWorkChain.get_available_protocols``."""
    protocols = WannierjlIbzWorkChain.get_available_protocols()
    assert sorted(protocols.keys()) == ["fast", "moderate", "precise"]
    assert WannierjlIbzWorkChain.get_default_protocol() == "moderate"


@pytest.mark.parametrize("structure", ("Si", "GaAs", "BaTiO3"))
def test_default(generate_builder_inputs_ibz, structure):
    """Test ``WannierjlIbzWorkChain.get_builder_from_protocol`` for the default protocol.

    The inputs of the builder must be valid for the workchain.
    """
    from aiida_wannier90_workflows.workflows.wannierjl_ibz import validate_inputs

    inputs = generate_builder_inputs_ibz(structure)
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, print_summary=False
    )

    assert isinstance(builder, ProcessBuilder)
    # pylint: disable=protected-access
    assert validate_inputs(builder._inputs(prune=True)) is None


def test_ibz_inputs(generate_builder_inputs_ibz):
    """Test that the nscf and pw2wannier90 inputs are those of a run on the irreducible Brillouin zone."""
    inputs = generate_builder_inputs_ibz("Si")
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, print_summary=False
    )

    # The nscf is on the mesh of the Wannierization, with symmetries
    mp_grid = builder.wannier90["wannier90"]["parameters"]["mp_grid"]
    mesh, offset = builder.nscf["kpoints"].get_kpoints_mesh()
    assert mesh == mp_grid
    assert offset == [0.0, 0.0, 0.0]
    assert "kpoints_distance" not in builder.nscf
    system = get_namelist(builder.nscf["pw"]["parameters"].get_dict(), "SYSTEM")
    assert "nosym" not in system
    assert "noinv" not in system
    # whereas the win file still lists all the k-points of the mesh
    kpoints = builder.wannier90["wannier90"]["kpoints"].get_kpoints()
    assert len(kpoints) == mp_grid[0] * mp_grid[1] * mp_grid[2]

    inputpp = get_namelist(
        builder.pw2wannier90["pw2wannier90"]["parameters"].get_dict(), "inputpp"
    )
    assert inputpp["irr_bz"] is True
    assert inputpp["atom_proj"] is True
    assert "write_spn" not in inputpp

    # pylint: disable=protected-access
    pruned = builder._inputs(prune=True)
    assert "projwfc" not in pruned
    assert "open_grid" not in pruned
    assert "tb2h5" not in pruned["wannierjl"]
    assert builder.wannierjl["code"].uuid == inputs["codes"]["wannierjl"].uuid
    assert builder.wannierjl["metadata"]["options"]["withmpi"] is False
    assert "max_iter" not in builder


def test_spin_orbit(generate_builder_inputs_ibz):
    """Test that the spin matrices are written for a spin-orbit calculation."""
    inputs = generate_builder_inputs_ibz("GaAs")
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, spin_type=SpinType.SPIN_ORBIT, print_summary=False
    )
    inputpp = get_namelist(
        builder.pw2wannier90["pw2wannier90"]["parameters"].get_dict(), "inputpp"
    )
    assert inputpp["irr_bz"] is True
    assert inputpp["write_spn"] is True
    assert inputpp["spn_formatted"] is True
    assert builder.wannier90["wannier90"]["parameters"]["spinors"] is True

    # unless overridden
    overrides = {
        "pw2wannier90": {
            "pw2wannier90": {"parameters": {"inputpp": {"write_spn": False}}}
        }
    }
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs,
        spin_type=SpinType.SPIN_ORBIT,
        overrides=overrides,
        print_summary=False,
    )
    inputpp = get_namelist(
        builder.pw2wannier90["pw2wannier90"]["parameters"].get_dict(), "inputpp"
    )
    assert inputpp["write_spn"] is False


def test_options(generate_builder_inputs_ibz, fixture_code, generate_bands_data):
    """Test the arguments specific to the ``WannierjlIbzWorkChain``."""
    inputs = generate_builder_inputs_ibz("Si")
    inputs["codes"]["julia"] = fixture_code("julia")
    reference_bands = generate_bands_data()
    overrides = {
        "wannierjl": {
            "metadata": {
                "options": {
                    "max_wallclock_seconds": 3600,
                    "environment_variables": {"JULIA_NUM_THREADS": "8"},
                }
            },
            "settings": {"additional_retrieve_list": ["wjl_tb.h5"]},
        },
        "clean_workdir": True,
    }
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs,
        max_iter=500,
        reference_bands=reference_bands,
        tb2h5_project="/path/to/project",
        overrides=overrides,
        print_summary=False,
    )

    assert builder.max_iter.value == 500
    assert builder.reference_bands is reference_bands
    assert builder.clean_workdir.value is True
    assert builder.wannierjl["tb2h5"]["code"].uuid == inputs["codes"]["julia"].uuid
    assert builder.wannierjl["tb2h5"]["project"].value == "/path/to/project"
    options = builder.wannierjl["metadata"]["options"]
    assert options["max_wallclock_seconds"] == 3600
    assert options["environment_variables"] == {"JULIA_NUM_THREADS": "8"}
    assert options["resources"] == {"num_machines": 1, "num_mpiprocs_per_machine": 1}
    assert builder.wannierjl["settings"].get_dict() == {
        "additional_retrieve_list": ["wjl_tb.h5"]
    }
    # The overrides are not modified
    assert "wannierjl" in overrides


def test_bands_kpoints(generate_builder_inputs_ibz):
    """Test that an explicit band path is passed on, as for the ``Wannier90BandsWorkChain``."""
    inputs = generate_builder_inputs_ibz("Si")
    bands_kpoints = orm.KpointsData()
    bands_kpoints.set_kpoints([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    bands_kpoints.labels = [(0, "GAMMA"), (1, "X")]
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, bands_kpoints=bands_kpoints, print_summary=False
    )
    assert builder.bands_kpoints is bands_kpoints


def test_invalid_arguments(generate_builder_inputs_ibz, fixture_code):
    """Test the arguments which the ``WannierjlIbzWorkChain`` does not support."""
    inputs = generate_builder_inputs_ibz("Si")

    with pytest.raises(ValueError, match=r"Only atomic projectors"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            **inputs, projection_type=WannierProjectionType.SCDM, print_summary=False
        )
    with pytest.raises(ValueError, match=r"ENERGY_AUTO"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            **inputs, frozen_type=WannierFrozenType.ENERGY_AUTO, print_summary=False
        )
    with pytest.raises(NotImplementedError, match=r"Collinear"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            **inputs, spin_type=SpinType.COLLINEAR, print_summary=False
        )
    with pytest.raises(ValueError, match=r"run_open_grid"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            **inputs, run_open_grid=True, print_summary=False
        )
    with pytest.raises(ValueError, match=r"specified together"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            **inputs, tb2h5_project="/path/to/project", print_summary=False
        )

    codes = dict(inputs["codes"])
    codes["julia"] = fixture_code("julia")
    with pytest.raises(ValueError, match=r"specified together"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            codes, inputs["structure"], print_summary=False
        )
    codes.pop("wannierjl")
    with pytest.raises(ValueError, match=r"required key: wannierjl"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            codes, inputs["structure"], print_summary=False
        )


def test_parent_folder(
    generate_builder_inputs_ibz, generate_remote_data, fixture_localhost
):
    """Test the two ways to start from the charge density of a previous calculation."""
    from aiida_wannier90_workflows.workflows.wannierjl_ibz import validate_inputs

    inputs = generate_builder_inputs_ibz("Si")
    parent_folder = generate_remote_data(fixture_localhost, "/path/to/scf")

    # pylint: disable=protected-access
    # By default the scf starts from the charge density, and the nscf from the scf
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, parent_folder=parent_folder, print_summary=False
    )
    pruned = builder._inputs(prune=True)
    assert pruned["scf"]["pw"]["parent_folder"] is parent_folder
    parameters = pruned["scf"]["pw"]["parameters"].get_dict()
    assert get_namelist(parameters, "ELECTRONS")["startingpot"] == "file"
    assert get_namelist(parameters, "CONTROL")["calculation"] == "scf"
    assert "parent_folder" not in pruned["nscf"]["pw"]
    assert validate_inputs(pruned) is None

    # Without the scf: the nscf starts from the charge density
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, parent_folder=parent_folder, restart_scf=False, print_summary=False
    )
    pruned = builder._inputs(prune=True)
    assert "scf" not in pruned
    assert pruned["nscf"]["pw"]["parent_folder"] is parent_folder
    assert pruned["shared_filesystem"].value is False
    assert validate_inputs(pruned) is None
    # The nscf is still on the mesh, with the symmetries
    assert pruned["nscf"]["kpoints"].get_kpoints_mesh()[0] == (
        pruned["wannier90"]["wannier90"]["parameters"]["mp_grid"]
    )


def test_shared_filesystem(generate_builder_inputs_ibz, generate_remote_data, tmp_path):
    """Test a `parent_folder` and codes on different computers."""
    from aiida_wannier90_workflows.workflows.wannierjl_ibz import (
        get_computers,
        validate_inputs,
    )

    other = orm.Computer(
        label="other-builder",
        hostname="localhost",
        transport_type="core.local",
        scheduler_type="core.direct",
        workdir=str(tmp_path),
    ).store()
    other.set_default_mpiprocs_per_machine(1)
    inputs = generate_builder_inputs_ibz("Si")
    inputs["codes"]["pw"] = orm.InstalledCode(
        label="pw-gpu",
        computer=other,
        filepath_executable="/bin/true",
        default_calc_job_plugin="quantumespresso.pw",
    )
    parent_folder = generate_remote_data(other, "/path/to/scf")

    # pylint: disable=protected-access
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, parent_folder=parent_folder, print_summary=False
    )
    pruned = builder._inputs(prune=True)
    localhost = inputs["codes"]["wannierjl"].computer.label
    assert get_computers(pruned) == {
        "scf.pw.parent_folder": "other-builder",
        "scf": "other-builder",
        "nscf": "other-builder",
        "pw2wannier90": localhost,
        "wannierjl": localhost,
    }
    assert "different computers" in validate_inputs(pruned)

    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, parent_folder=parent_folder, restart_scf=False, print_summary=False
    )
    pruned = builder._inputs(prune=True)
    assert get_computers(pruned) == {
        "nscf.pw.parent_folder": "other-builder",
        "nscf": "other-builder",
        "pw2wannier90": localhost,
        "wannierjl": localhost,
    }
    assert "different computers" in validate_inputs(pruned)

    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs,
        parent_folder=parent_folder,
        shared_filesystem=True,
        print_summary=False,
    )
    pruned = builder._inputs(prune=True)
    assert pruned["shared_filesystem"].value is True
    assert validate_inputs(pruned) is None


def test_parent_stash(generate_builder_inputs_ibz, fixture_localhost):
    """Test that the stashed files of a calculation can be the `parent_folder`."""
    from aiida.common.datastructures import StashMode

    inputs = generate_builder_inputs_ibz("Si")
    stash = orm.RemoteStashFolderData(
        stash_mode=StashMode.COPY,
        target_basepath="/stash/ab/cd/efgh",
        source_list=["out/aiida.save/charge-density.dat"],
        computer=fixture_localhost,
    ).store()
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, parent_folder=stash, print_summary=False
    )
    parent_folder = builder.scf["pw"]["parent_folder"]
    assert isinstance(parent_folder, orm.RemoteData)
    assert parent_folder.get_remote_path() == "/stash/ab/cd/efgh"
    assert parent_folder.computer.uuid == fixture_localhost.uuid
    assert parent_folder.creator.process_label == "get_remote_from_stash"
    assert parent_folder.creator.inputs.stash.uuid == stash.uuid

    # A compressed stash has no folder to start from
    compressed = orm.RemoteStashCompressedData(
        stash_mode=StashMode.COMPRESS_TAR,
        target_basepath="/stash/ab/cd/efgh.tar",
        source_list=["out/aiida.save/charge-density.dat"],
        dereference=False,
        computer=fixture_localhost,
    ).store()
    with pytest.raises(ValueError, match="not a folder"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            **inputs, parent_folder=compressed, print_summary=False
        )


def test_match_reference_calculation():
    """Test ``match_reference_calculation``: the magnetization is the one of the reference calculation."""
    from aiida_wannier90_workflows.workflows.wannierjl_ibz import (
        match_reference_calculation,
    )

    system = {
        "noncolin": True,
        "lspinorb": True,
        "nspin": 4,
        "ecutwfc": 92.0,
        "ecutrho": 368.0,
        "starting_magnetization": {"Ga": 0.1, "As": 0.1},
        "angle1": {"Ga": 0.0, "As": 0.0},
        "angle2": {"Ga": 0.0, "As": 0.0},
    }
    parameters = {"CONTROL": {"calculation": "scf"}, "SYSTEM": system}

    # A reference calculation without magnetization: time reversal must stay a symmetry
    reference = {
        "system": {
            "noncolin": True,
            "lspinorb": True,
            "ecutwfc": 92.0,
            "ecutrho": 368.0,
        }
    }
    result, differences = match_reference_calculation(parameters, reference)
    for key in ("starting_magnetization", "angle1", "angle2"):
        assert key not in result["SYSTEM"]
    assert result["SYSTEM"]["ecutwfc"] == 92.0
    assert result["CONTROL"] == {"calculation": "scf"}
    assert differences == []
    # the input is not modified
    assert "starting_magnetization" in parameters["SYSTEM"]

    # A magnetic reference calculation: its magnetization replaces the one of the protocol
    reference["system"].update(
        {
            "starting_magnetization": {"Ga": 0.5, "As": 0.0},
            "angle1": {"Ga": 90.0, "As": 0.0},
        }
    )
    result, differences = match_reference_calculation(parameters, reference)
    assert result["SYSTEM"]["starting_magnetization"] == {"Ga": 0.5, "As": 0.0}
    assert result["SYSTEM"]["angle1"] == {"Ga": 90.0, "As": 0.0}
    assert "angle2" not in result["SYSTEM"]

    # A reference calculation which converged without magnetization: its starting one is not used
    result, differences = match_reference_calculation(
        parameters, reference, magnetic=False
    )
    for key in ("starting_magnetization", "angle1", "angle2"):
        assert key not in result["SYSTEM"]

    # Other differences are reported, not changed
    reference["system"]["ecutwfc"] = 80.0
    reference["system"]["smearing"] = "cold"
    result, differences = match_reference_calculation(parameters, reference)
    assert result["SYSTEM"]["ecutwfc"] == 92.0
    assert differences == [
        "ecutwfc: 92.0, reference 80.0",
        "smearing: None, reference cold",
    ]

    # A different type of spin cannot be the same calculation
    with pytest.raises(ValueError, match="type of spin"):
        match_reference_calculation(
            parameters, {"SYSTEM": {"ecutwfc": 92.0, "ecutrho": 368.0}}
        )


@pytest.mark.parametrize(
    ("starting_magnetization", "absolute_magnetization", "magnetic"),
    (
        (False, None, False),
        (
            True,
            None,
            True,
        ),  # the magnetization of the scf is not known: the inputs decide
        (True, 2.5, True),
        (True, 0.0, False),  # converged to a state without magnetization
    ),
)
def test_reference_calculation(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    generate_builder_inputs_ibz,
    generate_bands_data,
    fixture_localhost,
    starting_magnetization,
    absolute_magnetization,
    magnetic,
):
    """Test that the scf and nscf take the magnetization of the calculation of the reference bands.

    The starting magnetization of that calculation is used only if its scf converged to a magnetic
    state.
    """
    from aiida.common import LinkType

    inputs = generate_builder_inputs_ibz("GaAs")
    kwargs = {"spin_type": SpinType.SPIN_ORBIT, "print_summary": False}

    # Without reference bands, or with bands which no calculation created: the protocol decides
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(**inputs, **kwargs)
    system = get_namelist(builder.scf["pw"]["parameters"].get_dict(), "SYSTEM")
    assert "starting_magnetization" in system
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, reference_bands=generate_bands_data(), **kwargs
    )
    protocol_system = get_namelist(builder.scf["pw"]["parameters"].get_dict(), "SYSTEM")
    assert protocol_system == system

    # The reference bands of a pw.x calculation
    reference_system = {
        key: protocol_system[key] for key in ("ecutwfc", "ecutrho", "occupations")
    }
    reference_system.update({"noncolin": True, "lspinorb": True})
    for key in ("smearing", "degauss"):
        if key in protocol_system:
            reference_system[key] = protocol_system[key]
    if starting_magnetization:
        reference_system["starting_magnetization"] = {"Ga": 0.3, "As": 0.0}
    calculation = orm.CalcJobNode(
        computer=fixture_localhost,
        process_type="aiida.calculations:quantumespresso.pw",
    )
    calculation.base.links.add_incoming(
        orm.Dict({"SYSTEM": reference_system}).store(),
        link_type=LinkType.INPUT_CALC,
        link_label="parameters",
    )
    if absolute_magnetization is not None:
        # The band structure calculation started from an scf, which reports the magnetization
        scf = orm.CalcJobNode(
            computer=fixture_localhost,
            process_type="aiida.calculations:quantumespresso.pw",
        )
        scf.store()
        remote_folder = orm.RemoteData(computer=fixture_localhost, remote_path="/tmp")
        remote_folder.base.links.add_incoming(
            scf, link_type=LinkType.CREATE, link_label="remote_folder"
        )
        remote_folder.store()
        output_parameters = orm.Dict({"absolute_magnetization": absolute_magnetization})
        output_parameters.base.links.add_incoming(
            scf, link_type=LinkType.CREATE, link_label="output_parameters"
        )
        output_parameters.store()
        calculation.base.links.add_incoming(
            remote_folder, link_type=LinkType.INPUT_CALC, link_label="parent_folder"
        )
    calculation.store()
    reference_bands = generate_bands_data()
    reference_bands.base.links.add_incoming(
        calculation, link_type=LinkType.CREATE, link_label="output_band"
    )
    reference_bands.store()

    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, reference_bands=reference_bands, **kwargs
    )
    for namespace in ("scf", "nscf"):
        system = get_namelist(
            builder[namespace]["pw"]["parameters"].get_dict(), "SYSTEM"
        )
        assert system["noncolin"] is True
        assert system["lspinorb"] is True
        assert "angle1" not in system
        assert "angle2" not in system
        if magnetic:
            assert system["starting_magnetization"] == {"Ga": 0.3, "As": 0.0}
        else:
            assert "starting_magnetization" not in system

    # Bands of a calculation without spin-orbit coupling are not those of this workchain
    calculation = orm.CalcJobNode(
        computer=fixture_localhost,
        process_type="aiida.calculations:quantumespresso.pw",
    )
    calculation.base.links.add_incoming(
        orm.Dict({"SYSTEM": {"ecutwfc": 30.0}}).store(),
        link_type=LinkType.INPUT_CALC,
        link_label="parameters",
    )
    calculation.store()
    other_bands = generate_bands_data()
    other_bands.base.links.add_incoming(
        calculation, link_type=LinkType.CREATE, link_label="output_band"
    )
    other_bands.store()
    with pytest.raises(ValueError, match="type of spin"):
        WannierjlIbzWorkChain.get_builder_from_protocol(
            **inputs, reference_bands=other_bands, **kwargs
        )


@pytest.mark.parametrize("structure", ("GaAs", "BaTiO3"))
def test_semicore_shells(generate_builder_inputs_ibz, structure):
    """With a band path, the semicore shells excluded by the protocol are selected from their character."""
    from aiida_wannier90_workflows.workflows.wannierjl_ibz import validate_inputs

    inputs = generate_builder_inputs_ibz(structure)
    bands_kpoints = orm.KpointsData()
    bands_kpoints.set_kpoints([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    bands_kpoints.labels = [(0, "GAMMA"), (1, "X")]
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, bands_kpoints=bands_kpoints, print_summary=False
    )
    inputpp = get_namelist(
        builder.pw2wannier90["pw2wannier90"]["parameters"].get_dict(), "inputpp"
    )
    excluded = inputpp["atom_proj_exclude"]
    shells = builder.semicore_shells.get_dict()
    projectors = sorted(p for shell in shells["shells"] for p in shell["projectors"])
    assert projectors == sorted(excluded)
    assert shells["num_projectors"] >= len(projectors)
    # pylint: disable=protected-access
    assert validate_inputs(builder._inputs(prune=True)) is None

    # Without a band path seekpath may change the structure: the lowest bands are excluded
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, print_summary=False
    )
    assert "semicore_shells" not in builder

    # Or on request
    builder = WannierjlIbzWorkChain.get_builder_from_protocol(
        **inputs, bands_kpoints=bands_kpoints, select_semicore=False, print_summary=False
    )
    assert "semicore_shells" not in builder

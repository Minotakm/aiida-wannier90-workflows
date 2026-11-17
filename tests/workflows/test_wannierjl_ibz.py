"""Tests for the `WannierjlIbzWorkChain` class."""

import io

from plumpy.process_states import ProcessState
import pytest

from aiida import orm
from aiida.common import LinkType

from aiida_wannier90_workflows.workflows.wannierjl_ibz import (
    WannierjlIbzWorkChain,
    get_bands_distance,
    get_namelist,
    update_energy_windows,
    validate_inputs,
)

# pylint: disable=redefined-outer-name,too-many-statements,too-many-locals

ENTRY_POINT = "wannier90_workflows.wannierjl_ibz"
FERMI_ENERGY = 6.0


@pytest.fixture
def generate_inputs_wannierjl_ibz(
    generate_inputs_pw, generate_kpoints_mesh, fixture_code
):
    """Generate default inputs for a `WannierjlIbzWorkChain`."""

    def _generate_inputs_wannierjl_ibz():
        from aiida_quantumespresso.utils.resources import get_default_options

        from aiida_wannier90_workflows.utils.kpoints import get_explicit_kpoints

        scf_pw_inputs = generate_inputs_pw()
        scf_pw_inputs.pop("kpoints")
        structure = scf_pw_inputs.pop("structure")
        scf = {"pw": scf_pw_inputs, "kpoints": generate_kpoints_mesh(2)}

        nscf_pw_inputs = dict(scf_pw_inputs.items())
        params = nscf_pw_inputs["parameters"].get_dict()
        params["CONTROL"]["calculation"] = "nscf"
        nscf_pw_inputs["parameters"] = orm.Dict(params)
        nscf = {"pw": nscf_pw_inputs, "kpoints": generate_kpoints_mesh(2)}

        pw2wan = {
            "code": fixture_code("quantumespresso.pw2wannier90"),
            "parameters": orm.Dict({"inputpp": {"atom_proj": True, "irr_bz": True}}),
            "metadata": {"options": get_default_options()},
        }
        options = get_default_options()
        options["stash"] = {
            "source_list": ["aiida.chk"],
            "target_base": "/stash",
            "stash_mode": "copy",
        }
        w90 = {
            "code": fixture_code("wannier90.wannier90"),
            "parameters": orm.Dict(
                {
                    "mp_grid": [2, 2, 2],
                    "num_wann": 4,
                    "num_bands": 5,
                    "num_iter": 300,
                    "dis_froz_max": 2.0,
                    "wannier_plot": True,
                    "wannier_plot_supercell": 3,
                }
            ),
            "kpoints": get_explicit_kpoints(generate_kpoints_mesh(2)),
            "metadata": {"options": options},
        }
        options = get_default_options()
        options["stash"] = {
            "source_list": ["wjl_tb.h5"],
            "target_base": "/stash",
            "stash_mode": "copy",
        }
        wjl = {
            "code": fixture_code("wannier90_workflows.wannierjl"),
            "metadata": {"options": options},
            "tb2h5": {
                "code": fixture_code("julia"),
                "project": orm.Str("/path/to/project"),
            },
        }
        bands_kpoints = orm.KpointsData()
        bands_kpoints.set_kpoints([[0.0, 0.0, 0.0], [0.625, 0.25, 0.625]])
        bands_kpoints.labels = [(0, "GAMMA"), (1, "U")]

        return {
            "structure": structure,
            "bands_kpoints": bands_kpoints,
            "scf": scf,
            "nscf": nscf,
            "pw2wannier90": {"pw2wannier90": pw2wan},
            "wannier90": {"wannier90": w90, "shift_energy_windows": True},
            "wannierjl": wjl,
        }

    return _generate_inputs_wannierjl_ibz


def _finish(node, outputs=None, link_type=LinkType.RETURN, exit_status=0):
    """Mock the termination of the process `node`, with the `outputs`."""
    for label, output in (outputs or {}).items():
        if link_type == LinkType.CREATE:
            output.base.links.add_incoming(node, link_type=link_type, link_label=label)
            output.store()
        else:
            output.store()
            output.base.links.add_incoming(node, link_type=link_type, link_label=label)
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(exit_status)


def test_outline(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """Test the workchain by calling the methods of its outline, mocking the outputs of the processes."""
    inputs = generate_inputs_wannierjl_ibz()
    inputs["reference_bands"] = generate_bands_data()
    workchain = generate_workchain(ENTRY_POINT, inputs)

    assert workchain.setup() is None
    assert workchain.should_run_seekpath() is False
    assert workchain.should_run_scf() is True

    def _remote(path):
        return generate_remote_data(computer=fixture_localhost, remote_path=path)

    # scf
    scf_workchain = workchain.run_scf()["workchain_scf"]
    _finish(
        scf_workchain,
        {
            "remote_folder": _remote("/path/scf"),
            "output_parameters": orm.Dict(
                {"fermi_energy": FERMI_ENERGY, "fermi_energy_units": "eV"}
            ),
            "output_band": generate_bands_data(),
        },
    )
    workchain.ctx.workchain_scf = scf_workchain
    assert workchain.inspect_scf() is None

    # nscf: on the mesh, i.e. on its irreducible k-points
    nscf_workchain = workchain.run_nscf()["workchain_nscf"]
    assert nscf_workchain.inputs.kpoints.get_kpoints_mesh()[0] == [2, 2, 2]
    assert nscf_workchain.inputs.pw.parent_folder == scf_workchain.outputs.remote_folder
    remote_nscf = _remote("/path/nscf")
    _finish(nscf_workchain, {"remote_folder": remote_nscf})
    workchain.ctx.workchain_nscf = nscf_workchain
    assert workchain.inspect_nscf() is None

    # nnkp
    calc_nnkp = workchain.run_nnkp()["calc_nnkp"]
    assert calc_nnkp.process_label == "WannierjlCalculation"
    assert calc_nnkp.inputs.commands.get_list() == [["nnkp", "aiida"]]
    assert calc_nnkp.inputs.structure.uuid == workchain.inputs.structure.uuid
    assert calc_nnkp.inputs.bands_kpoints.uuid == workchain.inputs.bands_kpoints.uuid
    assert "remote_input_folder" not in calc_nnkp.inputs
    assert "tb2h5" not in calc_nnkp.inputs
    assert "stash" not in calc_nnkp.get_options()
    parameters = calc_nnkp.inputs.parameters.get_dict()
    assert parameters["fermi_energy"] == FERMI_ENERGY
    assert parameters["bands_plot"] is True
    # The frozen window is relative to the Fermi energy (6 + 2 eV), and is lowered to the top of the
    # `num_wann` lowest bands: 6.66929678 for the bands of `generate_bands_data`
    assert parameters["dis_froz_max"] == pytest.approx(6.66929678)

    nnkp_file = orm.SinglefileData(io.BytesIO(b"content"))
    _finish(calc_nnkp, {"nnkp_file": nnkp_file}, link_type=LinkType.CREATE)
    workchain.ctx.calc_nnkp = calc_nnkp
    assert workchain.inspect_nnkp() is None

    # pw2wannier90
    pw2wan_workchain = workchain.run_pw2wannier90()["workchain_pw2wannier90"]
    pw2wan_inputs = pw2wan_workchain.inputs.pw2wannier90
    assert pw2wan_inputs.nnkp_file.uuid == nnkp_file.uuid
    assert pw2wan_inputs.parent_folder.uuid == remote_nscf.uuid
    assert get_namelist(pw2wan_inputs.parameters.get_dict(), "inputpp")["irr_bz"]
    remote_ibz = _remote("/path/pw2wannier90")
    _finish(pw2wan_workchain, {"remote_folder": remote_ibz})
    workchain.ctx.workchain_pw2wannier90 = pw2wan_workchain
    assert workchain.inspect_pw2wannier90() is None

    # localization
    calc_wannierjl = workchain.run_wannierjl()["calc_wannierjl"]
    assert calc_wannierjl.inputs.commands.get_list() == [
        ["localize", "aiida", "--symmetric", "--max-iter", "300"],
        ["spread", "aiida", "wjl_u_ibz.mat", "--symmetric"],
        ["tb", "aiida", "wjl_u_ibz.mat", "--symmetric"],
        ["band-structure", "wjl", "--win-file", "aiida.win"],
    ]
    assert calc_wannierjl.inputs.remote_input_folder.uuid == remote_ibz.uuid
    assert calc_wannierjl.inputs.nnkp_file.uuid == nnkp_file.uuid
    # One win file for all the steps
    assert calc_wannierjl.inputs.parameters.uuid == calc_nnkp.inputs.parameters.uuid
    assert calc_wannierjl.inputs.kpoints.uuid == calc_nnkp.inputs.kpoints.uuid
    assert calc_wannierjl.inputs.tb2h5.project.value == "/path/to/project"
    assert calc_wannierjl.get_options()["stash"]["source_list"] == ["wjl_tb.h5"]

    wannier_bands = generate_bands_data()
    _finish(
        calc_wannierjl,
        {
            "remote_folder": _remote("/path/wannierjl"),
            "interpolated_bands": wannier_bands,
        },
        link_type=LinkType.CREATE,
    )
    workchain.ctx.calc_wannierjl = calc_wannierjl
    assert workchain.inspect_wannierjl() is None

    assert workchain.results() is None
    outputs = workchain.outputs
    for namespace in (
        "scf",
        "nscf",
        "pw2wannier90",
        "wannierjl_nnkp",
        "wannierjl",
    ):
        assert namespace in outputs
    assert outputs["band_structure"].uuid == wannier_bands.uuid
    assert outputs["wannierjl_nnkp"]["nnkp_file"].uuid == nnkp_file.uuid
    # The mocked bands are those of the reference
    assert outputs["bands_distance"].value == pytest.approx(0.0)


def test_failures(generate_workchain, generate_inputs_wannierjl_ibz, fixture_localhost):
    """Test that the failure of a step is reported with its exit code."""
    inputs = generate_inputs_wannierjl_ibz()
    workchain = generate_workchain(ENTRY_POINT, inputs)
    exit_codes = WannierjlIbzWorkChain.exit_codes

    for key, method, exit_code in (
        ("calc_nnkp", workchain.inspect_nnkp, exit_codes.ERROR_SUB_PROCESS_FAILED_NNKP),
        (
            "workchain_pw2wannier90",
            workchain.inspect_pw2wannier90,
            exit_codes.ERROR_SUB_PROCESS_FAILED_PW2WANNIER90,
        ),
        (
            "calc_wannierjl",
            workchain.inspect_wannierjl,
            exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL,
        ),
    ):
        node = orm.CalcJobNode(computer=fixture_localhost)
        node.set_process_state(ProcessState.FINISHED)
        node.set_exit_status(300)
        node.store()
        workchain.ctx[key] = node
        assert method() == exit_code


def test_max_iter(generate_workchain, generate_inputs_wannierjl_ibz, fixture_localhost):
    """Test the maximum number of iterations of the localization."""

    def _commands(max_iter=None, num_iter=None):
        inputs = generate_inputs_wannierjl_ibz()
        if max_iter is not None:
            inputs["max_iter"] = max_iter
        workchain = generate_workchain(ENTRY_POINT, inputs)
        node = orm.CalcJobNode(computer=fixture_localhost)
        parameters = orm.Dict({} if num_iter is None else {"num_iter": num_iter})
        parameters.store()
        node.base.links.add_incoming(
            parameters, link_type=LinkType.INPUT_CALC, link_label="parameters"
        )
        node.store()
        workchain.ctx.calc_nnkp = node
        return workchain.get_localize_commands()[0]

    # the input takes precedence over the `num_iter` of the win file
    assert _commands(max_iter=50, num_iter=300)[-2:] == ["--max-iter", "50"]
    assert _commands(num_iter=300)[-2:] == ["--max-iter", "300"]
    # without any of them, or with `num_iter = 0`, the default of the solver is used
    assert _commands() == ["localize", "aiida", "--symmetric"]
    assert _commands(num_iter=0) == ["localize", "aiida", "--symmetric"]


def test_validate_inputs(generate_inputs_wannierjl_ibz, generate_kpoints_mesh):
    """Test the validation of the inputs of the workchain."""
    from aiida_wannier90_workflows.utils.kpoints import get_explicit_kpoints

    assert validate_inputs(generate_inputs_wannierjl_ibz()) is None

    def _check(message, modify):
        inputs = generate_inputs_wannierjl_ibz()
        modify(inputs)
        result = validate_inputs(inputs)
        assert result is not None and message in result, result

    def _set_inputpp(inputs, **kwargs):
        inputs["pw2wannier90"]["pw2wannier90"]["parameters"] = orm.Dict(
            {"inputpp": kwargs}
        )

    def _set_system(inputs, namespace, **kwargs):
        parameters = inputs[namespace]["pw"]["parameters"].get_dict()
        parameters["SYSTEM"].update(kwargs)
        inputs[namespace]["pw"]["parameters"] = orm.Dict(parameters)

    _check("irr_bz", lambda inputs: _set_inputpp(inputs, atom_proj=True))
    _check("atom_proj", lambda inputs: _set_inputpp(inputs, irr_bz=True))
    _check("nosym", lambda inputs: _set_system(inputs, "nscf", nosym=True))
    _check("noinv", lambda inputs: _set_system(inputs, "nscf", noinv=True))
    _check("Collinear", lambda inputs: _set_system(inputs, "scf", nspin=2))
    _check(
        "must be a mesh",
        lambda inputs: inputs["nscf"].update(
            {"kpoints": get_explicit_kpoints(generate_kpoints_mesh(2))}
        ),
    )
    _check(
        "differs from the `mp_grid`",
        lambda inputs: inputs["nscf"].update({"kpoints": generate_kpoints_mesh(3)}),
    )
    _check("`nscf.kpoints` is required", lambda inputs: inputs["nscf"].pop("kpoints"))
    _check(
        "auto_energy_windows",
        lambda inputs: inputs["wannier90"].update(
            {"auto_energy_windows": orm.Bool(True), "shift_energy_windows": False}
        ),
    )
    _check("projwfc", lambda inputs: inputs.update({"projwfc": {}}))

    # The namelists are matched case-insensitively
    inputs = generate_inputs_wannierjl_ibz()
    inputs["pw2wannier90"]["pw2wannier90"]["parameters"] = orm.Dict(
        {"INPUTPP": {"atom_proj": True, "irr_bz": True}}
    )
    assert validate_inputs(inputs) is None


def test_update_energy_windows(generate_bands_data):
    """Test `update_energy_windows`."""
    bands = generate_bands_data()
    parameters = {
        "fermi_energy": 6.0,
        "num_wann": 4,
        "dis_froz_max": 1.0,
        "dis_win_max": 10.0,
    }

    # Without shift nor bands, nothing changes, and the input is not modified
    assert update_energy_windows(parameters) == parameters
    assert parameters["dis_froz_max"] == 1.0

    # Metal (bands cross the Fermi energy): relative to the Fermi energy
    result = update_energy_windows(parameters, shift_energy_windows=True)
    assert result["dis_froz_max"] == pytest.approx(7.0)
    assert result["dis_win_max"] == pytest.approx(16.0)
    assert result["fermi_energy"] == 6.0

    # With the bands the system is found to have a gap between 3.98697455 and 6.66929678 at the
    # Fermi energy 5: relative to the bottom of the conduction bands
    parameters["fermi_energy"] = 5.0
    result = update_energy_windows(parameters, bands, shift_energy_windows=True)
    assert result["dis_win_max"] == pytest.approx(6.66929678 + 10.0)
    # and the frozen window is lowered to the top of the 4 lowest bands
    assert result["dis_froz_max"] == pytest.approx(6.66929678)

    # A lower frozen window is kept
    parameters["dis_froz_max"] = -1.0
    result = update_energy_windows(parameters, bands, shift_energy_windows=True)
    assert result["dis_froz_max"] == pytest.approx(6.66929678 - 1.0)

    # No more than `num_wann` states are frozen: below the bottom of the 3rd band, 1.82242466
    parameters.update({"dis_froz_max": 100.0, "num_wann": 2})
    result = update_energy_windows(parameters, bands)
    assert result["dis_froz_max"] == pytest.approx(1.82242466 - 1e-4)

    # The excluded bands (1-based) are not counted: the 4 remaining bands can all be frozen
    parameters.update({"num_wann": 4, "exclude_bands": [1]})
    result = update_energy_windows(parameters, bands)
    assert result["dis_froz_max"] == pytest.approx(8.91047649)


def test_get_bands_distance(generate_bands_data):
    """Test the `get_bands_distance` calcfunction."""
    reference = generate_bands_data()
    bands = generate_bands_data()
    energies = bands.get_bands()
    energies[:, 0] += 0.1
    bands.set_bands(energies, units="eV")
    parameters = orm.Dict({"fermi_energy": 6.0})

    assert get_bands_distance(reference, reference, parameters).value == 0.0
    distance = get_bands_distance(reference, bands, parameters).value
    assert 0.0 < distance < 0.1


@pytest.mark.parametrize("scf_fermi_in_stdout", (True, False))
def test_outline_saved_density(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    generate_calc_job_node,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
    tmp_path,
    scf_fermi_in_stdout,
):
    """Test the workchain starting from a saved charge density, with the nscf on another computer.

    The other computer shares the filesystem: each step uses the folder of the previous one through
    a `RemoteData` with the same path on its own computer.
    """
    other = orm.Computer(
        label=f"other-{scf_fermi_in_stdout}",
        hostname="localhost",
        transport_type="core.local",
        scheduler_type="core.direct",
        workdir=str(tmp_path),
    ).store()
    other.set_default_mpiprocs_per_machine(1)

    inputs = generate_inputs_wannierjl_ibz()
    inputs.pop("scf")
    # The charge density was saved from the first computer, the nscf runs on the other one
    density_folder = generate_remote_data(fixture_localhost, "/path/density").store()
    inputs["nscf"]["pw"]["parent_folder"] = density_folder
    inputs["nscf"]["pw"]["code"] = orm.InstalledCode(
        label="pw-gpu",
        computer=other,
        filepath_executable="/bin/true",
        default_calc_job_plugin="quantumespresso.pw",
    )

    # Different computers are only accepted with `shared_filesystem`
    with pytest.raises(ValueError, match=r"different computers"):
        generate_workchain(ENTRY_POINT, inputs)
    inputs["shared_filesystem"] = True
    workchain = generate_workchain(ENTRY_POINT, inputs)

    assert workchain.setup() is None
    assert workchain.should_run_scf() is False
    assert workchain.should_run_nscf() is True

    # nscf: from the folder of the saved density, declared on the computer of the nscf
    nscf_workchain = workchain.run_nscf()["workchain_nscf"]
    parent_folder = nscf_workchain.inputs.pw.parent_folder
    assert parent_folder.uuid != density_folder.uuid
    assert parent_folder.computer.uuid == other.uuid
    assert parent_folder.get_remote_path() == "/path/density"
    assert parent_folder.creator.process_label == "get_remote_on_computer"
    assert parent_folder.creator.inputs.remote.uuid == density_folder.uuid

    # The scf Fermi energy is read from the stdout of the nscf, if pw.x printed it
    stdout = "     the Fermi energy is     6.2000 ev\n"
    if scf_fermi_in_stdout:
        stdout += "     (compare with:     6.0000 eV, computed in scf)\n"
    calcjob = generate_calc_job_node("quantumespresso.pw", other, store=False)
    calcjob.base.links.add_incoming(
        nscf_workchain, link_type=LinkType.CALL_CALC, link_label="iteration_01"
    )
    calcjob.store()
    retrieved = orm.FolderData()
    retrieved.base.repository.put_object_from_filelike(
        io.BytesIO(stdout.encode()), "aiida.out"
    )
    _finish(calcjob, {"retrieved": retrieved}, link_type=LinkType.CREATE)

    remote_nscf = generate_remote_data(other, "/path/nscf")
    _finish(
        nscf_workchain,
        {
            "remote_folder": remote_nscf,
            "output_parameters": orm.Dict(
                {"fermi_energy": 6.2, "fermi_energy_units": "eV"}
            ),
            "output_band": generate_bands_data(),
        },
    )
    workchain.ctx.workchain_nscf = nscf_workchain
    assert workchain.inspect_nscf() is None

    # nnkp: the Fermi energy and the bands for the energy windows are those of the nscf
    calc_nnkp = workchain.run_nnkp()["calc_nnkp"]
    parameters = calc_nnkp.inputs.parameters.get_dict()
    assert parameters["fermi_energy"] == (6.0 if scf_fermi_in_stdout else 6.2)
    assert parameters["dis_froz_max"] == pytest.approx(6.66929678)
    nnkp_file = orm.SinglefileData(io.BytesIO(b"content"))
    _finish(calc_nnkp, {"nnkp_file": nnkp_file}, link_type=LinkType.CREATE)
    workchain.ctx.calc_nnkp = calc_nnkp
    assert workchain.inspect_nnkp() is None

    # pw2wannier90: on the first computer, from the folder of the nscf on the other one
    pw2wan_workchain = workchain.run_pw2wannier90()["workchain_pw2wannier90"]
    parent_folder = pw2wan_workchain.inputs.pw2wannier90.parent_folder
    assert parent_folder.computer.uuid == fixture_localhost.uuid
    assert parent_folder.get_remote_path() == "/path/nscf"
    assert parent_folder.creator.inputs.remote.uuid == remote_nscf.uuid
    remote_ibz = generate_remote_data(fixture_localhost, "/path/pw2wannier90")
    _finish(pw2wan_workchain, {"remote_folder": remote_ibz})
    workchain.ctx.workchain_pw2wannier90 = pw2wan_workchain
    assert workchain.inspect_pw2wannier90() is None

    # localization: on the computer of pw2wannier90, the folder is used as it is
    calc_wannierjl = workchain.run_wannierjl()["calc_wannierjl"]
    assert calc_wannierjl.inputs.remote_input_folder.uuid == remote_ibz.uuid
    wannier_bands = generate_bands_data()
    _finish(
        calc_wannierjl,
        {
            "remote_folder": generate_remote_data(fixture_localhost, "/path/wannierjl"),
            "interpolated_bands": wannier_bands,
        },
        link_type=LinkType.CREATE,
    )
    workchain.ctx.calc_wannierjl = calc_wannierjl
    assert workchain.inspect_wannierjl() is None

    assert workchain.results() is None
    outputs = workchain.outputs
    assert "scf" not in outputs
    for namespace in ("nscf", "pw2wannier90", "wannierjl_nnkp", "wannierjl"):
        assert namespace in outputs
    assert outputs["band_structure"].uuid == wannier_bands.uuid


def test_scf_from_density(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    tmp_path,
):
    """Test the scf starting from a saved charge density, also when it was saved from another computer."""
    inputs = generate_inputs_wannierjl_ibz()
    density_folder = generate_remote_data(fixture_localhost, "/path/density").store()
    parameters = inputs["scf"]["pw"]["parameters"].get_dict()
    parameters.setdefault("ELECTRONS", {})["startingpot"] = "file"
    inputs["scf"]["pw"]["parameters"] = orm.Dict(parameters)
    inputs["scf"]["pw"]["parent_folder"] = density_folder

    workchain = generate_workchain(ENTRY_POINT, inputs)
    assert workchain.setup() is None
    assert workchain.should_run_scf() is True
    scf_workchain = workchain.run_scf()["workchain_scf"]
    assert scf_workchain.inputs.pw.parent_folder.uuid == density_folder.uuid
    assert scf_workchain.inputs.pw.parameters["ELECTRONS"]["startingpot"] == "file"

    # The density saved from another computer, which shares the filesystem
    other = orm.Computer(
        label="other-density",
        hostname="localhost",
        transport_type="core.local",
        scheduler_type="core.direct",
        workdir=str(tmp_path),
    ).store()
    other.set_default_mpiprocs_per_machine(1)
    other_folder = generate_remote_data(other, "/path/density").store()
    inputs["scf"]["pw"]["parent_folder"] = other_folder
    with pytest.raises(ValueError, match=r"different computers"):
        generate_workchain(ENTRY_POINT, inputs)
    inputs["shared_filesystem"] = True
    workchain = generate_workchain(ENTRY_POINT, inputs)
    assert workchain.setup() is None
    scf_workchain = workchain.run_scf()["workchain_scf"]
    parent_folder = scf_workchain.inputs.pw.parent_folder
    assert parent_folder.computer.uuid == fixture_localhost.uuid
    assert parent_folder.get_remote_path() == "/path/density"
    assert parent_folder.creator.process_label == "get_remote_on_computer"
    assert parent_folder.creator.inputs.remote.uuid == other_folder.uuid

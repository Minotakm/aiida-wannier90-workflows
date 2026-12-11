"""Tests for the `WannierjlIbzWorkChain` class."""

from copy import deepcopy
import io

from plumpy.process_states import ProcessState
import pytest

from aiida import orm
from aiida.common import LinkType

from aiida_wannier90_workflows.workflows.wannierjl_ibz import (
    WannierjlIbzWorkChain,
    exclude_highest_bands,
    fit_resources_to_fft_planes,
    get_bands_distance,
    get_namelist,
    get_nscf_extra_bands,
    get_restart_gauge,
    update_energy_windows,
    validate_inputs,
)

# pylint: disable=redefined-outer-name,too-many-statements,too-many-locals,protected-access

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
    assert workchain.should_run_wannierjl() is True
    calc_wannierjl = workchain.run_wannierjl()["calc_wannierjl"]
    assert "initial_gauge" not in calc_wannierjl.inputs
    assert calc_wannierjl.inputs.commands.get_list() == [
        [
            "localize",
            "aiida",
            "--symmetric",
            "--max-iter",
            "300",
            "--checkpoint-interval",
            "1800",
        ],
        ["spread", "aiida", "wjl_u_ibz.mat", "--symmetric"],
        [
            "tb",
            "aiida",
            "wjl_u_ibz.mat",
            "--symmetric",
            "--format",
            "h5",
            "--win-file",
            "aiida.win",
        ],
    ]
    assert calc_wannierjl.inputs.remote_input_folder.uuid == remote_ibz.uuid
    assert calc_wannierjl.inputs.nnkp_file.uuid == nnkp_file.uuid
    # One win file for all the steps
    assert calc_wannierjl.inputs.parameters.uuid == calc_nnkp.inputs.parameters.uuid
    assert calc_wannierjl.inputs.kpoints.uuid == calc_nnkp.inputs.kpoints.uuid
    # The `h5` format writes the HDF5 file itself: no conversion of a text model
    assert "tb2h5" not in calc_wannierjl.inputs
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
    assert workchain.should_run_wannierjl() is False
    assert workchain.inspect_localization() is None
    assert workchain.should_scan_thresholds() is False
    # no `stash` inputs
    assert workchain.should_run_stash() is False

    assert workchain.results() is None
    outputs = workchain.outputs
    assert "stash" not in outputs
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

    def _commands(max_iter=None, num_iter=None, checkpoint_interval=0):
        inputs = generate_inputs_wannierjl_ibz()
        if checkpoint_interval is not None:
            inputs["checkpoint_interval"] = checkpoint_interval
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
    # the gauge is saved during the localization, every 30 minutes by default
    assert _commands(checkpoint_interval=600)[-2:] == ["--checkpoint-interval", "600"]
    assert _commands(checkpoint_interval=None)[-2:] == ["--checkpoint-interval", "1800"]
    assert _commands(max_iter=50, checkpoint_interval=600)[3:5] == ["--max-iter", "50"]


def test_tb_format(generate_workchain, generate_inputs_wannierjl_ibz, fixture_localhost):
    """Test the localization commands of the two `tb_format`."""

    def _workchain(tb_format=None):
        inputs = generate_inputs_wannierjl_ibz()
        if tb_format is not None:
            inputs["tb_format"] = tb_format
        workchain = generate_workchain(ENTRY_POINT, inputs)
        node = orm.CalcJobNode(computer=fixture_localhost)
        parameters = orm.Dict({"num_iter": 300})
        parameters.store()
        node.base.links.add_incoming(
            parameters, link_type=LinkType.INPUT_CALC, link_label="parameters"
        )
        node.store()
        workchain.ctx.calc_nnkp = node
        return workchain

    # `h5`, the default: one `tb` writes the HDF5 model and the bands
    commands = _workchain().get_localize_commands()
    assert [command[0] for command in commands] == ["localize", "spread", "tb"]
    assert commands[-1][-4:] == ["--format", "h5", "--win-file", "aiida.win"]

    # `dat`: the text model, read back by `band-structure` (and converted by `tb2h5`, if specified)
    commands = _workchain("dat").get_localize_commands()
    assert commands[-2] == ["tb", "aiida", "wjl_u_ibz.mat", "--symmetric"]
    assert commands[-1] == ["band-structure", "wjl", "--win-file", "aiida.win"]


def test_validate_tb_format():
    """Test the validation of the `tb_format`."""
    from aiida_wannier90_workflows.workflows.wannierjl_ibz import validate_tb_format

    assert validate_tb_format(orm.Str("h5"), None) is None
    assert validate_tb_format(orm.Str("dat"), None) is None
    assert "must be one of h5, dat" in validate_tb_format(orm.Str("hdf5"), None)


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

    # A band excluded beyond those of `bands` (one of the highest bands of the nscf) is ignored
    parameters.update({"exclude_bands": [1, 40]})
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


def test_get_bands_distance_gap(generate_bands_data):
    """Test that `get_bands_distance` measures from the bottom of the conduction bands when there is a gap."""
    from aiida_wannier90_workflows.utils.bands.distance import bands_distance

    reference = generate_bands_data()
    bands = generate_bands_data()
    energies = bands.get_bands()
    energies[0, 4] += 0.1  # the top of the conduction band, 8.91 eV
    bands.set_bands(energies, units="eV")
    # No band crosses 7 eV: four bands below, the fifth from 7.37979746 eV
    parameters = orm.Dict({"fermi_energy": 7.0})

    distance = get_bands_distance(reference, bands, parameters).value
    from_conduction = bands_distance(reference, bands, 7.37979746)[2, 1]
    from_fermi = bands_distance(reference, bands, 7.0)[2, 1]
    assert distance == pytest.approx(from_conduction)
    # up to Fermi energy + 2 eV the shifted state would count for less
    assert distance > from_fermi > 0.0


def test_get_distance_reference_energy(generate_bands_data):
    """Test `get_distance_reference_energy`: Fermi energy for a metal, conduction band minimum with a gap."""
    import numpy as np

    from aiida_wannier90_workflows.utils.workflows.wannierjl import (
        get_distance_reference_energy,
    )

    energies = generate_bands_data().get_bands()

    # the second band goes from -0.74 to 6.67 eV
    assert get_distance_reference_energy(energies, 6.0) == (6.0, False)
    assert get_distance_reference_energy(energies, 7.0) == (
        pytest.approx(7.37979746),
        True,
    )
    # no band above
    assert get_distance_reference_energy(energies, 10.0) == (10.0, False)

    # two spins: a gap only if neither has a band crossing, from the lowest conduction band of the two
    shifted = energies.copy()
    shifted[:, 4] -= 0.2
    assert get_distance_reference_energy(np.stack([energies, shifted]), 7.0) == (
        pytest.approx(7.17979746),
        True,
    )
    shifted[:, 4] -= 0.5  # now from 6.68 to 8.21 eV
    assert get_distance_reference_energy(np.stack([energies, shifted]), 7.0) == (
        7.0,
        False,
    )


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
    assert workchain.inspect_localization() is None
    assert workchain.should_scan_thresholds() is False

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


def _localization(computer, remote, exit_status, parameters=None):
    """Return a terminated localization `CalcJobNode` with the `exit_status` and the `parameters`."""
    node = orm.CalcJobNode(computer=computer)
    node.store()
    outputs = {}
    if remote is not None:
        outputs["remote_folder"] = remote
    if parameters is not None:
        outputs["output_parameters"] = orm.Dict(parameters)
    _finish(node, outputs, link_type=LinkType.CREATE, exit_status=exit_status)
    return node


def test_get_restart_gauge(fixture_localhost, generate_remote_data):
    """Test the gauge file with which an unfinished localization can be continued."""

    def _gauge(exit_status, parameters, with_remote=True):
        remote = None
        if with_remote:
            remote = generate_remote_data(
                computer=fixture_localhost, remote_path="/path"
            )
        return get_restart_gauge(
            _localization(fixture_localhost, remote, exit_status, parameters)
        )

    # stopped at the iteration limit: the gauge it wrote at its end
    assert _gauge(400, {"termination_reason": "iteration_limit"}) == "wjl_u_ibz.mat"
    # stopped for another reason
    assert _gauge(400, {"termination_reason": "vanishing_overlap"}) is None
    # interrupted: the last gauge it saved, if any
    assert (
        _gauge(410, {"checkpoint_file": "wjl_checkpoint_u_ibz.mat"})
        == "wjl_checkpoint_u_ibz.mat"
    )
    assert _gauge(410, {"interrupted": True}) is None
    # any other failure, or no working directory
    assert _gauge(300, {"termination_reason": "iteration_limit"}) is None
    assert (
        _gauge(400, {"termination_reason": "iteration_limit"}, with_remote=False)
        is None
    )


def test_localization_restart(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
):
    """Test that an unfinished localization is continued from its last gauge, a limited number of times."""
    exit_code = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL

    def _workchain(**kwargs):
        inputs = generate_inputs_wannierjl_ibz()
        inputs.update(kwargs)
        workchain = generate_workchain(ENTRY_POINT, inputs)
        # the nnkp step, of which the localization takes the win file and the nnkp file
        calc_nnkp = orm.CalcJobNode(computer=fixture_localhost)
        for label, value in (
            ("structure", inputs["structure"]),
            ("parameters", orm.Dict({"num_iter": 300})),
            ("kpoints", inputs["nscf"]["kpoints"]),
        ):
            value.store()
            calc_nnkp.base.links.add_incoming(
                value, link_type=LinkType.INPUT_CALC, link_label=label
            )
        calc_nnkp.store()
        _finish(
            calc_nnkp,
            {"nnkp_file": orm.SinglefileData(io.BytesIO(b"content"))},
            link_type=LinkType.CREATE,
        )
        workchain.ctx.calc_nnkp = calc_nnkp
        return workchain

    def _remote(path):
        return generate_remote_data(computer=fixture_localhost, remote_path=path)

    workchain = _workchain()
    assert workchain.should_run_wannierjl() is True
    link_labels = []
    submit_wannierjl = workchain._submit_wannierjl

    def _submit(inputs, description):
        link_labels.append(inputs["metadata"]["call_link_label"])
        return submit_wannierjl(inputs, description)

    workchain._submit_wannierjl = _submit

    # 1. stopped at the iteration limit: continued from the gauge it wrote
    remote = _remote("/path/first")
    workchain.ctx.calc_wannierjl = _localization(
        fixture_localhost, remote, 400, {"termination_reason": "iteration_limit"}
    )
    assert workchain.inspect_wannierjl() is None
    assert workchain.should_run_wannierjl() is True
    assert workchain.ctx.localization_restarts == 1

    calculation = workchain.run_wannierjl()["calc_wannierjl"]
    assert calculation.inputs.initial_gauge.folder.uuid == remote.uuid
    assert calculation.inputs.initial_gauge.filename.value == "wjl_u_ibz.mat"
    assert calculation.inputs.commands.get_list()[0] == [
        "localize",
        "aiida",
        "--symmetric",
        "--max-iter",
        "300",
        "--checkpoint-interval",
        "1800",
        "--initial-gauge",
        "initial_gauge.mat",
    ]
    assert link_labels == ["wannierjl_restart_1"]

    # 2. interrupted by the time limit: continued from the gauge it saved
    remote = _remote("/path/second")
    workchain.ctx.calc_wannierjl = _localization(
        fixture_localhost,
        remote,
        410,
        {"interrupted": True, "checkpoint_file": "wjl_checkpoint_u_ibz.mat"},
    )
    assert workchain.inspect_wannierjl() is None
    assert workchain.ctx.localization_restarts == 2
    calculation = workchain.run_wannierjl()["calc_wannierjl"]
    assert calculation.inputs.initial_gauge.folder.uuid == remote.uuid
    assert calculation.inputs.initial_gauge.filename.value == "wjl_checkpoint_u_ibz.mat"
    assert link_labels == ["wannierjl_restart_1", "wannierjl_restart_2"]

    # 3. unfinished again: the maximum number of restarts, 2 by default, is reached
    workchain.ctx.calc_wannierjl = _localization(
        fixture_localhost,
        _remote("/path/third"),
        400,
        {"termination_reason": "iteration_limit"},
    )
    assert workchain.inspect_wannierjl() == exit_code
    assert workchain.ctx.localization_restarts == 2

    # an interrupted localization which saved no gauge is not continued
    workchain = _workchain()
    workchain.ctx.calc_wannierjl = _localization(
        fixture_localhost, _remote("/path/first"), 410, {"interrupted": True}
    )
    assert workchain.inspect_wannierjl() == exit_code

    # nor is any localization with `max_localization_restarts = 0`
    workchain = _workchain(max_localization_restarts=0)
    workchain.ctx.calc_wannierjl = _localization(
        fixture_localhost,
        _remote("/path/first"),
        400,
        {"termination_reason": "iteration_limit"},
    )
    assert workchain.inspect_wannierjl() == exit_code

    # a finished localization ends the loop
    workchain = _workchain()
    workchain.ctx.calc_wannierjl = _localization(
        fixture_localhost, _remote("/path/first"), 0, {}
    )
    assert workchain.inspect_wannierjl() is None
    assert workchain.should_run_wannierjl() is False


def _shifted_bands(bands, shift):
    """Return the `bands` with all their energies shifted by `shift` eV."""
    shifted = orm.BandsData()
    shifted.set_kpoints(bands.get_kpoints())
    shifted.set_bands(bands.get_bands() + shift, units="eV")
    return shifted


@pytest.fixture
def generate_scan_workchain(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    generate_bands_data,
    fixture_localhost,
):
    """Return a `WannierjlIbzWorkChain` at its localization step, with `optimize_disproj`."""

    def _generate_scan_workchain(**kwargs):
        inputs = generate_inputs_wannierjl_ibz()
        parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
        parameters.update({"dis_proj_max": 0.95, "dis_proj_min": 0.01})
        inputs["wannier90"]["wannier90"]["parameters"] = orm.Dict(parameters)
        inputs["reference_bands"] = generate_bands_data()
        inputs["optimize_disproj"] = True
        # With the scan, the files are not stashed after each localization: see the `stash` inputs
        inputs["wannierjl"]["metadata"]["options"].pop("stash")
        inputs.update(kwargs)
        workchain = generate_workchain(ENTRY_POINT, inputs)

        # the nnkp step, of which the localization takes the win file and the nnkp file
        parameters["fermi_energy"] = FERMI_ENERGY
        calc_nnkp = orm.CalcJobNode(computer=fixture_localhost)
        for label, value in (
            ("structure", inputs["structure"]),
            ("parameters", orm.Dict(parameters)),
            ("kpoints", inputs["nscf"]["kpoints"]),
        ):
            value.store()
            calc_nnkp.base.links.add_incoming(
                value, link_type=LinkType.INPUT_CALC, link_label=label
            )
        calc_nnkp.store()
        _finish(
            calc_nnkp,
            {"nnkp_file": orm.SinglefileData(io.BytesIO(b"content"))},
            link_type=LinkType.CREATE,
        )
        workchain.ctx.calc_nnkp = calc_nnkp
        return workchain

    return _generate_scan_workchain


def _link_label(calculation):
    """Return the call link label with which the workchain submitted the `calculation`."""
    return calculation.base.attributes.get("metadata_inputs")["metadata"][
        "call_link_label"
    ]


def _run_localization(
    workchain, computer, bands=None, exit_status=0, parameters=None
):
    """Run the localization steps of the outline once, mocking the end of the calculation.

    :return: the calculation, and what `inspect_wannierjl` returned.
    """
    assert workchain.should_run_wannierjl() is True
    calculation = workchain.run_wannierjl()["calc_wannierjl"]
    outputs = {"remote_folder": orm.RemoteData(computer=computer, remote_path="/path")}
    if bands is not None:
        outputs["interpolated_bands"] = bands
    if parameters is not None:
        outputs["output_parameters"] = orm.Dict(parameters)
    _finish(calculation, outputs, link_type=LinkType.CREATE, exit_status=exit_status)
    workchain.ctx.calc_wannierjl = calculation
    return calculation, workchain.inspect_wannierjl()


def test_threshold_scan(generate_scan_workchain, fixture_localhost):
    """Test that the localization is repeated with other thresholds until the bands are close enough."""
    workchain = generate_scan_workchain()
    reference = workchain.inputs.reference_bands
    nnkp_parameters = workchain.ctx.calc_nnkp.inputs.parameters

    # 1. the thresholds of the inputs: bands 50 meV away
    first, result = _run_localization(
        workchain, fixture_localhost, _shifted_bands(reference, 0.05)
    )
    assert result is None
    assert first.inputs.parameters.uuid == nnkp_parameters.uuid
    assert _link_label(first) == "wannierjl"
    assert workchain.should_run_wannierjl() is False
    assert workchain.inspect_localization() is None
    assert workchain.ctx.attempts[0]["bands_distance"] == pytest.approx(0.05)
    assert workchain.should_scan_thresholds() is True

    # 2. the first pair of the grid: Wannier.jl refuses it, e.g. too many frozen states
    workchain.prepare_threshold_scan()
    assert workchain.should_run_wannierjl() is True
    second, result = _run_localization(workchain, fixture_localhost, exit_status=300)
    assert result is None
    parameters = second.inputs.parameters.get_dict()
    assert (parameters["dis_proj_max"], parameters["dis_proj_min"]) == (0.99, 0.02)
    # only the thresholds differ
    expected = nnkp_parameters.get_dict()
    expected.update({"dis_proj_max": 0.99, "dis_proj_min": 0.02})
    assert parameters == expected
    assert _link_label(second) == "wannierjl_scan_1"
    assert "initial_gauge" not in second.inputs
    assert workchain.should_run_wannierjl() is False
    workchain.inspect_localization()
    assert workchain.ctx.attempts[1]["exit_status"] == 300
    assert workchain.ctx.attempts[1]["bands_distance"] is None
    assert workchain.should_scan_thresholds() is True

    # 3. the next pair: bands 4 meV away, within the threshold
    workchain.prepare_threshold_scan()
    bands = _shifted_bands(reference, 0.004)
    third, result = _run_localization(workchain, fixture_localhost, bands)
    assert result is None
    parameters = third.inputs.parameters.get_dict()
    assert (parameters["dis_proj_max"], parameters["dis_proj_min"]) == (0.95, 0.02)
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is False

    assert workchain.results() is None
    outputs = workchain.outputs
    assert outputs["band_structure"].uuid == bands.uuid
    assert outputs["bands_distance"].value == pytest.approx(0.004)
    assert (
        outputs["wannierjl"]["remote_folder"].uuid == third.outputs.remote_folder.uuid
    )
    scan = outputs["threshold_scan"].get_dict()
    assert scan["best"] == 2
    assert (scan["dis_proj_max"], scan["dis_proj_min"]) == (0.95, 0.02)
    assert scan["reached_threshold"] is True
    assert [attempt["calculation"] for attempt in scan["attempts"]] == [
        first.uuid,
        second.uuid,
        third.uuid,
    ]


def test_threshold_scan_keeps_best(generate_scan_workchain, fixture_localhost):
    """Test that the best localization is kept when no pair of the grid is within the threshold."""
    workchain = generate_scan_workchain(
        optimize_disprojmax_range=[0.95, 0.9], optimize_disprojmin_range=[0.01]
    )
    reference = workchain.inputs.reference_bands

    best_bands = _shifted_bands(reference, 0.02)
    first, _ = _run_localization(workchain, fixture_localhost, best_bands)
    workchain.inspect_localization()
    # (0.95, 0.01) is that of the inputs: one pair left
    assert workchain.should_scan_thresholds() is True
    workchain.prepare_threshold_scan()
    second, _ = _run_localization(
        workchain, fixture_localhost, _shifted_bands(reference, 0.03)
    )
    assert second.inputs.parameters["dis_proj_max"] == 0.9
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is False

    assert workchain.results() is None
    outputs = workchain.outputs
    assert outputs["band_structure"].uuid == best_bands.uuid
    assert outputs["bands_distance"].value == pytest.approx(0.02)
    assert (
        outputs["wannierjl"]["remote_folder"].uuid == first.outputs.remote_folder.uuid
    )
    assert outputs["threshold_scan"]["best"] == 0
    assert outputs["threshold_scan"]["reached_threshold"] is False
    # the win parameters of the kept localization are again those of the workchain
    assert workchain.ctx.win_parameters.uuid == first.inputs.parameters.uuid
    assert workchain.ctx.calc_wannierjl.uuid == first.uuid


def test_threshold_scan_failures(generate_scan_workchain, fixture_localhost):
    """Test the failures with `optimize_disproj`: all the pairs fail, or the job itself fails."""
    exit_code = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL

    # not converged for a reason other than the iteration limit, with all the pairs
    workchain = generate_scan_workchain(
        optimize_disprojmax_range=[0.95, 0.9], optimize_disprojmin_range=[0.01]
    )
    not_converged = {"termination_reason": "vanishing_overlap"}
    _, result = _run_localization(
        workchain, fixture_localhost, exit_status=400, parameters=not_converged
    )
    assert result is None
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is True
    workchain.prepare_threshold_scan()
    _, result = _run_localization(
        workchain, fixture_localhost, exit_status=400, parameters=not_converged
    )
    assert result is None
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is False
    assert workchain.results() == exit_code

    # interrupted without a gauge to continue from: other thresholds would not help
    workchain = generate_scan_workchain()
    _, result = _run_localization(
        workchain, fixture_localhost, exit_status=410, parameters={"interrupted": True}
    )
    assert result == exit_code

    # without `optimize_disproj`, a refused localization stops the workchain, as before
    workchain = generate_scan_workchain(optimize_disproj=False)
    _, result = _run_localization(workchain, fixture_localhost, exit_status=300)
    assert result == exit_code


def test_validate_threshold_scan_inputs(
    generate_inputs_wannierjl_ibz, generate_bands_data
):
    """Test the validation of the inputs of the scan of the thresholds."""

    def _inputs(with_thresholds=True, **kwargs):
        inputs = generate_inputs_wannierjl_ibz()
        # With the scan, the files are not stashed after each localization: see the `stash` inputs
        inputs["wannierjl"]["metadata"]["options"].pop("stash")
        if with_thresholds:
            parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
            parameters.update({"dis_proj_max": 0.95, "dis_proj_min": 0.01})
            inputs["wannier90"]["wannier90"]["parameters"] = orm.Dict(parameters)
        inputs["reference_bands"] = generate_bands_data()
        inputs["optimize_disproj"] = orm.Bool(True)
        inputs["optimize_disprojmax_range"] = orm.List([0.99, 0.95])
        inputs["optimize_disprojmin_range"] = orm.List([0.02, 0.01])
        inputs["optimize_bands_distance_threshold"] = orm.Float(0.01)
        inputs.update(kwargs)
        return inputs

    assert validate_inputs(_inputs()) is None
    # the inputs of a builder, without the defaults
    inputs = _inputs()
    for key in (
        "optimize_disprojmax_range",
        "optimize_disprojmin_range",
        "optimize_bands_distance_threshold",
    ):
        inputs.pop(key)
    assert validate_inputs(inputs) is None

    inputs = _inputs()
    inputs.pop("reference_bands")
    assert "needs the `reference_bands`" in validate_inputs(inputs)
    # not asked for: nothing to validate
    inputs["optimize_disproj"] = orm.Bool(False)
    assert validate_inputs(inputs) is None

    assert "needs dis_proj_max and dis_proj_min" in validate_inputs(
        _inputs(with_thresholds=False)
    )
    assert "`optimize_disprojmax_range` must be a list of numbers" in validate_inputs(
        _inputs(optimize_disprojmax_range=orm.List([1.2]))
    )
    assert "`optimize_disprojmin_range` must be a list of numbers" in validate_inputs(
        _inputs(optimize_disprojmin_range=orm.List([]))
    )
    assert "`optimize_bands_distance_threshold` must be positive" in validate_inputs(
        _inputs(optimize_bands_distance_threshold=orm.Float(0.0))
    )


def test_validate_restart_inputs(generate_inputs_wannierjl_ibz):
    """Test the validation of the inputs of the restarts of the localization."""
    for key in ("max_localization_restarts", "checkpoint_interval"):
        inputs = generate_inputs_wannierjl_ibz()
        inputs[key] = orm.Int(-1)
        assert f"`{key}` must not be negative" in validate_inputs(inputs)
        inputs[key] = orm.Int(0)
        assert validate_inputs(inputs) is None


# Two Si with the projectors 2s, 2p, 3s, 3p each: the 2s and 2p are taken as the semicore shells
SEMICORE_SHELLS = {
    "num_projectors": 16,
    "shells": [
        {"kind": "Si", "label": "2S", "projectors": [1, 9]},
        {"kind": "Si", "label": "2P", "projectors": [2, 3, 4, 10, 11, 12]},
    ],
}
NNKP_CONTENT = """\
begin auto_projections
8
0
end auto_projections

begin exclude_bands
8
1
2
3
4
5
6
7
8
end exclude_bands
"""


def _semicore_inputs(generate_inputs_wannierjl_ibz):
    """Return inputs which exclude the 2s and 2p of both Si, as the 8 lowest bands."""
    inputs = generate_inputs_wannierjl_ibz()
    inputs["semicore_shells"] = orm.Dict(SEMICORE_SHELLS)
    inputs["pw2wannier90"]["pw2wannier90"]["parameters"] = orm.Dict(
        {
            "inputpp": {
                "atom_proj": True,
                "irr_bz": True,
                "atom_proj_exclude": [1, 2, 3, 4, 9, 10, 11, 12],
                "atom_proj_frozen": [5, 13],
            }
        }
    )
    parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
    parameters.update(
        {"num_wann": 8, "num_bands": 10, "exclude_bands": list(range(1, 9))}
    )
    parameters.pop("dis_froz_max")
    inputs["wannier90"]["wannier90"]["parameters"] = orm.Dict(parameters)
    return inputs


def _finished_nnkp(computer, inputs):
    """Return a finished nnkp `CalcJobNode` with the structure and k-points of the `inputs`."""
    calc_nnkp = orm.CalcJobNode(computer=computer)
    for label, value in (
        ("structure", inputs["structure"]),
        ("parameters", orm.Dict({"num_iter": 300})),
        ("kpoints", inputs["nscf"]["kpoints"]),
    ):
        value.store()
        calc_nnkp.base.links.add_incoming(
            value, link_type=LinkType.INPUT_CALC, link_label=label
        )
    calc_nnkp.store()
    _finish(
        calc_nnkp,
        {"nnkp_file": orm.SinglefileData(io.BytesIO(b"content"))},
        link_type=LinkType.CREATE,
    )
    return calc_nnkp


def test_fit_resources_to_fft_planes():
    """The MPI processes are reduced to the planes of the FFT grid, keeping the machines."""
    one_node = {"num_machines": 1, "num_mpiprocs_per_machine": 48}
    assert fit_resources_to_fft_planes(one_node, 32) == {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 32,
    }
    assert fit_resources_to_fft_planes(one_node, 48) is None
    assert fit_resources_to_fft_planes(one_node, 288) is None
    assert fit_resources_to_fft_planes(
        {"num_machines": 2, "num_mpiprocs_per_machine": 48, "tot_num_mpiprocs": 96}, 36
    ) == {"num_machines": 2, "num_mpiprocs_per_machine": 18}
    assert fit_resources_to_fft_planes({"tot_num_mpiprocs": 48}, 36) == {
        "tot_num_mpiprocs": 36
    }
    assert fit_resources_to_fft_planes({"num_machines": 4, "num_mpiprocs_per_machine": 1}, 2) == {
        "num_machines": 4,
        "num_mpiprocs_per_machine": 1,
    }


def test_pw2wannier90_processes_fit_fft(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
):
    """pw2wannier90 runs with at most as many processes as the FFT grid of the nscf has planes."""
    inputs = generate_inputs_wannierjl_ibz()
    inputs["pw2wannier90"]["pw2wannier90"]["metadata"]["options"]["resources"] = {
        "num_machines": 1,
        "num_mpiprocs_per_machine": 48,
    }
    workchain = generate_workchain(ENTRY_POINT, inputs)
    workchain.ctx.current_folder = generate_remote_data(
        computer=fixture_localhost, remote_path="/path/nscf"
    )
    workchain.ctx.calc_nnkp = _finished_nnkp(fixture_localhost, inputs)

    def _resources(grid):
        nscf = orm.WorkflowNode()
        parameters = {} if grid is None else {"smooth_fft_grid": grid, "fft_grid": [64, 64, 64]}
        _finish(nscf.store(), {"output_parameters": orm.Dict(parameters)})
        workchain.ctx.workchain_nscf = nscf
        options = workchain.prepare_pw2wannier90_inputs()["pw2wannier90"]["metadata"]["options"]
        return options["resources"]["num_mpiprocs_per_machine"]

    assert _resources([32, 32, 32]) == 32
    assert _resources([50, 50, 60]) == 48
    assert _resources(None) == 48


def test_outline_semicore(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """The semicore shells are excluded with the bands which carry them, if these are the same at all k."""
    import numpy as np

    inputs = _semicore_inputs(generate_inputs_wannierjl_ibz)
    workchain = generate_workchain(ENTRY_POINT, inputs)
    assert workchain.setup() is None
    assert workchain.should_select_semicore() is True

    def _remote(path):
        return generate_remote_data(computer=fixture_localhost, remote_path=path)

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

    nscf_workchain = workchain.run_nscf()["workchain_nscf"]
    remote_nscf = _remote("/path/nscf")
    _finish(
        nscf_workchain,
        {
            "remote_folder": remote_nscf,
            "output_parameters": orm.Dict(
                {"number_of_electrons": 24.0, "number_of_bands": 18}
            ),
        },
    )
    workchain.ctx.workchain_nscf = nscf_workchain
    assert workchain.inspect_nscf() is None

    calc_nnkp = workchain.run_nnkp()["calc_nnkp"]
    nnkp_file = orm.SinglefileData(io.BytesIO(NNKP_CONTENT.encode()))
    _finish(calc_nnkp, {"nnkp_file": nnkp_file}, link_type=LinkType.CREATE)
    workchain.ctx.calc_nnkp = calc_nnkp
    assert workchain.inspect_nnkp() is None

    # The amn of the semicore projectors only, on the 12 occupied bands
    calc_semicore = workchain.run_semicore_character()["calc_semicore"]
    assert calc_semicore.process_label == "Pw2wannier90AmnCalculation"
    assert calc_semicore.inputs.parent_folder.uuid == remote_nscf.uuid
    inputpp = calc_semicore.inputs.parameters.get_dict()["inputpp"]
    assert inputpp["atom_proj_exclude"] == [5, 6, 7, 8, 13, 14, 15, 16]
    assert inputpp["write_mmn"] is False
    assert "atom_proj_frozen" not in inputpp
    character_nnkp = calc_semicore.inputs.nnkp_file.get_content()
    assert "begin exclude_bands\n6\n13\n14\n15\n16\n17\n18\nend exclude_bands" in character_nnkp
    assert calc_semicore.get_option("max_wallclock_seconds") <= 3600

    # 2s: bands 3-4 at both k-points (above two valence bands); 2p: not the same bands at both k
    num_kpoints, num_bands = 2, 12
    weights = np.full((num_kpoints, num_bands, 4), 0.01)
    for k, p_bands in enumerate(([5, 6, 7], [5, 6, 8])):
        for group, bands in ((0, [3]), (2, [4]), (1, p_bands), (3, p_bands)):
            for band in bands:
                weights[k, band - 1, group] = 0.9
    character = orm.ArrayData()
    character.set_array("weights", weights)
    character.set_array("group_of_column", np.array([0, 1, 1, 1, 2, 3, 3, 3]))
    _finish(calc_semicore, {"character": character}, link_type=LinkType.CREATE)
    workchain.ctx.calc_semicore = calc_semicore
    assert workchain.inspect_semicore_character() is None

    selection = workchain.ctx.semicore_selection.get_dict()
    assert [shell["excluded"] for shell in selection["shells"]] == [True, False]
    assert selection["exclude_bands"] == [3, 4]
    assert selection["atom_proj_exclude"] == [1, 9]
    assert (selection["num_wann"], selection["num_bands"]) == (14, 16)

    # pw2wannier90 with the selected exclusion
    pw2wan_workchain = workchain.run_pw2wannier90()["workchain_pw2wannier90"]
    pw2wan_inputs = pw2wan_workchain.inputs.pw2wannier90
    inputpp = get_namelist(pw2wan_inputs.parameters.get_dict(), "inputpp")
    assert inputpp["atom_proj_exclude"] == [1, 9]
    assert inputpp["atom_proj_frozen"] == [5, 13]
    content = pw2wan_inputs.nnkp_file.get_content()
    assert "begin exclude_bands\n2\n3\n4\nend exclude_bands" in content
    assert "begin auto_projections\n14\n0" in content
    remote_ibz = _remote("/path/pw2wannier90")
    _finish(pw2wan_workchain, {"remote_folder": remote_ibz})
    workchain.ctx.workchain_pw2wannier90 = pw2wan_workchain
    assert workchain.inspect_pw2wannier90() is None

    # The localization has the win parameters and the nnkp of the selected exclusion
    calc_wannierjl = workchain.run_wannierjl()["calc_wannierjl"]
    parameters = calc_wannierjl.inputs.parameters.get_dict()
    assert parameters["exclude_bands"] == [3, 4]
    assert (parameters["num_wann"], parameters["num_bands"]) == (14, 16)
    assert parameters["fermi_energy"] == FERMI_ENERGY
    assert calc_wannierjl.inputs.nnkp_file.uuid == pw2wan_inputs.nnkp_file.uuid

    _finish(
        calc_wannierjl,
        {
            "remote_folder": _remote("/path/wannierjl"),
            "interpolated_bands": generate_bands_data(),
        },
        link_type=LinkType.CREATE,
    )
    workchain.ctx.calc_wannierjl = calc_wannierjl
    assert workchain.inspect_wannierjl() is None
    assert workchain.inspect_localization() is None
    assert workchain.should_scan_thresholds() is False
    assert workchain.results() is None
    assert workchain.outputs["semicore_selection"].uuid == workchain.ctx.semicore_selection.uuid


def test_semicore_failure(
    generate_workchain, generate_inputs_wannierjl_ibz, fixture_localhost
):
    """A failed calculation of the character stops the workchain."""
    workchain = generate_workchain(
        ENTRY_POINT, _semicore_inputs(generate_inputs_wannierjl_ibz)
    )
    node = orm.CalcJobNode(computer=fixture_localhost)
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(361)
    node.store()
    workchain.ctx.calc_semicore = node
    assert (
        workchain.inspect_semicore_character()
        == WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_SEMICORE
    )


def test_validate_semicore_inputs(generate_inputs_wannierjl_ibz):
    """The semicore shells must be those which the inputs exclude."""
    inputs = _semicore_inputs(generate_inputs_wannierjl_ibz)
    assert validate_inputs(inputs) is None

    def _check(message, modify):
        inputs = _semicore_inputs(generate_inputs_wannierjl_ibz)
        modify(inputs)
        result = validate_inputs(inputs)
        assert result is not None and message in result, result

    def _set_exclude(inputs, excluded):
        parameters = inputs["pw2wannier90"]["pw2wannier90"]["parameters"].get_dict()
        parameters["inputpp"]["atom_proj_exclude"] = excluded
        inputs["pw2wannier90"]["pw2wannier90"]["parameters"] = orm.Dict(parameters)

    def _set_bands(inputs, bands):
        parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
        parameters["exclude_bands"] = bands
        inputs["wannier90"]["wannier90"]["parameters"] = orm.Dict(parameters)

    _check("`atom_proj_exclude`", lambda inputs: _set_exclude(inputs, [1, 9]))
    _check("`exclude_bands`", lambda inputs: _set_bands(inputs, [1, 2]))
    _check("`kpoint_path` or `bands_kpoints`", lambda inputs: inputs.pop("bands_kpoints"))
    _check("requires the nscf", lambda inputs: inputs.pop("nscf"))

    # Besides the semicore bands, only the highest bands of the nscf may be excluded
    def _set_highest(inputs, bands, nbnd=18):
        parameters = inputs["nscf"]["pw"]["parameters"].get_dict()
        parameters.setdefault("SYSTEM", {})["nbnd"] = nbnd
        inputs["nscf"]["pw"]["parameters"] = orm.Dict(parameters)
        _set_bands(inputs, list(range(1, 9)) + bands)

    inputs = _semicore_inputs(generate_inputs_wannierjl_ibz)
    _set_highest(inputs, [17, 18])
    assert validate_inputs(inputs) is None
    _check("highest bands of the nscf", lambda inputs: _set_highest(inputs, [16, 17]))
    _check("highest bands of the nscf", lambda inputs: _set_highest(inputs, [17, 18], nbnd=20))


def test_exclude_highest_bands():
    """The highest bands of the nscf are added to the `exclude_bands`, and `num_bands` lowered."""

    def _builder():
        builder = WannierjlIbzWorkChain.get_builder()
        builder.nscf.pw.parameters = orm.Dict({"SYSTEM": {"nbnd": 18}})
        builder.wannier90.wannier90.parameters = orm.Dict(
            {"num_wann": 4, "num_bands": 10, "exclude_bands": list(range(1, 9))}
        )
        return builder

    builder = _builder()
    exclude_highest_bands(builder, 0)
    assert builder.wannier90.wannier90.parameters.get_dict()["num_bands"] == 10

    exclude_highest_bands(builder, 2)
    parameters = builder.wannier90.wannier90.parameters.get_dict()
    assert parameters["num_bands"] == 8
    assert parameters["exclude_bands"] == list(range(1, 9)) + [17, 18]
    assert parameters["num_wann"] == 4

    with pytest.raises(ValueError, match="already excluded"):
        exclude_highest_bands(builder, 2)
    with pytest.raises(ValueError, match="Wannier functions"):
        exclude_highest_bands(_builder(), 6)

    builder = _builder()
    builder.nscf.pw.parameters = orm.Dict({"SYSTEM": {"nbnd": 30}})
    with pytest.raises(ValueError, match="is not the `num_bands`"):
        exclude_highest_bands(builder, 2)


# Two Si with a 3s (base) and a 4s (added) projector each
PROJECTOR_SHELLS = {
    "num_projectors": 4,
    "shells": [
        {"kind": "Si", "label": "3S", "added": False, "projectors": [1, 3]},
        {"kind": "Si", "label": "4S", "added": True, "projectors": [2, 4]},
    ],
}


def _shell_scores(score):
    """Return the output of `wannier projector-shells` for the `PROJECTOR_SHELLS`, the 4s with the `score`."""
    state = {"band": 2, "kpoint": 1, "energy": 1.5}
    return {
        "n_projectors": 4,
        "energy_max": 6.66929678,
        "shells": [
            {"projectors": [1, 3], "score": 0.9, **state},
            {"projectors": [2, 4], "score": score, **state},
        ],
    }


def _projector_workchain(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """Return a workchain with `projector_shells`, up to the end of the pw2wannier90 step."""
    inputs = generate_inputs_wannierjl_ibz()
    inputs["projector_shells"] = orm.Dict(deepcopy(PROJECTOR_SHELLS))
    workchain = generate_workchain(ENTRY_POINT, inputs)
    assert workchain.setup() is None
    assert workchain.should_select_projectors() is True

    def _remote(path):
        return generate_remote_data(computer=fixture_localhost, remote_path=path)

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

    nscf_workchain = workchain.run_nscf()["workchain_nscf"]
    _finish(nscf_workchain, {"remote_folder": _remote("/path/nscf")})
    workchain.ctx.workchain_nscf = nscf_workchain
    assert workchain.inspect_nscf() is None

    calc_nnkp = workchain.run_nnkp()["calc_nnkp"]
    # The frozen window is lowered to the top of the 4 lowest bands
    parameters = calc_nnkp.inputs.parameters.get_dict()
    assert parameters["num_wann"] == 4
    assert parameters["dis_froz_max"] == pytest.approx(6.66929678)
    nnkp_file = orm.SinglefileData(io.BytesIO(b"content"))
    _finish(calc_nnkp, {"nnkp_file": nnkp_file}, link_type=LinkType.CREATE)
    workchain.ctx.calc_nnkp = calc_nnkp
    assert workchain.inspect_nnkp() is None

    # pw2wannier90 writes raw projections and the overlaps of the projectors
    pw2wan_workchain = workchain.run_pw2wannier90()["workchain_pw2wannier90"]
    inputpp = get_namelist(
        pw2wan_workchain.inputs.pw2wannier90.parameters.get_dict(), "inputpp"
    )
    assert inputpp["atom_proj_ortho"] is False
    assert inputpp["atom_proj_write_ovl"] is True
    remote_ibz = _remote("/path/pw2wannier90")
    _finish(pw2wan_workchain, {"remote_folder": remote_ibz})
    workchain.ctx.workchain_pw2wannier90 = pw2wan_workchain
    assert workchain.inspect_pw2wannier90() is None

    # The scores of the shells, from the files of pw2wannier90 and the win of the nnkp step
    calc_shells = workchain.run_projector_shells()["calc_projector_shells"]
    assert calc_shells.inputs.commands.get_list() == [
        ["projector-shells", "aiida", "--symmetric"]
    ]
    assert calc_shells.inputs.remote_input_folder.uuid == remote_ibz.uuid
    assert calc_shells.inputs.parameters.get_dict() == parameters
    assert calc_shells.get_option("max_wallclock_seconds") <= 1800
    assert "stash" not in calc_shells.get_options()
    return workchain, calc_shells, _remote


def test_outline_projector_selection(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """An added shell with a low score is left out of the Wannierization, with `select_projections`."""
    workchain, calc_shells, _remote = _projector_workchain(
        generate_workchain,
        generate_inputs_wannierjl_ibz,
        fixture_localhost,
        generate_remote_data,
        generate_bands_data,
    )
    _finish(
        calc_shells,
        {"projector_shells": orm.Dict(_shell_scores(0.05))},
        link_type=LinkType.CREATE,
    )
    workchain.ctx.calc_projector_shells = calc_shells
    assert workchain.inspect_projector_shells() is None

    selection = workchain.ctx.projector_selection.get_dict()
    assert selection["select_projections"] == "1, 3"
    assert selection["num_wann"] == 2
    assert [shell["kept"] for shell in selection["shells"]] == [True, False]

    # The localization wannierizes the two 3s, with the frozen window lowered below the 3rd band
    calc_wannierjl = workchain.run_wannierjl()["calc_wannierjl"]
    parameters = calc_wannierjl.inputs.parameters.get_dict()
    assert parameters["num_wann"] == 2
    assert parameters["num_bands"] == 5
    assert parameters["select_projections"] == "1, 3"
    assert parameters["dis_froz_max"] == pytest.approx(1.82242466 - 1e-4)
    assert parameters["fermi_energy"] == FERMI_ENERGY
    assert calc_wannierjl.inputs.nnkp_file.uuid == workchain.ctx.calc_nnkp.outputs.nnkp_file.uuid

    _finish(
        calc_wannierjl,
        {
            "remote_folder": _remote("/path/wannierjl"),
            "interpolated_bands": generate_bands_data(),
        },
        link_type=LinkType.CREATE,
    )
    workchain.ctx.calc_wannierjl = calc_wannierjl
    assert workchain.inspect_wannierjl() is None
    assert workchain.inspect_localization() is None
    assert workchain.should_scan_thresholds() is False
    assert workchain.results() is None
    assert workchain.outputs["projector_selection"].uuid == workchain.ctx.projector_selection.uuid
    assert "projector_shells" in workchain.outputs["wannierjl_projector_shells"]


def test_projector_selection_all_kept(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """With all the shells kept the win parameters are those of the nnkp step."""
    workchain, calc_shells, _ = _projector_workchain(
        generate_workchain,
        generate_inputs_wannierjl_ibz,
        fixture_localhost,
        generate_remote_data,
        generate_bands_data,
    )
    _finish(
        calc_shells,
        {"projector_shells": orm.Dict(_shell_scores(0.1))},
        link_type=LinkType.CREATE,
    )
    workchain.ctx.calc_projector_shells = calc_shells
    assert workchain.inspect_projector_shells() is None
    assert workchain.ctx.projector_selection["select_projections"] is None
    assert "win_parameters" not in workchain.ctx

    calc_wannierjl = workchain.run_wannierjl()["calc_wannierjl"]
    parameters = calc_wannierjl.inputs.parameters.get_dict()
    assert parameters["num_wann"] == 4
    assert "select_projections" not in parameters
    assert parameters == workchain.ctx.calc_nnkp.inputs.parameters.get_dict()


def test_projector_selection_failures(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """A failed calculation of the scores, or shells which are not those of the files, stop the workchain."""
    workchain, calc_shells, _ = _projector_workchain(
        generate_workchain,
        generate_inputs_wannierjl_ibz,
        fixture_localhost,
        generate_remote_data,
        generate_bands_data,
    )
    scores = _shell_scores(0.05)
    scores["shells"][1]["projectors"] = [2]
    scores["shells"].append(dict(scores["shells"][1], projectors=[4]))
    _finish(
        calc_shells,
        {"projector_shells": orm.Dict(scores)},
        link_type=LinkType.CREATE,
    )
    workchain.ctx.calc_projector_shells = calc_shells
    exit_code = workchain.inspect_projector_shells()
    assert exit_code.status == 560
    assert "Si 4S are not a shell of the orb file" in exit_code.message
    assert "projector_selection" not in workchain.ctx

    node = orm.CalcJobNode(computer=fixture_localhost)
    node.set_process_state(ProcessState.FINISHED)
    node.set_exit_status(300)
    node.store()
    workchain.ctx.calc_projector_shells = node
    assert (
        workchain.inspect_projector_shells()
        == WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_PROJECTOR_SHELLS
    )


def test_validate_projector_inputs(generate_inputs_wannierjl_ibz):
    """The projector shells must be those of the projectors of the inputs."""

    def _inputs():
        inputs = generate_inputs_wannierjl_ibz()
        inputs["projector_shells"] = orm.Dict(deepcopy(PROJECTOR_SHELLS))
        return inputs

    assert validate_inputs(_inputs()) is None

    def _check(message, modify):
        inputs = _inputs()
        modify(inputs)
        result = validate_inputs(inputs)
        assert result is not None and message in result, result

    def _set_shells(inputs, modify):
        shells = inputs["projector_shells"].get_dict()
        modify(shells)
        inputs["projector_shells"] = orm.Dict(shells)

    def _set_num_wann(inputs):
        parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
        parameters["num_wann"] = 2
        inputs["wannier90"]["wannier90"]["parameters"] = orm.Dict(parameters)

    def _no_added(shells):
        shells["shells"][1]["added"] = False

    def _missing(shells):
        shells["shells"][1]["projectors"] = [2]

    _check("`kpoint_path` or `bands_kpoints`", lambda inputs: inputs.pop("bands_kpoints"))
    _check("no added shell", lambda inputs: _set_shells(inputs, _no_added))
    _check("each of its `num_projectors`", lambda inputs: _set_shells(inputs, _missing))
    _check("`num_wann = 2`", _set_num_wann)
    _check(
        "between 0 and 1",
        lambda inputs: inputs.update({"projector_score_threshold": orm.Float(1.5)}),
    )


STASH_ENTRY_POINT = "wannier90_workflows.wannierjl_stash"


@pytest.fixture
def generate_inputs_stash(fixture_code):
    """Return the `stash` inputs of the `WannierjlIbzWorkChain`."""

    def _generate_inputs_stash(**stash):
        from aiida_quantumespresso.utils.resources import get_default_options

        options = get_default_options()
        options["stash"] = {"target_base": "/stash", **stash}
        return {
            "code": fixture_code(STASH_ENTRY_POINT),
            "metadata": {"options": options},
        }

    return _generate_inputs_stash


def _finish_stash(calculation, computer, exit_status=0):
    """Mock the end of the `WannierjlStashCalculation`."""
    from aiida.common.datastructures import StashMode

    outputs = {
        "remote_folder": orm.RemoteData(computer=computer, remote_path="/path/stash"),
        "remote_stash": orm.RemoteStashFolderData(
            computer=computer,
            target_basepath="/stash/ab/cd/ef",
            stash_mode=StashMode.COPY,
            source_list=["overlaps", "model"],
        ),
    }
    if exit_status == 0:
        outputs["output_parameters"] = orm.Dict({"finished": True, "size": 10})
    _finish(calculation, outputs, link_type=LinkType.CREATE, exit_status=exit_status)


def test_stash(generate_scan_workchain, generate_inputs_stash, fixture_localhost):
    """Test that only the localization which is kept is stashed, once, after the scan."""
    workchain = generate_scan_workchain(
        optimize_disprojmax_range=[0.95, 0.9],
        optimize_disprojmin_range=[0.01],
        stash=generate_inputs_stash(),
    )
    reference = workchain.inputs.reference_bands

    best_bands = _shifted_bands(reference, 0.02)
    first, _ = _run_localization(workchain, fixture_localhost, best_bands)
    assert "stash" not in first.get_options()
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is True
    workchain.prepare_threshold_scan()
    second, _ = _run_localization(
        workchain, fixture_localhost, _shifted_bands(reference, 0.03)
    )
    assert "stash" not in second.get_options()
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is False

    # the first localization is the best one, not the last one
    assert workchain.should_run_stash() is True
    calc_stash = workchain.run_stash()["calc_stash"]
    assert calc_stash.process_label == "WannierjlStashCalculation"
    assert _link_label(calc_stash) == "stash"
    assert calc_stash.inputs.source_folder.uuid == first.outputs.remote_folder.uuid
    assert calc_stash.inputs.folders.get_dict() == {
        "overlaps": ["aiida.immn", "aiida.iamn"],
        "model": [
            "wjl_tb.h5",
            "wjl_u_ibz.mat",
            "aiida.ieig",
            "aiida.isym",
            "aiida.nnkp",
            "aiida.win",
            "aiida.orb",
        ],
    }
    assert calc_stash.inputs.uncompressed.get_list() == ["wjl_tb.h5"]
    assert calc_stash.get_options()["stash"] == {
        "target_base": "/stash",
        "source_list": ["overlaps", "model"],
        "stash_mode": "copy",
    }

    _finish_stash(calc_stash, fixture_localhost)
    workchain.ctx.calc_stash = calc_stash
    assert workchain.inspect_stash() is None

    assert workchain.results() is None
    outputs = workchain.outputs
    assert outputs["band_structure"].uuid == best_bands.uuid
    assert (
        outputs["wannierjl"]["remote_folder"].uuid == first.outputs.remote_folder.uuid
    )
    assert (
        outputs["stash"]["remote_stash"].uuid == calc_stash.outputs.remote_stash.uuid
    )
    assert outputs["stash"]["output_parameters"]["size"] == 10


def test_stash_failed(generate_scan_workchain, generate_inputs_stash, fixture_localhost):
    """Test a stash which fails: the results are in the outputs, with the exit code of the stash."""
    workchain = generate_scan_workchain(stash=generate_inputs_stash())
    bands = _shifted_bands(workchain.inputs.reference_bands, 0.004)
    _run_localization(workchain, fixture_localhost, bands)
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is False

    assert workchain.should_run_stash() is True
    calc_stash = workchain.run_stash()["calc_stash"]
    _finish_stash(calc_stash, fixture_localhost, exit_status=300)
    workchain.ctx.calc_stash = calc_stash
    assert workchain.inspect_stash() is None

    exit_code = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_STASH
    assert workchain.results() == exit_code
    outputs = workchain.outputs
    assert outputs["band_structure"].uuid == bands.uuid
    assert outputs["bands_distance"].value == pytest.approx(0.004)
    assert "stash" not in outputs


def test_stash_no_localization(
    generate_scan_workchain, generate_inputs_stash, fixture_localhost
):
    """Test that nothing is stashed when all the localizations failed."""
    workchain = generate_scan_workchain(
        optimize_disprojmax_range=[0.95],
        optimize_disprojmin_range=[0.01],
        stash=generate_inputs_stash(),
    )
    _run_localization(workchain, fixture_localhost, exit_status=300)
    workchain.inspect_localization()
    assert workchain.should_scan_thresholds() is False
    assert workchain.should_run_stash() is False
    exit_code = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_WANNIERJL
    assert workchain.results() == exit_code


def test_get_stash_folders(
    generate_workchain, generate_inputs_wannierjl_ibz, generate_inputs_stash
):
    """Test the default folders of the stash: only the files which the workchain writes."""

    def _folders(write_spn=False, select_projectors=False, **kwargs):
        inputs = generate_inputs_wannierjl_ibz()
        inputs["wannierjl"]["metadata"]["options"].pop("stash")
        inputs["stash"] = generate_inputs_stash()
        if write_spn:
            pw2wannier90 = inputs["pw2wannier90"]["pw2wannier90"]
            parameters = pw2wannier90["parameters"].get_dict()
            get_namelist(parameters, "inputpp")["write_spn"] = True
            pw2wannier90["parameters"] = orm.Dict(parameters)
        inputs.update(kwargs)
        workchain = generate_workchain(ENTRY_POINT, inputs)
        if select_projectors:
            workchain.should_select_projectors = lambda: True
        return workchain.get_stash_folders()

    small = ["aiida.ieig", "aiida.isym", "aiida.nnkp", "aiida.win", "aiida.orb"]
    assert _folders() == {
        "overlaps": ["aiida.immn", "aiida.iamn"],
        "model": ["wjl_tb.h5", "wjl_u_ibz.mat", *small],
    }
    # the production runs: spin-orbit, and the projectors selected from a large set
    assert _folders(write_spn=True, select_projectors=True)["overlaps"] == [
        "aiida.immn",
        "aiida.ispn",
        "aiida.iamn",
        "aiida.iaovl",
    ]
    # the text model is converted to HDF5 by `tb2h5`, which is in the inputs of the fixture
    assert _folders(tb_format="dat")["model"][0] == "wjl_tb.h5"

    inputs = generate_inputs_wannierjl_ibz()
    inputs["wannierjl"].pop("tb2h5")
    inputs["wannierjl"]["metadata"]["options"].pop("stash")
    folders = _folders(tb_format="dat", wannierjl=inputs["wannierjl"])
    assert folders["model"] == ["wjl_tb.dat", "wjl_wsvec.dat", "wjl_u_ibz.mat", *small]


def test_validate_stash_inputs(
    generate_inputs_wannierjl_ibz, generate_inputs_stash, generate_bands_data
):
    """Test the validation of the stash options."""

    def _message(stash=None, keep_stash_each=False, **kwargs):
        inputs = generate_inputs_wannierjl_ibz()
        if not keep_stash_each:
            inputs["wannierjl"]["metadata"]["options"].pop("stash")
        if stash is not None:
            inputs["stash"] = stash
        if "optimize_disproj" in kwargs:
            # the thresholds from which the scan starts
            parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
            parameters.update({"dis_proj_max": 0.95, "dis_proj_min": 0.01})
            inputs["wannier90"]["wannier90"]["parameters"] = orm.Dict(parameters)
        inputs.update(kwargs)
        return validate_inputs(inputs)

    assert _message() is None
    assert _message(keep_stash_each=True) is None
    assert _message(stash=generate_inputs_stash()) is None

    # either after each localization, or once
    message = _message(stash=generate_inputs_stash(), keep_stash_each=True)
    assert "not both" in message
    # with the scan, the stash of each localization would be one copy per pair of thresholds
    scan = {
        "optimize_disproj": orm.Bool(True),
        "reference_bands": generate_bands_data(),
    }
    assert "use the `stash` inputs" in _message(keep_stash_each=True, **scan)
    assert _message(stash=generate_inputs_stash(), **scan) is None

    stash = generate_inputs_stash()
    stash["metadata"]["options"].pop("stash")
    assert "`stash.metadata.options.stash.target_base` is required" in _message(stash)
    stash = generate_inputs_stash(target_base="relative/path")
    assert "the absolute path" in _message(stash)
    stash = generate_inputs_stash(source_list=["wjl_tb.h5"], stash_mode="tar")
    assert "['source_list', 'stash_mode'] cannot be specified" in _message(stash)


def test_get_nscf_extra_bands():
    """The bands added to an nscf which failed: the fraction of its bands, rounded up to an even number."""
    assert get_nscf_extra_bands(472, 0.35) == 166
    assert get_nscf_extra_bands(100, 0.2) == 20
    assert get_nscf_extra_bands(10, 0.35) == 4
    assert get_nscf_extra_bands(10, 0.25) == 4


def _nscf_extra_bands_workchain(
    generate_workchain, inputs, remote, bands, extra=0.35, diagonalization=None
):  # pylint: disable=too-many-arguments
    """Return the workchain of the `inputs` with an nscf of 20 bands, after its scf."""
    parameters = inputs["nscf"]["pw"]["parameters"].get_dict()
    parameters["SYSTEM"]["nbnd"] = 20
    inputs["nscf"]["pw"]["parameters"] = orm.Dict(parameters)
    win_parameters = inputs["wannier90"]["wannier90"]["parameters"].get_dict()
    win_parameters.update({"num_bands": 18, "exclude_bands": [1, 2]})
    inputs["wannier90"]["wannier90"]["parameters"] = orm.Dict(win_parameters)
    if extra is not None:
        inputs["nscf_extra_bands"] = orm.Float(extra)
    if diagonalization is not None:
        inputs["nscf_fallback_diagonalization"] = orm.Str(diagonalization)

    workchain = generate_workchain(ENTRY_POINT, inputs)
    assert workchain.setup() is None
    scf_workchain = workchain.run_scf()["workchain_scf"]
    _finish(
        scf_workchain,
        {
            "remote_folder": remote("/path/scf"),
            "output_parameters": orm.Dict(
                {"fermi_energy": FERMI_ENERGY, "fermi_energy_units": "eV"}
            ),
            "output_band": bands,
        },
    )
    workchain.ctx.workchain_scf = scf_workchain
    assert workchain.inspect_scf() is None
    return workchain


def test_nscf_extra_bands(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """An nscf which fails is repeated once with more bands, which are left out of the Wannier functions."""

    def _remote(path):
        return generate_remote_data(computer=fixture_localhost, remote_path=path)

    workchain = _nscf_extra_bands_workchain(
        generate_workchain, generate_inputs_wannierjl_ibz(), _remote, generate_bands_data()
    )
    assert workchain.should_run_nscf() is True
    link_labels = []
    submit = workchain.submit

    def _submit(process, **inputs):
        link_labels.append(inputs["metadata"]["call_link_label"])
        return submit(process, **inputs)

    workchain.submit = _submit

    # The first nscf: the bands of the inputs, a failed diagonalization comes back to the workchain
    first = workchain.run_nscf()["workchain_nscf"]
    assert first.inputs.pw.parameters.get_dict()["SYSTEM"]["nbnd"] == 20
    assert first.inputs.handler_overrides.get_dict() == {
        "handle_diagonalization_errors": {"enabled": False}
    }
    _finish(first, exit_status=300)
    workchain.ctx.workchain_nscf = first
    assert workchain.inspect_nscf() is None
    assert workchain.ctx.nscf_added_bands == list(range(21, 29))
    assert workchain.should_run_nscf() is True

    # The second one: 35 % more bands (7, rounded up to 8), from the same folder of the scf
    second = workchain.run_nscf()["workchain_nscf"]
    assert second.inputs.pw.parameters.get_dict()["SYSTEM"]["nbnd"] == 28
    assert second.inputs.pw.parent_folder.get_remote_path() == "/path/scf"
    assert second.inputs.handler_overrides.get_dict() == {
        "handle_diagonalization_errors": {"enabled": False}
    }
    assert link_labels == ["nscf", "nscf_more_bands"]
    # The inputs of the workchain are not changed
    assert workchain.inputs.nscf.pw.parameters.get_dict()["SYSTEM"]["nbnd"] == 20
    _finish(second, {"remote_folder": _remote("/path/nscf")})
    workchain.ctx.workchain_nscf = second
    assert workchain.inspect_nscf() is None
    assert workchain.should_run_nscf() is False
    assert workchain.ctx.current_folder.get_remote_path() == "/path/nscf"

    # The win file: the same bands for the Wannier functions, the added ones excluded
    calc_nnkp = workchain.run_nnkp()["calc_nnkp"]
    parameters = calc_nnkp.inputs.parameters.get_dict()
    assert parameters["num_bands"] == 18
    assert parameters["exclude_bands"] == [1, 2] + list(range(21, 29))
    assert parameters["num_wann"] == 4


def test_nscf_fallback_diagonalization(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """An nscf which fails also with more bands is repeated with another diagonalization and the bands of the inputs."""

    def _remote(path):
        return generate_remote_data(computer=fixture_localhost, remote_path=path)

    disabled = {"handle_diagonalization_errors": {"enabled": False}}
    workchain = _nscf_extra_bands_workchain(
        generate_workchain,
        generate_inputs_wannierjl_ibz(),
        _remote,
        generate_bands_data(),
        diagonalization="cg",
    )
    link_labels = []
    submit = workchain.submit

    def _submit(process, **inputs):
        link_labels.append(inputs["metadata"]["call_link_label"])
        return submit(process, **inputs)

    workchain.submit = _submit

    # 1. the nscf of the inputs, 2. with more bands: both fail
    for nbnd in (20, 28):
        nscf = workchain.run_nscf()["workchain_nscf"]
        parameters = nscf.inputs.pw.parameters.get_dict()
        assert parameters["SYSTEM"]["nbnd"] == nbnd
        assert "diagonalization" not in parameters["ELECTRONS"]
        assert nscf.inputs.handler_overrides.get_dict() == disabled
        _finish(nscf, exit_status=300)
        workchain.ctx.workchain_nscf = nscf
        assert workchain.inspect_nscf() is None
        assert workchain.should_run_nscf() is True

    # 3. the other diagonalization, with the bands of the inputs: none added, none left out
    assert "nscf_added_bands" not in workchain.ctx
    nscf = workchain.run_nscf()["workchain_nscf"]
    parameters = nscf.inputs.pw.parameters.get_dict()
    assert parameters["SYSTEM"]["nbnd"] == 20
    assert parameters["ELECTRONS"]["diagonalization"] == "cg"
    assert nscf.inputs.pw.parent_folder.get_remote_path() == "/path/scf"
    assert nscf.inputs.handler_overrides.get_dict() == disabled
    assert link_labels == ["nscf", "nscf_more_bands", "nscf_diagonalization"]
    assert "diagonalization" not in workchain.inputs.nscf.pw.parameters.get_dict()["ELECTRONS"]
    _finish(nscf, {"remote_folder": _remote("/path/nscf")})
    workchain.ctx.workchain_nscf = nscf
    assert workchain.inspect_nscf() is None
    assert workchain.should_run_nscf() is False

    parameters = workchain.run_nnkp()["calc_nnkp"].inputs.parameters.get_dict()
    assert parameters["num_bands"] == 18
    assert parameters["exclude_bands"] == [1, 2]

    # The third failure stops the workchain
    workchain = _nscf_extra_bands_workchain(
        generate_workchain,
        generate_inputs_wannierjl_ibz(),
        _remote,
        generate_bands_data(),
        diagonalization="cg",
    )
    failed = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_NSCF
    for expected in (None, None, failed):
        nscf = workchain.run_nscf()["workchain_nscf"]
        _finish(nscf, exit_status=300)
        workchain.ctx.workchain_nscf = nscf
        assert workchain.inspect_nscf() == expected
    assert workchain.should_run_nscf() is False

    # Only the other diagonalization: it is the second nscf
    workchain = _nscf_extra_bands_workchain(
        generate_workchain,
        generate_inputs_wannierjl_ibz(),
        _remote,
        generate_bands_data(),
        extra=None,
        diagonalization="cg",
    )
    nscf = workchain.run_nscf()["workchain_nscf"]
    assert nscf.inputs.handler_overrides.get_dict() == disabled
    _finish(nscf, exit_status=300)
    workchain.ctx.workchain_nscf = nscf
    assert workchain.inspect_nscf() is None
    parameters = workchain.run_nscf()["workchain_nscf"].inputs.pw.parameters.get_dict()
    assert parameters["SYSTEM"]["nbnd"] == 20
    assert parameters["ELECTRONS"]["diagonalization"] == "cg"


def test_nscf_extra_bands_failures(
    generate_workchain,
    generate_inputs_wannierjl_ibz,
    fixture_localhost,
    generate_remote_data,
    generate_bands_data,
):
    """The nscf is repeated only once, and only with `nscf_extra_bands`; one which ends well is not repeated."""

    def _remote(path):
        return generate_remote_data(computer=fixture_localhost, remote_path=path)

    failed = WannierjlIbzWorkChain.exit_codes.ERROR_SUB_PROCESS_FAILED_NSCF

    # Two failures: the workchain stops
    workchain = _nscf_extra_bands_workchain(
        generate_workchain, generate_inputs_wannierjl_ibz(), _remote, generate_bands_data()
    )
    for expected in (None, failed):
        nscf = workchain.run_nscf()["workchain_nscf"]
        _finish(nscf, exit_status=300)
        workchain.ctx.workchain_nscf = nscf
        assert workchain.inspect_nscf() == expected
    assert workchain.should_run_nscf() is False

    # Without `nscf_extra_bands`: as before, the first failure stops the workchain and the handlers
    # of the `PwBaseWorkChain` are untouched
    workchain = _nscf_extra_bands_workchain(
        generate_workchain,
        generate_inputs_wannierjl_ibz(),
        _remote,
        generate_bands_data(),
        extra=None,
    )
    nscf = workchain.run_nscf()["workchain_nscf"]
    assert "handler_overrides" not in nscf.inputs
    _finish(nscf, exit_status=300)
    workchain.ctx.workchain_nscf = nscf
    assert workchain.inspect_nscf() == failed
    assert workchain.should_run_nscf() is False

    # An nscf which ends well: no band is added
    workchain = _nscf_extra_bands_workchain(
        generate_workchain, generate_inputs_wannierjl_ibz(), _remote, generate_bands_data()
    )
    nscf = workchain.run_nscf()["workchain_nscf"]
    _finish(nscf, {"remote_folder": _remote("/path/nscf")})
    workchain.ctx.workchain_nscf = nscf
    assert workchain.inspect_nscf() is None
    assert workchain.should_run_nscf() is False
    assert "nscf_added_bands" not in workchain.ctx
    parameters = workchain.run_nnkp()["calc_nnkp"].inputs.parameters.get_dict()
    assert parameters["exclude_bands"] == [1, 2]

    # The handler of the diagonalization failures stays as the inputs set it
    inputs = generate_inputs_wannierjl_ibz()
    inputs["nscf"]["handler_overrides"] = orm.Dict(
        {"handle_diagonalization_errors": {"enabled": True}}
    )
    workchain = _nscf_extra_bands_workchain(
        generate_workchain, inputs, _remote, generate_bands_data()
    )
    nscf = workchain.run_nscf()["workchain_nscf"]
    assert nscf.inputs.handler_overrides.get_dict() == {
        "handle_diagonalization_errors": {"enabled": True}
    }


def test_validate_nscf_extra_bands_inputs(generate_inputs_wannierjl_ibz):
    """Test the validation of `nscf_extra_bands` and `nscf_fallback_diagonalization`."""

    def _inputs(fraction=0.35, nbnd=20):
        inputs = generate_inputs_wannierjl_ibz()
        inputs["nscf_extra_bands"] = orm.Float(fraction)
        if nbnd is not None:
            parameters = inputs["nscf"]["pw"]["parameters"].get_dict()
            parameters["SYSTEM"]["nbnd"] = nbnd
            inputs["nscf"]["pw"]["parameters"] = orm.Dict(parameters)
        return inputs

    assert validate_inputs(_inputs()) is None
    assert "above 0 and at most 1" in validate_inputs(_inputs(fraction=0.0))
    assert "above 0 and at most 1" in validate_inputs(_inputs(fraction=35.0))
    assert "requires `nbnd`" in validate_inputs(_inputs(nbnd=None))
    inputs = _inputs()
    inputs.pop("nscf")
    assert "nscf" in validate_inputs(inputs)


    def _diagonalization(value, current=None):
        inputs = generate_inputs_wannierjl_ibz()
        inputs["nscf_fallback_diagonalization"] = orm.Str(value)
        if current is not None:
            parameters = inputs["nscf"]["pw"]["parameters"].get_dict()
            parameters["ELECTRONS"]["diagonalization"] = current
            inputs["nscf"]["pw"]["parameters"] = orm.Dict(parameters)
        return inputs

    # It does not need `nbnd`
    assert validate_inputs(_diagonalization("cg")) is None
    assert validate_inputs(_diagonalization("david", current="cg")) is None
    assert "must be one of" in validate_inputs(_diagonalization("lanczos"))
    assert "of the nscf itself" in validate_inputs(_diagonalization("david"))
    assert "of the nscf itself" in validate_inputs(_diagonalization("cg", current="cg"))
    inputs = _diagonalization("cg")
    inputs.pop("nscf")
    assert "requires the nscf" in validate_inputs(inputs)


def test_clean_workdir(generate_workchain, generate_inputs_wannierjl_ibz, monkeypatch):
    """With `clean_workdir` the folders of the jobs are cleaned only if the workchain ended well."""
    from aiida.engine import Process

    from aiida_wannier90_workflows.workflows.wannier90 import Wannier90WorkChain

    calls = []
    monkeypatch.setattr(
        Wannier90WorkChain, "on_terminated", lambda self: calls.append("clean")
    )
    monkeypatch.setattr(Process, "on_terminated", lambda self: calls.append("keep"))

    def _terminate(clean, exit_status):
        inputs = generate_inputs_wannierjl_ibz()
        inputs["clean_workdir"] = orm.Bool(clean)
        workchain = generate_workchain(ENTRY_POINT, inputs)
        if exit_status is not None:
            workchain.node.set_exit_status(exit_status)
        calls.clear()
        workchain.on_terminated()
        return list(calls)

    # Ended well: the cleaning of the parent class
    assert _terminate(True, 0) == ["clean"]
    # Failed (570: the files were not stashed), or killed: nothing is cleaned
    assert _terminate(True, 570) == ["keep"]
    assert _terminate(True, 520) == ["keep"]
    assert _terminate(True, None) == ["keep"]
    # Without `clean_workdir` the parent class is in charge: it cleans nothing
    assert _terminate(False, 520) == ["clean"]

"""Tests for the `WannierjlCalculation` class."""

import io

import pytest

from aiida import orm
from aiida.common import datastructures

from aiida_wannier90_workflows.calculations.wannierjl import (
    WannierjlCalculation,
    validate_commands,
)

# pylint: disable=redefined-outer-name

ENTRY_POINT = "wannier90_workflows.wannierjl"


@pytest.fixture
def generate_inputs_wannierjl(fixture_code, generate_structure, generate_kpoints_mesh):
    """Generate default inputs for a `WannierjlCalculation`."""

    def _generate_inputs_wannierjl(commands=None):
        from aiida_wannier90_workflows.utils.kpoints import get_explicit_kpoints

        return {
            "code": fixture_code(ENTRY_POINT),
            "commands": orm.List(commands or [["nnkp", "aiida"]]),
            "structure": generate_structure(),
            "parameters": orm.Dict(
                {"num_wann": 8, "num_bands": 12, "mp_grid": [2, 2, 2]}
            ),
            "kpoints": get_explicit_kpoints(generate_kpoints_mesh(2)),
            "metadata": {
                "options": {
                    "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
                    "max_wallclock_seconds": 1800,
                }
            },
        }

    return _generate_inputs_wannierjl


def test_nnkp(fixture_sandbox, generate_calc_job, generate_inputs_wannierjl):
    """Test a calculation running the `nnkp` subcommand only."""
    inputs = generate_inputs_wannierjl()
    calc_info = generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)

    assert isinstance(calc_info, datastructures.CalcInfo)
    assert calc_info.codes_run_mode == datastructures.CodeRunMode.SERIAL
    assert len(calc_info.codes_info) == 1

    code_info = calc_info.codes_info[0]
    assert code_info.cmdline_params == ["nnkp", "aiida"]
    assert code_info.stdout_name == "nnkp.out"
    assert code_info.stderr_name == "nnkp.err"

    assert calc_info.local_copy_list == []
    assert calc_info.remote_symlink_list == []
    assert calc_info.retrieve_temporary_list == ["aiida.nnkp"]
    assert calc_info.retrieve_list == [
        "nnkp.out",
        "nnkp.err",
        "*_band.dat",
        "*_band.kpt",
        "*_band.labelinfo.dat",
        "*_shells.toml",
    ]

    # The win file is that of a `Wannier90Calculation` with the same inputs
    assert fixture_sandbox.get_content_list() == ["aiida.win"]
    with fixture_sandbox.open("aiida.win") as handle:
        win = handle.read()
    assert "num_wann = 8" in win
    assert "mp_grid = 2, 2, 2" in win
    assert "begin kpoints" in win
    assert "begin unit_cell_cart" in win


def test_localize(
    fixture_sandbox,
    fixture_code,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_wannierjl,
    generate_remote_data,
):
    """Test a calculation running several subcommands on the files of a remote folder."""
    commands = [
        ["localize", "aiida", "--symmetric", "--max-iter", "4000"],
        ["spread", "aiida", "wjl_u_ibz.mat", "--symmetric"],
        ["tb", "aiida", "wjl_u_ibz.mat", "--symmetric"],
        ["band-structure", "wjl", "--win-file", "aiida.win"],
    ]
    inputs = generate_inputs_wannierjl(commands)
    inputs["nnkp_file"] = orm.SinglefileData(io.BytesIO(b"nnkp"), filename="any.nnkp")
    inputs["remote_input_folder"] = generate_remote_data(
        fixture_localhost, "/path/on/remote"
    )
    inputs["tb2h5"] = {
        "code": fixture_code("julia"),
        "project": orm.Str("/path/to/project"),
    }
    inputs["settings"] = orm.Dict({"additional_retrieve_list": ["wjl_tb.h5"]})
    calc_info = generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)

    assert [_.cmdline_params for _ in calc_info.codes_info] == commands + [
        ["--project=/path/to/project", "tb2h5.jl", "wjl"]
    ]
    assert [_.stdout_name for _ in calc_info.codes_info] == [
        "localize.out",
        "spread.out",
        "tb.out",
        "band-structure.out",
        "tb2h5.out",
    ]
    assert [_.code_uuid for _ in calc_info.codes_info] == [inputs["code"].uuid] * 4 + [
        inputs["tb2h5"]["code"].uuid
    ]

    assert calc_info.local_copy_list == [
        (inputs["nnkp_file"].uuid, "any.nnkp", "aiida.nnkp")
    ]
    symlinks = [_[1] for _ in calc_info.remote_symlink_list]
    assert all(_[0] == fixture_localhost.uuid for _ in calc_info.remote_symlink_list)
    assert all(_[2] == "." for _ in calc_info.remote_symlink_list)
    for suffix in (".iamn", ".immn", ".ieig", ".ispn", ".isym", ".orb", ".amn"):
        assert f"/path/on/remote/*{suffix}" in symlinks

    assert calc_info.retrieve_temporary_list == []
    assert "wjl_tb.h5" in calc_info.retrieve_list
    assert "tb2h5.err" in calc_info.retrieve_list

    assert sorted(fixture_sandbox.get_content_list()) == ["aiida.win", "tb2h5.jl"]
    with fixture_sandbox.open("tb2h5.jl") as handle:
        assert "write_operator" in handle.read()


def test_get_log_names():
    """Test `WannierjlCalculation.get_log_names`."""
    assert WannierjlCalculation.get_log_names("spread") == ("spread.out", "spread.err")


def test_validate_commands_repeated():
    """Test that a subcommand cannot be run twice: its logs would be overwritten."""
    commands = [["spread", "aiida"], ["localize", "aiida"], ["spread", "aiida", "u"]]
    assert "only be run once" in validate_commands(orm.List(commands), None)


@pytest.mark.parametrize(
    "commands",
    ([], [[]], ["nnkp aiida"], [["nnkp", 1]], [["../nnkp", "aiida"]], [["nnkp", ""]]),
)
def test_validate_commands(commands):
    """Test that invalid `commands` are rejected."""
    assert validate_commands(orm.List(commands), None) is not None


def test_validate_commands_valid():
    """Test that valid `commands` are accepted."""
    commands = [["band-structure", "wjl"], ["ibz2fbz", "aiida"]]
    assert validate_commands(orm.List(commands), None) is None


def test_validate_inputs(
    fixture_sandbox, fixture_code, generate_calc_job, generate_inputs_wannierjl
):
    """Test the validation of the inputs."""
    inputs = generate_inputs_wannierjl()
    inputs["tb2h5"] = {"code": fixture_code("julia")}
    with pytest.raises(ValueError, match=r"`tb2h5.project` is required"):
        generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)

    inputs = generate_inputs_wannierjl()
    inputs["settings"] = orm.Dict({"unknown": True})
    with pytest.raises(ValueError, match=r"Invalid settings"):
        generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)

    inputs = generate_inputs_wannierjl()
    inputs["commands"] = orm.List([])
    with pytest.raises(ValueError, match=r"at least one command"):
        generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)

    inputs = generate_inputs_wannierjl()
    inputs["initial_gauge"] = {"filename": orm.Str("wjl_u_ibz.mat")}
    with pytest.raises(ValueError, match=r"must be specified together"):
        generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)


def test_initial_gauge(
    fixture_sandbox,
    fixture_localhost,
    generate_calc_job,
    generate_inputs_wannierjl,
    generate_remote_data,
):
    """Test a localization which starts from the gauge of a previous calculation."""
    commands = [
        ["localize", "aiida", "--symmetric", "--initial-gauge", "initial_gauge.mat"]
    ]
    inputs = generate_inputs_wannierjl(commands)
    inputs["remote_input_folder"] = generate_remote_data(
        fixture_localhost, "/path/on/remote"
    )
    inputs["initial_gauge"] = {
        "folder": generate_remote_data(fixture_localhost, "/path/of/previous"),
        "filename": orm.Str("wjl_checkpoint_u_ibz.mat"),
    }
    calc_info = generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)

    assert calc_info.codes_info[0].cmdline_params == commands[0]
    assert (
        fixture_localhost.uuid,
        "/path/of/previous/wjl_checkpoint_u_ibz.mat",
        "initial_gauge.mat",
    ) in calc_info.remote_symlink_list

    # the file must be in the folder itself
    inputs["initial_gauge"]["filename"] = orm.Str("../wjl_u_ibz.mat")
    with pytest.raises(ValueError, match=r"must be the name of a file"):
        generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)


def test_submit_script(
    fixture_code,
    fixture_localhost,
    generate_inputs_wannierjl,
    generate_remote_data,
    tmp_path,
    monkeypatch,
):
    """Test that the submit script runs the subcommands one after another, each with its own stdout."""
    from aiida.engine import run_get_node

    monkeypatch.chdir(tmp_path)

    commands = [
        ["localize", "aiida", "--symmetric", "--max-iter", "4000"],
        ["spread", "aiida", "wjl_u_ibz.mat", "--symmetric"],
    ]
    inputs = generate_inputs_wannierjl(commands)
    inputs["remote_input_folder"] = generate_remote_data(
        fixture_localhost, "/path/on/remote"
    )
    inputs["tb2h5"] = {
        "code": fixture_code("julia"),
        "project": orm.Str("/path/to/project"),
    }
    # The codes are loaded from the database when writing the submit script
    inputs["code"].store()
    inputs["tb2h5"]["code"].store()
    inputs["metadata"]["dry_run"] = True
    inputs["metadata"]["store_provenance"] = False
    inputs["metadata"]["options"]["environment_variables"] = {"JULIA_NUM_THREADS": "8"}

    _, node = run_get_node(WannierjlCalculation, **inputs)
    folder = node.dry_run_info["folder"]
    with open(f"{folder}/_aiidasubmit.sh", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if not line.startswith("#")]
    lines = [line for line in lines if line]

    assert (
        'export JULIA_NUM_THREADS="8"' in lines
        or "export JULIA_NUM_THREADS='8'" in lines
    )
    executed = [line for line in lines if line.startswith("'/bin/true'")]
    assert executed == [
        "'/bin/true' 'localize' 'aiida' '--symmetric' '--max-iter' '4000'  > 'localize.out' 2> 'localize.err'",
        "'/bin/true' 'spread' 'aiida' 'wjl_u_ibz.mat' '--symmetric'  > 'spread.out' 2> 'spread.err'",
        "'/bin/true' '--project=/path/to/project' 'tb2h5.jl' 'wjl'  > 'tb2h5.out' 2> 'tb2h5.err'",
    ]


def test_validate_tb2h5_computer(
    fixture_sandbox, generate_calc_job, generate_inputs_wannierjl, tmp_path
):
    """Test that the code of the conversion must be on the computer of the `wannier` code."""
    computer = orm.Computer(
        label="other-tb2h5",
        hostname="localhost",
        transport_type="core.local",
        scheduler_type="core.direct",
        workdir=str(tmp_path),
    ).store()
    inputs = generate_inputs_wannierjl()
    inputs["tb2h5"] = {
        "code": orm.InstalledCode(
            label="julia", computer=computer, filepath_executable="/bin/true"
        ),
        "project": orm.Str("/path/to/project"),
    }
    with pytest.raises(ValueError, match=r"must be on the same computer"):
        generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)

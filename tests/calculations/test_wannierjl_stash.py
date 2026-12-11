"""Tests for the `WannierjlStashCalculation` class."""

import shutil
import subprocess

import pytest

from aiida import orm
from aiida.common import datastructures
from aiida.common import exceptions as exc

from aiida_wannier90_workflows.calculations.wannierjl_stash import (
    get_stash_script,
    validate_folders,
)

# pylint: disable=redefined-outer-name

ENTRY_POINT = "wannier90_workflows.wannierjl_stash"

FOLDERS = {
    "overlaps": ["aiida.immn", "aiida.ispn", "aiida.iamn"],
    "model": ["wjl_tb.h5", "wjl_u_ibz.mat", "aiida.win"],
}


@pytest.fixture
def generate_inputs_stash(fixture_code, fixture_localhost, generate_remote_data):
    """Generate default inputs for a `WannierjlStashCalculation`."""

    def _generate_inputs_stash(folders=None, stash=None):
        folders = folders or FOLDERS
        if stash is None:
            stash = {
                "target_base": "/stash",
                "source_list": list(folders),
                "stash_mode": "copy",
            }
        options = {
            "resources": {"num_machines": 1, "num_mpiprocs_per_machine": 1},
            "max_wallclock_seconds": 1800,
        }
        if stash:
            options["stash"] = stash
        return {
            "code": fixture_code(ENTRY_POINT),
            "source_folder": generate_remote_data(
                fixture_localhost, "/scratch/the localization"
            ),
            "folders": orm.Dict(folders),
            "metadata": {"options": options},
        }

    return _generate_inputs_stash


def test_default(fixture_sandbox, generate_calc_job, generate_inputs_stash):
    """Test the calculation: one command, which runs the script."""
    calc_info = generate_calc_job(fixture_sandbox, ENTRY_POINT, generate_inputs_stash())

    assert isinstance(calc_info, datastructures.CalcInfo)
    assert len(calc_info.codes_info) == 1
    code_info = calc_info.codes_info[0]
    assert code_info.cmdline_params == ["stash.sh"]
    assert code_info.stdout_name == "stash.out"
    assert code_info.stderr_name == "stash.err"
    assert code_info.withmpi is False

    assert calc_info.local_copy_list == []
    assert calc_info.remote_copy_list == []
    assert calc_info.remote_symlink_list == []
    assert calc_info.retrieve_list == ["stash.out", "stash.err"]

    with fixture_sandbox.open("stash.sh") as handle:
        script = handle.read()
    # The path of the source is quoted
    assert "SOURCE='/scratch/the localization'\n" in script
    # The HDF5 model is copied, the other files are compressed
    assert "store model wjl_tb.h5 0 &\n" in script
    assert "store model wjl_u_ibz.mat 1 &\n" in script
    assert "store overlaps aiida.immn 1 &\n" in script
    assert script.count("store ") == 7  # the six files and the definition of the function
    assert 'mv "$STAGING"/overlaps overlaps || exit 1\n' in script
    assert script.rstrip().endswith('echo "STASH DONE"')


def test_validate_inputs(fixture_sandbox, generate_calc_job, generate_inputs_stash):
    """Test the validation of the stash options: they must be those of the folders."""

    def _message(**kwargs):
        with pytest.raises(ValueError) as exception:
            generate_calc_job(
                fixture_sandbox, ENTRY_POINT, generate_inputs_stash(**kwargs)
            )
        return str(exception.value)

    assert "`metadata.options.stash` is required" in _message(stash={})
    stash = {"target_base": "/stash", "source_list": ["model"], "stash_mode": "copy"}
    assert "must be the folders ['model', 'overlaps']" in _message(stash=stash)
    stash = {
        "target_base": "/stash",
        "source_list": list(FOLDERS),
        "stash_mode": "tar",
        "dereference": False,
    }
    assert "must be `copy`" in _message(stash=stash)
    folders = {"staging": ["aiida.immn"]}
    stash = {"target_base": "/stash", "source_list": ["staging"], "stash_mode": "copy"}
    assert "`staging` cannot be the name of a folder" in _message(
        folders=folders, stash=stash
    )


def test_validate_folders():
    """Test the validation of the `folders` input."""
    assert validate_folders(orm.Dict(FOLDERS), None) is None

    for folders, message in (
        ({}, "at least one folder"),
        ({"a/b": ["file"]}, "invalid name of folder `a/b`"),
        ({"model": []}, "non-empty list"),
        ({"model": "wjl_tb.h5"}, "non-empty list"),
        ({"model": ["../wjl_tb.h5"]}, "invalid name of file '../wjl_tb.h5'"),
        ({"model": ["wjl tb.h5"]}, "invalid name of file 'wjl tb.h5'"),
        ({"model": ["$(rm)"]}, "invalid name of file"),
        ({"model": [1]}, "invalid name of file 1"),
        ({"model": ["a.win"], "overlaps": ["a.win"]}, "several times ['a.win']"),
    ):
        assert message in validate_folders(orm.Dict(folders), None), folders


def test_other_computer(
    fixture_sandbox, generate_calc_job, generate_inputs_stash, generate_remote_data
):
    """Test that the source folder must be on the computer of the code."""
    computer = orm.Computer(
        label="other",
        hostname="other",
        transport_type="core.local",
        scheduler_type="core.direct",
        workdir="/tmp",
    ).store()
    inputs = generate_inputs_stash()
    inputs["source_folder"] = generate_remote_data(computer, "/scratch/localization")
    with pytest.raises(exc.InputValidationError, match="same computer"):
        generate_calc_job(fixture_sandbox, ENTRY_POINT, inputs)


@pytest.fixture
def run_script(tmp_path):
    """Run the script of `get_stash_script` on files of a temporary folder."""
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")

    def _run_script(files, folders, uncompressed=("wjl_tb.h5",)):
        """Return the process, and the working directory of the script.

        :param files: the content of the files of pw2wannier90, which are symlinks in the source.
        """
        source = tmp_path / "the localization"
        original = tmp_path / "pw2wannier90"
        workdir = tmp_path / "stash"
        for folder in (source, original, workdir):
            folder.mkdir()
        for name, content in files.items():
            (original / name).write_bytes(content)
            (source / name).symlink_to(original / name)

        (workdir / "stash.sh").write_text(
            get_stash_script(str(source), folders, uncompressed), encoding="utf-8"
        )
        process = subprocess.run(
            [bash, "stash.sh"],
            cwd=workdir,
            capture_output=True,
            text=True,
            check=False,
        )
        return process, workdir

    return _run_script


def test_script(run_script):
    """Test the script: the files are copied or compressed in the folders, and can be read back."""
    import gzip

    files = {
        "aiida.immn": b"0.123456789012 -0.210987654321\n" * 5000,
        "aiida.iamn": b"1 1 1 0.5 0.25\n" * 2000,
        "wjl_tb.h5": bytes(range(256)) * 40,
        "aiida.win": b"num_wann = 8\n",
    }
    folders = {
        "overlaps": ["aiida.immn", "aiida.iamn"],
        "model": ["wjl_tb.h5", "aiida.win"],
    }
    process, workdir = run_script(files, folders)

    assert process.returncode == 0, process.stderr
    assert process.stderr == ""
    lines = process.stdout.splitlines()
    assert lines[-1] == "STASH DONE"
    assert f"STORED model/wjl_tb.h5 {256 * 40} {256 * 40}" in lines
    assert sorted(line.split()[1] for line in lines[:-1]) == [
        "model/aiida.win.gz",
        "model/wjl_tb.h5",
        "overlaps/aiida.iamn.gz",
        "overlaps/aiida.immn.gz",
    ]

    stored = sorted(
        str(path.relative_to(workdir)) for path in workdir.rglob("*") if path.is_file()
    )
    assert stored == [
        "model/aiida.win.gz",
        "model/wjl_tb.h5",
        "overlaps/aiida.iamn.gz",
        "overlaps/aiida.immn.gz",
        "stash.sh",
    ]
    assert not (workdir / "staging").exists()
    assert (workdir / "model" / "wjl_tb.h5").read_bytes() == files["wjl_tb.h5"]
    for folder, name in (
        ("overlaps", "aiida.immn"),
        ("overlaps", "aiida.iamn"),
        ("model", "aiida.win"),
    ):
        path = workdir / folder / f"{name}.gz"
        assert gzip.decompress(path.read_bytes()) == files[name]
        assert not path.is_symlink()
    # The text files are much smaller
    size = (workdir / "overlaps" / "aiida.immn.gz").stat().st_size
    assert size < len(files["aiida.immn"]) / 10
    assert f"STORED overlaps/aiida.immn.gz {len(files['aiida.immn'])} {size}" in lines


def test_script_missing_file(run_script):
    """Test the script with a file which is missing: it fails and leaves no folder to stash."""
    files = {"aiida.immn": b"0.5\n" * 100, "aiida.win": b"num_wann = 8\n"}
    folders = {"overlaps": ["aiida.immn", "aiida.iaovl"], "model": ["aiida.win"]}
    process, workdir = run_script(files, folders)

    assert process.returncode == 1
    lines = process.stdout.splitlines()
    assert "MISSING aiida.iaovl" in lines
    assert lines[-1] == "STASH FAILED: 1 files"
    assert "STASH DONE" not in lines
    assert not (workdir / "overlaps").exists()
    assert not (workdir / "model").exists()

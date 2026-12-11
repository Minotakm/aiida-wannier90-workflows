"""Tests for the `WannierjlParser` class."""

import io

import pytest

from aiida import orm
from aiida.common import LinkType

from aiida_wannier90_workflows.parsers.wannierjl import (
    get_band_subcommand,
    get_error_message,
    parse_localize,
    parse_spreads,
)

# pylint: disable=redefined-outer-name

ENTRY_POINT = "wannier90_workflows.wannierjl"

LOCALIZE_COMMANDS = [
    ["localize", "aiida", "--symmetric", "--max-iter", "4000"],
    ["spread", "aiida", "wjl_u_ibz.mat", "--symmetric"],
    ["tb", "aiida", "wjl_u_ibz.mat", "--symmetric"],
    ["band-structure", "wjl", "--win-file", "aiida.win"],
]

# The `h5` format: `tb` writes the HDF5 model and interpolates the bands
LOCALIZE_COMMANDS_H5 = [
    ["localize", "aiida", "--symmetric", "--max-iter", "4000"],
    ["spread", "aiida", "wjl_u_ibz.mat", "--symmetric"],
    ["tb", "aiida", "wjl_u_ibz.mat", "--symmetric", "--format", "h5", "--win-file", "aiida.win"],
]


@pytest.fixture
def filepath_localize(filepath_fixtures):
    """Return the folder with the outputs of a localization."""
    return filepath_fixtures / "calcjob" / "wannierjl" / "localize"


@pytest.fixture
def generate_wannierjl_node(fixture_localhost, generate_structure, filepath_localize):
    """Return a `CalcJobNode` of a `WannierjlCalculation` with a `retrieved` folder."""

    def _generate_wannierjl_node(commands, files=None, overrides=None, exclude=()):
        """Return the node.

        :param commands: the `commands` input.
        :param files: names of the files of the localization fixture to put in the `retrieved` folder,
            all of them by default.
        :param overrides: content of files to add to or replace in the `retrieved` folder.
        :param exclude: names of files to leave out of the `retrieved` folder.
        """
        from aiida.plugins.entry_point import format_entry_point_string

        entry_point = format_entry_point_string("aiida.calculations", ENTRY_POINT)
        node = orm.CalcJobNode(computer=fixture_localhost, process_type=entry_point)
        node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
        node.set_option("max_wallclock_seconds", 1800)

        for label, value in (
            ("commands", orm.List(commands)),
            ("structure", generate_structure()),
        ):
            value.store()
            node.base.links.add_incoming(
                value, link_type=LinkType.INPUT_CALC, link_label=label
            )
        node.store()

        retrieved = orm.FolderData()
        if files is None:
            files = [path.name for path in filepath_localize.iterdir()]
        for name in files:
            if name not in exclude:
                retrieved.base.repository.put_object_from_file(
                    str(filepath_localize / name), name
                )
        for name, content in (overrides or {}).items():
            retrieved.base.repository.put_object_from_filelike(
                io.BytesIO(content.encode("utf-8")), name
            )
        retrieved.base.links.add_incoming(
            node, link_type=LinkType.CREATE, link_label="retrieved"
        )
        retrieved.store()

        return node

    return _generate_wannierjl_node


def test_parse_spreads(filepath_localize):
    """Test `parse_spreads` on the stdout of the `spread` subcommand."""
    lines = (filepath_localize / "spread.out").read_text(encoding="utf-8").splitlines()
    tables = parse_spreads(lines)

    assert len(tables) == 1
    table = tables[0]
    assert table["number_wfs"] == 70
    assert table["Omega_I"] == pytest.approx(55.04551699)
    assert table["Omega_tilde"] == pytest.approx(25.27138417)
    assert table["Omega_OD"] == pytest.approx(25.26268465)
    assert table["Omega_D"] == pytest.approx(0.00869952)
    assert table["Omega_total"] == pytest.approx(80.31690116)

    wfs = table["wannier_functions_output"]
    assert [_["wf_ids"] for _ in wfs] == list(range(1, 71))
    assert wfs[0] == {
        "wf_ids": 1,
        "wf_centres": [0.0, 0.0, 0.0],
        "wf_spreads": 2.05414007,
    }
    assert wfs[18]["wf_centres"] == [1.88971723, 1.09102875, 2.85990681]
    assert sum(_["wf_spreads"] for _ in wfs) == pytest.approx(80.31690116, abs=1e-6)


def test_parse_localize(filepath_localize):
    """Test `parse_localize` on the stdout of the `localize` subcommand."""
    lines = (
        (filepath_localize / "localize.out").read_text(encoding="utf-8").splitlines()
    )
    result = parse_localize(lines)

    assert result["Omega_total_input_gauge"] == pytest.approx(112.66451693)
    assert result["Omega_total_initial"] == pytest.approx(238.55783776)
    assert result["Omega_I_initial"] == pytest.approx(168.10478215)
    assert result["Omega_total"] == pytest.approx(80.31690116)
    assert result["number_of_iterations"] == 1294
    assert result["termination_reason"] == "spread_tolerance"
    assert result["gradient_norm"] == pytest.approx(5.163e-05)
    assert result["converged"] is True
    assert result["number_wfs"] == 70


@pytest.mark.parametrize(
    "content, expected",
    (
        ("", None),
        ("┌ Warning: something\n└ @ Wannier\n", None),
        (
            "wannier localize: aiida.isym does not exist\nusage: wannier localize ...\n",
            "wannier localize: aiida.isym does not exist",
        ),
        (
            "ERROR: LoadError: SystemError: opening file\nStacktrace:\n [1] ...\n",
            "ERROR: LoadError: SystemError: opening file",
        ),
    ),
)
def test_get_error_message(content, expected):
    """Test `get_error_message`."""
    assert get_error_message(content) == expected


@pytest.mark.parametrize(
    "commands, subcommands",
    (
        (LOCALIZE_COMMANDS, ["localize", "spread", "tb", "band-structure"]),
        (LOCALIZE_COMMANDS_H5, ["localize", "spread", "tb"]),
    ),
)
def test_localize(generate_wannierjl_node, generate_parser, commands, subcommands):
    """Test parsing a successful localization, with the bands of `band-structure` or of `tb`."""
    node = generate_wannierjl_node(commands)
    parser = generate_parser(ENTRY_POINT)
    results, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_finished, calcfunction.exception
    assert calcfunction.is_finished_ok, calcfunction.exit_message

    parameters = results["output_parameters"].get_dict()
    assert parameters["commands"] == subcommands
    assert parameters["number_wfs"] == 70
    assert parameters["Omega_total"] == pytest.approx(80.31690116)
    assert parameters["Omega_I"] == pytest.approx(55.04551699)
    assert parameters["converged"] is True
    assert parameters["number_of_iterations"] == 1294
    assert parameters["length_units"] == "Ang"
    assert parameters["warnings"] == []

    bands = results["interpolated_bands"]
    # The fixture holds the first 4 bands on the 262 k-points of the path
    assert bands.get_bands().shape == (262, 4)
    assert bands.get_bands()[0, 0] == pytest.approx(1.03239783)
    assert bands.labels[:3] == [(0, "GAMMA"), (37, "M"), (58, "K")]


@pytest.mark.parametrize(
    "commands, expected",
    (
        (LOCALIZE_COMMANDS, "band-structure"),
        (LOCALIZE_COMMANDS_H5, "tb"),
        ([["tb", "aiida", "wjl_u_ibz.mat", "--win-file=aiida.win"]], "tb"),
        ([["tb", "aiida", "wjl_u_ibz.mat", "--symmetric"]], None),
        ([["nnkp", "aiida"]], None),
    ),
)
def test_get_band_subcommand(commands, expected):
    """Test `get_band_subcommand`."""
    assert get_band_subcommand(commands) == expected


def test_nnkp(generate_wannierjl_node, generate_parser, tmp_path):
    """Test parsing the `nnkp` subcommand, whose file is in the temporary retrieved folder."""
    node = generate_wannierjl_node(
        [["nnkp", "aiida"]], files=[], overrides={"nnkp.out": "", "nnkp.err": ""}
    )
    (tmp_path / "aiida.nnkp").write_text("nnkp content", encoding="utf-8")
    parser = generate_parser(ENTRY_POINT)
    results, calcfunction = parser.parse_from_node(
        node, store_provenance=False, retrieved_temporary_folder=str(tmp_path)
    )

    assert calcfunction.is_finished_ok, calcfunction.exit_message
    assert results["nnkp_file"].get_content() == "nnkp content"
    assert results["output_parameters"].get_dict() == {
        "commands": ["nnkp"],
        "warnings": [],
    }


def test_nnkp_missing(generate_wannierjl_node, generate_parser, tmp_path):
    """Test that a missing nnkp file is reported."""
    node = generate_wannierjl_node(
        [["nnkp", "aiida"]], files=[], overrides={"nnkp.out": "", "nnkp.err": ""}
    )
    parser = generate_parser(ENTRY_POINT)
    _, calcfunction = parser.parse_from_node(
        node, store_provenance=False, retrieved_temporary_folder=str(tmp_path)
    )

    assert calcfunction.is_failed
    assert (
        calcfunction.exit_status
        == node.process_class.exit_codes.ERROR_OUTPUT_FILE_MISSING.status
    )


def test_command_failed(generate_wannierjl_node, generate_parser):
    """Test that the first failing subcommand is reported, with what was parsed before it."""
    node = generate_wannierjl_node(
        LOCALIZE_COMMANDS,
        overrides={"tb.err": "ERROR: OutOfMemoryError()\nStacktrace:\n [1] foo\n"},
    )
    parser = generate_parser(ENTRY_POINT)
    results, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_failed
    assert (
        calcfunction.exit_status
        == node.process_class.exit_codes.ERROR_COMMAND_FAILED.status
    )
    assert "`tb` failed: ERROR: OutOfMemoryError()" in calcfunction.exit_message
    # The spreads of the commands before the failing one are still parsed
    assert results["output_parameters"]["Omega_total"] == pytest.approx(80.31690116)
    assert "interpolated_bands" not in results


def test_stdout_missing(generate_wannierjl_node, generate_parser):
    """Test that a subcommand without stdout, i.e. which was not run, is reported."""
    node = generate_wannierjl_node(LOCALIZE_COMMANDS, exclude=("spread.out",))
    parser = generate_parser(ENTRY_POINT)
    _, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_failed
    assert (
        calcfunction.exit_status
        == node.process_class.exit_codes.ERROR_OUTPUT_STDOUT_MISSING.status
    )
    assert "`spread`" in calcfunction.exit_message


def test_bands_missing(generate_wannierjl_node, generate_parser):
    """Test that missing band structure files are reported."""
    node = generate_wannierjl_node(LOCALIZE_COMMANDS, exclude=("wjl_band.dat",))
    parser = generate_parser(ENTRY_POINT)
    _, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_failed
    assert (
        calcfunction.exit_status
        == node.process_class.exit_codes.ERROR_OUTPUT_FILE_MISSING.status
    )


def test_not_converged(generate_wannierjl_node, generate_parser, filepath_localize):
    """Test that a localization stopped by the iteration limit is reported, with its outputs."""
    stdout = (filepath_localize / "localize.out").read_text(encoding="utf-8")
    assert "iterations: spread_tolerance" in stdout
    stdout = stdout.replace(
        "iterations: spread_tolerance", "iterations: iteration_limit"
    )
    node = generate_wannierjl_node(
        LOCALIZE_COMMANDS, overrides={"localize.out": stdout}
    )
    parser = generate_parser(ENTRY_POINT)
    results, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_failed
    assert (
        calcfunction.exit_status
        == node.process_class.exit_codes.ERROR_LOCALIZATION_NOT_CONVERGED.status
    )
    assert "iteration_limit" in calcfunction.exit_message
    assert results["output_parameters"]["converged"] is False
    assert "interpolated_bands" in results


def _interrupted_stdout(filepath_localize, checkpoints=()):
    """Return the stdout of the localization fixture cut during the iterations, with `checkpoints`."""
    lines = (
        (filepath_localize / "localize.out").read_text(encoding="utf-8").splitlines()
    )
    end = next(i for i, line in enumerate(lines) if line.startswith("Stopped after"))
    lines = lines[: end - 20]
    for iteration, objective in checkpoints:
        lines.append(
            f"Checkpoint: gauge of iteration {iteration}, objective {objective:.8f}, "
            "written to wjl_checkpoint_u_ibz.mat"
        )
    return "\n".join(lines) + "\n"


def test_parse_localize_interrupted(filepath_localize):
    """Test `parse_localize` on the stdout of a localization interrupted during the iterations."""
    stdout = _interrupted_stdout(filepath_localize, ((480, 91.5), (950, 81.25)))
    result = parse_localize(stdout.splitlines())

    assert result["interrupted"] is True
    # the last saved gauge
    assert result["checkpoint_file"] == "wjl_checkpoint_u_ibz.mat"
    assert result["checkpoint_iteration"] == 950
    assert result["checkpoint_objective"] == pytest.approx(81.25)
    # the only table of spreads is that of the initial gauge
    assert result["Omega_total_input_gauge"] == pytest.approx(112.66451693)
    assert result["Omega_total_initial"] == pytest.approx(238.55783776)
    for key in ("Omega_total", "wannier_functions_output", "converged"):
        assert key not in result

    # without a saved gauge
    result = parse_localize(_interrupted_stdout(filepath_localize).splitlines())
    assert result["interrupted"] is True
    assert "checkpoint_file" not in result
    # nothing written yet
    assert parse_localize([]) == {"interrupted": True}


def test_parse_localize_checkpoints(filepath_localize):
    """Test that the checkpoints of a localization which reached its end are not reported."""
    stdout = (filepath_localize / "localize.out").read_text(encoding="utf-8")
    stdout = stdout.replace(
        "Stopped after",
        "Checkpoint: gauge of iteration 950, objective 81.25000000, written to "
        "wjl_checkpoint_u_ibz.mat\nStopped after",
    )
    result = parse_localize(stdout.splitlines())

    assert "interrupted" not in result
    assert "checkpoint_file" not in result
    assert result["number_of_iterations"] == 1294
    assert result["Omega_total"] == pytest.approx(80.31690116)


@pytest.mark.parametrize("with_checkpoint", (True, False))
def test_interrupted(
    generate_wannierjl_node, generate_parser, filepath_localize, with_checkpoint
):
    """Test a localization interrupted by the time limit of the job: the next commands did not run."""
    checkpoints = ((950, 81.25),) if with_checkpoint else ()
    node = generate_wannierjl_node(
        LOCALIZE_COMMANDS,
        files=["localize.err"],
        overrides={"localize.out": _interrupted_stdout(filepath_localize, checkpoints)},
    )
    parser = generate_parser(ENTRY_POINT)
    results, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_failed
    assert (
        calcfunction.exit_status
        == node.process_class.exit_codes.ERROR_LOCALIZATION_INTERRUPTED.status
    )
    parameters = results["output_parameters"].get_dict()
    assert parameters["interrupted"] is True
    if with_checkpoint:
        assert parameters["checkpoint_file"] == "wjl_checkpoint_u_ibz.mat"
        assert "iteration 950" in calcfunction.exit_message
    else:
        assert "checkpoint_file" not in parameters
        assert "saved no gauge" in calcfunction.exit_message


SHELLS_TOML = """\
amn_file = "aiida.iamn"
energy_max = 7.19
n_bands = 284
n_kpoints = 16
n_projectors = 6
n_states = 1234
orthonormalized = true

[[shells]]
band = 12
energy = 1.25
kpoint = 3
l = 0
n = 1
projectors = [1, 2]
score = 0.91
species = "As"

[[shells]]
band = 40
energy = 6.5
kpoint = 1
l = 1
n = 1
projectors = [3, 4, 5, 6]
score = 0.094
species = "As"
"""


def test_projector_shells(generate_wannierjl_node, generate_parser):
    """Test parsing the `projector-shells` subcommand: the table of `wjl_shells.toml`."""
    node = generate_wannierjl_node(
        [["projector-shells", "aiida", "--symmetric"]],
        files=[],
        overrides={
            "projector-shells.out": "",
            "projector-shells.err": "",
            "wjl_shells.toml": SHELLS_TOML,
        },
    )
    parser = generate_parser(ENTRY_POINT)
    results, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_finished_ok, calcfunction.exit_message
    table = results["projector_shells"].get_dict()
    assert table["n_projectors"] == 6 and table["energy_max"] == 7.19
    assert table["orthonormalized"] is True
    assert [shell["projectors"] for shell in table["shells"]] == [[1, 2], [3, 4, 5, 6]]
    assert [shell["score"] for shell in table["shells"]] == [0.91, 0.094]
    assert results["output_parameters"]["commands"] == ["projector-shells"]


@pytest.mark.parametrize(
    "content, exit_code",
    (
        (None, "ERROR_OUTPUT_FILE_MISSING"),
        ("n_projectors = [", "ERROR_OUTPUT_PARSING"),
        ("n_projectors = 6\n", "ERROR_OUTPUT_PARSING"),
    ),
)
def test_projector_shells_failed(
    generate_wannierjl_node, generate_parser, content, exit_code
):
    """Test that a missing or incomplete table of the shells is reported."""
    overrides = {"projector-shells.out": "", "projector-shells.err": ""}
    if content is not None:
        overrides["wjl_shells.toml"] = content
    node = generate_wannierjl_node(
        [["projector-shells", "aiida"]], files=[], overrides=overrides
    )
    parser = generate_parser(ENTRY_POINT)
    _, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_failed
    assert (
        calcfunction.exit_status
        == getattr(node.process_class.exit_codes, exit_code).status
    )

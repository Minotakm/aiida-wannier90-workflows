"""Tests for the `WannierjlParser` class."""

import io

import pytest

from aiida import orm
from aiida.common import LinkType

from aiida_wannier90_workflows.parsers.wannierjl import (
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


def test_localize(generate_wannierjl_node, generate_parser):
    """Test parsing a successful localization."""
    node = generate_wannierjl_node(LOCALIZE_COMMANDS)
    parser = generate_parser(ENTRY_POINT)
    results, calcfunction = parser.parse_from_node(node, store_provenance=False)

    assert calcfunction.is_finished, calcfunction.exception
    assert calcfunction.is_finished_ok, calcfunction.exit_message

    parameters = results["output_parameters"].get_dict()
    assert parameters["commands"] == ["localize", "spread", "tb", "band-structure"]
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

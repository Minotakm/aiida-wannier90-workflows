"""Tests for the `WannierjlStashParser` class."""

import io

import pytest

from aiida import orm
from aiida.common import LinkType

from aiida_wannier90_workflows.parsers.wannierjl_stash import parse_stash

# pylint: disable=redefined-outer-name

ENTRY_POINT = "wannier90_workflows.wannierjl_stash"

STDOUT = """STORED model/wjl_tb.h5 97577567 97577567
STORED model/aiida.win.gz 18438 4210
STORED overlaps/aiida.iamn.gz 38489187 10007188
STORED overlaps/aiida.immn.gz 360089367 126031278
"""


@pytest.fixture
def generate_stash_node(fixture_localhost):
    """Return a `CalcJobNode` of a `WannierjlStashCalculation` with a `retrieved` folder."""

    def _generate_stash_node(stdout=None):
        from aiida.plugins.entry_point import format_entry_point_string

        entry_point = format_entry_point_string("aiida.calculations", ENTRY_POINT)
        node = orm.CalcJobNode(computer=fixture_localhost, process_type=entry_point)
        node.set_option("resources", {"num_machines": 1, "num_mpiprocs_per_machine": 1})
        node.set_option("max_wallclock_seconds", 1800)
        node.store()

        retrieved = orm.FolderData()
        if stdout is not None:
            retrieved.base.repository.put_object_from_filelike(
                io.BytesIO(stdout.encode("utf-8")), "stash.out"
            )
        retrieved.base.links.add_incoming(
            node, link_type=LinkType.CREATE, link_label="retrieved"
        )
        retrieved.store()
        return node

    return _generate_stash_node


def test_parse_stash():
    """Test `parse_stash` on the stdout of the script."""
    result = parse_stash((STDOUT + "STASH DONE\n").splitlines())
    assert result["finished"] is True
    assert result["missing"] == []
    assert result["failed"] == []
    assert list(result["files"]) == [
        "model/wjl_tb.h5",
        "model/aiida.win.gz",
        "overlaps/aiida.iamn.gz",
        "overlaps/aiida.immn.gz",
    ]
    assert result["files"]["overlaps/aiida.immn.gz"] == {
        "original_size": 360089367,
        "size": 126031278,
    }
    assert result["original_size"] == 97577567 + 18438 + 38489187 + 360089367
    assert result["size"] == 97577567 + 4210 + 10007188 + 126031278

    lines = [
        "STORED model/wjl_tb.h5 100 100",
        "MISSING aiida.ispn",
        "FAILED aiida.immn",
        "MISSING aiida.iaovl",
        "STASH FAILED: 3 files",
    ]
    result = parse_stash(lines)
    assert result["finished"] is False
    assert result["missing"] == ["aiida.iaovl", "aiida.ispn"]
    assert result["failed"] == ["aiida.immn"]
    assert result["size"] == 100

    assert parse_stash([]) == {
        "files": {},
        "missing": [],
        "failed": [],
        "finished": False,
        "original_size": 0,
        "size": 0,
    }


def test_default(generate_stash_node, generate_parser):
    """Test the parser on a calculation which stored all its files."""
    node = generate_stash_node(STDOUT + "STASH DONE\n")
    results, calcfunction = generate_parser(ENTRY_POINT).parse_from_node(
        node, store_provenance=False
    )

    assert calcfunction.is_finished_ok, calcfunction.exit_message
    parameters = results["output_parameters"].get_dict()
    assert len(parameters["files"]) == 4
    assert parameters["files"]["model/aiida.win.gz"] == {
        "original_size": 18438,
        "size": 4210,
    }
    assert parameters["size"] == 233620243
    assert parameters["finished"] is True


@pytest.mark.parametrize(
    "stdout, label, message",
    (
        (None, "ERROR_OUTPUT_STDOUT_MISSING", "was not retrieved"),
        (
            STDOUT + "MISSING aiida.ispn\nSTASH FAILED: 1 files\n",
            "ERROR_MISSING_FILES",
            "not in the source folder: aiida.ispn.",
        ),
        (
            STDOUT + "FAILED aiida.ispn\nFAILED aiida.isym\nSTASH FAILED: 2 files\n",
            "ERROR_FAILED_FILES",
            "differs from the source: aiida.ispn, aiida.isym.",
        ),
        # e.g. interrupted by the time limit of the job
        (STDOUT, "ERROR_NOT_FINISHED", "did not reach its end"),
    ),
)
def test_failures(generate_stash_node, generate_parser, stdout, label, message):
    """Test the exit codes of the parser."""
    node = generate_stash_node(stdout)
    _, calcfunction = generate_parser(ENTRY_POINT).parse_from_node(
        node, store_provenance=False
    )

    exit_codes = node.process_class.exit_codes
    assert calcfunction.is_failed
    assert calcfunction.exit_status == getattr(exit_codes, label).status
    assert message in calcfunction.exit_message

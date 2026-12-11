"""Tests for the scan of the projectability thresholds."""

import pytest

from aiida import orm

from aiida_wannier90_workflows.utils.threshold_scan import (
    DIS_PROJ_MAX_RANGE,
    DIS_PROJ_MIN_RANGE,
    get_pending_thresholds,
    get_threshold_grid,
    select_attempt,
    select_threshold_attempt,
)


def _attempt(dis_proj_max, dis_proj_min, distance, exit_status=0):
    return {
        "dis_proj_max": dis_proj_max,
        "dis_proj_min": dis_proj_min,
        "exit_status": exit_status,
        "bands_distance": distance,
    }


def test_get_threshold_grid():
    """Test the order of the grid: `dis_proj_max` changes the fastest."""
    grid = get_threshold_grid(DIS_PROJ_MAX_RANGE, DIS_PROJ_MIN_RANGE)
    assert len(grid) == 20
    assert grid[:5] == [
        (0.99, 0.02),
        (0.95, 0.02),
        (0.90, 0.02),
        (0.85, 0.02),
        (0.99, 0.01),
    ]
    assert grid[-1] == (0.85, 0.0)


def test_get_pending_thresholds():
    """Test that the pairs which were tried are left out, whatever the order of the attempts."""
    attempts = [
        _attempt(0.95, 0.01, 0.03),
        _attempt(0.99, 0.02, None, exit_status=300),
    ]
    pending = get_pending_thresholds(attempts, DIS_PROJ_MAX_RANGE, DIS_PROJ_MIN_RANGE)
    assert len(pending) == 18
    assert pending[0] == (0.95, 0.02)
    assert (0.95, 0.01) not in pending
    # the thresholds of the first localization need not be on the grid
    pending = get_pending_thresholds([_attempt(0.97, 0.01, 0.03)], [0.95, 0.9], [0.01])
    assert pending == [(0.95, 0.01), (0.9, 0.01)]
    # without thresholds in the win file, nothing of the grid was tried
    assert len(get_pending_thresholds([_attempt(None, None, 0.03)], [0.95], [0.01])) == 1


def test_select_attempt():
    """Test that the successful attempt with the smallest distance is kept."""
    attempts = [
        _attempt(0.95, 0.01, 0.030),
        _attempt(0.99, 0.02, None, exit_status=300),
        _attempt(0.95, 0.02, 0.012),
        _attempt(0.90, 0.02, 0.020),
    ]
    selection = select_attempt(attempts, 0.01)
    assert selection["best"] == 2
    assert selection["dis_proj_max"] == 0.95
    assert selection["dis_proj_min"] == 0.02
    assert selection["bands_distance"] == pytest.approx(0.012)
    assert selection["reached_threshold"] is False
    assert selection["attempts"] == attempts

    assert select_attempt(attempts, 0.012)["reached_threshold"] is True

    # all failed
    selection = select_attempt([_attempt(0.95, 0.01, None, exit_status=400)], 0.01)
    assert selection["best"] is None
    assert selection["reached_threshold"] is False

    # no distance, e.g. without reference bands: the first successful one
    selection = select_attempt(
        [_attempt(0.95, 0.01, None, exit_status=300), _attempt(0.99, 0.02, None)], 0.01
    )
    assert selection["best"] == 1
    assert selection["bands_distance"] is None
    assert selection["reached_threshold"] is False


def test_select_threshold_attempt():
    """Test the calcfunction which stores the selection."""
    attempts = [_attempt(0.95, 0.01, 0.030), _attempt(0.99, 0.02, 0.004)]
    selection = select_threshold_attempt(orm.List(attempts), orm.Float(0.01))
    assert selection.is_stored
    assert selection["best"] == 1
    assert selection["reached_threshold"] is True

"""Unit tests for the :py:mod:`~aiida_quantumespresso.utils.kpoints` module."""

import numpy as np

from aiida import orm


def test_create_kpoints_from_distance(generate_structure):
    """Test the function ``aiida_wannier90_workflows.utils.kpoints.create_kpoints_from_distance``."""
    from aiida_wannier90_workflows.utils.kpoints import create_kpoints_from_distance

    structure = generate_structure("Si")
    kpoints = create_kpoints_from_distance(structure, 0.2)
    mesh, offset = kpoints.get_kpoints_mesh()

    assert np.allclose(mesh, [11, 11, 11])
    assert np.allclose(offset, [0.0, 0.0, 0.0])

    # Test force_parity
    kpoints = create_kpoints_from_distance(structure, 0.2, force_parity=True)
    mesh, offset = kpoints.get_kpoints_mesh()

    assert np.allclose(mesh, [12, 12, 12])
    assert np.allclose(offset, [0.0, 0.0, 0.0])


def test_create_kpoints_from_distance_equal_lengths():
    """Test that ``create_kpoints_from_distance`` returns a uniform mesh for cell vectors of equal length.

    The reciprocal vectors of this primitive cell, in a body-centred tetragonal setting, have
    different lengths: without the rule the mesh would be 10x10x11.
    """
    from aiida_wannier90_workflows.utils.kpoints import create_kpoints_from_distance

    half_a, half_c = 2.0593, 2.9123
    structure = orm.StructureData(
        cell=[
            [-half_a, half_a, half_c],
            [half_a, -half_a, half_c],
            [half_a, half_a, -half_c],
        ]
    )
    structure.append_atom(position=(0.0, 0.0, 0.0), symbols="Al", name="Al")

    mesh, offset = create_kpoints_from_distance(structure, 0.2).get_kpoints_mesh()
    assert np.allclose(mesh, [11, 11, 11])
    assert np.allclose(offset, [0.0, 0.0, 0.0])

    mesh, _ = create_kpoints_from_distance(
        structure, orm.Float(0.2), force_parity=orm.Bool(True)
    ).get_kpoints_mesh()
    assert np.allclose(mesh, [12, 12, 12])

    # A non-periodic direction keeps its single k-point
    structure.pbc = (True, True, False)
    mesh, _ = create_kpoints_from_distance(structure, 0.2).get_kpoints_mesh()
    assert np.allclose(mesh, [10, 10, 1])


def test_create_kpoints_from_distance_minimum():
    """Test that ``create_kpoints_from_distance`` gives at least three k-points in a periodic direction.

    The cell of I8Pb4 (MC3D), with a c vector of 28.5 Angstrom: without the rule the mesh is 9x9x2, on
    which the localization of the Wannier functions fails.
    """
    from aiida_wannier90_workflows.utils.kpoints import create_kpoints_from_distance

    structure = orm.StructureData(
        cell=[[4.51741, 0.0, 0.0], [-2.2587, 3.91219, 0.0], [0.0, 0.0, 28.49644]]
    )
    structure.append_atom(position=(0.0, 0.0, 0.0), symbols="Pb", name="Pb")

    mesh, offset = create_kpoints_from_distance(structure, 0.2).get_kpoints_mesh()
    assert np.allclose(mesh, [9, 9, 3])
    assert np.allclose(offset, [0.0, 0.0, 0.0])

    mesh, _ = create_kpoints_from_distance(structure, 0.2, minimum=1).get_kpoints_mesh()
    assert np.allclose(mesh, [9, 9, 2])

    # The lower limit keeps the parity
    mesh, _ = create_kpoints_from_distance(
        structure, 0.2, force_parity=True
    ).get_kpoints_mesh()
    assert np.allclose(mesh, [10, 10, 4])

    # A non-periodic direction keeps its single k-point
    structure.pbc = (True, True, False)
    mesh, _ = create_kpoints_from_distance(structure, 0.2).get_kpoints_mesh()
    assert np.allclose(mesh, [9, 9, 1])


def test_get_mesh_from_kpoints():
    """Test the function ``aiida_wannier90_workflows.utils.kpoints.get_mesh_from_kpoints``."""
    from aiida_wannier90_workflows.utils.kpoints import (
        cartesian_product,
        get_mesh_from_kpoints,
    )

    x = np.linspace(0, 1, 3)
    y = np.linspace(0, 1, 4)
    z = np.linspace(0, 1, 5)
    klist = cartesian_product(x, y, z)
    kpoints = orm.KpointsData()
    kpoints.set_kpoints(klist)

    mesh = get_mesh_from_kpoints(kpoints)

    assert np.allclose(mesh, [3, 4, 5])

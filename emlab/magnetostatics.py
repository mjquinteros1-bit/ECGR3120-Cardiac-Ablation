
"""ECGR 3120 - Course Project
Milestone 1: Navigation Field
Author: Miguel Quinteros
"""

import numpy as np

from . import constants as C
from .geometry import CoilPair


def loop_segments(radius, centre_z=0.0, n_seg=400):
    """Divide a circular current loop into straight segments."""

    phi = np.linspace(0, 2 * np.pi, n_seg + 1)

    x = radius * np.cos(phi)
    y = radius * np.sin(phi)
    z = np.full_like(phi, centre_z)

    nodes = np.stack([x, y, z], axis=1)

    seg_vec = nodes[1:] - nodes[:-1]
    seg_mid = 0.5 * (nodes[1:] + nodes[:-1])

    return seg_mid, seg_vec


def biot_savart(points, seg_mid, seg_vec, current):
    """Calculate magnetic flux density using the Biot-Savart law."""

    points = np.atleast_2d(np.asarray(points, dtype=float))

    R = points[:, None, :] - seg_mid[None, :, :]
    dist = np.linalg.norm(R, axis=2)

    cross_product = np.cross(seg_vec[None, :, :], R)

    contributions = cross_product / dist[:, :, None]**3

    B = (C.MU0 * current / (4 * np.pi)) * np.sum(
        contributions, axis=1
    )

    return B


def coil_pair_field(points, coil: CoilPair = None, n_seg=400):
    """Calculate the combined magnetic field of both coils."""

    if coil is None:
        coil = CoilPair()

    points = np.atleast_2d(points)
    total = np.zeros((points.shape[0], 3))

    for zc in coil.centres:
        mid, vec = loop_segments(coil.radius, zc, n_seg)

        total += biot_savart(
            points, mid, vec, coil.ampere_turns
        )

    return total


def on_axis_loop_bz(z, radius, current, turns=1):
    """Calculate the theoretical on-axis field of one coil."""

    z = np.asarray(z, dtype=float)

    return (
        C.MU0 * turns * current * radius**2
        / (2 * (radius**2 + z**2)**1.5)
    )


def on_axis_pair_bz(z, coil: CoilPair = None):
    """Calculate the theoretical on-axis field of both coils."""

    if coil is None:
        coil = CoilPair()

    z = np.asarray(z, dtype=float)
    za, zb = coil.centres

    return (
        on_axis_loop_bz(
            z - za, coil.radius, coil.current, coil.turns
        )
        + on_axis_loop_bz(
            z - zb, coil.radius, coil.current, coil.turns
        )
    )


def uniformity(field_magnitudes, reference=None):
    """Calculate magnetic field variation as a fraction."""

    values = np.asarray(field_magnitudes, dtype=float)

    if reference is None:
        reference = values.mean()

    return (values.max() - values.min()) / reference


def working_volume_points(half_width=0.050, n=7):
    """Generate a three-dimensional grid of field points."""

    s = np.linspace(-half_width, half_width, n)

    X, Y, Z = np.meshgrid(s, s, s, indexing="ij")

    return np.stack(
        [X.ravel(), Y.ravel(), Z.ravel()], axis=1
    )

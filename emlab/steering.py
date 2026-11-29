
"""ECGR 3120 - Course Project
Milestone 2: Force and Torque
Author: Miguel Quinteros
"""

import numpy as np

from scipy.optimize import brentq
from . import constants as C
from .geometry import TipMagnet, Catheter
from .magnetostatics import loop_segments


def moment_vector(magnet: TipMagnet = None,
                  direction=(0.0, 0.0, 1.0)):
    """Calculate the magnetic moment vector."""

    if magnet is None:
        magnet = TipMagnet()

    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)

    return magnet.moment_magnitude * d


def equivalent_loop(magnet: TipMagnet = None,
                    tilt=0.0, n_seg=180):
    """Represent the permanent magnet as a current loop."""

    if magnet is None:
        magnet = TipMagnet()

    current = magnet.magnetisation * magnet.length

    mid, vec = loop_segments(
        magnet.radius, 0.0, n_seg
    )

    c = np.cos(tilt)
    s = np.sin(tilt)

    rot = np.array([
        [c, 0, s],
        [0, 1, 0],
        [-s, 0, c]
    ])

    return mid @ rot.T, vec @ rot.T, current


def force_on_loop(seg_mid, seg_vec, current, b_field):
    """Calculate the net magnetic force on the loop."""

    if callable(b_field):
        B = b_field(seg_mid)
    else:
        B = np.broadcast_to(
            np.asarray(b_field, dtype=float),
            seg_mid.shape
        )

    return current * np.sum(
        np.cross(seg_vec, B), axis=0
    )


def torque_on_loop(seg_mid, seg_vec, current, b_field,
                   origin=(0.0, 0.0, 0.0)):
    """Calculate the magnetic torque about an origin."""

    if callable(b_field):
        B = b_field(seg_mid)
    else:
        B = np.broadcast_to(
            np.asarray(b_field, dtype=float),
            seg_mid.shape
        )

    dF = current * np.cross(seg_vec, B)

    r = seg_mid - np.asarray(origin, dtype=float)

    return np.sum(np.cross(r, dF), axis=0)


def equilibrium_tilt(commanded, b_magnitude,
                     catheter: Catheter = None):
    """Solve for the catheter's equilibrium angle."""

    if catheter is None:
        catheter = Catheter()

    m = catheter.magnet.moment_magnitude
    k = catheter.shaft_stiffness

    if commanded <= 0:
        return 0.0

    def residual(theta):
        return (
            k * theta
            - m * b_magnitude * np.sin(commanded - theta)
        )

    return float(
        brentq(residual, 0.0, commanded, xtol=1e-12)
    )


def angle_error(commanded, b_magnitude,
                catheter: Catheter = None):
    """Calculate commanded angle minus achieved angle."""

    return commanded - equilibrium_tilt(
        commanded, b_magnitude, catheter
    )

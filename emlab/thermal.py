"""ECGR 3120 - Course Project
Milestone 3: Coil Budget
Author: Miguel Quinteros
"""

import numpy as np

from . import constants as C
from .geometry import CoilPair
from .magnetostatics import loop_segments, biot_savart


def wire_resistance(length, area, sigma=C.SIGMA_COPPER):
    """Resistance of a straight conductor."""
    return length / (sigma * area)


def coil_resistance(coil: CoilPair = None, sigma=C.SIGMA_COPPER):
    """Resistance of ONE coil."""
    if coil is None:
        coil = CoilPair()
    return wire_resistance(coil.wire_length, coil.wire_area, sigma)


def coil_dissipation(coil: CoilPair = None, sigma=C.SIGMA_COPPER):
    """Heat dissipated in one coil winding."""
    if coil is None:
        coil = CoilPair()
    return coil.current**2 * coil_resistance(coil, sigma)


def current_density(coil: CoilPair = None):
    """Current density in the conductor, A/m^2."""
    if coil is None:
        coil = CoilPair()
    return coil.current / coil.wire_area


def force_between_coils(coil: CoilPair = None, n_seg=720):
    """Axial force between the two coils, positive = attraction."""
    if coil is None:
        coil = CoilPair()

    za, zb = coil.centres

    mid1, vec1 = loop_segments(coil.radius, za, n_seg)
    mid2, vec2 = loop_segments(coil.radius, zb, n_seg)

    B1 = biot_savart(mid2, mid1, vec1, coil.ampere_turns)
    F = coil.ampere_turns * np.sum(np.cross(vec2, B1), axis=0)

    return float(-F[2])


def force_per_length_parallel_wires(current_1, current_2, separation):
    """Force per unit length between long parallel wires."""
    return C.MU0 * current_1 * current_2 / (2 * np.pi * separation)


def convective_area(coil: CoilPair = None):
    """Outer surface area of the winding bundle, m^2."""
    if coil is None:
        coil = CoilPair()

    side = np.sqrt(coil.turns * coil.wire_area)
    return (2 * np.pi * coil.radius) * (4 * side)


def temperature_rise(coil: CoilPair = None, h=C.H_FREE_CONVECTION):
    """Lumped free-convection temperature rise, kelvin."""
    if coil is None:
        coil = CoilPair()
    return coil_dissipation(coil) / (h * convective_area(coil))
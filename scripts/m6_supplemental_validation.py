
"""ECGR 3120 - Course Project
Supplemental Numerical Validation
Author: Miguel Quinteros
"""

import _bootstrap

import numpy as np

from emlab import conduction as cd
from emlab import steering as st
from emlab.geometry import (
    AblationSettings,
    Catheter,
    seating_depth
)


def print_results(label, out):
    print(
        f"{label:12s} | "
        f"Z = {out['impedance']:.4f} ohm | "
        f"Tissue = {out['fraction_myocardium']*100:.4f}% | "
        f"Lesion = {out['lesion_volume']*1e9:.4f} mm^3"
    )


# STUDY 1: Harmonic vs arithmetic conductivity

print("=" * 65)
print("STUDY 1: HARMONIC VS ARITHMETIC MEAN")
print("=" * 65)

original_mean = cd.harmonic_mean

for depth in (0.5e-3, 2.0e-3, 3.5e-3):

    settings = AblationSettings(
        depth=depth,
        cells_per_tip_radius=12
    )

    print(f"\nContact depth: {depth*1000:.2f} mm")

    harmonic = cd.solve(settings)

    try:
        cd.harmonic_mean = lambda a, b: 0.5 * (a + b)
        arithmetic = cd.solve(settings)

    finally:
        cd.harmonic_mean = original_mean

    print_results("Harmonic", harmonic)
    print_results("Arithmetic", arithmetic)

    for key in ("impedance", "lesion_volume"):
        change = (
            100 * (arithmetic[key] - harmonic[key])
            / harmonic[key]
        )
        print(f"{key} change: {change:+.4f}%")

    share_change = 100 * (
        arithmetic["fraction_myocardium"]
        - harmonic["fraction_myocardium"]
    )

    print(
        f"Tissue share change: "
        f"{share_change:+.4f} percentage points"
    )


# STUDY 2: Lesion volume grid refinement

print("\n" + "=" * 65)
print("STUDY 2: LESION VOLUME GRID REFINEMENT")
print("=" * 65)

commanded = np.radians(75.0)
catheter = Catheter()

for field in (0.040, 0.080, 0.160):

    reached = st.equilibrium_tilt(
        commanded, field, catheter
    )

    error = commanded - reached
    depth = float(seating_depth(error))

    print(f"\nMagnetic field: {field*1000:.0f} mT")
    print(f"Commanded angle: 75 degrees")
    print(f"Seating depth: {depth*1000:.4f} mm")

    volumes = {}

    for cells in (6, 12, 24):

        settings = AblationSettings(
            depth=depth,
            cells_per_tip_radius=cells
        )

        out = cd.solve(settings)
        volume = out["lesion_volume"] * 1e9
        volumes[cells] = volume

        print(
            f"{cells:2d} cells/radius: "
            f"{volume:.4f} mm^3"
        )

    difference = abs(volumes[24] - volumes[12])

    relative_difference = (
        difference / volumes[24] * 100
    )

    lower_bound = volumes[12] - difference

    print(f"12-to-24 difference: {difference:.4f} mm^3")
    print(f"Relative difference: {relative_difference:.4f}%")
    print(f"Estimated numerical margin: +/- {difference:.4f} mm^3")
    print(f"Estimated lower value: {lower_bound:.4f} mm^3")

    extrapolated = 2 * volumes[24] - volumes[12]

    print(
        f"First-order extrapolation: "
        f"{extrapolated:.4f} mm^3"
    )

print("\nSupplemental validation complete.")

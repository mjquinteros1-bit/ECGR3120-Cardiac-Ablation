# ECGR 3120 - Magnetically Steered Cardiac Ablation

## Project Information

- University: UNC Charlotte
- Course: ECGR 3120 - Electromagnetic Fields and Waves
- Semester: Fall 2026
- Instructor: Dr. Soumitra R. Joy
- Author: Miguel Quinteros

## Project Overview

This project models a magnetically steered cardiac ablation
system using electromagnetic field calculations, magnetic
force and torque, coil power dissipation, and finite-volume
electrical conduction in tissue.

## Installation

Python 3.13.7 was used during project development and testing.

Clone this repository:

```bash
git clone https://github.com/mjquinteros1-bit/ECGR3120-Cardiac-Ablation.git
cd ECGR3120-Cardiac-Ablation
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Install the required dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Acceptance Testing

Run the complete acceptance test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Expected result: 29 passed.

## Running the Milestones

### Milestone 1 - Navigation Field

```powershell
.\.venv\Scripts\python.exe scripts/m1_navigation_field.py
```

### Milestone 2 - Force and Torque

```powershell
.\.venv\Scripts\python.exe scripts/m2_steering.py
```

### Milestone 3 - Coil Budget

```powershell
.\.venv\Scripts\python.exe scripts/m3_coil_budget.py
```

### Milestone 4 - Conduction in Tissue

```powershell
.\.venv\Scripts\python.exe scripts/m4_tissue.py
```

Improved figure formatting for the technical report:

```powershell
.\.venv\Scripts\python.exe scripts/m4_tissue_report.py
```

### Milestone 5 - System Integration

```powershell
.\.venv\Scripts\python.exe scripts/m5_system.py
```

## Supplemental Numerical Validation

```powershell
.\.venv\Scripts\python.exe scripts/m6_supplemental_validation.py
```

This script evaluates harmonic versus arithmetic conductivity
averaging and lesion-volume grid refinement.

## Optional Interactive Simulator

Cardiac Ablation Interactive Simulator (CAIS):

```powershell
.\.venv\Scripts\python.exe scripts/cardiac_ablation_simulator_v2.py
```

The simulator provides an interactive demonstration of the
electromagnetic model and is not intended for clinical use.

## Baseline Results

| Parameter | Computed Result |
|---|---:|
| Helmholtz center field | 79.642 mT |
| On-axis field uniformity | 0.0469% |
| Coil dissipation per coil | 1.451 kW |
| Coil attraction force | 690.3 N |
| Acceptance tests passed | 29/29 |

## Design Recommendation

An applied magnetic field of 80 mT is recommended among
the three tested field strengths for the assumed minimum
lesion-proxy volume of 300 cubic millimeters.

This threshold is an engineering design-study assumption,
not a clinically validated treatment criterion.

## Model Limitations

The tissue conduction model is static, and the calculated
lesion volume is a power-density threshold proxy rather
than a prediction of actual thermal tissue damage.

The anatomical simulator is schematic and intended solely
for educational purposes.

## Acknowledgments

The original project framework, acceptance tests, constants,
geometry definitions, and provided numerical solver components
were supplied by Dr. Soumitra R. Joy for ECGR 3120.

"""
Day 17 – Future PINN Validation Requirements
==============================================
Documents all requirements for developing a future real-CFD-based PINN
using EEE-HPT data, based on Day 16 and Day 17 findings.

This script does NOT retrain the existing PINN.
It produces a structured requirements document.

Saves: backend/day17_results/pinn_requirements.json
"""

import sys, json
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
RESULTS = BACKEND / "day17_results"
RESULTS.mkdir(exist_ok=True)


def main():
    print("="*70)
    print("DAY 17 – FUTURE PINN REQUIREMENTS")
    print("="*70)

    requirements = {
        "purpose": (
            "Requirements for developing a future Physics-Informed Neural Network "
            "that can be trained and validated against EEE-HPT CFD data."
        ),

        "1_absolute_temperature": {
            "status": "PARTIALLY_AVAILABLE",
            "finding": (
                "StaticTemperature_K is stored in absolute Kelvin (confirmed from .INOUT files). "
                "However, ~88% of extracted surface points have near-zero or negative temperatures "
                "from endwall mesh regions. Only ~10-12% per zone (~686-740 pts) are in the "
                "expected HPT blade range [900-1800K]."
            ),
            "action_required": (
                "Filter to T > 900K OR obtain mesh connectivity tables to separate "
                "blade-surface from endwall nodes geometrically."
            ),
        },

        "2_reference_temperature": {
            "status": "NOT_NEEDED",
            "finding": (
                "No T_ref is used — temperatures are absolute Kelvin in the LEO solver. "
                "The near-zero and negative values are endwall/connectivity artefacts, "
                "NOT reference-relative temperatures."
            ),
            "action_required": "No T_ref conversion required. Filter by geometry or T threshold.",
        },

        "3_coordinate_system": {
            "status": "REQUIRES_CONVERSION",
            "finding": (
                "LEO solver uses cylindrical coordinates (x=axial, r=radial, θ=circumferential). "
                "Extracted coordinates appear to be: X~rθ [mm], Y~r [mm], Z~x [mm]. "
                "The actual mapping depends on how Tecplot exported the cylindrical variables."
            ),
            "action_required": (
                "Confirm Tecplot export variable mapping (which column = axial x, which = r). "
                "Convert cylindrical (x, r, θ) to Cartesian (X, Y, Z) if needed. "
                "Normalise to [0,1] using blade bounding box per blade row."
            ),
        },

        "4_blade_geometry": {
            "status": "AVAILABLE_INCOMPLETE",
            "finding": (
                "IGS/STEP/STL files available in EEE_Files. hub.csv and shroud.csv "
                "define the annulus in (x, r) cylindrical coordinates. "
                "19 blade section CSV files available (x, rθ, r) per blade row."
            ),
            "action_required": (
                "Load blade section CSV files for coordinate normalisation bounding box. "
                "Use hub.csv and shroud.csv to define the computational domain boundaries."
            ),
        },

        "5_operating_conditions": {
            "status": "AVAILABLE",
            "finding": {
                "HPT_Stator1_blade0": {"inlet_T0_K": 1588.0, "inlet_P0_kNm2": 1257.4},
                "HPT_Rotor1_blade1":  {"inlet_T0_K": 1416.0, "inlet_P0_kNm2": 1118.0},
                "HPT_Stator2_blade2": {"inlet_T0_K": 1318.0, "inlet_P0_kNm2": 540.8},
                "HPT_Rotor2_blade3":  {"inlet_T0_K": 1108.0, "inlet_P0_kNm2": 252.0},
            },
            "action_required": "Use per-blade-row conditions for normalisation and BCs.",
        },

        "6_steady_state_vs_transient": {
            "status": "BLOCKER",
            "finding": (
                "EEE-HPT CFD is steady-state (single snapshot, no time dimension). "
                "The existing PINN includes a time dimension t ∈ [0,1] from the "
                "transient heat equation. A direct comparison requires either: "
                "(a) removing t from the PINN (steady-state formulation), or "
                "(b) setting t to a physically justified fixed value."
            ),
            "action_required": (
                "Redesign the PINN as a steady-state model "
                "(remove t input, use ∇²T = 0 or Navier-Stokes energy equation). "
                "Or: use the CFD as a boundary condition dataset only (no full validation)."
            ),
        },

        "7_governing_equation": {
            "status": "MISMATCH",
            "finding": (
                "Current PINN enforces: T_t = α(T_xx + T_yy + T_zz) (transient conduction). "
                "EEE-HPT CFD solves: full Navier-Stokes with turbulence (k-ω), compressible flow. "
                "These are different governing equations."
            ),
            "action_required": (
                "A new PINN for HPT validation should enforce: "
                "∇·(ρu T) = ∇·(k∇T) + Φ (energy transport equation), or "
                "use the CFD data purely as supervised labels without PDE loss enforcement."
            ),
        },

        "8_boundary_conditions": {
            "status": "PARTIALLY_AVAILABLE",
            "finding": (
                "Adiabatic walls confirmed (heat flux = 0). "
                "Inlet total temperature and pressure available per blade row from .INOUT files. "
                "WallTemperature_K is not absolute — cannot be used as wall BC directly."
            ),
            "action_required": (
                "Use inlet T0 values as thermal inlet BC. "
                "Confirm whether the adiabatic wall assumption is appropriate for PINN BC."
            ),
        },

        "9_data_preprocessing": {
            "status": "DEFINED",
            "steps": [
                "1. Filter: keep only StaticTemperature_K ∈ [900, 2000] K per zone",
                "2. Coordinate mapping: confirm (X_extracted=rθ, Y_extracted=r, Z_extracted=x)",
                "3. Normalise: per-blade-row bounding box -> [0,1]³",
                "4. Label: tag all data as 'CFD simulation, not experiment'",
                "5. Split: 80% training, 20% validation",
                "6. Exclude: File 2 zones 0,2,3,4 (INVALID)",
            ],
        },

        "10_minimum_viable_dataset": {
            "status": "DEFINED",
            "description": (
                "After T>900K filtering, the minimum viable dataset is:"
            ),
            "available_points": {
                "EEE-HPT-0_Stator1": 686,
                "EEE-HPT-1_Rotor1":  686,
                "EEE-HPT-3_Rotor2":  686,
                "total_T_filtered":  2058,
            },
            "note": (
                "2058 points is very sparse for 3D PINN training. "
                "A full-quality dataset requires pytecplot to extract all surface nodes "
                "and separate blade from endwall correctly. "
                "Expected blade-surface node count: ~4000-5000 per blade row."
            ),
        },

        "11_tools_required": {
            "pytecplot": {
                "status": "NOT INSTALLED",
                "reason": "Required for correct zone parsing of FEPolyhedral surface data",
                "licence": "Tecplot 360 EX licence or educational licence",
            },
            "new_pinn": {
                "status": "NOT STARTED",
                "reason": "HPT-scale PINN (1079-1706K domain) does not exist yet",
                "note": "Current PINN (277-380K synthetic) cannot be used for HPT validation",
            },
        },

        "12_blockers_summary": [
            "pytecplot not installed — File 2 (Stator2) full extraction not possible",
            "Steady-state CFD vs transient PINN — time dimension incompatibility",
            "Temperature domain mismatch — current PINN 277-380K, HPT CFD 1079-1706K",
            "Governing equation mismatch — heat conduction vs Navier-Stokes",
            "Only ~2058 T-filtered points available — too sparse for 3D PINN training",
            "Coordinate system conversion (cylindrical to Cartesian) not confirmed",
        ],
    }

    print("\n[1] Absolute temperature: " + requirements["1_absolute_temperature"]["status"])
    print("[2] Reference temperature: " + requirements["2_reference_temperature"]["status"])
    print("[3] Coordinate system:     " + requirements["3_coordinate_system"]["status"])
    print("[4] Blade geometry:        " + requirements["4_blade_geometry"]["status"])
    print("[5] Operating conditions:  " + requirements["5_operating_conditions"]["status"])
    print("[6] Steady vs transient:   " + requirements["6_steady_state_vs_transient"]["status"])
    print("[7] Governing equation:    " + requirements["7_governing_equation"]["status"])
    print("[8] Boundary conditions:   " + requirements["8_boundary_conditions"]["status"])
    print(f"[9] Preprocessing:         {requirements['9_data_preprocessing']['status']}")
    print(f"[10] Minimum dataset:      {requirements['10_minimum_viable_dataset']['available_points']['total_T_filtered']} pts (T>900K filter)")
    print(f"\n[Blockers]:")
    for b in requirements["12_blockers_summary"]:
        print(f"  FAIL {b}")

    out_path = RESULTS / "pinn_requirements.json"
    with open(out_path, "w") as f:
        json.dump(requirements, f, indent=2)
    print(f"\nSaved: {out_path}")
    return requirements


if __name__ == "__main__":
    main()


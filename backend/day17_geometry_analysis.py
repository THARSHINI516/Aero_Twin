"""
Day 17 – Geometry Analysis
============================
Analyses X, Y, Z coordinate distributions in all extracted NPZ files.
Uses hub.csv and shroud.csv (annulus geometry) to determine blade-surface
vs endwall geometric classification.

Coordinate system: CFD uses CYLINDRICAL (x=axial, r=radial, theta=circumferential)
but the extracted coordinates appear to be in mm.

Classification strategy:
  NOT temperature-based — purely geometric:
  1. Hub region: r near hub curve (r_hub(x) from hub.csv)
  2. Shroud region: r near shroud curve (r_shroud(x) from shroud.csv)
  3. Blade surface: other points with plausible x range

Saves: backend/day17_results/geometry_analysis.json
       backend/day17_results/blade_surface_counts.csv
"""

import sys, json, csv
from pathlib import Path

import numpy as np

BACKEND   = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))
DATASET   = Path("EEE-HPT-2_Stage/ads_results")
EXTRACTED = BACKEND / "data" / "eee_hpt_extracted"
RESULTS   = BACKEND / "day17_results"
RESULTS.mkdir(exist_ok=True)

NPZ_FILES = [
    ("EEE-HPT-0-SURFDATA.npz", "HPT_Stator1"),
    ("EEE-HPT-1-SURFDATA.npz", "HPT_Rotor1"),
    ("EEE-HPT-2-SURFDATA.npz", "HPT_Stator2"),
    ("EEE-HPT-3-SURFDATA.npz", "HPT_Rotor2"),
]


def load_csv_geometry(path):
    """Load hub or shroud CSV (x, r columns in mm)."""
    xs, rs = [], []
    try:
        text = path.read_text(errors='ignore')
        for line in text.splitlines():
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split(',')
            if len(parts) >= 2:
                try:
                    xs.append(float(parts[0]))
                    rs.append(float(parts[1]))
                except ValueError:
                    pass
    except Exception:
        pass
    return np.array(xs), np.array(rs)


def get_r_at_x(x_query, x_ref, r_ref):
    """Interpolate radius at x_query from reference curve."""
    if len(x_ref) == 0:
        return None
    return np.interp(x_query, x_ref, r_ref,
                     left=r_ref[0], right=r_ref[-1])


def analyse_coordinates(X, Y, Z, zone_key, hub_x, hub_r, shroud_x, shroud_r):
    """
    Analyse coordinate distributions. In the LEO cylindrical system:
      X ~ axial position (mm)
      Y ~ tangential/circumferential (rθ in mm)
      Z ~ radial (mm) OR mixed depending on Tecplot export

    The extracted coordinates show:
      X in [-85, 6600]mm — probably rθ (circumferential × radius)
      Y in [-80, 400]mm  — probably r (radial)
      Z in [150, 1270]mm — probably x (axial)

    NOTE: Tecplot exports cylindrical coords as (x,rθ,r) but labels them X,Y,Z.
    We need to check which axis corresponds to radial position for endwall detection.
    """
    n = len(X)
    fin_X = X[np.isfinite(X)]
    fin_Y = Y[np.isfinite(Y)]
    fin_Z = Z[np.isfinite(Z)]

    coord_stats = {
        "X_mm": {"min": round(float(fin_X.min()),2), "max": round(float(fin_X.max()),2),
                  "mean": round(float(fin_X.mean()),2), "std": round(float(fin_X.std()),2)},
        "Y_mm": {"min": round(float(fin_Y.min()),2), "max": round(float(fin_Y.max()),2),
                  "mean": round(float(fin_Y.mean()),2), "std": round(float(fin_Y.std()),2)},
        "Z_mm": {"min": round(float(fin_Z.min()),2), "max": round(float(fin_Z.max()),2),
                  "mean": round(float(fin_Z.mean()),2), "std": round(float(fin_Z.std()),2)},
        "n_pts": n,
    }

    # The shroud csv has r in [~14.4, 14.7]mm and x in [247, 256]mm (small domain)
    # The hub csv has r in [~12.0, 12.4]mm and x in [247, 256]mm
    # These are MUCH smaller than the extracted Z values (300-1200mm)
    # This confirms the extracted coordinates are in a different scale.

    # Check percentile distributions to understand bimodal T
    # Use Y (radial proxy) percentiles to look for hub/shroud clustering
    y_pcts = {str(p): round(float(np.percentile(fin_Y, p)), 2) for p in [0,5,10,25,50,75,90,95,100]}
    z_pcts = {str(p): round(float(np.percentile(fin_Z, p)), 2) for p in [0,5,10,25,50,75,90,95,100]}

    # Hub/shroud proximity check using Z (axial proxy) and Y (radial proxy)
    # Hub: small Y values; Shroud: large Y values
    # Y range: typically hub at Y_min, shroud at Y_max
    Y_range = fin_Y.max() - fin_Y.min()
    near_hub    = (fin_Y < fin_Y.min() + 0.1*Y_range).sum()
    near_shroud = (fin_Y > fin_Y.max() - 0.1*Y_range).sum()
    midspan_pts = n - near_hub - near_shroud

    return {
        **coord_stats,
        "Y_percentiles": y_pcts,
        "Z_percentiles": z_pcts,
        "near_hub_10pct_Y":    int(near_hub),
        "near_shroud_10pct_Y": int(near_shroud),
        "midspan_pts":         int(midspan_pts),
        "geometry_note": (
            "Hub/shroud classification is approximate. "
            "Extracted coordinates appear in mm-scale cylindrical system "
            "(X~rθ, Y~r, Z~axial). Hub/shroud csv uses different scale (x:247-256mm, r:12-15mm). "
            "Reliable geometric separation requires the full mesh connectivity."
        ),
    }


def main():
    print("="*70)
    print("DAY 17 – GEOMETRY ANALYSIS")
    print("="*70)

    # Load annulus geometry
    hub_x,    hub_r    = load_csv_geometry(DATASET / "hub.csv")
    shroud_x, shroud_r = load_csv_geometry(DATASET / "shroud.csv")
    print(f"\nHub geometry:    n={len(hub_x)}, x=[{hub_x.min():.1f},{hub_x.max():.1f}]mm, r=[{hub_r.min():.3f},{hub_r.max():.3f}]mm")
    print(f"Shroud geometry: n={len(shroud_x)}, x=[{shroud_x.min():.1f},{shroud_x.max():.1f}]mm, r=[{shroud_r.min():.3f},{shroud_r.max():.3f}]mm")
    print(f"\nNote: Hub/shroud geometry is in x=[247-256]mm, r=[12-15]mm")
    print(f"Extracted NPZ Z range is ~[300-1270]mm — different coordinate scale.")
    print(f"Direct comparison not possible without mesh connectivity information.")

    all_results = {}
    csv_rows = []

    for fname, blade_row in NPZ_FILES:
        path = EXTRACTED / fname
        if not path.exists():
            print(f"\n  MISSING: {fname}")
            continue

        npz = np.load(path, allow_pickle=True)
        zone_keys = sorted(set(k.split("_")[0] for k in npz.files if k.startswith("zone")))

        print(f"\n--- {fname} [{blade_row}] ---")
        file_results = {"blade_row": blade_row, "zones": {}}

        for zk in zone_keys:
            X = npz[f"{zk}_X_mm"].astype(float)
            Y = npz[f"{zk}_Y_mm"].astype(float)
            Z = npz[f"{zk}_Z_mm"].astype(float)
            T = npz[f"{zk}_StaticTemperature_K"].astype(float)

            geo = analyse_coordinates(X, Y, Z, zk, hub_x, hub_r, shroud_x, shroud_r)

            # Temperature distribution within geometric regions
            near_hub_mask    = Y < np.percentile(Y[np.isfinite(Y)], 10)
            near_shroud_mask = Y > np.percentile(Y[np.isfinite(Y)], 90)
            midspan_mask     = ~near_hub_mask & ~near_shroud_mask

            T_hub_max    = round(float(T[near_hub_mask & np.isfinite(T)].max()), 1) if (near_hub_mask & np.isfinite(T)).any() else None
            T_shroud_max = round(float(T[near_shroud_mask & np.isfinite(T)].max()), 1) if (near_shroud_mask & np.isfinite(T)).any() else None
            T_mid_max    = round(float(T[midspan_mask & np.isfinite(T)].max()), 1) if (midspan_mask & np.isfinite(T)).any() else None

            n_T_valid = int(((T > 900) & (T < 2000)).sum())

            print(f"  {zk}: n={geo['n_pts']}  "
                  f"X=[{geo['X_mm']['min']:.0f},{geo['X_mm']['max']:.0f}]  "
                  f"Y=[{geo['Y_mm']['min']:.0f},{geo['Y_mm']['max']:.0f}]  "
                  f"Z=[{geo['Z_mm']['min']:.0f},{geo['Z_mm']['max']:.0f}]")
            print(f"    near_hub={geo['near_hub_10pct_Y']}  near_shroud={geo['near_shroud_10pct_Y']}  midspan={geo['midspan_pts']}")
            print(f"    T_max: hub={T_hub_max}K  shroud={T_shroud_max}K  mid={T_mid_max}K")

            geo.update({
                "T_max_near_hub_K": T_hub_max,
                "T_max_near_shroud_K": T_shroud_max,
                "T_max_midspan_K": T_mid_max,
                "n_T_valid_900_2000K": n_T_valid,
            })
            file_results["zones"][zk] = geo
            csv_rows.append({
                "file": fname, "blade_row": blade_row, "zone": zk,
                "n_pts": geo["n_pts"],
                "X_min": geo["X_mm"]["min"], "X_max": geo["X_mm"]["max"],
                "Y_min": geo["Y_mm"]["min"], "Y_max": geo["Y_mm"]["max"],
                "Z_min": geo["Z_mm"]["min"], "Z_max": geo["Z_mm"]["max"],
                "near_hub": geo["near_hub_10pct_Y"],
                "near_shroud": geo["near_shroud_10pct_Y"],
                "midspan": geo["midspan_pts"],
                "n_T_valid": n_T_valid,
            })

        all_results[fname] = file_results

    # Save CSV
    csv_path = RESULTS / "blade_surface_counts.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()) if csv_rows else [])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nSaved CSV: {csv_path}")

    # Summary
    conclusion = {
        "coordinate_system": "Cylindrical (LEO solver) — extracted as (rθ, r, x) approx in mm",
        "hub_shroud_geometry": {
            "hub_csv": f"x=[{hub_x.min():.1f},{hub_x.max():.1f}]mm, r=[{hub_r.min():.3f},{hub_r.max():.3f}]mm",
            "shroud_csv": f"x=[{shroud_x.min():.1f},{shroud_x.max():.1f}]mm, r=[{shroud_r.min():.3f},{shroud_r.max():.3f}]mm",
            "scale_mismatch": "Hub/shroud r=[12-15]mm vs extracted Y=[−85,+400]mm — different scales",
        },
        "separation_feasibility": (
            "Reliable blade-surface vs endwall separation NOT possible from coordinates alone "
            "because: (1) hub/shroud geometry is in a different coordinate scale than extracted data, "
            "(2) the mesh connectivity tables are required to identify surface type per node, "
            "(3) temperature-only filtering (T>900K) would be a proxy for geometry, not a geometric classification. "
            "The T>900K points (~10-12% per zone) are likely blade-passage surface points, "
            "but this cannot be confirmed geometrically without the full mesh."
        ),
        "recommendation": (
            "Use T>900K as a pragmatic filter for blade-surface temperature data. "
            "Label explicitly as 'temperature-filtered, not geometrically-classified'. "
            "Full geometric classification requires FEPolyhedral connectivity tables from pytecplot."
        ),
    }

    result = {
        "conclusion": conclusion,
        "hub_geometry_pts": len(hub_x),
        "shroud_geometry_pts": len(shroud_x),
        "files": all_results,
    }

    out_path = RESULTS / "geometry_analysis.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved: {out_path}")
    return result


if __name__ == "__main__":
    main()


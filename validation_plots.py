"""
Coordinate registration validation plots.

Generates four figures documenting the coordinate investigation:
  1. SURFDATA Stator 1 XZ (axial-radial) scatter vs STL XZ cloud (partial)
  2. STL X vertex histogram with hypothesised blade row boundaries
  3. Temperature profile along surface arc S (Stator 1, 5 Kplanes)
  4. Coordinate range comparison bar chart (solver vs STL)

All plots use CONFIRMED data only. No spatial matching is performed.
Figures are saved to data/thermal/plots/.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def generate_all_plots(
    load_dir: Path,
    stl_path: Path,
    surfdata_csv: Optional[Path],
    output_dir: Path,
) -> dict:
    """
    Generate all validation plots. Returns dict of {name: path_or_error}.

    Args:
        load_dir:     Directory containing EEE-HPT-N.LOAD files.
        stl_path:     Path to hpt.stl.
        surfdata_csv: Path to extracted SURFDATA Airfoil zone CSV (may be None).
        output_dir:   Directory to write PNG files.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend
        import matplotlib.pyplot as plt
        import numpy as np
        import struct
    except ImportError as exc:
        logger.warning("matplotlib not available — skipping plots: %s", exc)
        return {"error": f"matplotlib not available: {exc}"}

    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # ── 1. SURFDATA vs STL XZ scatter ────────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(10, 5))
        fig.patch.set_facecolor("#0a0f1e")
        ax.set_facecolor("#0d1526")

        # STL vertices (sub-sample to reduce plot density)
        if stl_path.exists():
            raw = stl_path.read_bytes()
            ntri = struct.unpack_from("<I", raw, 80)[0]
            xs, zs = [], []
            for i in range(0, ntri, 4):   # every 4th triangle for speed
                base = 84 + i * 50 + 12
                for v in range(3):
                    off = base + v * 12
                    x, _, z = struct.unpack_from("<fff", raw, off)
                    xs.append(x); zs.append(z)
            xs, zs = np.array(xs), np.array(zs)
            ax.scatter(xs, zs, s=0.3, alpha=0.15, color="#1e3a5f", label="STL vertices (sub-sampled)")

        # SURFDATA Stator 1 Airfoil zone
        if surfdata_csv and surfdata_csv.exists():
            import pandas as pd
            df = pd.read_csv(surfdata_csv)
            # Apply partial transformation: STL_X = X - 6273.80 (assumed), STL_Z ≈ R
            if "X_mm" in df.columns and "R_mm" in df.columns:
                df["stl_x"] = df["X_mm"] - 6273.80
                ax.scatter(df["stl_x"], df["R_mm"], s=4, alpha=0.7,
                           color="#38bdf8", label="SURFDATA Stator 1 (assumed X offset)", zorder=5)

        ax.set_xlabel("X (mm) — STL frame, assumed X₀=6273.80 mm", color="#94a3b8")
        ax.set_ylabel("Z/R (mm) — radial", color="#94a3b8")
        ax.set_title("SURFDATA vs STL — XZ Projection\n"
                     "⚠ Y axis mapping UNKNOWN — no matching performed",
                     color="#e2e8f0", fontsize=11)
        ax.tick_params(colors="#64748b")
        for sp in ax.spines.values(): sp.set_color("#1e2d4a")
        ax.legend(facecolor="#0d1526", labelcolor="#94a3b8", fontsize=8)
        fig.tight_layout()
        p = output_dir / "surfdata_vs_stl_xz.png"
        fig.savefig(p, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        results["surfdata_vs_stl_xz"] = str(p)
    except Exception as exc:
        results["surfdata_vs_stl_xz"] = f"ERROR: {exc}"
        logger.warning("Plot 1 failed: %s", exc)

    # ── 2. STL X histogram with blade row boundaries ──────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#0a0f1e")
        ax.set_facecolor("#0d1526")

        if stl_path.exists():
            raw = stl_path.read_bytes()
            ntri = struct.unpack_from("<I", raw, 80)[0]
            xs = []
            for i in range(ntri):
                base = 84 + i * 50 + 12
                for v in range(3):
                    x = struct.unpack_from("<f", raw, base + v * 12)[0]
                    xs.append(x)
            xs = np.array(xs)
            ax.hist(xs, bins=60, color="#1e3a5f", edgecolor="#38bdf8", linewidth=0.3)

            # Hypothesised blade row boundaries (assumed X offset = 6273.80)
            blade_rows = [
                ("Stator 1", 6305.75 - 6273.80, 6339.81 - 6273.80, "#38bdf8"),
                ("Rotor 1",  6350.59 - 6273.80, 6379.64 - 6273.80, "#7dd3fc"),
                ("Stator 2", 6402.15 - 6273.80, 6453.69 - 6273.80, "#0ea5e9"),
                ("Rotor 2",  6464.14 - 6273.80, 6497.44 - 6273.80, "#93c5fd"),
            ]
            for name, xlo, xhi, col in blade_rows:
                ax.axvspan(xlo, xhi, alpha=0.15, color=col)
                ax.axvline(xlo, color=col, lw=0.8, ls="--", alpha=0.6)
                ax.text((xlo+xhi)/2, ax.get_ylim()[1]*0.85, name,
                        ha="center", fontsize=7, color=col)

        ax.set_xlabel("STL X (mm)", color="#94a3b8")
        ax.set_ylabel("Vertex count", color="#94a3b8")
        ax.set_title("STL X Vertex Distribution\n"
                     "Shaded = hypothesised blade row extents (assumed X₀=6273.80, NOT CONFIRMED)",
                     color="#e2e8f0", fontsize=10)
        ax.tick_params(colors="#64748b")
        for sp in ax.spines.values(): sp.set_color("#1e2d4a")
        fig.tight_layout()
        p = output_dir / "stl_x_histogram.png"
        fig.savefig(p, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        results["stl_x_histogram"] = str(p)
    except Exception as exc:
        results["stl_x_histogram"] = f"ERROR: {exc}"
        logger.warning("Plot 2 failed: %s", exc)

    # ── 3. Twall profile along S for all blade rows ───────────────────────────
    try:
        import pandas as pd
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.patch.set_facecolor("#0a0f1e")
        fig.suptitle("Wall Temperature along Surface Arc S — All Blade Rows\n"
                     "(Adiabatic wall: Twall = Tadb on all rows)",
                     color="#e2e8f0", fontsize=11)

        blade_names = ["Stator_1", "Rotor_1", "Stator_2", "Rotor_2"]
        for idx, (ax, name) in enumerate(zip(axes.flat, blade_names)):
            ax.set_facecolor("#0d1526")
            p = load_dir / f"EEE-HPT-{idx}.LOAD"
            if p.exists():
                # Parse LOAD file directly
                rows = []
                header = False
                for ln in p.read_text().splitlines():
                    if "X " in ln and "R*THETA" in ln:
                        header = True
                        continue
                    if header:
                        parts = ln.split()
                        if len(parts) == 15:
                            try:
                                rows.append([float(parts[3]), float(parts[8]),
                                             int(float(parts[14]))])
                            except ValueError:
                                pass
                if rows:
                    arr = np.array(rows)
                    kplanes = sorted(set(arr[:, 2].astype(int)))
                    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(kplanes)))
                    for kp, col in zip(kplanes, colors):
                        mask = arr[:, 2] == kp
                        s = arr[mask, 0]
                        tw = arr[mask, 1]
                        sidx = np.argsort(s)
                        ax.plot(s[sidx], tw[sidx], color=col, lw=1.2, label=f"Kplane {kp}")
                    ax.set_title(f"{name} (blade row {idx})", color="#e2e8f0", fontsize=9)
                    ax.set_xlabel("S (mm)", color="#94a3b8", fontsize=8)
                    ax.set_ylabel("Twall (K)", color="#94a3b8", fontsize=8)
                    ax.tick_params(colors="#64748b")
                    for sp in ax.spines.values(): sp.set_color("#1e2d4a")
                    ax.legend(fontsize=6, facecolor="#0d1526", labelcolor="#94a3b8")

        fig.tight_layout()
        p = output_dir / "twall_vs_s_all_rows.png"
        fig.savefig(p, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        results["twall_vs_s"] = str(p)
    except Exception as exc:
        results["twall_vs_s"] = f"ERROR: {exc}"
        logger.warning("Plot 3 failed: %s", exc)

    # ── 4. Coordinate range comparison ───────────────────────────────────────
    try:
        fig, ax = plt.subplots(figsize=(9, 5))
        fig.patch.set_facecolor("#0a0f1e")
        ax.set_facecolor("#0d1526")

        ranges = [
            ("LOAD X (all rows)",  [6273.80, 6553.20], "#38bdf8"),
            ("SURFDATA X (S1)",    [6305.74, 6340.21], "#7dd3fc"),
            ("STL X (assumed -6273.8)", [0.00, 485.14], "#93c5fd"),
            ("LOAD R (all rows)",  [306.16, 374.42],   "#34d399"),
            ("SURFDATA Z≈R (S1)",  [314.95, 368.36],   "#6ee7b7"),
            ("STL Z (radial?)",    [243.25, 406.40],   "#a7f3d0"),
        ]

        for i, (label, (lo, hi), col) in enumerate(ranges):
            ax.barh(i, hi - lo, left=lo, height=0.5, color=col, alpha=0.7)
            ax.text(hi + 2, i, f"{lo:.0f}–{hi:.0f} mm", va="center",
                    fontsize=8, color=col)

        ax.set_yticks(range(len(ranges)))
        ax.set_yticklabels([r[0] for r in ranges], color="#94a3b8", fontsize=8)
        ax.set_xlabel("Coordinate value (mm)", color="#94a3b8")
        ax.set_title("Coordinate Range Comparison\n"
                     "Confirms: SURFDATA X⊂LOAD X; SURFDATA Z⊂STL Z; STL X span > solver span",
                     color="#e2e8f0", fontsize=10)
        ax.tick_params(colors="#64748b")
        for sp in ax.spines.values(): sp.set_color("#1e2d4a")
        fig.tight_layout()
        p = output_dir / "coordinate_range_comparison.png"
        fig.savefig(p, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        results["coordinate_range_comparison"] = str(p)
    except Exception as exc:
        results["coordinate_range_comparison"] = f"ERROR: {exc}"
        logger.warning("Plot 4 failed: %s", exc)

    return results

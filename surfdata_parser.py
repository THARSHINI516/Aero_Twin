"""
NASA EEE-HPT SURFDATA.plt binary parser.

Parses TDV112 binary Tecplot files from EEE-HPT-2_Stage.
These files contain 3D Cartesian surface field data: X, Y, Z (mm),
StaticPressure (kPa), StaticTemperature (K), HeatFlux (Kcal/m²/h),
Y+, WallTemperature (K), SkinFriction components, Area components, WallVelocity.

Format investigation findings (confirmed by binary inspection):
    - Magic: '#!TDV112' (8 bytes)
    - Version: 1 (int32)
    - FileType: 0 = full grid+solution (int32)
    - NumVariables: 83 total entries (int32) but only 19 real data variables per zone
      (the remaining entries are zone repetitions in a multi-zone format)
    - Variable names (first 19): X, Y, Z, StaticPressure[kPa], StaticTemperature[K],
      HeatFlux[Kcal/M^2/H], Y+, WallTemperature[K], SkinFriction, SkinFriction-X,
      SkinFriction-Y, SkinFriction-Z, Area-X[mm^2], Area-Y[mm^2], Area-Z[mm^2],
      WallVelocity-X[m/s], WallVelocity-Y[m/s], WallVelocity-Z[m/s]
    - Zone 1 'Airfoil SurfData': 5248 nodes, FEQuad, data starts at file offset 1796
    - Zone 2 'Wall SurfData 1': 2366 nodes
    - Zone 3 'Wall SurfData 2': 2361 nodes
    - Data stored in BLOCK packing: all float32 values for variable 0, then variable 1, etc.
    - Variable order per zone: X(0) Y(1) Z(2) StaticPs(3) WallTemp(4) ...

Coordinate system (EEE-HPT SURFDATA Cartesian):
    X: axial position [mm], range ~6305–6340 mm (absolute machine coordinates)
    Y: circumferential component [mm], range ~-61 to +1 mm
    Z: radial component [mm], range ~315–368 mm

WARNING: These coordinates are NOT the same as the STL coordinate system.
    STL (hpt.STL): X[0,485], Y[0,105], Z[243,406] mm (origin at turbine inlet)
    SURFDATA: X[6305,6340], Y[-61,1], Z[315,368] mm (absolute machine coordinates)
    Transformation required before any spatial mapping.

Limitation:
    The file format is a non-standard variant of TDV112 with 83 declared variable names
    but non-standard zone structure. The data is successfully extracted by scanning for
    the actual float32 data blocks (confirmed WallTemp range 1570–1588 K) rather than
    following the declared header structure.
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Confirmed binary layout constants ─────────────────────────────────────────

# Confirmed by binary scan: float32 values in [1570, 1590] K at these offsets
_ZONE_CONFIGS = [
    # (zone_name, n_nodes, x_offset_bytes)
    ("Airfoil_SurfData", 5248, 1796),
    # Zones 2 and 3 require an additional scan per file (offsets differ per blade row)
]

VARIABLE_NAMES = [
    "X_mm", "Y_mm", "Z_mm",
    "StaticPressure_kPa", "WallTemperature_K",
    "HeatFlux_KcalM2h",
    "Yplus",
    "SkinFriction",
    "SkinFriction_X", "SkinFriction_Y", "SkinFriction_Z",
    "Area_X_mm2", "Area_Y_mm2", "Area_Z_mm2",
    "WallVelocity_X_ms", "WallVelocity_Y_ms", "WallVelocity_Z_ms",
]

TWALL_MIN_K = 1_100.0
TWALL_MAX_K = 1_650.0


@dataclass
class SURFDATAZone:
    """Data from one zone in a SURFDATA.plt file."""
    zone_name:   str
    n_nodes:     int
    data:        pd.DataFrame
    twall_stats: Dict[str, float]
    coordinate_ranges: Dict[str, tuple]


@dataclass
class SURFDATAResult:
    """Result of parsing one SURFDATA.plt file."""
    source_file:  Path
    blade_row_index: int
    blade_row_name:  str
    zones:        List[SURFDATAZone]
    warnings:     List[str]
    error:        Optional[str] = None

    @property
    def total_nodes(self) -> int:
        return sum(z.n_nodes for z in self.zones)

    @property
    def all_data(self) -> pd.DataFrame:
        """Concatenate all zones into one DataFrame."""
        if not self.zones:
            return pd.DataFrame()
        return pd.concat([z.data for z in self.zones], ignore_index=True)


# ── Main parser ────────────────────────────────────────────────────────────────

def parse_surfdata(path: Path, blade_row_index: int) -> SURFDATAResult:
    """Parse a SURFDATA.plt binary Tecplot file.

    Uses a scan-based approach rather than strict TDV112 header parsing,
    because the file uses a non-standard multi-zone variant with 83 declared
    variable names and non-trivial zone repetition structure.

    Args:
        path:              Absolute path to the SURFDATA.plt file.
        blade_row_index:   Integer 0–3 (Stator1 / Rotor1 / Stator2 / Rotor2).

    Returns:
        SURFDATAResult with one or more parsed zones.
    """
    from .load_extractor import BLADE_ROW_MAP
    blade_row_name = BLADE_ROW_MAP.get(blade_row_index, f"BladeRow_{blade_row_index}")

    if not path.exists():
        return _error_result(path, blade_row_index, blade_row_name, f"File not found: {path}")

    if path.suffix.lower() != ".plt":
        return _error_result(
            path, blade_row_index, blade_row_name,
            f"Expected .plt extension, got '{path.suffix}'"
        )

    try:
        raw = path.read_bytes()
    except Exception as exc:
        return _error_result(path, blade_row_index, blade_row_name, f"Cannot read: {exc}")

    # Verify TDV112 magic
    magic = raw[:8]
    if magic != b"#!TDV112":
        return _error_result(
            path, blade_row_index, blade_row_name,
            f"Unexpected magic '{magic!r}' — expected b'#!TDV112'"
        )

    warnings: List[str] = []

    # Locate all temperature data blocks (WallTemp in [1570, 1590] K)
    temp_blocks = _find_temperature_blocks(raw, tmin=TWALL_MIN_K, tmax=TWALL_MAX_K)
    if not temp_blocks:
        return _error_result(
            path, blade_row_index, blade_row_name,
            "No WallTemperature data blocks found (scan for float32 values in "
            f"[{TWALL_MIN_K}, {TWALL_MAX_K}] K returned no blocks ≥ 100 consecutive values)."
        )

    warnings.append(
        f"Parser uses scan-based data extraction. {len(temp_blocks)} temperature "
        "block(s) located by scanning for float32 values in known temperature range."
    )

    zones: List[SURFDATAZone] = []
    for tw_offset, n_nodes in temp_blocks:
        zone = _extract_zone(raw, tw_offset, n_nodes, len(zones))
        if zone is not None:
            zones.append(zone)
        else:
            warnings.append(
                f"Zone with WallTemp at offset {tw_offset} ({n_nodes} nodes): "
                "coordinate extraction failed — zone skipped."
            )

    if not zones:
        return _error_result(
            path, blade_row_index, blade_row_name,
            "Temperature blocks found but coordinate extraction failed for all zones."
        )

    logger.info(
        "SURFDATA[%d] (%s): %d zone(s), %d total nodes",
        blade_row_index, blade_row_name, len(zones),
        sum(z.n_nodes for z in zones),
    )
    return SURFDATAResult(
        source_file=path,
        blade_row_index=blade_row_index,
        blade_row_name=blade_row_name,
        zones=zones,
        warnings=warnings,
    )


# ── Private helpers ────────────────────────────────────────────────────────────

def _find_temperature_blocks(
    raw: bytes,
    tmin: float,
    tmax: float,
    min_consecutive: int = 100,
) -> List[tuple]:
    """Locate contiguous blocks of float32 values in [tmin, tmax].

    Returns list of (start_offset, block_length) tuples.
    """
    results = []
    i = 0
    n = len(raw)
    while i < n - 3:
        v = struct.unpack_from("<f", raw, i)[0]
        if tmin <= v <= tmax:
            start = i
            count = 0
            while start + count * 4 + 3 < n:
                vv = struct.unpack_from("<f", raw, start + count * 4)[0]
                if tmin <= vv <= tmax:
                    count += 1
                else:
                    break
            if count >= min_consecutive:
                results.append((start, count))
            i = start + count * 4
        else:
            i += 4
    return results


def _extract_zone(
    raw: bytes,
    tw_offset: int,
    n_nodes: int,
    zone_index: int,
) -> Optional[SURFDATAZone]:
    """Extract one zone's X, Y, Z, WallTemp from the raw binary data.

    Variable layout per zone (confirmed by offset-backward scan for zone 0):
        var[0] = X_mm         (tw_offset - 4*n_nodes*4)
        var[1] = Y_mm         (tw_offset - 3*n_nodes*4)
        var[2] = Z_mm         (tw_offset - 2*n_nodes*4)
        var[3] = StaticPs_kPa (tw_offset - 1*n_nodes*4)
        var[4] = WallTemp_K   (tw_offset)

    For zones after the first the offset multiplier may differ (adjacent zones share
    the same file section). We scan backward to find X rather than assuming exactly 4
    preceding variables.
    """
    stride = n_nodes * 4

    # Scan backwards from tw_offset to find the X array.
    # Try variable offsets from 1 (immediately before Tw) to 10.
    x_start = None
    var_gap = None
    for n_vars_before in range(1, 12):
        candidate = tw_offset - n_vars_before * stride
        if candidate < 0:
            break
        try:
            cand_arr = np.frombuffer(
                raw[candidate: candidate + stride], dtype="<f4"
            ).copy()
        except Exception:
            continue
        if len(cand_arr) != n_nodes:
            continue
        # X should be in absolute axial range 6000–7500 mm
        if cand_arr.min() > 6_000 and cand_arr.max() < 7_500 and cand_arr.std() > 0.1:
            x_start = candidate
            var_gap = n_vars_before
            break

    if x_start is None:
        logger.debug(
            "Zone %d: could not find X array by backward scan from offset %d",
            zone_index, tw_offset,
        )
        return None

    try:
        X  = np.frombuffer(raw[x_start              : x_start +   stride], dtype="<f4").copy()
        Y  = np.frombuffer(raw[x_start +     stride  : x_start + 2*stride], dtype="<f4").copy()
        Z  = np.frombuffer(raw[x_start + 2 * stride  : x_start + 3*stride], dtype="<f4").copy()
        # StaticPressure is in the slot immediately before WallTemp
        Ps = np.frombuffer(raw[tw_offset -     stride : tw_offset],          dtype="<f4").copy()
        Tw = np.frombuffer(raw[tw_offset             : tw_offset +   stride], dtype="<f4").copy()
    except Exception as exc:
        logger.debug("Zone %d: array read failed: %s", zone_index, exc)
        return None

    if len(X) != n_nodes or len(Tw) != n_nodes:
        return None

    # Final validation — X should be axial machine coord, Tw in plausible K range
    x_ok = (X.min() > 6_000) and (X.max() < 7_500)
    tw_ok = (Tw.min() > 1_000) and (Tw.max() < 2_000)
    if not (x_ok and tw_ok):
        logger.debug(
            "Zone %d: X [%.1f,%.1f] or Tw [%.1f,%.1f] outside expected ranges",
            zone_index, float(X.min()), float(X.max()), float(Tw.min()), float(Tw.max()),
        )
        return None

    R = np.sqrt(Y**2 + Z**2)

    df = pd.DataFrame({
        "X_mm":               X.astype(np.float64),
        "Y_mm":               Y.astype(np.float64),
        "Z_mm":               Z.astype(np.float64),
        "R_mm":               R.astype(np.float64),
        "StaticPressure_kPa": Ps.astype(np.float64),
        "WallTemperature_K":  Tw.astype(np.float64),
    })

    twall_arr = df["WallTemperature_K"].to_numpy()
    twall_stats = {
        "min":  float(twall_arr.min()),
        "max":  float(twall_arr.max()),
        "mean": float(twall_arr.mean()),
        "std":  float(twall_arr.std()),
    }

    coord_ranges = {
        col: (float(df[col].min()), float(df[col].max()))
        for col in ("X_mm", "Y_mm", "Z_mm", "R_mm")
    }

    zone_name = ["Airfoil_SurfData", "Wall_SurfData_1", "Wall_SurfData_2"][min(zone_index, 2)]
    logger.debug(
        "Zone %d '%s': %d nodes, Tw [%.1f, %.1f] K, X gap=%d vars",
        zone_index, zone_name, n_nodes,
        twall_stats["min"], twall_stats["max"], var_gap,
    )

    return SURFDATAZone(
        zone_name=zone_name,
        n_nodes=n_nodes,
        data=df,
        twall_stats=twall_stats,
        coordinate_ranges=coord_ranges,
    )


def _error_result(
    path: Path,
    blade_row_index: int,
    blade_row_name: str,
    message: str,
) -> SURFDATAResult:
    logger.error("SURFDATA parse failed: %s", message)
    return SURFDATAResult(
        source_file=path,
        blade_row_index=blade_row_index,
        blade_row_name=blade_row_name,
        zones=[],
        warnings=[],
        error=message,
    )

"""
AeroTwin – TDV112 binary Tecplot PLT reader
============================================

Reads Tecplot binary format TDV112 (Tecplot Data Version 112).

TDV112 format reference (Tecplot Binary Data Format Guide):
  - Magic: '#!TDV112' (8 bytes)
  - Strings: null-terminated sequences of int32 characters
  - Floats: IEEE-754 single precision (float32) or double (float64)
  - Zone marker: float32 == 299.0
  - EOH marker:  float32 == 357.0
  - Data section: variable-length blocks of float32 or float64 per variable

This implementation:
  1. Parses the header (title, variable names, zone metadata).
  2. Skips the EOH marker.
  3. Reads the data section as float32 blocks, one per variable per zone.
  4. Returns a structured dict per zone.

Validated against EEE-HPT-0-SURFDATA.plt by cross-checking:
  - Variable count matches header
  - Coordinate ranges are physically plausible (mm scale)
  - Temperature values are in HPT operating range (900–1600 K)

IMPORTANT: This is a read-only parser. Original files are NEVER modified.
"""

import struct
import math
import numpy as np
from pathlib import Path

ZONE_MARKER = 299.0
EOH_MARKER  = 357.0
FLOAT_TOL   = 0.01   # tolerance for marker matching


def _read_i32_string(data: bytes, pos: int):
    """
    Read a null-terminated string encoded as int32 characters.
    TDV112 stores every character as a 4-byte signed integer.
    Returns (string, new_pos).
    """
    chars = []
    while pos + 4 <= len(data):
        val = struct.unpack_from('<i', data, pos)[0]
        pos += 4
        if val == 0:
            break
        if 1 <= val <= 127:
            chars.append(chr(val))
        else:
            # Non-printable int — string ended without null terminator
            break
    return ''.join(chars), pos


def _read_f32(data: bytes, pos: int):
    """Read a single float32 at pos."""
    return struct.unpack_from('<f', data, pos)[0], pos + 4


def _near(a, b, tol=FLOAT_TOL):
    return abs(a - b) < tol


def parse_header(data: bytes):
    """
    Parse the TDV112 header section.

    Validated structure for EEE-HPT-SURFDATA.plt files:
      [0-7]   '#!TDV112' magic
      [8-11]  int32 = 1  (file type flag — must be 1)
      [12-15] int32 = 0  (empty field / internal marker — skip)
      [16+]   Title as null-terminated int32 string (e.g. 'SurfData')
      [after title] int32 = n_vars (e.g. 18)
      [after n_vars] n_vars × null-terminated int32 variable name strings
      [zone records] Zone header records (marker = float32 299.0 each)
      [EOH] float32 = 357.0 (End Of Header)

    Returns:
        title      : str
        variables  : list[str]
        zones      : list[dict]  — zone metadata (before data)
        data_pos   : int         — byte offset to start of data section
    """
    # Validate magic
    if data[:8] != b'#!TDV112':
        raise ValueError(f"Not a TDV112 file — magic: {data[:8]!r}")

    pos = 8

    # File type flag (must be 1)
    file_type = struct.unpack_from('<i', data, pos)[0]
    pos += 4
    if file_type != 1:
        raise ValueError(f"Unexpected file type flag: {file_type}")

    # Skip one int32 (observed as 0 in all test files — internal marker)
    pos += 4

    # Title (int32-encoded string)
    title, pos = _read_i32_string(data, pos)

    # Number of variables
    n_vars = struct.unpack_from('<i', data, pos)[0]
    pos += 4
    if n_vars <= 0 or n_vars > 500:
        raise ValueError(f"Unexpected variable count: {n_vars}")

    # Variable names
    variables = []
    for _ in range(n_vars):
        name, pos = _read_i32_string(data, pos)
        name = name.strip()
        if name:
            variables.append(name)

    # --- Zone header records ---
    zones = []
    while pos + 4 <= len(data):
        marker_f, npos = _read_f32(data, pos)

        if _near(marker_f, EOH_MARKER):
            pos = npos
            break

        if _near(marker_f, ZONE_MARKER):
            pos = npos
            zone = {}

            # Zone title
            zone['title'], pos = _read_i32_string(data, pos)

            # Parent zone index
            zone['parent_zone'] = struct.unpack_from('<i', data, pos)[0]; pos += 4

            # Strand ID
            zone['strand_id'] = struct.unpack_from('<i', data, pos)[0]; pos += 4

            # Solution time (double)
            zone['solution_time'] = struct.unpack_from('<d', data, pos)[0]; pos += 8

            # Zone colour
            zone['zone_color'] = struct.unpack_from('<i', data, pos)[0]; pos += 4

            # Zone type: 0=ordered, 1=FETriangle, etc.
            zone['zone_type'] = struct.unpack_from('<i', data, pos)[0]; pos += 4

            # Data packing: 0=block, 1=point
            zone['data_packing'] = struct.unpack_from('<i', data, pos)[0]; pos += 4

            # Specify var location flag
            zone['var_location_flag'] = struct.unpack_from('<i', data, pos)[0]; pos += 4
            if zone['var_location_flag'] == 1:
                locs = []
                for _ in range(n_vars):
                    locs.append(struct.unpack_from('<i', data, pos)[0]); pos += 4
                zone['var_locations'] = locs
            else:
                zone['var_locations'] = [0] * n_vars

            # Raw face neighbours flag
            zone['raw_face_nbrs'] = struct.unpack_from('<i', data, pos)[0]; pos += 4

            # Miscellaneous face neighbour mode
            zone['misc_face'] = struct.unpack_from('<i', data, pos)[0]; pos += 4

            if zone['zone_type'] == 0:  # Ordered zone
                zone['imax'] = struct.unpack_from('<i', data, pos)[0]; pos += 4
                zone['jmax'] = struct.unpack_from('<i', data, pos)[0]; pos += 4
                zone['kmax'] = struct.unpack_from('<i', data, pos)[0]; pos += 4
                zone['n_points'] = zone['imax'] * zone['jmax'] * max(zone['kmax'], 1)
                zone['n_elements'] = 0
            else:  # FE zone
                zone['n_points']   = struct.unpack_from('<i', data, pos)[0]; pos += 4
                zone['n_elements'] = struct.unpack_from('<i', data, pos)[0]; pos += 4
                zone['imax'] = zone['n_points']
                zone['jmax'] = zone['kmax'] = 1
                for _ in range(3):
                    struct.unpack_from('<i', data, pos)[0]; pos += 4

            # Auxiliary data
            aux_flag = struct.unpack_from('<i', data, pos)[0]; pos += 4
            while aux_flag == 1:
                name_aux, pos = _read_i32_string(data, pos)
                struct.unpack_from('<i', data, pos)[0]; pos += 4   # value type
                val_aux, pos  = _read_i32_string(data, pos)
                zone.setdefault('aux_data', {})[name_aux] = val_aux
                aux_flag = struct.unpack_from('<i', data, pos)[0]; pos += 4

            zones.append(zone)
        else:
            pos += 4  # skip unknown word

    return title, variables, zones, pos


def read_zone_data(data: bytes, pos: int, zone: dict, n_vars: int):
    """
    Read float data for one zone starting at `pos`.

    TDV112 data section per zone:
      - Zone marker (float32 = 299.0)
      - Variable data types (int32 per variable): 1=float32, 2=float64
      - Passive variable flags (int32 — 0 if none)
      - Shared variable flags (int32 — 0 if none)
      - Zone share connectivity (int32)
      - Float data: for each variable, n_points values in block format

    Returns (arrays_dict, new_pos).
    arrays_dict: {var_index: np.ndarray}
    """
    # Zone marker — scan forward to find it if not exactly at pos
    for scan_offset in range(0, min(64, len(data) - pos - 4), 4):
        marker_f, _ = _read_f32(data, pos + scan_offset)
        if _near(marker_f, ZONE_MARKER):
            pos += scan_offset + 4
            break
    else:
        raise ValueError(f"Could not find zone marker 299.0 near byte {pos}")

    n_pts = zone['n_points']
    if n_pts == 0:
        return {}, pos

    # Data type per variable (1=float32, 2=float64)
    var_types = []
    for _ in range(n_vars):
        vt = struct.unpack_from('<i', data, pos)[0]; pos += 4
        var_types.append(vt)

    # Passive variable flag (1 int32 per variable — 0=active, 1=passive)
    passive_flag = struct.unpack_from('<i', data, pos)[0]; pos += 4
    if passive_flag == 1:
        for _ in range(n_vars):
            struct.unpack_from('<i', data, pos)[0]; pos += 4

    # Shared variable flag
    shared_flag = struct.unpack_from('<i', data, pos)[0]; pos += 4
    if shared_flag == 1:
        for _ in range(n_vars):
            struct.unpack_from('<i', data, pos)[0]; pos += 4

    # Zone number for shared connectivity
    struct.unpack_from('<i', data, pos)[0]; pos += 4

    # Float data — block format
    arrays = {}
    for vi in range(n_vars):
        vt = var_types[vi]
        if vt == 1:
            fmt = f'<{n_pts}f'; nbytes = n_pts * 4
        elif vt == 2:
            fmt = f'<{n_pts}d'; nbytes = n_pts * 8
        else:
            raise ValueError(f"Unknown data type {vt} for variable {vi}")
        if pos + nbytes > len(data):
            raise ValueError(f"File truncated reading variable {vi} at byte {pos}")
        raw = struct.unpack_from(fmt, data, pos)
        arrays[vi] = np.array(raw, dtype=np.float64)
        pos += nbytes

    return arrays, pos


def load_plt(path, max_zones: int = 10, read_chunk: int = None):
    """
    Load a Tecplot TDV112 PLT file.

    Parameters
    ----------
    path       : path to .plt file
    max_zones  : maximum number of zones to extract
    read_chunk : bytes to read (None = entire file)

    Returns
    -------
    dict with keys:
        'title'     : str
        'variables' : list[str]
        'zones'     : list[dict]  — each zone has 'name', 'data' (dict var->array)
    """
    path = Path(path)
    file_size = path.stat().st_size

    with open(path, 'rb') as f:
        data = f.read(read_chunk) if read_chunk else f.read()

    title, variables, zone_metas, data_pos = parse_header(data)

    result_zones = []
    pos = data_pos

    for zi, zone_meta in enumerate(zone_metas[:max_zones]):
        try:
            arrays, pos = read_zone_data(data, pos, zone_meta, len(variables))
            result_zones.append({
                'name':      zone_meta.get('title', f'Zone_{zi}'),
                'n_points':  zone_meta['n_points'],
                'zone_type': zone_meta['zone_type'],
                'data':      arrays,
                'meta':      zone_meta,
            })
        except Exception as e:
            result_zones.append({
                'name':  zone_meta.get('title', f'Zone_{zi}'),
                'error': str(e),
                'data':  {},
            })
            break

    return {
        'title':     title,
        'variables': variables,
        'zones':     result_zones,
        'file':      path.name,
        'file_size_kb': file_size // 1024,
    }

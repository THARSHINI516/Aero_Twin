"""
Dataset loader dispatcher for AeroTwin.

Inspects the source directory for each dataset, selects the correct
format-specific reader based on actual file extensions and content,
and returns a list of DatasetRecord objects.

Supported formats found in the actual datasets:
  - .txt  (tab-separated with multi-section header)  → LS94 aerodynamics / heat-transfer
  - .xlsx (Excel with coordinate / test data)        → LS94 geometry, IR_data
  - .csv  (comma-separated geometry)                 → EEE-HPT blade-row profiles
  - .DATA (fixed-width columnar, NASA LEO solver)    → EEE-HPT upstream / downstream
  - .MEANVALUE / .FORCES / .OVERALL (space-delimited performance tables) → EEE-HPT
  - .szplt (binary Tecplot SZL format)               → EEE-HPT surface field data
                                                       (detected but not decoded –
                                                        proprietary binary)

What is NOT available:
  - VTK files   : none found in any dataset.
  - 3-D velocity field (u, v, w) : not present in LS94 or IR data.
  - Temperature in EEE-HPT CSV blade-row files (coordinates only).

Usage:
    from app.data.dataset_loader import load_dataset, DatasetRecord
    records = load_dataset("ls94",   "C:/path/to/LS94_database_REV260302")
    records = load_dataset("ir_data","C:/path/to/IR_data")
    records = load_dataset("eee_hpt","C:/path/to/EEE-HPT-2_Stage/ads_results")
    records = load_dataset("eee_files","C:/path/to/EEE_Files/EEE_Files")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import pandas as pd

from app.data.datasets.ls94_loader import load_ls94
from app.data.datasets.ir_loader import load_ir_data
from app.data.datasets.eee_hpt_loader import load_eee_hpt
from app.data.datasets.eee_files_loader import load_eee_files
from app.data.datasets.record import DatasetRecord

logger = logging.getLogger(__name__)

_LOADER_MAP = {
    "ls94":      load_ls94,
    "ir_data":   load_ir_data,
    "eee_hpt":   load_eee_hpt,
    "eee_files": load_eee_files,
}


def load_dataset(dataset_id: str, source_path: str | Path) -> List[DatasetRecord]:
    """Load all readable files from *source_path* for *dataset_id*.

    Args:
        dataset_id:  One of "ls94", "ir_data", "eee_hpt", "eee_files".
        source_path: Absolute path to the extracted dataset directory on disk.

    Returns:
        List of DatasetRecord objects, one per successfully loaded file.

    Raises:
        ValueError: If dataset_id is unknown.
        FileNotFoundError: If source_path does not exist.
    """
    dataset_id = dataset_id.lower()
    if dataset_id not in _LOADER_MAP:
        raise ValueError(
            f"Unknown dataset_id '{dataset_id}'. "
            f"Valid choices: {list(_LOADER_MAP)}"
        )
    p = Path(source_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {p}")

    logger.info("Loading dataset '%s' from %s", dataset_id, p)
    records = _LOADER_MAP[dataset_id](p)
    logger.info("Loaded %d record(s) for dataset '%s'", len(records), dataset_id)
    return records


def inspect_extensions(source_path: str | Path) -> dict[str, int]:
    """Return a count of file extensions found under *source_path*.

    Useful for diagnosing unknown datasets before writing a loader.
    """
    counts: dict[str, int] = {}
    for f in Path(source_path).rglob("*"):
        if f.is_file():
            ext = f.suffix.lower() or "(no extension)"
            counts[ext] = counts.get(ext, 0) + 1
    return dict(sorted(counts.items()))

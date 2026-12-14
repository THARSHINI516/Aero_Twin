"""
Metadata writer – persists dataset metadata as JSON files.

One metadata.json is written per dataset into the corresponding
app/data/datasets/<dataset_id>/ directory.  The file is human-readable
and machine-parseable, capturing:
  - dataset identity and source path
  - file count and total rows loaded
  - per-record variable and unit information
  - loading warnings and rows dropped
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from app.data.datasets.record import DatasetRecord

logger = logging.getLogger(__name__)

# Base directory for metadata output
_BASE_DIR = Path(__file__).parent / "datasets"


def write_metadata(
    dataset_id: str,
    source_path: str | Path,
    records: List[DatasetRecord],
    out_dir: str | Path | None = None,
) -> Path:
    """Write a metadata.json file for *dataset_id*.

    Args:
        dataset_id:  Dataset identifier string.
        source_path: Original source directory on disk.
        records:     List of loaded DatasetRecords.
        out_dir:     Output directory; defaults to datasets/<dataset_id>/.

    Returns:
        Path to the written metadata.json file.
    """
    if out_dir is None:
        out_dir = _BASE_DIR / dataset_id
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metadata.json"

    total_rows = sum(len(r.data) for r in records)
    total_warnings = sum(len(r.warnings) for r in records)
    total_rows_dropped = sum(r.rows_dropped for r in records)

    record_summaries = []
    for r in records:
        record_summaries.append({
            "file_key":       r.file_key,
            "source_file":    str(r.source_file),
            "section":        r.section,
            "test_case_id":   r.test_case_id,
            "shape":          list(r.data.shape),
            "variables":      r.variables,
            "units":          r.units,
            "rows_dropped":   r.rows_dropped,
            "warnings":       r.warnings,
            "extra_metadata": {
                k: v for k, v in r.extra_metadata.items()
                if isinstance(v, (str, int, float, bool, type(None)))
            },
        })

    metadata = {
        "dataset_id":       dataset_id,
        "source_path":      str(source_path),
        "generated_at":     datetime.now(tz=timezone.utc).isoformat(),
        "total_records":    len(records),
        "total_rows":       total_rows,
        "total_rows_dropped": total_rows_dropped,
        "total_warnings":   total_warnings,
        "records":          record_summaries,
    }

    out_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    logger.info("Metadata written to %s", out_path)
    return out_path

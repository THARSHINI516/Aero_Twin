"""
Full ingestion pipeline for all four AeroTwin datasets.

Calling `run_ingestion()` loads, validates, preprocesses, writes metadata
JSON files, and generates a summary report.  Returns a dict of
dataset_id → list of DatasetRecord ready for downstream use.

Usage:
    from app.data.ingestion_pipeline import run_ingestion, DatasetPaths

    paths = DatasetPaths(
        ls94    = "C:/Users/.../LS94_database_REV260302",
        ir_data = "C:/Users/.../IR_data",
        eee_hpt = "C:/Users/.../EEE-HPT-2_Stage/ads_results",
        eee_files = "C:/Users/.../EEE_Files/EEE_Files",
    )
    result = run_ingestion(paths, report_path="report.md")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from app.data.dataset_loader import load_dataset
from app.data.datasets.record import DatasetRecord
from app.data.data_validation import validate_records, ValidationReport
from app.data.preprocessing import preprocess_records, PreprocessingConfig
from app.data.metadata_writer import write_metadata
from app.data.report_generator import generate_report

logger = logging.getLogger(__name__)


@dataclass
class DatasetPaths:
    """Filesystem paths for the four datasets."""
    ls94:       str | Path = ""
    ir_data:    str | Path = ""
    eee_hpt:    str | Path = ""
    eee_files:  str | Path = ""


@dataclass
class IngestionResult:
    """Return value of run_ingestion()."""
    records:            Dict[str, List[DatasetRecord]]
    validation_reports: Dict[str, List[ValidationReport]]
    metadata_paths:     Dict[str, Path]
    report_text:        str
    report_path:        Optional[Path]


def run_ingestion(
    paths: DatasetPaths,
    preprocess: bool = True,
    write_metadata_files: bool = True,
    report_path: Optional[str | Path] = None,
) -> IngestionResult:
    """Run the full ingestion pipeline for all configured datasets.

    Args:
        paths:                 Source directory paths for each dataset.
        preprocess:            Whether to run the preprocessing step.
        write_metadata_files:  Whether to write metadata.json per dataset.
        report_path:           If given, write the Markdown report to this path.

    Returns:
        IngestionResult containing all records, validation reports, and metadata.
    """
    dataset_map: Dict[str, str | Path] = {
        "ls94":       paths.ls94,
        "ir_data":    paths.ir_data,
        "eee_hpt":    paths.eee_hpt,
        "eee_files":  paths.eee_files,
    }

    all_records:   Dict[str, List[DatasetRecord]] = {}
    all_vreports:  Dict[str, List[ValidationReport]] = {}
    metadata_paths: Dict[str, Path] = {}

    for ds_id, src_path in dataset_map.items():
        if not src_path:
            logger.info("Skipping dataset '%s': no path configured.", ds_id)
            continue
        p = Path(src_path)
        if not p.exists():
            logger.warning("Dataset '%s' path does not exist: %s", ds_id, p)
            continue

        logger.info("=== Ingesting dataset: %s ===", ds_id)

        # 1. Load
        records = load_dataset(ds_id, p)

        # 2. Validate (before preprocessing to catch raw-data issues)
        vreports = validate_records(records)
        all_vreports[ds_id] = vreports

        invalid = [v for v in vreports if not v.is_valid]
        if invalid:
            logger.warning(
                "Dataset '%s': %d / %d record(s) failed validation.",
                ds_id, len(invalid), len(records),
            )

        # 3. Preprocess
        if preprocess:
            records = preprocess_records(records, PreprocessingConfig())

        all_records[ds_id] = records

        # 4. Write metadata
        if write_metadata_files:
            meta_path = write_metadata(ds_id, p, records)
            metadata_paths[ds_id] = meta_path

    # 5. Generate summary report
    report_text = generate_report(
        datasets=all_records,
        validation_reports=all_vreports,
        out_path=report_path,
    )

    return IngestionResult(
        records=all_records,
        validation_reports=all_vreports,
        metadata_paths=metadata_paths,
        report_text=report_text,
        report_path=Path(report_path) if report_path else None,
    )

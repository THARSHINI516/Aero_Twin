"""
Training history persistence — saves epoch-level metrics to JSON and CSV.

The history is written incrementally (append on each save call) so that a
run interrupted by an error or early stopping still retains all logged epochs.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import List

from app.training.loss_tracker import EpochMetrics

logger = logging.getLogger(__name__)


class TrainingHistory:
    """Persists training and validation metrics to disk.

    Files created:
        <dir>/<problem_id>_history.json  — full history list (overwritten each save)
        <dir>/<problem_id>_history.csv   — same data in CSV format (appended per call)
    """

    def __init__(self, output_dir: str | Path, problem_id: str) -> None:
        self.dir        = Path(output_dir)
        self.problem_id = problem_id
        self._records: List[dict] = []
        self.dir.mkdir(parents=True, exist_ok=True)
        self._json_path = self.dir / f"{problem_id}_history.json"
        self._csv_path  = self.dir / f"{problem_id}_history.csv"
        self._csv_header_written = False
        logger.debug("TrainingHistory: dir=%s", self.dir)

    def append(self, metrics: EpochMetrics) -> None:
        """Add one epoch's metrics to the in-memory list."""
        self._records.append(metrics.to_dict())

    def save(self) -> None:
        """Write all accumulated records to JSON and CSV."""
        # JSON — full overwrite
        self._json_path.write_text(
            json.dumps(self._records, indent=2), encoding="utf-8"
        )

        # CSV — append only new rows since last save
        if not self._records:
            return
        fieldnames = list(self._records[0].keys())
        mode = "a" if self._csv_header_written else "w"
        with open(self._csv_path, mode, newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if not self._csv_header_written:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerows(self._records)
        # Reset so we don't re-write rows on the next call
        self._records = []
        logger.debug("Saved history → %s, %s", self._json_path.name, self._csv_path.name)

    @property
    def json_path(self) -> Path:
        return self._json_path

    @property
    def csv_path(self) -> Path:
        return self._csv_path

    def load_json(self) -> List[dict]:
        """Read the saved JSON history (empty list if file absent)."""
        if not self._json_path.exists():
            return []
        return json.loads(self._json_path.read_text(encoding="utf-8"))

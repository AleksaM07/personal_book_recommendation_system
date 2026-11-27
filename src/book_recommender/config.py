"""Application paths and runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Filesystem and API settings used throughout the project."""

    project_root: Path = PROJECT_ROOT
    csv_path: Path = PROJECT_ROOT / "goodreads_library_export.csv"
    raw_api_path: Path = PROJECT_ROOT / "data" / "raw" / "open_library.jsonl"
    goodreads_latest_path: Path = PROJECT_ROOT / "data" / "raw" / "goodreads_latest.csv"
    database_path: Path = PROJECT_ROOT / "data" / "processed" / "books.duckdb"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    report_dir: Path = PROJECT_ROOT / "reports"
    api_contact: str = os.getenv("OPENLIBRARY_CONTACT", "")

    def create_directories(self) -> None:
        """Create all generated-data directories."""
        self.raw_api_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.report_dir.mkdir(parents=True, exist_ok=True)


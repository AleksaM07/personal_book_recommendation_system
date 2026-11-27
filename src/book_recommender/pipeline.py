"""Straightforward ETL entrypoint shared by the CLI and DAG."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from book_recommender.api import OpenLibraryClient
from book_recommender.config import Settings
from book_recommender.extract import extract_library_metadata, load_goodreads_csv
from book_recommender.features import build_vector_features
from book_recommender.kpis import calculate_user_kpis
from book_recommender.report import write_kpi_report
from book_recommender.storage import load_warehouse
from book_recommender.transform import transform_library

LOGGER = logging.getLogger(__name__)


def run_etl(
    csv_path: Path | None = None,
    allow_api: bool = False,
    refresh_api: bool = False,
    settings: Settings | None = None,
) -> dict[str, object]:
    """Run extract, transform, vectorize, load, and report stages."""
    config = settings or Settings()
    if csv_path is not None:
        config = replace(config, csv_path=csv_path)
    config.create_directories()

    LOGGER.info("Extracting Goodreads library from %s", config.csv_path)
    raw_library = load_goodreads_csv(config.csv_path)
    client = OpenLibraryClient(config.api_contact) if allow_api else None
    api_records = extract_library_metadata(
        raw_library,
        config.raw_api_path,
        client=client,
        refresh=refresh_api,
    )

    LOGGER.info("Transforming %d books", len(raw_library))
    books = transform_library(raw_library, api_records)
    vector_features, edges, _ = build_vector_features(books, config.artifact_dir)
    user_kpis = calculate_user_kpis(books)
    load_warehouse(
        config.database_path,
        books,
        vector_features,
        edges,
        user_kpis,
    )
    report_path = write_kpi_report(
        books, user_kpis, config.report_dir / "kpi_report.md"
    )
    return {
        "book_count": len(books),
        "api_record_count": len(api_records),
        "database_path": config.database_path,
        "report_path": report_path,
        "vector_dimension": int(vector_features["vector_dimension"].iloc[0]),
    }


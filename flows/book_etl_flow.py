"""Prefect DAG for the personal book ETL pipeline."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("PREFECT_HOME", str(PROJECT_ROOT / ".prefect"))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

from prefect import flow, task

from book_recommender.api import OpenLibraryClient
from book_recommender.config import Settings
from book_recommender.extract import extract_library_metadata, load_goodreads_csv
from book_recommender.features import build_vector_features
from book_recommender.kpis import calculate_user_kpis
from book_recommender.report import write_kpi_report
from book_recommender.storage import load_warehouse
from book_recommender.transform import transform_library

DEFAULT_CSV_PATH = Settings().csv_path


@task(retries=2, retry_delay_seconds=5)
def extract_task(csv_path: Path, allow_api: bool, refresh_api: bool):
    """Extract the CSV and cached/API metadata."""
    settings = Settings()
    raw_library = load_goodreads_csv(csv_path)
    client = OpenLibraryClient(settings.api_contact) if allow_api else None
    api_records = extract_library_metadata(
        raw_library, settings.raw_api_path, client, refresh=refresh_api
    )
    return raw_library, api_records


@task
def transform_task(extracted):
    """Normalize and enrich raw book records."""
    raw_library, api_records = extracted
    return transform_library(raw_library, api_records)


@task
def vector_task(books):
    """Create TF-IDF vectors and the similarity graph."""
    return build_vector_features(books, Settings().artifact_dir)[:2]


@task
def kpi_task(books):
    """Calculate portfolio KPIs."""
    return calculate_user_kpis(books)


@task
def load_task(books, vector_results, user_kpis):
    """Load all curated tables into DuckDB."""
    vector_features, edges = vector_results
    settings = Settings()
    load_warehouse(
        settings.database_path, books, vector_features, edges, user_kpis
    )
    return settings.database_path


@task
def report_task(books, user_kpis):
    """Create the Markdown KPI report."""
    settings = Settings()
    return write_kpi_report(
        books, user_kpis, settings.report_dir / "kpi_report.md"
    )


@flow(name="personal-book-etl", log_prints=True)
def book_etl_flow(
    csv_path: Path = DEFAULT_CSV_PATH,
    allow_api: bool = False,
    refresh_api: bool = False,
) -> dict[str, str]:
    """Orchestrate the complete idempotent book ETL DAG."""
    Settings().create_directories()
    extracted = extract_task(csv_path, allow_api, refresh_api)
    books = transform_task(extracted)
    vector_results = vector_task(books)
    user_kpis = kpi_task(books)
    database_path = load_task(books, vector_results, user_kpis)
    report_path = report_task(books, user_kpis)
    return {"database": str(database_path), "report": str(report_path)}


if __name__ == "__main__":
    book_etl_flow()


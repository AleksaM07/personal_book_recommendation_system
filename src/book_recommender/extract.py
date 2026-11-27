"""Extract Goodreads data and optional Open Library enrichment."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from book_recommender.api import OpenLibraryClient

LOGGER = logging.getLogger(__name__)


def clean_isbn(value: object) -> str:
    """Return a digits/X-only ISBN or an empty string."""
    if pd.isna(value):
        return ""
    return re.sub(r"[^0-9Xx]", "", str(value)).upper()


def load_goodreads_csv(csv_path: Path) -> pd.DataFrame:
    """Load a Goodreads export while preserving ISBN strings."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Goodreads CSV does not exist: {csv_path}")

    try:
        library = pd.read_csv(
            csv_path,
            dtype={"ISBN": "string", "ISBN13": "string", "Book Id": "string"},
        )
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Goodreads CSV is empty: {csv_path}") from exc

    required = {"Book Id", "Title", "Author", "Exclusive Shelf", "My Rating"}
    missing = required - set(library.columns)
    if missing:
        raise ValueError(f"Missing Goodreads columns: {sorted(missing)}")
    if library.empty:
        raise ValueError(f"Goodreads CSV has no book rows: {csv_path}")
    return library


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read cached API records from JSON Lines."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write API records atomically enough for a local workflow."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary_path.replace(path)


def extract_library_metadata(
    library: pd.DataFrame,
    cache_path: Path,
    client: OpenLibraryClient | None,
    refresh: bool = False,
) -> list[dict[str, Any]]:
    """Return cached metadata and optionally fetch missing ISBNs."""
    cached = [] if refresh else read_jsonl(cache_path)
    cached_isbns = {
        str(record.get("_requested_isbn", "")) for record in cached
    }
    isbn13 = library.get("ISBN13", pd.Series(dtype="string")).map(clean_isbn)
    isbn10 = library.get("ISBN", pd.Series(dtype="string")).map(clean_isbn)
    requested = {
        preferred_isbn
        for isbn13_value, isbn10_value in zip(isbn13, isbn10, strict=False)
        if (preferred_isbn := isbn13_value or isbn10_value)
    }
    missing_isbns = sorted(requested - cached_isbns)

    if client is None:
        LOGGER.info("API disabled; using %d cached records", len(cached))
        return cached
    if not missing_isbns:
        LOGGER.info("API cache is complete for available ISBNs")
        return cached

    fetched = client.fetch_isbns(missing_isbns)
    combined_by_isbn = {
        str(record.get("_requested_isbn", "")): record
        for record in [*cached, *fetched]
        if record.get("_requested_isbn")
    }
    combined = list(combined_by_isbn.values())
    write_jsonl(cache_path, combined)
    LOGGER.info("Cached %d Open Library records", len(combined))
    return combined


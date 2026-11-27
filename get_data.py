"""Fetch and cache Open Library metadata for the Goodreads export."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from book_recommender.api import OpenLibraryClient
from book_recommender.config import Settings
from book_recommender.extract import extract_library_metadata, load_goodreads_csv


def main() -> None:
    """Load the CSV and optionally call the metadata API."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Settings().csv_path)
    parser.add_argument(
        "--allow-api",
        action="store_true",
        help="Explicitly allow sending available ISBNs to Open Library",
    )
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    settings = Settings()
    settings.create_directories()
    library = load_goodreads_csv(args.csv)
    client = OpenLibraryClient(settings.api_contact) if args.allow_api else None
    records = extract_library_metadata(
        library, settings.raw_api_path, client=client, refresh=args.refresh
    )
    print(
        f"Loaded {len(library)} CSV rows and {len(records)} cached API records. "
        f"Cache: {settings.raw_api_path}"
    )


if __name__ == "__main__":
    main()


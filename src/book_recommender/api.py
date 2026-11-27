"""Small, rate-limited Open Library API client."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

LOGGER = logging.getLogger(__name__)
BASE_URL = "https://openlibrary.org"
SEARCH_FIELDS = (
    "key,title,author_name,isbn,subject,language,first_publish_year,"
    "edition_count,ratings_average,ratings_count,want_to_read_count,"
    "already_read_count,readinglog_count,number_of_pages_median,cover_i"
)


def batched(values: list[str], size: int) -> Iterable[list[str]]:
    """Yield fixed-size batches from a list."""
    for start in range(0, len(values), size):
        yield values[start : start + size]


class OpenLibraryClient:
    """Access low-volume Open Library endpoints with retries and throttling."""

    def __init__(self, contact: str = "", timeout_seconds: int = 30) -> None:
        identity = "PersonalBookRecommender/0.1"
        if contact:
            identity = f"{identity} ({contact})"

        retry = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": identity})
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.timeout_seconds = timeout_seconds
        self.minimum_interval_seconds = 0.34 if contact else 1.05
        self._last_request_at = 0.0

    def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.minimum_interval_seconds:
            time.sleep(self.minimum_interval_seconds - elapsed)

        response = self.session.get(
            f"{BASE_URL}{path}", params=params, timeout=self.timeout_seconds
        )
        self._last_request_at = time.monotonic()
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Open Library returned an unexpected response shape")
        return payload

    def fetch_isbns(self, isbns: Iterable[str]) -> list[dict[str, Any]]:
        """Fetch edition metadata in API-efficient ISBN batches."""
        clean_isbns = sorted({isbn for isbn in isbns if isbn})
        books: list[dict[str, Any]] = []

        for isbn_batch in batched(clean_isbns, 40):
            LOGGER.info("Fetching metadata for %d ISBNs", len(isbn_batch))
            bibkeys = ",".join(f"ISBN:{isbn}" for isbn in isbn_batch)
            payload = self._get(
                "/api/books",
                {"bibkeys": bibkeys, "jscmd": "data", "format": "json"},
            )
            returned_isbns: set[str] = set()
            for bibkey, book in payload.items():
                if not isinstance(book, dict):
                    continue
                book["_source"] = "open_library_books_api"
                book["_requested_isbn"] = bibkey.removeprefix("ISBN:")
                returned_isbns.add(book["_requested_isbn"])
                books.append(book)
            books.extend(
                {
                    "_source": "open_library_books_api",
                    "_requested_isbn": isbn,
                    "_not_found": True,
                }
                for isbn in isbn_batch
                if isbn not in returned_isbns
            )

        return books

    def search(self, query: str, limit: int = 50) -> list[dict[str, Any]]:
        """Search for recommendation candidates."""
        LOGGER.info("Searching Open Library for recommendation candidates")
        payload = self._get(
            "/search.json",
            {"q": query, "fields": SEARCH_FIELDS, "limit": min(limit, 100)},
        )
        documents = payload.get("docs", [])
        if not isinstance(documents, list):
            return []
        for document in documents:
            if isinstance(document, dict):
                document["_source"] = "open_library_search_api"
        return [item for item in documents if isinstance(item, dict)]


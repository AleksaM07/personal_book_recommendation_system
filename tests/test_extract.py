from pathlib import Path

import pandas as pd
import pytest

from book_recommender.api import OpenLibraryClient
from book_recommender.extract import clean_isbn, load_goodreads_csv


def test_clean_isbn_preserves_leading_zero() -> None:
    assert clean_isbn("=\"0345539842\"") == "0345539842"
    assert clean_isbn("978-0-345-53984-7") == "9780345539847"


def test_load_goodreads_requires_expected_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "books.csv"
    pd.DataFrame({"Title": ["Dune"]}).to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="Missing Goodreads columns"):
        load_goodreads_csv(csv_path)


def test_api_client_caches_not_found_isbns(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OpenLibraryClient()
    monkeypatch.setattr(
        client,
        "_get",
        lambda path, params: {
            "ISBN:1111111111": {
                "title": "Found",
                "identifiers": {"isbn_10": ["1111111111"]},
            }
        },
    )

    records = client.fetch_isbns(["1111111111", "2222222222"])

    by_isbn = {record["_requested_isbn"]: record for record in records}
    assert by_isbn["1111111111"]["title"] == "Found"
    assert by_isbn["2222222222"]["_not_found"] is True


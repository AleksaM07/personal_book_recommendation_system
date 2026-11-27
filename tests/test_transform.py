import math

import pandas as pd

from book_recommender.transform import transform_library


def make_library() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Book Id": ["1", "2"],
            "Title": ["Example Saga (#2)", "Standalone"],
            "Author": ["A. Writer", "B. Writer"],
            "Additional Authors": ["Co Author", ""],
            "ISBN": ["0123456789", ""],
            "ISBN13": ["9780123456786", ""],
            "My Rating": [5, 0],
            "Average Rating": [4.2, 3.8],
            "Publisher": ["Publisher", "Publisher"],
            "Number of Pages": [300, 200],
            "Year Published": [2020, 2010],
            "Date Read": ["2024-01-01", ""],
            "Date Added": ["2023-01-01", "2023-02-01"],
            "Bookshelves": ["", ""],
            "Exclusive Shelf": ["read", "to-read"],
            "My Review": ["<b>Excellent</b> story.", ""],
            "Read Count": [1, 0],
        }
    )


def test_transform_derives_structural_features() -> None:
    transformed = transform_library(make_library(), [])

    first = transformed.iloc[0]
    assert first["isbn10"] == "0123456789"
    assert first["author_count"] == 2
    assert first["is_series"]
    assert first["series_index"] == 2
    assert first["my_review"] == "Excellent story."
    assert math.isnan(first["popularity_score"])


def test_transform_merges_api_metadata() -> None:
    api_records = [
        {
            "_source": "open_library_books_api",
            "_requested_isbn": "9780123456786",
            "title": "Example Saga",
            "authors": [{"name": "A. Writer"}],
            "subjects": [{"name": "Fantasy"}, {"name": "Adventure"}],
            "identifiers": {"isbn_13": ["9780123456786"]},
        }
    ]
    transformed = transform_library(make_library(), api_records)

    assert transformed.iloc[0]["subject_count"] == 2
    assert transformed.iloc[0]["subjects"] == "Fantasy | Adventure"


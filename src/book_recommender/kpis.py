"""Portfolio-level KPI calculations."""

from __future__ import annotations

from datetime import date

import pandas as pd


def calculate_user_kpis(books: pd.DataFrame) -> pd.DataFrame:
    """Calculate actionable library and reading KPIs."""
    read = books[books["exclusive_shelf"].eq("read")]
    rated = books[books["my_rating"].gt(0)]
    pages_read = read["number_of_pages"].fillna(0).sum()
    added_dates = pd.to_datetime(books["date_added"], errors="coerce")
    current_year = date.today().year
    added_this_year = added_dates.dt.year.eq(current_year).sum()
    read_dates = pd.to_datetime(books["date_read"], errors="coerce")
    read_this_year = read_dates.dt.year.eq(current_year).sum()

    values: list[tuple[str, float, str]] = [
        ("library_books", float(len(books)), "books"),
        ("books_read", float(len(read)), "books"),
        (
            "completion_rate",
            float(len(read) / len(books)) if len(books) else 0.0,
            "ratio",
        ),
        (
            "backlog_books",
            float(books["exclusive_shelf"].eq("to-read").sum()),
            "books",
        ),
        ("rated_books", float(len(rated)), "books"),
        (
            "average_personal_rating",
            float(rated["my_rating"].mean()) if not rated.empty else 0.0,
            "stars",
        ),
        (
            "rating_bias_vs_catalog",
            float((rated["my_rating"] - rated["average_rating"]).mean())
            if not rated.empty
            else 0.0,
            "stars",
        ),
        ("estimated_pages_read", float(pages_read), "pages"),
        (
            "review_coverage",
            float(books["my_review"].fillna("").ne("").mean()),
            "ratio",
        ),
        (
            "isbn_coverage",
            float(books[["isbn10", "isbn13"]].ne("").any(axis=1).mean()),
            "ratio",
        ),
        (
            "api_metadata_coverage",
            float(books["openlibrary_id"].fillna("").ne("").mean()),
            "ratio",
        ),
        ("books_added_this_year", float(added_this_year), "books"),
        ("books_read_this_year", float(read_this_year), "books"),
    ]
    return pd.DataFrame(values, columns=["kpi", "value", "unit"])


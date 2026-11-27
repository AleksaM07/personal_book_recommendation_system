"""Normalize raw records and derive deterministic book features."""

from __future__ import annotations

import html
import math
import re
from collections import Counter
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from book_recommender.extract import clean_isbn

SERIES_PATTERN = re.compile(r"(?:#|book\s+)(\d+(?:\.\d+)?)", re.IGNORECASE)
HTML_PATTERN = re.compile(r"<[^>]+>")
WORD_PATTERN = re.compile(r"[A-Za-zÀ-ž0-9']+")
SENTENCE_PATTERN = re.compile(r"[.!?]+")
VOWEL_GROUP_PATTERN = re.compile(r"[aeiouy]+", re.IGNORECASE)
PASSIVE_PATTERN = re.compile(
    r"\b(?:is|are|was|were|be|been|being)\s+\w+(?:ed|en)\b", re.IGNORECASE
)
GENRE_KEYWORDS = {
    "fantasy": ("fantasy", "magic", "dragons", "sorcery"),
    "science_fiction": ("science fiction", "space", "cyberpunk", "dystopia"),
    "mystery_crime": ("mystery", "detective", "crime", "thriller"),
    "romance": ("romance", "love stories"),
    "horror": ("horror", "ghost", "supernatural"),
    "historical": ("historical", "history", "war"),
    "literary": ("literary fiction", "classics"),
    "nonfiction": ("biography", "essays", "philosophy", "psychology", "science"),
}


def clean_text(value: object) -> str:
    """Remove HTML and normalize whitespace."""
    if pd.isna(value):
        return ""
    text = html.unescape(str(value))
    text = HTML_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def first_item(value: Any, default: Any = None) -> Any:
    """Return the first list item, or the original scalar value."""
    if isinstance(value, list):
        return value[0] if value else default
    return value if value is not None else default


def names_from_objects(value: Any) -> list[str]:
    """Extract names from Open Library object arrays."""
    if not isinstance(value, list):
        return []
    names = []
    for item in value:
        if isinstance(item, dict) and item.get("name"):
            names.append(str(item["name"]))
        elif isinstance(item, str):
            names.append(item)
    return names


def normalize_api_records(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize Books API and Search API payloads to one schema."""
    normalized: list[dict[str, Any]] = []
    for record in records:
        source = str(record.get("_source", "open_library"))
        is_search = source == "open_library_search_api"
        identifiers = record.get("identifiers", {})
        if not isinstance(identifiers, dict):
            identifiers = {}

        raw_subjects = record.get("subject", []) or []
        raw_authors = record.get("author_name", []) or []
        subjects = (
            [str(item) for item in raw_subjects]
            if is_search
            else names_from_objects(record.get("subjects"))
        )
        authors = (
            [str(item) for item in raw_authors]
            if is_search
            else names_from_objects(record.get("authors"))
        )
        publishers = names_from_objects(record.get("publishers"))
        isbn13_values = identifiers.get("isbn_13", [])
        isbn10_values = identifiers.get("isbn_10", [])
        if is_search:
            isbn_values = [
                clean_isbn(value) for value in (record.get("isbn", []) or [])
            ]
            isbn13_values = [value for value in isbn_values if len(value) == 13]
            isbn10_values = [value for value in isbn_values if len(value) == 10]

        requested_isbn = clean_isbn(record.get("_requested_isbn", ""))
        primary_isbn13 = clean_isbn(first_item(isbn13_values, ""))
        primary_isbn10 = clean_isbn(first_item(isbn10_values, ""))
        if len(requested_isbn) == 13:
            primary_isbn13 = requested_isbn
        elif len(requested_isbn) == 10:
            primary_isbn10 = requested_isbn

        cover_id = record.get("cover_i")
        cover = record.get("cover", {})
        cover_url = ""
        if isinstance(cover, dict):
            cover_url = str(cover.get("medium", ""))
        if cover_id:
            cover_url = f"https://covers.openlibrary.org/b/id/{cover_id}-M.jpg"

        description = record.get("description", "")
        if isinstance(description, dict):
            description = description.get("value", "")

        normalized.append(
            {
                "openlibrary_id": str(record.get("key", record.get("url", "")))
                .removeprefix("https://openlibrary.org")
                .removeprefix("/works/"),
                "title_api": str(record.get("title", "")),
                "authors_api": " | ".join(authors),
                "isbn10_api": primary_isbn10,
                "isbn13_api": primary_isbn13,
                "subjects": " | ".join(dict.fromkeys(subjects[:60])),
                "languages": " | ".join(record.get("language", [])[:20])
                if isinstance(record.get("language"), list)
                else "",
                "publisher_api": " | ".join(publishers),
                "first_publish_year_api": pd.to_numeric(
                    record.get("first_publish_year"), errors="coerce"
                ),
                "number_of_pages_api": pd.to_numeric(
                    record.get("number_of_pages", record.get("number_of_pages_median")),
                    errors="coerce",
                ),
                "edition_count": pd.to_numeric(
                    record.get("edition_count"), errors="coerce"
                ),
                "ratings_average_api": pd.to_numeric(
                    record.get("ratings_average"), errors="coerce"
                ),
                "ratings_count": pd.to_numeric(
                    record.get("ratings_count"), errors="coerce"
                ),
                "want_to_read_count": pd.to_numeric(
                    record.get("want_to_read_count"), errors="coerce"
                ),
                "already_read_count": pd.to_numeric(
                    record.get("already_read_count"), errors="coerce"
                ),
                "description": clean_text(description),
                "cover_url": cover_url,
                "source": source,
            }
        )
    return pd.DataFrame(normalized)


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _series_index(title: str) -> float:
    match = SERIES_PATTERN.search(title)
    return float(match.group(1)) if match else math.nan


def _text_metrics(text: str) -> dict[str, float]:
    words = [word.lower() for word in WORD_PATTERN.findall(text)]
    sentences = max(1, len(SENTENCE_PATTERN.findall(text))) if words else 0
    if not words:
        return {
            "text_word_count": 0,
            "lexical_richness": math.nan,
            "sentence_complexity": math.nan,
            "flesch_reading_ease": math.nan,
            "dialogue_ratio": math.nan,
            "passive_voice_ratio": math.nan,
        }
    syllables = sum(max(1, len(VOWEL_GROUP_PATTERN.findall(word))) for word in words)
    word_count = len(words)
    reading_ease = (
        206.835
        - 1.015 * (word_count / sentences)
        - 84.6 * (syllables / word_count)
    )
    quoted_words = sum(
        len(WORD_PATTERN.findall(match))
        for match in re.findall(r'"([^"]+)"', text)
    )
    passive_count = len(PASSIVE_PATTERN.findall(text))
    return {
        "text_word_count": word_count,
        "lexical_richness": len(set(words)) / word_count,
        "sentence_complexity": word_count / sentences,
        "flesch_reading_ease": reading_ease,
        "dialogue_ratio": quoted_words / word_count,
        "passive_voice_ratio": passive_count / sentences,
    }


def derive_genres(value: object) -> list[str]:
    """Map noisy Open Library subjects into broad, explainable genres."""
    text = str(value).lower()
    return [
        genre
        for genre, keywords in GENRE_KEYWORDS.items()
        if any(keyword in text for keyword in keywords)
    ]


def transform_library(
    raw_library: pd.DataFrame, api_records: list[dict[str, Any]]
) -> pd.DataFrame:
    """Normalize Goodreads rows and merge available API metadata."""
    library = raw_library.copy()
    rename_map = {
        "Book Id": "goodreads_book_id",
        "Title": "title",
        "Author": "author",
        "Additional Authors": "additional_authors",
        "ISBN": "isbn10",
        "ISBN13": "isbn13",
        "My Rating": "my_rating",
        "Average Rating": "goodreads_average_rating",
        "Publisher": "publisher",
        "Number of Pages": "number_of_pages",
        "Year Published": "publication_year",
        "Date Read": "date_read",
        "Date Added": "date_added",
        "Bookshelves": "bookshelves",
        "Exclusive Shelf": "exclusive_shelf",
        "My Review": "my_review",
        "Read Count": "read_count",
    }
    library = library.rename(columns=rename_map)
    keep = list(rename_map.values())
    library = library[[column for column in keep if column in library.columns]]

    for column in ("isbn10", "isbn13"):
        library[column] = library[column].map(clean_isbn)
    for column in (
        "my_rating",
        "goodreads_average_rating",
        "number_of_pages",
        "publication_year",
        "read_count",
    ):
        library[column] = _safe_numeric(library[column])
    for column in ("date_read", "date_added"):
        library[column] = pd.to_datetime(library[column], errors="coerce")
    library["my_review"] = library["my_review"].map(clean_text)
    library["book_id"] = "goodreads:" + library["goodreads_book_id"].astype(str)

    api = normalize_api_records(api_records)
    if not api.empty:
        api = api.drop_duplicates(subset=["isbn13_api", "isbn10_api"])
        by_isbn13 = api[api["isbn13_api"].ne("")].drop_duplicates("isbn13_api")
        library = library.merge(
            by_isbn13,
            how="left",
            left_on="isbn13",
            right_on="isbn13_api",
        )
        missing_api = library["openlibrary_id"].isna()
        if missing_api.any():
            by_isbn10 = api[api["isbn10_api"].ne("")].drop_duplicates("isbn10_api")
            fallback = library.loc[missing_api, ["book_id", "isbn10"]].merge(
                by_isbn10, how="left", left_on="isbn10", right_on="isbn10_api"
            )
            fallback = fallback.set_index("book_id")
            api_columns = [
                column for column in api.columns if column in library.columns
            ]
            for column in api_columns:
                mapping = fallback[column]
                library.loc[missing_api, column] = library.loc[
                    missing_api, "book_id"
                ].map(mapping)
    else:
        for column in normalize_api_records([{}]).columns:
            library[column] = np.nan

    library["publication_year"] = library["publication_year"].fillna(
        library["first_publish_year_api"]
    )
    library["number_of_pages"] = library["number_of_pages"].fillna(
        library["number_of_pages_api"]
    )
    library["publisher"] = library["publisher"].fillna(library["publisher_api"])
    library["average_rating"] = library["ratings_average_api"].fillna(
        library["goodreads_average_rating"]
    )

    current_year = date.today().year
    library["author_count"] = library.apply(
        lambda row: 1
        + len(
            [
                author
                for author in str(row.get("additional_authors", "")).split(",")
                if author.strip() and author.strip().lower() != "nan"
            ]
        ),
        axis=1,
    )
    library["book_age"] = (current_year - library["publication_year"]).where(
        library["publication_year"].between(1000, current_year)
    )
    library["series_index"] = library["title"].map(_series_index)
    library["is_series"] = library["series_index"].notna()
    library["language_count"] = library["languages"].astype("string").fillna("").map(
        lambda value: len([item for item in str(value).split(" | ") if item])
    )
    library["subject_count"] = library["subjects"].astype("string").fillna("").map(
        lambda value: len([item for item in str(value).split(" | ") if item])
    )
    library["subject_entropy"] = library["subject_count"].map(
        lambda count: math.log2(count) if count > 0 else math.nan
    )
    genres = library["subjects"].map(derive_genres)
    library["genre_labels"] = genres.map(lambda values: " | ".join(values))
    library["cross_genre_overlap"] = genres.map(len)
    library["popularity_score"] = np.log1p(library["ratings_count"])
    library["longevity_score"] = library["ratings_count"] / library[
        "book_age"
    ].clip(lower=1)
    library["rating_count_percentile"] = library["ratings_count"].rank(pct=True)
    library["shelf_penetration"] = (
        library["want_to_read_count"]
        / (library["want_to_read_count"] + library["already_read_count"])
    )

    publisher_counts = library["publisher"].fillna("Unknown").value_counts()
    publisher_ranks = publisher_counts.rank(method="dense", ascending=False)
    library["publisher_frequency_rank"] = library["publisher"].fillna(
        "Unknown"
    ).map(publisher_ranks)

    text_source = (
        library["description"].astype("string").fillna("")
        + " "
        + library["my_review"].astype("string").fillna("")
    ).str.strip()
    text_metrics = pd.DataFrame(text_source.map(_text_metrics).tolist())
    library = pd.concat([library.reset_index(drop=True), text_metrics], axis=1)
    return library


def document_text(book: pd.Series | dict[str, Any]) -> str:
    """Build the text representation used by TF-IDF."""
    get = book.get
    title = clean_text(get("title", get("title_api", "")))
    author = clean_text(get("author", get("authors_api", "")))
    subjects = clean_text(get("subjects", "")).replace(" | ", " ")
    description = clean_text(get("description", ""))
    review = clean_text(get("my_review", ""))
    author_token = re.sub(r"\W+", "_", author.lower()).strip("_")
    return " ".join(
        part
        for part in (
            title,
            title,
            author,
            author_token,
            subjects,
            subjects,
            description,
            review,
        )
        if part
    )


def top_terms(value: str, limit: int = 5) -> list[str]:
    """Return frequent pipe-delimited terms for readable explanations."""
    terms = [term.strip() for term in str(value).split(" | ") if term.strip()]
    return [term for term, _ in Counter(terms).most_common(limit)]


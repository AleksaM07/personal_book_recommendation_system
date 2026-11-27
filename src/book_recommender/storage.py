"""DuckDB warehouse loading and querying."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd


def load_warehouse(
    database_path: Path,
    books: pd.DataFrame,
    vector_features: pd.DataFrame,
    similarity_edges: pd.DataFrame,
    user_kpis: pd.DataFrame,
) -> None:
    """Atomically replace derived warehouse tables for an idempotent ETL run."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(database_path)) as connection:
        connection.execute("BEGIN TRANSACTION")
        try:
            _replace_table(connection, "books", books)
            _replace_table(connection, "book_vectors", vector_features)
            _replace_table(connection, "book_similarity_edges", similarity_edges)
            _replace_table(connection, "user_kpis", user_kpis)
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS etl_runs (
                    run_at TIMESTAMPTZ,
                    book_count BIGINT,
                    api_enriched_count BIGINT,
                    vector_dimension BIGINT
                )
                """
            )
            connection.execute(
                "INSERT INTO etl_runs VALUES (?, ?, ?, ?)",
                [
                    datetime.now(UTC),
                    len(books),
                    int(books["openlibrary_id"].fillna("").ne("").sum()),
                    int(vector_features["vector_dimension"].iloc[0]),
                ],
            )
            _create_views(connection)
            connection.execute("COMMIT")
        except Exception:
            connection.execute("ROLLBACK")
            raise


def _replace_table(
    connection: duckdb.DuckDBPyConnection, name: str, frame: pd.DataFrame
) -> None:
    connection.register("incoming_frame", frame)
    connection.execute(
        f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM incoming_frame"
    )
    connection.unregister("incoming_frame")


def _create_views(connection: duckdb.DuckDBPyConnection) -> None:
    connection.execute(
        """
        CREATE OR REPLACE VIEW book_kpis AS
        SELECT
            b.book_id,
            b.title,
            b.author,
            b.author_count,
            b.book_age,
            b.edition_count,
            b.language_count,
            b.subject_entropy,
            b.genre_labels,
            b.cross_genre_overlap,
            b.is_series,
            b.series_index,
            b.publisher_frequency_rank,
            b.rating_count_percentile,
            b.popularity_score,
            b.longevity_score,
            b.shelf_penetration,
            b.lexical_richness,
            b.sentence_complexity,
            b.flesch_reading_ease,
            b.dialogue_ratio,
            b.passive_voice_ratio,
            v.novelty_score,
            v.taste_similarity_score,
            v.dominant_terms,
            v.closest_genre,
            v.genre_similarity_score,
            v.author_consistency_index,
            v.cohort_novelty_score,
            v.cohort_performance
        FROM books AS b
        LEFT JOIN book_vectors AS v USING (book_id)
        """
    )


def read_table(database_path: Path, table: str) -> pd.DataFrame:
    """Read an allow-listed warehouse table."""
    allowed = {"books", "book_kpis", "user_kpis", "book_similarity_edges"}
    if table not in allowed:
        raise ValueError(f"Unknown table: {table}")
    if not database_path.exists():
        raise FileNotFoundError(
            f"Warehouse does not exist: {database_path}. Run the ETL first."
        )
    with duckdb.connect(str(database_path), read_only=True) as connection:
        return connection.execute(f"SELECT * FROM {table}").df()


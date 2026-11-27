"""Vector features, semantic KPIs, and similarity graph construction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from book_recommender.transform import document_text


def build_vector_features(
    books: pd.DataFrame, artifact_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, TfidfVectorizer]:
    """Fit TF-IDF, calculate semantic KPIs, and build nearest-neighbor edges."""
    if books.empty:
        raise ValueError("Cannot create vectors for an empty library")

    documents = books.apply(document_text, axis=1).tolist()
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        max_features=5_000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(documents)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, artifact_dir / "tfidf_vectorizer.joblib")
    joblib.dump(matrix, artifact_dir / "library_vectors.joblib")

    metrics = _calculate_semantic_metrics(books, matrix, vectorizer)
    edges = _nearest_neighbor_edges(books, matrix, neighbors=5)
    return metrics, edges, vectorizer


def _calculate_semantic_metrics(
    books: pd.DataFrame,
    matrix: csr_matrix,
    vectorizer: TfidfVectorizer,
) -> pd.DataFrame:
    mean_vector = np.asarray(matrix.mean(axis=0))
    novelty = 1.0 - cosine_similarity(matrix, mean_vector).ravel()

    liked_mask = books["my_rating"].fillna(0).ge(4).to_numpy()
    if liked_mask.any():
        liked_centroid = np.asarray(matrix[liked_mask].mean(axis=0))
        taste_similarity = cosine_similarity(matrix, liked_centroid).ravel()
    else:
        taste_similarity = np.zeros(len(books))

    author_consistency = np.full(len(books), np.nan)
    for _, group in books.reset_index().groupby("author"):
        positions = group["index"].to_numpy()
        if len(positions) < 2:
            continue
        similarities = cosine_similarity(matrix[positions])
        pair_mask = ~np.eye(len(positions), dtype=bool)
        author_consistency[positions] = similarities[pair_mask].mean()

    cohort_novelty = np.full(len(books), np.nan)
    years = pd.to_numeric(books["publication_year"], errors="coerce").to_numpy()
    for position, year in enumerate(years):
        if math.isnan(year):
            continue
        cohort_mask = np.isfinite(years) & (np.abs(years - year) <= 5)
        cohort_mask[position] = False
        if not cohort_mask.any():
            continue
        cohort_centroid = np.asarray(matrix[cohort_mask].mean(axis=0))
        similarity = cosine_similarity(matrix[position], cohort_centroid)[0, 0]
        cohort_novelty[position] = 1.0 - similarity

    decade = (pd.to_numeric(books["publication_year"], errors="coerce") // 10) * 10
    cohort_mean_rating = books.groupby(decade)["average_rating"].transform("mean")
    cohort_performance = books["average_rating"] - cohort_mean_rating
    closest_genre, genre_similarity = _genre_centroid_similarity(books, matrix)
    dominant_terms = _dominant_terms(matrix, vectorizer, limit=8)

    return pd.DataFrame(
        {
            "book_id": books["book_id"].astype(str),
            "vector_model": "tfidf_word_ngrams_v1",
            "vector_dimension": matrix.shape[1],
            "vector": [row.toarray().ravel().astype(float).tolist() for row in matrix],
            "dominant_terms": dominant_terms,
            "novelty_score": novelty,
            "taste_similarity_score": taste_similarity,
            "closest_genre": closest_genre,
            "genre_similarity_score": genre_similarity,
            "author_consistency_index": author_consistency,
            "cohort_novelty_score": cohort_novelty,
            "cohort_performance": cohort_performance,
        }
    )


def _dominant_terms(
    matrix: csr_matrix, vectorizer: TfidfVectorizer, limit: int
) -> list[str]:
    terms = vectorizer.get_feature_names_out()
    results: list[str] = []
    for row in matrix:
        if row.nnz == 0:
            results.append("")
            continue
        local_positions = np.argsort(row.data)[-limit:][::-1]
        feature_positions = row.indices[local_positions]
        results.append(" | ".join(terms[feature_positions]))
    return results


def _genre_centroid_similarity(
    books: pd.DataFrame, matrix: csr_matrix
) -> tuple[list[str], np.ndarray]:
    labels = sorted(
        {
            label
            for value in books["genre_labels"].fillna("")
            for label in str(value).split(" | ")
            if label
        }
    )
    if not labels:
        return [""] * len(books), np.full(len(books), np.nan)

    score_columns: list[np.ndarray] = []
    for label in labels:
        mask = books["genre_labels"].fillna("").map(
            lambda value, genre=label: genre in str(value).split(" | ")
        )
        centroid = np.asarray(matrix[mask.to_numpy()].mean(axis=0))
        score_columns.append(cosine_similarity(matrix, centroid).ravel())
    scores = np.column_stack(score_columns)
    best_positions = scores.argmax(axis=1)
    return [labels[position] for position in best_positions], scores.max(axis=1)


def _nearest_neighbor_edges(
    books: pd.DataFrame, matrix: csr_matrix, neighbors: int
) -> pd.DataFrame:
    similarity = cosine_similarity(matrix)
    np.fill_diagonal(similarity, -1.0)
    rows: list[dict[str, Any]] = []
    for position, book_id in enumerate(books["book_id"]):
        neighbor_positions = np.argsort(similarity[position])[-neighbors:][::-1]
        for rank, neighbor_position in enumerate(neighbor_positions, start=1):
            score = float(similarity[position, neighbor_position])
            if score <= 0:
                continue
            rows.append(
                {
                    "source_book_id": str(book_id),
                    "target_book_id": str(books.iloc[neighbor_position]["book_id"]),
                    "similarity": score,
                    "neighbor_rank": rank,
                }
            )
    return pd.DataFrame(rows)


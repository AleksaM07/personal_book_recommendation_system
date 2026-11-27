"""Explainable three-lane recommendation ranking."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from book_recommender.transform import document_text, normalize_api_records, top_terms

RecommendationKind = Literal["sa_liste", "van_liste", "neocekivana"]

SERBIAN_CONCEPTS = {
    "fantastika": "fantasy",
    "fantazija": "fantasy",
    "fantastiku": "fantasy",
    "naucna": "science",
    "svemir": "space",
    "svemirski": "space",
    "mračan": "dark",
    "mračna": "dark",
    "mračnu": "dark",
    "mracan": "dark",
    "mracna": "dark",
    "mracnu": "dark",
    "magija": "magic",
    "magiju": "magic",
    "avantura": "adventure",
    "misterija": "mystery",
    "istorijski": "historical",
    "istorijska": "historical",
    "ljubavna": "romance",
    "romansa": "romance",
    "smešna": "humor",
    "smesna": "humor",
    "duhovita": "humor",
    "psihološka": "psychological",
    "psiholoska": "psychological",
    "filozofska": "philosophical",
    "rat": "war",
    "distopija": "dystopia",
    "krimi": "crime",
    "horor": "horror",
    "zmajevi": "dragons",
    "politika": "politics",
    "likovi": "characters",
    "likove": "characters",
    "jake": "strong",
    "akcija": "action",
    "političke": "politics",
    "politicke": "politics",
    "spletke": "intrigue",
    "klasik": "classic",
    "kratka": "short",
    "kratko": "short",
    "duga": "long",
}
STOPWORDS = {
    "da",
    "je",
    "mi",
    "neka",
    "bude",
    "knjiga",
    "knjigu",
    "želim",
    "zelim",
    "hoću",
    "hocu",
    "ali",
    "sa",
    "i",
    "ili",
    "koja",
    "koji",
    "the",
    "a",
    "an",
}
GENRE_ANCHORS = {
    "fantasy",
    "science fiction",
    "mystery",
    "crime",
    "romance",
    "horror",
    "historical",
    "dystopia",
}


@dataclass(frozen=True)
class Recommendation:
    """One ranked recommendation with user-facing evidence."""

    kind: RecommendationKind
    title: str
    author: str
    score: float
    reason: str
    subjects: list[str]
    average_rating: float | None
    publication_year: int | None
    cover_url: str
    openlibrary_id: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize a recommendation."""
        return asdict(self)


def normalize_preference_text(user_input: str) -> str:
    """Add lightweight Serbian-to-English book concepts without an LLM."""
    normalized = unicodedata.normalize("NFKC", user_input).lower()
    words = re.findall(r"[\wčćžšđ]+", normalized, flags=re.UNICODE)
    concepts: list[str] = []
    for word in words:
        if word not in STOPWORDS:
            concepts.append(word)
        translated = SERBIAN_CONCEPTS.get(word)
        if translated:
            concepts.append(translated)
    if "naucna" in concepts or "naučna" in concepts:
        concepts.extend(["science", "fiction"])
    return " ".join(dict.fromkeys(concepts)).strip()


def build_candidate_queries(user_input: str) -> list[str]:
    """Build broad API queries; local vectors handle the precise ranking."""
    normalized = unicodedata.normalize("NFKC", user_input).lower()
    words = re.findall(r"[\wčćžšđ]+", normalized, flags=re.UNICODE)
    translations = [
        SERBIAN_CONCEPTS[word] for word in words if word in SERBIAN_CONCEPTS
    ]
    concepts = list(dict.fromkeys(translations))
    if not concepts:
        concepts = normalize_preference_text(user_input).split()
    if not concepts:
        raise ValueError("Preference input nema prepoznatljive pojmove")

    anchor = next((value for value in concepts if value in GENRE_ANCHORS), concepts[0])
    modifiers = [
        value
        for value in concepts
        if value != anchor and value not in {"strong", "characters", "action"}
    ]
    queries: list[str] = []
    if modifiers:
        queries.append(f"{modifiers[0]} {anchor}")
    if len(modifiers) > 1:
        queries.append(f"{anchor} {modifiers[1]}")
    queries.append(anchor)
    return list(dict.fromkeys(queries))[:3]


def prepare_candidates(api_records: list[dict[str, Any]]) -> pd.DataFrame:
    """Convert search results to the library-compatible recommendation schema."""
    candidates = normalize_api_records(api_records)
    if candidates.empty:
        return candidates
    candidates = candidates.rename(
        columns={
            "title_api": "title",
            "authors_api": "author",
            "first_publish_year_api": "publication_year",
            "ratings_average_api": "average_rating",
            "number_of_pages_api": "number_of_pages",
        }
    )
    candidates["book_id"] = "openlibrary:" + candidates["openlibrary_id"].astype(str)
    candidates["my_rating"] = 0.0
    candidates["my_review"] = ""
    return candidates.drop_duplicates(subset=["title", "author"])


def exclude_known_books(
    library: pd.DataFrame, candidates: pd.DataFrame
) -> pd.DataFrame:
    """Remove every candidate already present in the Goodreads library."""
    if candidates.empty:
        return candidates

    def identity(frame: pd.DataFrame) -> pd.Series:
        title = (
            frame["title"].fillna("").str.lower().str.replace(r"\W+", "", regex=True)
        )
        author = (
            frame["author"]
            .fillna("")
            .str.lower()
            .str.replace(r"\W+", "", regex=True)
        )
        return title + "|" + author

    known_identities = set(identity(library))
    known_isbns = (
        set(library["isbn10"].fillna(""))
        | set(library["isbn13"].fillna(""))
    ) - {""}
    candidate_identity = identity(candidates)
    candidate_known_isbn = candidates.apply(
        lambda row: bool(
            {
                value
                for value in (
                    str(row.get("isbn10_api", "")),
                    str(row.get("isbn13_api", "")),
                )
                if value
            }
            & known_isbns
        ),
        axis=1,
    )
    return candidates.loc[
        ~candidate_identity.isin(known_identities) & ~candidate_known_isbn
    ].reset_index(drop=True)


def recommend_three(
    library: pd.DataFrame,
    external_candidates: pd.DataFrame,
    user_input: str,
) -> list[Recommendation]:
    """Recommend one backlog, one external, and one calibrated-surprise book."""
    if not user_input.strip():
        raise ValueError("Preference input cannot be empty")
    backlog = library[library["exclusive_shelf"].eq("to-read")].copy()
    if backlog.empty:
        backlog = library[library["exclusive_shelf"].ne("read")].copy()
    if backlog.empty:
        raise ValueError("There is no unread book available for the on-list lane")
    if len(external_candidates) < 2:
        raise ValueError("At least two unknown API candidates are required")

    query = normalize_preference_text(user_input)
    all_books = pd.concat([library, external_candidates], ignore_index=True, sort=False)
    documents = all_books.apply(document_text, axis=1).tolist()
    vectorizer = TfidfVectorizer(
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform([*documents, query])
    query_vector = matrix[-1]
    book_matrix = matrix[:-1]
    semantic = cosine_similarity(book_matrix, query_vector).ravel()

    liked_positions = np.flatnonzero(
        pd.to_numeric(all_books["my_rating"], errors="coerce").fillna(0).ge(4)
    )
    if len(liked_positions):
        taste_centroid = np.asarray(book_matrix[liked_positions].mean(axis=0))
        taste = cosine_similarity(book_matrix, taste_centroid).ravel()
    else:
        taste = np.zeros(len(all_books))

    all_books = all_books.copy()
    all_books["semantic_score"] = semantic
    all_books["taste_score"] = taste
    average_rating = pd.to_numeric(all_books["average_rating"], errors="coerce")
    ratings_count = pd.to_numeric(all_books["ratings_count"], errors="coerce")
    quality = ((average_rating.fillna(3.0) - 1.0) / 4.0).clip(0, 1)
    popularity = np.log1p(ratings_count.fillna(0))
    max_popularity = popularity.max()
    if max_popularity > 0:
        popularity = popularity / max_popularity
    all_books["quality_score"] = quality
    all_books["base_score"] = (
        0.60 * all_books["semantic_score"]
        + 0.25 * all_books["taste_score"]
        + 0.10 * quality
        + 0.05 * popularity
    )

    backlog_scored = all_books[all_books["book_id"].isin(backlog["book_id"])].copy()
    on_list = backlog_scored.sort_values("base_score", ascending=False).iloc[0]

    external_ids = set(external_candidates["book_id"])
    external_scored = all_books[all_books["book_id"].isin(external_ids)].copy()
    outside = external_scored.sort_values("base_score", ascending=False).iloc[0]

    surprise_pool = external_scored[
        external_scored["book_id"].ne(outside["book_id"])
    ].copy()
    relevance_floor = max(0.01, float(external_scored["semantic_score"].quantile(0.25)))
    relevant_surprises = surprise_pool[
        surprise_pool["semantic_score"].ge(relevance_floor)
    ]
    if not relevant_surprises.empty:
        surprise_pool = relevant_surprises
    surprise_pool["surprise_score"] = (
        0.35 * surprise_pool["semantic_score"]
        + 0.30 * (1.0 - surprise_pool["taste_score"].clip(0, 1))
        + 0.25 * surprise_pool["quality_score"]
        + 0.10 * (1.0 - surprise_pool["base_score"].rank(pct=True))
    )
    surprising = surprise_pool.sort_values("surprise_score", ascending=False).iloc[0]

    return [
        _to_recommendation(on_list, "sa_liste", user_input),
        _to_recommendation(outside, "van_liste", user_input),
        _to_recommendation(surprising, "neocekivana", user_input, surprise=True),
    ]


def _to_recommendation(
    row: pd.Series,
    kind: RecommendationKind,
    user_input: str,
    surprise: bool = False,
) -> Recommendation:
    subjects = top_terms(str(row.get("subjects", "")), limit=4)
    subject_text = ", ".join(subjects[:3]) if subjects else "temama i tonu knjige"
    semantic_percent = int(round(float(row.get("semantic_score", 0)) * 100))
    if kind == "sa_liste":
        reason = (
            f"Već je na tvojoj `to-read` polici; poklapa se sa unosom „{user_input}“ "
            f"kroz {subject_text} (tekstualna sličnost {semantic_percent}%)."
        )
    elif surprise:
        reason = (
            f"Kontrolisano iznenađenje: zadržava vezu sa unosom kroz {subject_text}, "
            "ali je udaljenije od obrasca tvojih visoko ocenjenih knjiga."
        )
    else:
        reason = (
            f"Nije u tvojoj biblioteci, a najbolje spaja unos sa tvojim dosadašnjim "
            f"ukusom; najjači signali su {subject_text}."
        )

    average_rating = pd.to_numeric(row.get("average_rating"), errors="coerce")
    publication_year = pd.to_numeric(row.get("publication_year"), errors="coerce")
    return Recommendation(
        kind=kind,
        title=str(row.get("title", "Unknown title")),
        author=str(row.get("author", "Unknown author")),
        score=round(float(row.get("surprise_score", row.get("base_score", 0))), 4),
        reason=reason,
        subjects=subjects,
        average_rating=(
            None if pd.isna(average_rating) else round(float(average_rating), 2)
        ),
        publication_year=None if pd.isna(publication_year) else int(publication_year),
        cover_url=str(row.get("cover_url", "") or ""),
        openlibrary_id=str(row.get("openlibrary_id", "") or ""),
    )


import pandas as pd

from book_recommender.recommend import (
    build_candidate_queries,
    exclude_known_books,
    normalize_preference_text,
    recommend_three,
)


def test_serbian_preference_adds_english_concepts() -> None:
    normalized = normalize_preference_text("Želim mračnu fantastiku i magiju")
    assert "fantasy" in normalized
    assert "magic" in normalized
    assert "dark" in normalized


def test_candidate_queries_are_broad_and_english() -> None:
    queries = build_candidate_queries(
        "Želim mračnu fantastiku, jake likove i političke spletke"
    )

    assert queries == ["dark fantasy", "fantasy politics", "fantasy"]


def test_exclude_known_books_matches_title_and_author() -> None:
    library = pd.DataFrame(
        {
            "title": ["Dune"],
            "author": ["Frank Herbert"],
            "isbn10": [""],
            "isbn13": ["9780441172719"],
        }
    )
    candidates = pd.DataFrame(
        {
            "title": ["Dune", "Neuromancer"],
            "author": ["Frank Herbert", "William Gibson"],
            "isbn10_api": ["", ""],
            "isbn13_api": ["9780441172719", "9780441569595"],
        }
    )

    result = exclude_known_books(library, candidates)
    assert result["title"].tolist() == ["Neuromancer"]


def test_recommendation_returns_three_distinct_lanes() -> None:
    library = pd.DataFrame(
        {
            "book_id": ["g:1", "g:2", "g:3"],
            "title": ["Dark Magic", "Space War", "Dragon Road"],
            "author": ["A", "B", "C"],
            "subjects": [
                "Fantasy | Magic",
                "Science fiction | War",
                "Fantasy | Dragons",
            ],
            "description": ["dark magical quest", "space fleet", "dragon adventure"],
            "my_review": ["excellent magic", "", ""],
            "my_rating": [5, 0, 0],
            "average_rating": [4.5, 4.0, 4.2],
            "ratings_count": [100, 50, 70],
            "exclusive_shelf": ["read", "to-read", "to-read"],
            "publication_year": [2020, 2021, 2019],
            "cover_url": ["", "", ""],
            "openlibrary_id": ["", "", ""],
        }
    )
    candidates = pd.DataFrame(
        {
            "book_id": ["ol:1", "ol:2", "ol:3"],
            "title": ["The Black Spell", "A Wizard's Trial", "Strange Gods"],
            "author": ["D", "E", "F"],
            "subjects": [
                "Dark fantasy | Magic",
                "Fantasy | Wizards",
                "Mythology | Horror",
            ],
            "description": ["dark magic", "wizard magic adventure", "gods and terror"],
            "my_review": ["", "", ""],
            "my_rating": [0, 0, 0],
            "average_rating": [4.4, 4.1, 4.8],
            "ratings_count": [200, 100, 20],
            "exclusive_shelf": ["", "", ""],
            "publication_year": [2022, 2018, 2000],
            "cover_url": ["", "", ""],
            "openlibrary_id": ["1", "2", "3"],
        }
    )

    result = recommend_three(library, candidates, "mračna fantastika sa magijom")

    assert [item.kind for item in result] == [
        "sa_liste",
        "van_liste",
        "neocekivana",
    ]
    assert len({item.title for item in result}) == 3


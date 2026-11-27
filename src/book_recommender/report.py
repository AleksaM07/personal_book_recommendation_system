"""Markdown KPI and recommendation reports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from book_recommender.recommend import Recommendation


def write_kpi_report(
    books: pd.DataFrame, user_kpis: pd.DataFrame, output_path: Path
) -> Path:
    """Write a readable portfolio KPI report."""
    values = user_kpis.set_index("kpi")["value"]
    top_authors = books["author"].value_counts().head(10)
    rated = books[books["my_rating"].gt(0)]
    favorite_authors = (
        rated.groupby("author")
        .agg(books=("book_id", "count"), average_rating=("my_rating", "mean"))
        .query("books >= 2")
        .sort_values(["average_rating", "books"], ascending=False)
        .head(10)
    )
    rating_distribution = rated["my_rating"].value_counts().sort_index()

    lines = [
        "# Izveštaj lične biblioteke",
        "",
        "## Glavni KPI-jevi",
        "",
        f"- Knjige u biblioteci: **{int(values['library_books'])}**",
        f"- Pročitano: **{int(values['books_read'])}** "
        f"({values['completion_rate']:.1%})",
        f"- `to-read` backlog: **{int(values['backlog_books'])}**",
        f"- Prosečna lična ocena: **{values['average_personal_rating']:.2f}/5**",
        f"- Odstupanje od kataloške ocene: "
        f"**{values['rating_bias_vs_catalog']:+.2f}** zvezdice",
        f"- Procena pročitanih strana: **{int(values['estimated_pages_read']):,}**",
        f"- Pokrivenost recenzijama: **{values['review_coverage']:.1%}**",
        f"- ISBN pokrivenost: **{values['isbn_coverage']:.1%}**",
        f"- API metadata pokrivenost: **{values['api_metadata_coverage']:.1%}**",
        "",
        "## Najzastupljeniji autori",
        "",
        "| Autor | Broj knjiga |",
        "|---|---:|",
    ]
    lines.extend(f"| {author} | {count} |" for author, count in top_authors.items())
    lines.extend(
        [
            "",
            "## Omiljeni autori (najmanje 2 ocenjene knjige)",
            "",
            "| Autor | Ocenjene knjige | Prosek |",
            "|---|---:|---:|",
        ]
    )
    lines.extend(
        f"| {author} | {int(row.books)} | {row.average_rating:.2f} |"
        for author, row in favorite_authors.iterrows()
    )
    lines.extend(
        [
            "",
            "## Raspodela ličnih ocena",
            "",
            "| Ocena | Knjige |",
            "|---:|---:|",
        ]
    )
    lines.extend(
        f"| {int(rating)} | {int(count)} |"
        for rating, count in rating_distribution.items()
    )
    lines.extend(
        [
            "",
            "## Kako čitati napredne KPI-jeve",
            "",
            "Tabela `book_kpis` u DuckDB-u sadrži strukturne, tekstualne, "
            "popularnosne i semantičke karakteristike. `NULL` znači da izvor nema "
            "potreban podatak; sistem ne izmišlja prodaju, demografiju ili istorijske "
            "trendove.",
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def write_recommendation_report(
    user_input: str,
    recommendations: list[Recommendation],
    markdown_path: Path,
    json_path: Path,
) -> tuple[Path, Path]:
    """Persist the latest explainable recommendations."""
    labels = {
        "sa_liste": "Sa tvoje liste",
        "van_liste": "Van tvoje liste",
        "neocekivana": "Neočekivana",
    }
    lines = [
        "# Tvoje tri preporuke",
        "",
        f"> Unos: {user_input}",
        "",
    ]
    for index, recommendation in enumerate(recommendations, start=1):
        catalog_rating = (
            recommendation.average_rating
            if recommendation.average_rating is not None
            else "n/a"
        )
        lines.extend(
            [
                f"## {index}. {labels[recommendation.kind]} — {recommendation.title}",
                "",
                f"**Autor:** {recommendation.author}",
                "",
                recommendation.reason,
                "",
                f"**Godina:** {recommendation.publication_year or 'nepoznata'} · "
                f"**Open Library ocena:** {catalog_rating}",
                "",
            ]
        )
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "input": user_input,
                "recommendations": [item.to_dict() for item in recommendations],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return markdown_path, json_path


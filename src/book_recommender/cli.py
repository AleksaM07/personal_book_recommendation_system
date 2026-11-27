"""Command-line interface for ETL, KPIs, and recommendations."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import requests
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from book_recommender.api import OpenLibraryClient
from book_recommender.config import Settings
from book_recommender.extract import load_goodreads_csv
from book_recommender.pipeline import run_etl
from book_recommender.recommend import (
    build_candidate_queries,
    exclude_known_books,
    prepare_candidates,
    recommend_three,
)
from book_recommender.report import write_recommendation_report
from book_recommender.storage import read_table

CONSOLE = Console()
ERROR_CONSOLE = Console(stderr=True)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="books", description="Lični ETL i sistem za preporuku knjiga"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Prikaži detaljne logove"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    etl = subparsers.add_parser("etl", help="Pokreni ceo ETL")
    etl.add_argument("--csv", type=Path, default=Settings().csv_path)
    etl.add_argument(
        "--allow-api",
        action="store_true",
        help="Dozvoli slanje ISBN-ova Open Library API-ju radi obogaćivanja",
    )
    etl.add_argument("--refresh-api", action="store_true")

    subparsers.add_parser("kpis", help="Prikaži glavne KPI-jeve iz warehouse-a")

    recommend = subparsers.add_parser("recommend", help="Preporuči tačno tri knjige")
    recommend.add_argument("preference", help="Slobodan opis onoga što želiš da čitaš")
    recommend.add_argument(
        "--allow-api",
        action="store_true",
        help="Dozvoli slanje ovog unosa Open Library Search API-ju",
    )
    recommend.add_argument("--candidate-limit", type=int, default=70)

    import_goodreads = subparsers.add_parser(
        "import-goodreads",
        help="Uvezi svež Goodreads CSV export i pokreni ETL",
    )
    import_goodreads.add_argument(
        "csv",
        type=Path,
        help="Putanja do CSV-a preuzetog sa Goodreads Import & Export stranice",
    )
    import_goodreads.add_argument(
        "--output",
        type=Path,
        default=Settings().goodreads_latest_path,
        help="Projektna putanja na kojoj se čuva najnoviji snapshot",
    )
    import_goodreads.add_argument(
        "--no-etl",
        action="store_true",
        help="Samo napravi CSV, bez automatskog ETL-a",
    )
    import_goodreads.add_argument(
        "--allow-openlibrary",
        action="store_true",
        help="Tokom ETL-a obogati nove ISBN-ove preko Open Library API-ja",
    )
    return parser


def command_etl(args: argparse.Namespace) -> None:
    """Execute the ETL command."""
    result = run_etl(
        csv_path=args.csv,
        allow_api=args.allow_api,
        refresh_api=args.refresh_api,
    )
    CONSOLE.print(
        Panel.fit(
            f"[green]ETL završen[/green]\n"
            f"Knjige: {result['book_count']}\n"
            f"API zapisi: {result['api_record_count']}\n"
            f"Dimenzija vektora: {result['vector_dimension']}\n"
            f"Baza: {result['database_path']}\n"
            f"Izveštaj: {result['report_path']}",
            title="Personal Book Recommender",
        )
    )


def command_kpis(_: argparse.Namespace) -> None:
    """Display user KPIs."""
    kpis = read_table(Settings().database_path, "user_kpis")
    table = Table(title="KPI biblioteke")
    table.add_column("KPI")
    table.add_column("Vrednost", justify="right")
    table.add_column("Jedinica")
    for row in kpis.itertuples(index=False):
        value = f"{row.value:.2%}" if row.unit == "ratio" else f"{row.value:,.2f}"
        table.add_row(str(row.kpi), value, str(row.unit))
    CONSOLE.print(table)


def command_recommend(args: argparse.Namespace) -> None:
    """Fetch external candidates and print three recommendation lanes."""
    if not args.allow_api:
        raise ValueError(
            "Preporuke van tvoje liste traže Open Library pretragu. "
            "Ponovi komandu sa --allow-api; šalje se samo tekst trenutnog unosa."
        )
    settings = Settings()
    library = read_table(settings.database_path, "books")
    client = OpenLibraryClient(settings.api_contact)
    CONSOLE.print(
        "[dim]Pretražujem Open Library i rangiram kandidate (obično 2–20 s)...[/dim]"
    )
    queries = build_candidate_queries(args.preference)
    per_query_limit = max(20, min(50, args.candidate_limit // len(queries)))
    raw_candidates = []
    for query in queries:
        raw_candidates.extend(client.search(query, limit=per_query_limit))
    candidates = exclude_known_books(library, prepare_candidates(raw_candidates))
    recommendations = recommend_three(library, candidates, args.preference)
    markdown_path, _ = write_recommendation_report(
        args.preference,
        recommendations,
        settings.report_dir / "latest_recommendations.md",
        settings.report_dir / "latest_recommendations.json",
    )

    labels = {
        "sa_liste": "1 · SA TVOJE LISTE",
        "van_liste": "2 · VAN TVOJE LISTE",
        "neocekivana": "3 · NEOČEKIVANA",
    }
    styles = {"sa_liste": "cyan", "van_liste": "green", "neocekivana": "magenta"}
    for item in recommendations:
        metadata = []
        if item.publication_year:
            metadata.append(str(item.publication_year))
        if item.average_rating is not None:
            metadata.append(f"OL {item.average_rating:.2f}/5")
        CONSOLE.print(
            Panel(
                f"[bold]{item.title}[/bold]\n{item.author}\n"
                f"[dim]{' · '.join(metadata)}[/dim]\n\n{item.reason}",
                title=labels[item.kind],
                border_style=styles[item.kind],
            )
        )
    CONSOLE.print(f"[dim]Sačuvano u {markdown_path}[/dim]")


def command_import_goodreads(args: argparse.Namespace) -> None:
    """Validate a Goodreads export, snapshot it, and optionally run the ETL."""
    settings = Settings()
    source_path = args.csv.expanduser().resolve()
    library = load_goodreads_csv(source_path)
    output_path = args.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if source_path != output_path:
        shutil.copy2(source_path, output_path)
    CONSOLE.print(
        f"[green]Goodreads export validiran i sačuvan:[/green] {output_path}\n"
        f"Knjige: {len(library)}"
    )
    if args.no_etl:
        return
    CONSOLE.print("[dim]Pokrećem ETL nad najnovijim Goodreads exportom...[/dim]")
    result = run_etl(
        csv_path=output_path,
        allow_api=args.allow_openlibrary,
        settings=settings,
    )
    CONSOLE.print(
        f"[green]Sync + ETL završeni.[/green] Knjige: {result['book_count']} · "
        f"Baza: {result['database_path']}"
    )


def main() -> None:
    """Run the command-line interface."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    commands = {
        "etl": command_etl,
        "kpis": command_kpis,
        "recommend": command_recommend,
        "import-goodreads": command_import_goodreads,
    }
    try:
        commands[args.command](args)
    except (FileNotFoundError, ValueError, requests.RequestException) as exc:
        ERROR_CONSOLE.print(f"[red]Greška:[/red] {exc}")
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()


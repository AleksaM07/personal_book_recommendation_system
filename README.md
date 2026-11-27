# Personal Book Recommendation System

Lokalni ETL, analitika i objašnjiv sistem preporuke nad Goodreads izvozom.
Projekat koristi CSV kao izvor tvog ličnog ponašanja, Open Library API za
bibliografsko obogaćivanje i kandidate van biblioteke, DuckDB kao lokalni
warehouse, TF-IDF vektore za semantičku sličnost i Prefect za jedan jasan DAG.

## Šta dobijaš

- `get_data.py`: API extract sa retry, rate-limit i lokalnim JSONL cache-om.
- ETL: extract → transform → load u `data/processed/books.duckdb`.
- KPI-jevi: strukturni, popularnosni, tekstualni, semantički i portfolio KPI-jevi.
- Vektori: do 5.000 TF-IDF dimenzija, centroid ukusa, novelty i top-5 similarity graf.
- Preporuka: jedna knjiga sa `to-read` liste, jedna van cele biblioteke i jedna
  kontrolisano neočekivana.
- Izveštaji: `reports/kpi_report.md` i `reports/latest_recommendations.md`.
- Prefect DAG: `flows/book_etl_flow.py`.

Goodreads je ovde namerno samo CSV seed. Ne oslanjamo se na stari Goodreads API.
Open Library se koristi kao otvoren, niskofrekventan metadata/search servis i
odgovori se keširaju.

## Instalacija

Python 3.11+:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[orchestration,dev]"
```

Opcionalno postavi kontakt koji Open Library traži za identifikovane API pozive:

```powershell
$env:OPENLIBRARY_CONTACT = "tvoj-email@example.com"
```

Kontakt se šalje samo u `User-Agent` zaglavlju; ne upisuje se u bazu ili log.

## Pokretanje

### Najnovije stanje sa Goodreads-a

Goodreads je ugasio developer API, a od oktobra 2026. i RSS police. Jedini
podržani kompletan izvor je korisnički CSV export:

1. Otvori `https://www.goodreads.com/review/import`.
2. Klikni **Export Library** i sačekaj da Goodreads napravi fajl.
3. Preuzmi CSV, pa prosledi njegovu putanju:

```powershell
books import-goodreads "C:\Users\aleks\Downloads\goodreads_library_export.csv" --allow-openlibrary
```

Komanda validira export, kopira ga u `data/raw/goodreads_latest.csv`, obogaćuje
samo nove ISBN-ove iz postojećeg Open Library cache-a/API-ja i automatski pokreće
ceo ETL. Originalni fajl u `Downloads` ostaje nepromenjen.

Samo validacija i projektni snapshot, bez ETL-a:

```powershell
books import-goodreads "C:\putanja\do\exporta.csv" --no-etl
```

Prvi lokalni ETL bez mreže:

```powershell
books etl
```

ETL sa bibliografskim API obogaćivanjem (eksplicitno odobrava slanje ISBN-ova):

```powershell
books etl --allow-api
```

Isto možeš prvo pokrenuti samo kao extract:

```powershell
python get_data.py --allow-api
```

Prikaži KPI-jeve:

```powershell
books kpis
```

Dobij tri preporuke iz prirodnog unosa na srpskom ili engleskom:

```powershell
books recommend "Želim mračnu fantastiku, jake likove i političke spletke" --allow-api
```

`--allow-api` za preporuku šalje Open Library-ju samo tekst trenutnog upita, ne
celu biblioteku. Rezultat se prikazuje u lepim panelima i čuva kao Markdown i JSON.

Pokreni orkestracioni DAG:

```powershell
python flows/book_etl_flow.py
```

Za Prefect UI možeš opciono pokrenuti `prefect server start`; sam DAG radi i bez
stalnog servera.

## Warehouse

DuckDB sadrži:

| Tabela/view | Sadržaj |
|---|---|
| `books` | Kurirani Goodreads + API podaci i deterministički KPI-jevi |
| `book_vectors` | Vektori i semantički KPI-jevi |
| `book_similarity_edges` | Top-5 suseda po knjizi (influence/similarity graf) |
| `book_kpis` | Jedinstven view svih book-level KPI-jeva |
| `user_kpis` | KPI-jevi tvoje biblioteke i čitalačkog ponašanja |
| `etl_runs` | Audit istorija ETL izvršavanja |

Primer Python/DuckDB analize:

```python
import duckdb

with duckdb.connect("data/processed/books.duckdb", read_only=True) as connection:
    result = connection.sql("""
        SELECT title, author, novelty_score, taste_similarity_score
        FROM book_kpis
        ORDER BY taste_similarity_score DESC
        LIMIT 10
    """).df()
```

Ili otvori bazu sa `duckdb data/processed/books.duckdb` i koristi običan SQL.

## KPI logika i ograničenja

Implementirani su, kada izvor ima podatke:

- author count, age, edition/language count, series flag/index, subject entropy,
  publisher frequency rank;
- rating percentile, `log1p(ratings_count)` popularity, ratings-per-year
  longevity i shelf penetration;
- word count, lexical richness, sentence complexity, približan Flesch score,
  dialogue/passive voice proxy;
- dominantne TF-IDF teme, žanrovski centroid i cross-genre overlap;
- novelty, similarity prema centroidu tvojih ocena 4–5, author consistency,
  cohort novelty/performance i similarity graph;
- biblioteka, completion, backlog, rating bias, pages read, review/ISBN/API coverage.

`NULL` je ispravan rezultat kada Open Library ili CSV nemaju ulaz. Prodaja,
prihod, marketing, prava demografija, istorijska brzina preuzimanja i pravi
„ahead-of-its-time” signal se ne izmišljaju. Flesch i passive-voice metrike su
korisne prvenstveno za engleski tekst. `subject_entropy` je proxy zasnovan na
broju ravnomerno ponderisanih tagova, ne naučena distribucija tema.

## Zašto nema LLM-a u prvoj verziji

Za 405 knjiga TF-IDF je brži, lokalni, besplatan i objašnjiv. Mali LLM bi najviše
ulepšao tekst obrazloženja, ali ne bi automatski poboljšao rangiranje, a dodao bi
trošak i privatnosni rizik. Arhitektura odvaja ranking od prikaza, pa se lokalni
Ollama model kasnije može dodati samo kao opcioni „writer”, bez menjanja ETL-a.

## Testovi i kvalitet

```powershell
pytest
ruff check .
```

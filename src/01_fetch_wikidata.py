"""Сбор людей из Wikidata через QLever SPARQL.

Батчи по году рождения (1900-1990), каждый год сохраняется в
data/raw/qlever_people_YYYY.parquet — при падении скрипт продолжает с места остановки.
Затем отдельные запросы: место рождения -> страна (P17), метки профессий.
Итог объединяется в data/interim/wikidata_all.parquet.
"""

import argparse
import io
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

ENDPOINT = "https://qlever.dev/api/wikidata"
UA = "zodiac-research-bot (https://github.com/ya5an/zodiac-study; asan3demir@gmail.com)"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
YEARS = range(1900, 1991)

PREFIXES = """\
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX p: <http://www.wikidata.org/prop/>
PREFIX psv: <http://www.wikidata.org/prop/statement/value/>
PREFIX wikibase: <http://wikiba.se/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
"""

PEOPLE_QUERY = PREFIXES + """\
SELECT ?person ?name ?dob ?calendar ?rank ?sitelinks
       (GROUP_CONCAT(DISTINCT STR(?occ); SEPARATOR="|") AS ?occupations)
       (GROUP_CONCAT(DISTINCT STR(?cit); SEPARATOR="|") AS ?citizenships)
       (GROUP_CONCAT(DISTINCT STR(?pob); SEPARATOR="|") AS ?places_birth)
       (GROUP_CONCAT(DISTINCT STR(?gen); SEPARATOR="|") AS ?genders)
WHERE {{
  ?person wdt:P31 wd:Q5 .
  ?person p:P569 ?st .
  ?st psv:P569 ?v .
  ?st wikibase:rank ?rank .
  FILTER(?rank != wikibase:DeprecatedRank)
  ?v wikibase:timePrecision 11 .
  ?v wikibase:timeValue ?dob .
  ?v wikibase:timeCalendarModel ?calendar .
  FILTER(?dob >= "{y}-01-01T00:00:00Z"^^<http://www.w3.org/2001/XMLSchema#dateTime>)
  FILTER(?dob < "{y1}-01-01T00:00:00Z"^^<http://www.w3.org/2001/XMLSchema#dateTime>)
  ?person wikibase:sitelinks ?sitelinks .
  OPTIONAL {{ ?person rdfs:label ?name . FILTER(LANG(?name) = "en") }}
  OPTIONAL {{ ?person wdt:P106 ?occ . }}
  OPTIONAL {{ ?person wdt:P27 ?cit . }}
  OPTIONAL {{ ?person wdt:P19 ?pob . }}
  OPTIONAL {{ ?person wdt:P21 ?gen . }}
}}
GROUP BY ?person ?name ?dob ?calendar ?rank ?sitelinks
"""

PLACE_COUNTRY_QUERY = PREFIXES + """\
SELECT DISTINCT ?place ?country WHERE {
  ?person wdt:P31 wd:Q5 ; wdt:P19 ?place .
  ?place wdt:P17 ?country .
}
"""

OCC_LABEL_QUERY = PREFIXES + """\
SELECT ?occ (SAMPLE(?l) AS ?label) WHERE {
  ?person wdt:P31 wd:Q5 ; wdt:P106 ?occ .
  ?occ rdfs:label ?l . FILTER(LANG(?l) = "en")
}
GROUP BY ?occ
"""


def run_query(query: str, retries: int = 5) -> pd.DataFrame:
    for attempt in range(retries):
        try:
            r = requests.get(
                ENDPOINT,
                params={"query": query},
                headers={"Accept": "text/csv", "User-Agent": UA},
                timeout=600,
            )
            r.raise_for_status()
            return pd.read_csv(io.BytesIO(r.content))
        except Exception as e:
            wait = 2 ** (attempt + 2)
            print(f"  retry {attempt + 1}/{retries} after error: {e} (wait {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError("query failed after retries")


def strip_entity_prefix(s: pd.Series) -> pd.Series:
    return s.str.replace("http://www.wikidata.org/entity/", "", regex=False)


def record_index(reference: Path) -> None:
    target = reference / "qlever_index.json"
    if any(RAW.glob("qlever_people_*.parquet")):
        # При возобновлении годовые файлы принадлежат начатой ранее выгрузке.
        if not json.loads(target.read_text()).get("collection_date_utc"):
            raise ValueError("Для существующей выгрузки не указана дата начала")
        return
    started = datetime.now(UTC).date().isoformat()
    response = requests.get(ENDPOINT, params={"cmd": "stats"},
                            headers={"User-Agent": UA}, timeout=60)
    response.raise_for_status()
    stats = response.json()
    if not stats.get("name-index"):
        raise ValueError("QLever не вернул описание индекса")
    stats["collection_date_utc"] = started
    with TemporaryDirectory(dir=reference) as directory:
        tmp = Path(directory) / target.name
        tmp.write_text(json.dumps(stats, ensure_ascii=False, indent=4) + "\n")
        tmp.replace(target)


def fetch_people() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        out = RAW / f"qlever_people_{y}.parquet"
        if out.exists():
            continue
        t0 = time.time()
        df = run_query(PEOPLE_QUERY.format(y=y, y1=y + 1))
        for col in ("person", "calendar"):
            df[col] = strip_entity_prefix(df[col])
        for col in ("occupations", "citizenships", "places_birth", "genders"):
            df[col] = strip_entity_prefix(df[col].fillna(""))
        df["rank"] = df["rank"].str.replace("http://wikiba.se/ontology#", "", regex=False)
        df.to_parquet(out, index=False)
        print(f"{y}: {len(df)} rows in {time.time() - t0:.1f}s", flush=True)
        time.sleep(1)


def fetch_aux() -> None:
    pc = RAW / "place_country.parquet"
    if not pc.exists():
        df = run_query(PLACE_COUNTRY_QUERY)
        df["place"] = strip_entity_prefix(df["place"])
        df["country"] = strip_entity_prefix(df["country"])
        df.to_parquet(pc, index=False)
        print(f"place->country: {len(df)} rows", flush=True)
    ol = RAW / "occupation_labels.parquet"
    if not ol.exists():
        df = run_query(OCC_LABEL_QUERY)
        df["occ"] = strip_entity_prefix(df["occ"])
        df.to_parquet(ol, index=False)
        print(f"occupation labels: {len(df)} rows", flush=True)


def merge() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    parts = [pd.read_parquet(RAW / f"qlever_people_{y}.parquet") for y in YEARS]
    allp = pd.concat(parts, ignore_index=True)
    allp.to_parquet(INTERIM / "wikidata_all.parquet", index=False)
    print(f"merged: {len(allp)} rows -> {INTERIM / 'wikidata_all.parquet'}", flush=True)


def fetch_geography(reference: Path) -> None:
    """Обновить коды и континенты. При нескольких ответах сохранить прежний,
    если он всё ещё есть в Wikidata, иначе выбрать первый код по алфавиту."""
    for column, prop, filename in [("iso3", "P298", "country_iso3.parquet"),
                                   ("continent", "P30", "country_continent.parquet")]:
        old = pd.read_parquet(reference / filename)
        countries = sorted(set(old["country"]) | {"Q55", "Q756617"})
        values = " ".join("wd:" + qid for qid in countries)
        selector = "{ VALUES ?country { " + values + " } } UNION { ?country wdt:P298 ?code . }"
        label = ' OPTIONAL { ?country rdfs:label ?label . FILTER(LANG(?label)="en") }'
        include_label = column == "iso3"
        query = (PREFIXES + "SELECT DISTINCT ?country ?" + column
                 + (" ?label" if include_label else "") + " WHERE { { " + selector
                 + " } ?country wdt:" + prop + " ?" + column + " . "
                 + (label if include_label else "") + " }")
        df = run_query(query)
        df["country"] = strip_entity_prefix(df["country"])
        if column == "continent":
            df[column] = strip_entity_prefix(df[column])
        prior = old[["country", column]].drop_duplicates("country").assign(previous=True)
        df = df.merge(prior, on=["country", column], how="left")
        df = df.sort_values(["country", "previous", column], ascending=[True, False, True])
        df = df.drop_duplicates("country").drop(columns="previous").reset_index(drop=True)
        df.to_parquet(reference / filename, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geography", action="store_true",
                        help="также обновить справочники P298 и P30 из текущего индекса")
    args = parser.parse_args()
    record_index(ROOT / "data/reference")
    if args.geography:
        fetch_geography(ROOT / "data/reference")
    fetch_people()
    fetch_aux()
    merge()
    print("DONE", flush=True)

"""Загрузка внешних снимков, не входящих в Git (лицензии источников не проверены
на право распространения), в data/raw с проверкой SHA256.

Закреплённые источники (скачиваются побайтово те же версии, на которых получены
результаты; несовпадение хеша — ошибка):
- Pantheon 2020 (шаг 04, таксономия профессий);
- Transfermarkt players.csv, HF ngeorgea/transfermarkt-player-scores, ревизия
  проверена 2026-11-29 (шаг 09);
- индекс EveryPolitician countries.json, коммит 158e95f (шаг 09); popolo-файлы
  легислатур адресуются в нём по конкретному коммиту, поэтому сборка политиков
  детерминирована и её результат тоже проверяется по SHA256.

Живой источник:
- Nobel Prize API (шаги 08, 09) — выгружается постранично целиком; хеш
  зафиксированной выгрузки хранится в DATA_MANIFEST.md, расхождение — предупреждение.

Запуск: python src/00_fetch_external.py [--force]
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "zodiac-research-bot (https://github.com/ya5an/zodiac-study)"}

PINNED = {
    "pantheon_person_2020.csv.bz2": (
        "https://storage.googleapis.com/pantheon-public-data/person_2020_update.csv.bz2",
        "c32c2034bd9f7bbf12ad4f27ab1e381b41568a509b46484e417825f390503e99"),
    "transfermarkt_players.csv": (
        "https://huggingface.co/datasets/ngeorgea/transfermarkt-player-scores/resolve/"
        "76d6fcbd6e23af5133a8a075f4fbbf764b804715/players.csv",
        "ea3a3903eda7d40cbf265b3e470307ea60622d7d03a7de06a055b2f1d36bc727"),
    "everypolitician_countries.json": (
        "https://raw.githubusercontent.com/everypolitician/everypolitician-data/"
        "158e95fcb8e9cb4c9b4f547f24a5bdfd3c8dae23/countries.json",  # ревизия индекса
        "368b46673874f492b73b1d90d20b7e7d222b10703d6b3063f6f3bade12fd0d25"),
}
# сборка из закреплённых popolo-файлов детерминирована: хеш результата известен
EP_PERSONS_SHA256 = "2e65badf4cb800828a9521fa0e21e4519ad80413bc96761069940ec9004d128c"
NOBEL_URL = "https://api.nobelprize.org/2.1/laureates"
NOBEL_SHA256 = "b7d78c6bc1cf466d1c19dcbcabf2ae8e285b1a4e7fa70c03f6c4c0d4048b30fc"  # выгрузка 2026-11-29


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_pinned(name: str, url: str, expected: str, force: bool) -> None:
    path = RAW / name
    if path.exists() and not force and sha256(path) == expected:
        print(f"{name}: уже есть, хеш совпадает")
        return
    r = requests.get(url, headers=UA, timeout=600)
    r.raise_for_status()
    got = hashlib.sha256(r.content).hexdigest()
    if got != expected:
        raise RuntimeError(f"{name}: SHA256 {got} != ожидаемого {expected}")
    path.write_bytes(r.content)
    print(f"{name}: скачан, хеш совпадает")


def fetch_nobel(force: bool) -> None:
    """Все страницы API. Прежняя выгрузка брала только первую (limit=1000 из 1018)."""
    path = RAW / "nobel_laureates.json"
    if path.exists() and not force and sha256(path) == NOBEL_SHA256:
        print("nobel_laureates.json: уже есть, хеш совпадает")
        return
    laureates, offset, meta = [], 0, None
    while True:
        r = requests.get(NOBEL_URL, params={"offset": offset, "limit": 1000},
                         headers=UA, timeout=120)
        r.raise_for_status()
        page = r.json()
        meta = page["meta"]
        laureates += page["laureates"]
        offset += len(page["laureates"])
        if not page["laureates"] or offset >= meta["count"]:
            break
    if len(laureates) != meta["count"]:
        raise RuntimeError(f"Nobel: получено {len(laureates)} из {meta['count']}")
    meta = {k: v for k, v in meta.items() if k not in ("offset", "limit")}
    path.write_text(json.dumps({"laureates": laureates, "meta": meta},
                               ensure_ascii=False, sort_keys=True), encoding="utf-8")
    got = sha256(path)
    note = "совпадает с манифестом" if got == NOBEL_SHA256 else \
        f"ОТЛИЧАЕТСЯ от манифеста ({got}): API изменился, результаты 08/09 могут сдвинуться"
    print(f"nobel_laureates.json: {len(laureates)} лауреатов, хеш {note}")


def fetch_everypolitician(force: bool) -> None:
    """Политики с полной датой рождения. Единица наблюдения — человек (country, person_id):
    один человек в нескольких легислатурах страны учитывается один раз, разные люди
    с одинаковой датой рождения — каждый."""
    path = RAW / "everypolitician_persons.parquet"
    if path.exists() and not force:
        if sha256(path) == EP_PERSONS_SHA256:
            print("everypolitician_persons.parquet: уже есть, хеш совпадает")
            return
        # например, кеш до v1.3 без person_id — пересобираем
        print("everypolitician_persons.parquet: хеш не совпадает, пересборка")
    idx = json.load(open(RAW / "everypolitician_countries.json"))
    rows = []
    for c in idx:
        for leg in c["legislatures"]:
            url = leg["popolo_url"].replace(
                "https://cdn.rawgit.com/", "https://raw.githubusercontent.com/")
            r = requests.get(url, headers=UA, timeout=120)
            r.raise_for_status()  # URL закреплены на коммите: пропуск легислатуры — ошибка
            for person in r.json().get("persons", []):
                bd = person.get("birth_date", "")
                if len(bd) == 10:
                    rows.append({"country": c["name"], "person_id": person["id"],
                                 "birth_date": bd})
            time.sleep(0.1)
    df = pd.DataFrame(rows)
    conflicts = df.groupby(["country", "person_id"])["birth_date"].nunique()
    n_conf = int((conflicts > 1).sum())
    df = (df.sort_values(["country", "person_id", "birth_date"])
            .drop_duplicates(["country", "person_id"], keep="first")
            .reset_index(drop=True))
    df.to_parquet(path, index=False)
    if sha256(path) != EP_PERSONS_SHA256:
        raise RuntimeError("everypolitician_persons.parquet: сборка не совпала с манифестом "
                           "(другая версия pandas/pyarrow или изменились исходники)")
    print(f"everypolitician_persons.parquet: {len(df)} персон, "
          f"{n_conf} с разными датами в разных легислатурах (взята первая)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="перекачать всё заново")
    force = ap.parse_args().force
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in PINNED.items():
        fetch_pinned(name, url, expected, force)
    fetch_nobel(force)
    fetch_everypolitician(force)


if __name__ == "__main__":
    main()

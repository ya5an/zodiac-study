"""Общая подготовка данных для анализа (шаги 05-07).

- Аналитическая выборка по критериям PREREGISTRATION §3: исключены born_jan1,
  требуется category_primary и страна рождения.
- Флаги профессиональных групп H2-H4/H-RAE (операционализация из §1).
- Ожидаемые вероятности знаков по стратам iso3×decade из сезонного контроля.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from stats_lib import expected_sign_probs, expected_sign_var

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"
REFERENCE = ROOT / "data" / "reference"  # версионируемые справочники (см. data/reference/README.md)

MIN_STRATUM = 200   # минимальный размер страты для H1 (PREREGISTRATION §6)
MIN_CATEGORY = 5000  # минимальный размер категории (§4)

H2_OCCS = {"ACTOR"}
H3_MILITARY = {"MILITARY PERSONNEL"}
H4_OCCS = {"MUSICIAN", "SINGER", "COMPOSER", "CONDUCTOR",
           "PAINTER", "SCULPTOR", "PHOTOGRAPHER"}
RAE_SOCCER = {"SOCCER PLAYER"}
RAE_HOCKEY = {"HOCKEY PLAYER"}


# Составные королевства включают заморские территории, которых нет в сезонной
# статистике страны (HMD/HFD: без Гренландии, Фарер, Карибских частей). Место
# рождения с P17 = королевство может быть и Кюрасао, и Гренландией, поэтому для
# записей по месту рождения территория неоднозначна; для прокси по гражданству
# королевство означает гражданство страны, как у всех прочих прокси.
PROXY_ONLY_REALMS = {"Q29999": "Kingdom of the Netherlands", "Q756617": "Kingdom of Denmark"}


def _country_map(snapshot: str, column: str) -> pd.Series:
    """QID страны → значение из снимка data/reference плюс документированные
    сопоставления country_overrides.csv; исторические государства намеренно
    не сопоставляются. Для королевств см. resolve_country."""
    snap = pd.read_parquet(REFERENCE / snapshot)[["country", column]]
    over = pd.read_csv(REFERENCE / "country_overrides.csv", dtype=str)[["country", column]]
    assert not over["country"].isin(snap["country"]).any(), "override дублирует снимок"
    both = pd.concat([snap.drop_duplicates("country"), over], ignore_index=True)
    return both.set_index("country")[column]


def country_iso3_map() -> pd.Series:
    return _country_map("country_iso3.parquet", "iso3")


def country_continent_map() -> pd.Series:
    return _country_map("country_continent.parquet", "continent")


def resolve_country(df: pd.DataFrame, cmap: pd.Series) -> pd.Series:
    """birth_country → значение карты с правилом для королевств: для
    PROXY_ONLY_REALMS значение даётся только прокси по гражданству, запись
    по месту рождения остаётся без ISO/континента (ревью v1.5, 2026-09-26)."""
    out = df["birth_country"].map(cmap)
    ambiguous = df["birth_country"].isin(list(PROXY_ONLY_REALMS)) & \
        (df["country_source"] == "place_of_birth")
    return out.mask(ambiguous)


def load_analysis_frame(exclude_jan1: bool = True) -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED / "dataset_categorized.parquet")
    tax = pd.read_csv(PROCESSED / "occupation_taxonomy.csv", dtype=str)
    qid_occ = tax.dropna(subset=["pantheon_occupation"]).set_index("qid")["pantheon_occupation"]
    qid_domain = tax.dropna(subset=["domain"]).set_index("qid")["domain"]

    df["iso3"] = resolve_country(df, country_iso3_map())

    occ_d, dom_d = qid_occ.to_dict(), qid_domain.to_dict()
    flags = {"h2_actor": [], "h3_military": [], "h3_sports": [],
             "h4_music_art": [], "rae_soccer": [], "rae_hockey": []}
    for occs in df["occupations"].fillna(""):
        qids = occs.split("|") if occs else []
        occ_set = {occ_d[q] for q in qids if q in occ_d}
        dom_set = {dom_d[q] for q in qids if q in dom_d}
        flags["h2_actor"].append(bool(occ_set & H2_OCCS))
        flags["h3_military"].append(bool(occ_set & H3_MILITARY))
        flags["h3_sports"].append("SPORTS" in dom_set)
        flags["h4_music_art"].append(bool(occ_set & H4_OCCS))
        flags["rae_soccer"].append(bool(occ_set & RAE_SOCCER))
        flags["rae_hockey"].append(bool(occ_set & RAE_HOCKEY))
    for k, v in flags.items():
        df[k] = v

    keep = df["category_primary"].notna()
    if exclude_jan1:
        keep &= ~df["born_jan1"]
    df = df[keep].copy()
    return df


@lru_cache(maxsize=None)
def _seasonal() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / "seasonal_births.parquet")


@lru_cache(maxsize=8192)
def control_sign_probs(iso3: str, decade: int,
                       exclude_jan1: bool = True) -> pd.Series | None:
    """Вероятности знаков для страты iso3×decade; None если контроля нет.

    По умолчанию условные на «не рождён 1 января» — аналитическая выборка
    исключает 1 января; exclude_jan1=False для сенситивити S1 (пререг §3.5).
    """
    s = _seasonal()
    sub = s[(s["iso3"] == iso3) & (s["decade"] == decade)]
    if len(sub) != 12:
        return None
    shares = sub.set_index("month")["share_of_year"]
    return expected_sign_probs(shares, exclude_jan1=exclude_jan1)


@lru_cache(maxsize=8192)
def control_sign_var(iso3: str, decade: int) -> pd.Series | None:
    """Дисперсия оценки вероятности знака (межгодовая вариация контроля / n лет);
    None если контроля нет или в seasonal нет колонки share_var (старый parquet)."""
    s = _seasonal()
    if "share_var" not in s.columns:
        return None
    sub = s[(s["iso3"] == iso3) & (s["decade"] == decade)]
    if len(sub) != 12:
        return None
    sub = sub.set_index("month")
    return expected_sign_var(sub["share_var"], sub["n_years"])

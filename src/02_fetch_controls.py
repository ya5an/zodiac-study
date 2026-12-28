"""Контрольный датасет сезонной рождаемости.

Основной источник: Our World in Data `births-per-month-annual` (Human Mortality Database).
Семантика: среднесуточное число рождений на миллион населения, по месяцам года.
Покрытие по странам и годам определяется загруженным снимком.

Дополнительный источник (UNdata Demographic Yearbook table 55) докачивается при
доступности; при недоступности фиксируется как ограничение (см. PREREGISTRATION §5:
страты без месячного контроля не участвуют в H2-H4).

Выход: data/processed/seasonal_births.parquet со схемой
  country, iso3, decade, month, mean_daily_rate, share_of_year, n_years
где share_of_year — средняя по годам декады доля рождений года, приходящаяся на месяц
(с учётом фактических длин месяцев, включая високосные феврали).
"""

import argparse
import calendar
import io
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
REFERENCE = ROOT / "data" / "reference"
PROCESSED = ROOT / "data" / "processed"
OWID_URL = "https://ourworldindata.org/grapher/births-per-month-annual.csv"
UA = "zodiac-research-bot (https://github.com/ya5an/zodiac-study)"

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]


MAX_MONTH_RATIO = 5.0


def valid_years(df: pd.DataFrame) -> pd.Series:
    """Маска пригодных страна×год. Доля месяца считается внутри года, поэтому год
    без части месяцев подменил бы знаменатель (при пропуске января доля февраля
    28/334 вместо 28/365). Исключаются:
    - годы с пропущенными месяцами (в снимке 2026-07-11 — Belgium 1918);
    - годы с неправдоподобной внутригодовой формой: max/min среднесуточного темпа
      > MAX_MONTH_RATIO. Настоящая сезонность в снимке даёт ≤ 4.1 (Iceland 1883),
      артефакты на краях пропусков HMD — ≥ 11 (Belgium 1914, 1918; Scotland 2020);
      любой порог в (4.1, 11) исключает тот же набор.
    """
    complete = df[MONTHS].notna().all(axis=1)
    ratio = df[MONTHS].max(axis=1) / df[MONTHS].min(axis=1)
    return complete & df[MONTHS].min(axis=1).gt(0) & (ratio <= MAX_MONTH_RATIO)


def build_seasonal(df: pd.DataFrame) -> pd.DataFrame:
    required = {"Entity", "Code", "Year", *MONTHS}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"В OWID отсутствуют столбцы: {sorted(missing)}")
    ok = valid_years(df)
    for _, r in df.loc[~ok, ["Entity", "Year"]].iterrows():
        print(f"  исключён год контроля: {r['Entity']} {r['Year']}")
    df = df[ok]
    long = df.melt(
        id_vars=["Entity", "Code", "Year"],
        value_vars=MONTHS,
        var_name="month_name",
        value_name="daily_rate",
    ).dropna(subset=["daily_rate"])
    long["month"] = long["month_name"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    long["days_in_month"] = [
        calendar.monthrange(y, m)[1] for y, m in zip(long["Year"], long["month"])
    ]
    long["month_births"] = long["daily_rate"] * long["days_in_month"]
    # доля месяца внутри каждого конкретного года
    year_tot = long.groupby(["Entity", "Year"])["month_births"].transform("sum")
    long["share_of_year"] = long["month_births"] / year_tot
    long["decade"] = (long["Year"] // 10) * 10

    seasonal = (
        long.groupby(["Entity", "Code", "decade", "month"])
        .agg(
            mean_daily_rate=("daily_rate", "mean"),
            share_of_year=("share_of_year", "mean"),
            share_var=("share_of_year", "var"),  # межгодовая дисперсия доли месяца
            n_years=("Year", "nunique"),
        )
        .reset_index()
        .rename(columns={"Entity": "country", "Code": "iso3"})
    )
    seasonal["share_var"] = seasonal["share_var"].fillna(0.0)  # декады с 1 годом
    # ренормировка: средние по годам доли могут суммироваться не ровно в 1
    tot = seasonal.groupby(["country", "decade"])["share_of_year"].transform("sum")
    seasonal["share_of_year"] = seasonal["share_of_year"] / tot
    totals = seasonal.groupby(["country", "decade"])["share_of_year"].sum()
    if seasonal.empty or not (totals - 1).abs().lt(1e-9).all():
        raise ValueError("OWID не содержит пригодного сезонного контроля")
    return seasonal


def update_controls(refresh: bool) -> None:
    name = "owid_births_monthly.csv"
    outputs = {}
    if refresh:
        response = requests.get(OWID_URL, headers={"User-Agent": UA}, timeout=300)
        response.raise_for_status()
        df = pd.read_csv(io.BytesIO(response.content))
        outputs = {RAW / name: response.content, REFERENCE / name: response.content}
    else:
        df = pd.read_csv(REFERENCE / name)
    seasonal = build_seasonal(df)
    out = PROCESSED / "seasonal_births.parquet"
    outputs[out] = seasonal.to_parquet(index=False)
    # Полностью подготовить все файлы перед заменой любого из снимков.
    with ExitStack() as stack:
        staged = {}
        for target, content in outputs.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            directory = stack.enter_context(TemporaryDirectory(dir=target.parent))
            staged[target] = Path(directory) / target.name
            staged[target].write_bytes(content)
        with ExitStack() as rollback:
            for target, tmp in staged.items():
                if target.exists():
                    previous = tmp.with_name("previous")
                    shutil.copy2(target, previous)
                    tmp.replace(target)
                    rollback.callback(previous.replace, target)
                else:
                    tmp.replace(target)
                    rollback.callback(target.unlink)
            rollback.pop_all()
    print(f"{out}: {len(seasonal)} rows, "
          f"{seasonal.country.nunique()} стран, "
          f"декады {seasonal.decade.min()}-{seasonal.decade.max()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="обновить снимок OWID")
    update_controls(parser.parse_args().refresh)
